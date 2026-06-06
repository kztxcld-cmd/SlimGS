#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os
from os import makedirs
import torch
import torchvision
from random import randint
import numpy as np
from utils.loss_utils import l1_loss, ssim
from gaussian_renderer import render, network_gui
import sys
import time
from scene import Scene, GaussianModel
from utils.general_utils import safe_state, get_expon_lr_func
import uuid
from tqdm import tqdm
from utils.image_utils import psnr
from lpipsPyTorch import lpips
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams
from matplotlib import pyplot as plt
import csv
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False

try:
    from fused_ssim import fused_ssim
    FUSED_SSIM_AVAILABLE = True
except:
    FUSED_SSIM_AVAILABLE = False

try:
    from diff_gaussian_rasterization import SparseGaussianAdam
    SPARSE_ADAM_AVAILABLE = True
except:
    SPARSE_ADAM_AVAILABLE = False

layer_num = 10

def training(dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, debug_from):

    if not SPARSE_ADAM_AVAILABLE and opt.optimizer_type == "sparse_adam":
        sys.exit(f"Trying to use sparse adam but it is not installed, please install the correct rasterizer using pip install [3dgs_accel].")

    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset)
    gaussians = GaussianModel(dataset.sh_degree, opt.optimizer_type)
    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)
    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    use_sparse_adam = opt.optimizer_type == "sparse_adam" and SPARSE_ADAM_AVAILABLE 
    depth_l1_weight = get_expon_lr_func(opt.depth_l1_weight_init, opt.depth_l1_weight_final, max_steps=opt.iterations)
    # Hyperparameters for robust multi-threshold training
    # (fallback defaults are used if not registered in arguments).
    lambda_thresh_consistency = getattr(opt, "lambda_thresh_consistency", 0.01)
    lambda_thresh_robust = getattr(opt, "lambda_thresh_robust", 0.02)
    lambda_thresh_rate = getattr(opt, "lambda_thresh_rate", 0.005)
    lambda_thresh_sparse = getattr(opt, "lambda_thresh_sparse", 0.015)
    lambda_gate_reg = getattr(opt, "lambda_gate_reg", 1e-3)
    thresh_aux_delta = getattr(opt, "thresh_aux_delta", 0.35)
    target_keep_ratio = getattr(opt, "target_keep_ratio", 0.42)
    robust_softmax_temp = getattr(opt, "robust_softmax_temp", 8.0)
    # Two-stage training and delayed auxiliary-loss activation settings.
    aux_stage_start_ratio = getattr(opt, "aux_stage_start_ratio", 0.55)
    aux_start_after_densify = getattr(opt, "aux_start_after_densify", 2500)
    aux_interval_early = getattr(opt, "aux_interval_early", 25)  # Early stage: typically 20-30
    aux_interval_mid = getattr(opt, "aux_interval_mid", 10)      # Mid stage: typically 10
    aux_interval_late = getattr(opt, "aux_interval_late", 5)     # Late stage: typically 5
    # Marginal-gain self-supervision: suppress tail Gaussians whose removal
    # causes negligible reconstruction change.
    lambda_tail_margin = getattr(opt, "lambda_tail_margin", 0.05)
    tail_suppress_frac = getattr(opt, "tail_suppress_frac", 0.10)
    tail_margin_gamma = getattr(opt, "tail_margin_gamma", 3e-4)
    tail_margin_alpha = getattr(opt, "tail_margin_alpha", 2e4)
    tail_aux_min_progress = getattr(opt, "tail_aux_min_progress", 0.50)
    tail_sparse_beta = getattr(opt, "tail_sparse_beta", 3.0)

    viewpoint_stack = scene.getTrainCameras().copy()
    viewpoint_indices = list(range(len(viewpoint_stack)))
    ema_loss_for_log = 0.0
    ema_Ll1depth_for_log = 0.0

    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1
    aux_stage_start_iter = max(
        int(opt.iterations * aux_stage_start_ratio),
        int(opt.densify_from_iter + aux_start_after_densify),
    )
    for iteration in range(first_iter, opt.iterations + 1):
        # Two-stage training:
        # A) main reconstruction only
        # B) enable threshold-related auxiliary losses for compression/robustness.
        train_progress = float(iteration) / float(opt.iterations)
        use_aux_stage = iteration >= aux_stage_start_iter
        if train_progress <= 0.60:
            curr_aux_interval = aux_interval_early
        elif train_progress <= 0.85:
            curr_aux_interval = aux_interval_mid
        else:
            curr_aux_interval = aux_interval_late

        if use_aux_stage:
            # Within stage B, progressively increase regularization strength.
            phase2_end = 0.85
            if train_progress <= 0.60:
                schedule_rate = lambda_thresh_rate * 0.5
                schedule_sparse = lambda_thresh_sparse * 0.3
                scheduled_target_keep_ratio = min(target_keep_ratio + 0.08, 0.95)
            elif train_progress <= phase2_end:
                ramp_mid = (train_progress - 0.60) / (phase2_end - 0.60)
                schedule_rate = lambda_thresh_rate * (0.5 + 0.5 * ramp_mid)
                schedule_sparse = lambda_thresh_sparse * (0.3 + 0.5 * ramp_mid)
                scheduled_target_keep_ratio = target_keep_ratio + 0.08 * (1.0 - ramp_mid)
            else:
                ramp_late = (train_progress - phase2_end) / (1.0 - phase2_end)
                schedule_rate = lambda_thresh_rate * (1.0 + 0.5 * ramp_late)
                schedule_sparse = lambda_thresh_sparse * (0.8 + 0.2 * ramp_late)
                scheduled_target_keep_ratio = target_keep_ratio
        else:
            schedule_rate = 0.0
            schedule_sparse = 0.0
            scheduled_target_keep_ratio = target_keep_ratio

        if network_gui.conn == None:
            network_gui.try_connect()
        while network_gui.conn != None:
            try:
                net_image_bytes = None
                custom_cam, do_training, pipe.convert_SHs_python, pipe.compute_cov3D_python, keep_alive, scaling_modifer = network_gui.receive()
                if custom_cam != None:
                    net_image = render(custom_cam, gaussians, pipe, background, scaling_modifier=scaling_modifer, use_trained_exp=dataset.train_test_exp, separate_sh=SPARSE_ADAM_AVAILABLE)["render"]
                    net_image_bytes = memoryview((torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())
                network_gui.send(net_image_bytes, dataset.source_path)
                if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
                    break
            except Exception as e:
                network_gui.conn = None

        iter_start.record()

        gaussians.get_iteration(iteration)

        gaussians.update_learning_rate(iteration)

        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        # Pick a random Camera
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
            viewpoint_indices = list(range(len(viewpoint_stack)))
        rand_idx = randint(0, len(viewpoint_indices) - 1)
        viewpoint_cam = viewpoint_stack.pop(rand_idx)
        vind = viewpoint_indices.pop(rand_idx)

        # Render
        if (iteration - 1) == debug_from:
            pipe.debug = True

        bg = torch.rand((3), device="cuda") if opt.random_background else background
        # gaussians.iteration_update_opacity(iteration)
        render_pkg = render(viewpoint_cam, gaussians, pipe, bg, use_trained_exp=dataset.train_test_exp, separate_sh=SPARSE_ADAM_AVAILABLE)
        image, viewspace_point_tensor, visibility_filter, radii = render_pkg["render"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]

        if viewpoint_cam.alpha_mask is not None:
            alpha_mask = viewpoint_cam.alpha_mask.cuda()
            image *= alpha_mask

        # Loss
        gt_image = viewpoint_cam.original_image.cuda()
        Ll1 = l1_loss(image, gt_image)
        if FUSED_SSIM_AVAILABLE:
            ssim_value = fused_ssim(image.unsqueeze(0), gt_image.unsqueeze(0))
        else:
            ssim_value = ssim(image, gt_image)

        base_recon_loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim_value)
        main_loss = base_recon_loss
        aux_loss = torch.tensor(0.0, device=base_recon_loss.device)

        # Depth regularization
        Ll1depth_pure = 0.0
        if depth_l1_weight(iteration) > 0 and viewpoint_cam.depth_reliable:
            print("Depth regularization")
            invDepth = render_pkg["depth"]
            mono_invdepth = viewpoint_cam.invdepthmap.cuda()
            depth_mask = viewpoint_cam.depth_mask.cuda()

            Ll1depth_pure = torch.abs((invDepth  - mono_invdepth) * depth_mask).mean()
            Ll1depth = depth_l1_weight(iteration) * Ll1depth_pure 
            main_loss += Ll1depth
            Ll1depth = Ll1depth.item()
        else:
            Ll1depth = 0

        # Multi-threshold objectives: consistency + soft-max robust risk +
        # keep-ratio constraint.
        if use_aux_stage and curr_aux_interval > 0 and iteration % curr_aux_interval == 0:
            gaussians.set_threshold_shift(+thresh_aux_delta)
            render_plus = render(viewpoint_cam, gaussians, pipe, bg, use_trained_exp=dataset.train_test_exp, separate_sh=SPARSE_ADAM_AVAILABLE)["render"]
            if viewpoint_cam.alpha_mask is not None:
                render_plus = render_plus * alpha_mask
            l1_plus = l1_loss(render_plus, gt_image)
            if FUSED_SSIM_AVAILABLE:
                ssim_plus = fused_ssim(render_plus.unsqueeze(0), gt_image.unsqueeze(0))
            else:
                ssim_plus = ssim(render_plus, gt_image)
            recon_plus = (1.0 - opt.lambda_dssim) * l1_plus + opt.lambda_dssim * (1.0 - ssim_plus)

            gaussians.set_threshold_shift(-thresh_aux_delta)
            render_minus = render(viewpoint_cam, gaussians, pipe, bg, use_trained_exp=dataset.train_test_exp, separate_sh=SPARSE_ADAM_AVAILABLE)["render"]
            if viewpoint_cam.alpha_mask is not None:
                render_minus = render_minus * alpha_mask
            l1_minus = l1_loss(render_minus, gt_image)
            if FUSED_SSIM_AVAILABLE:
                ssim_minus = fused_ssim(render_minus.unsqueeze(0), gt_image.unsqueeze(0))
            else:
                ssim_minus = ssim(render_minus, gt_image)
            recon_minus = (1.0 - opt.lambda_dssim) * l1_minus + opt.lambda_dssim * (1.0 - ssim_minus)

            gaussians.set_threshold_shift(0.0)

            loss_consistency = 0.5 * (
                l1_loss(render_plus, image.detach()) + l1_loss(render_minus, image.detach())
            )

            recon_stack = torch.stack([base_recon_loss.detach(), recon_plus, recon_minus], dim=0)
            robust_weights = torch.softmax(robust_softmax_temp * recon_stack.detach(), dim=0)
            loss_robust = (robust_weights * recon_stack).sum()

            keep_base = gaussians.get_importances.mean()
            gaussians.set_threshold_shift(+thresh_aux_delta)
            keep_plus = gaussians.get_importances.mean()
            gaussians.set_threshold_shift(-thresh_aux_delta)
            keep_minus = gaussians.get_importances.mean()
            gaussians.set_threshold_shift(0.0)

            target_base = torch.tensor(scheduled_target_keep_ratio, device=keep_base.device)
            # +delta -> stricter threshold, thus lower target keep ratio;
            # -delta -> looser threshold, thus higher target keep ratio.
            target_plus = torch.tensor(max(scheduled_target_keep_ratio - 0.1, 0.02), device=keep_base.device)
            target_minus = torch.tensor(min(scheduled_target_keep_ratio + 0.1, 0.98), device=keep_base.device)
            loss_rate = ((keep_base - target_base) ** 2 + (keep_plus - target_plus) ** 2 + (keep_minus - target_minus) ** 2) / 3.0
            # Additional sparsity regularization: global mean + tail-weighted
            # penalty to suppress redundant low-importance Gaussians.
            imp_soft = gaussians.importances_activation(gaussians._importances.squeeze(-1))
            n_total = imp_soft.shape[0]
            n_tail = max(1, int(float(tail_suppress_frac) * n_total))
            _, tail_idx_sparse = torch.topk(imp_soft.detach(), n_tail, largest=False)
            tail_keep = imp_soft[tail_idx_sparse].mean()
            loss_sparse = (keep_base + keep_plus + keep_minus) / 3.0 + tail_sparse_beta * tail_keep

            aux_loss = aux_loss + lambda_thresh_consistency * loss_consistency
            aux_loss = aux_loss + lambda_thresh_robust * loss_robust
            aux_loss = aux_loss + schedule_rate * loss_rate
            aux_loss = aux_loss + schedule_sparse * loss_sparse

            # Marginal-gain self-supervision: render after suppressing a random
            # low-importance tail subset.
            # If reconstruction degradation relative to the main branch is
            # negligible, increase pressure to reduce their effective importance
            # (in sigmoid space).
            if lambda_tail_margin > 0 and train_progress >= tail_aux_min_progress:
                gaussians.set_importance_tail_suppress(tail_suppress_frac)
                try:
                    render_tail = render(
                        viewpoint_cam, gaussians, pipe, bg,
                        use_trained_exp=dataset.train_test_exp, separate_sh=SPARSE_ADAM_AVAILABLE,
                    )["render"]
                    if viewpoint_cam.alpha_mask is not None:
                        render_tail = render_tail * alpha_mask
                    l1_tail = l1_loss(render_tail, gt_image)
                    if FUSED_SSIM_AVAILABLE:
                        ssim_tail = fused_ssim(render_tail.unsqueeze(0), gt_image.unsqueeze(0))
                    else:
                        ssim_tail = ssim(render_tail, gt_image)
                    recon_tail = (1.0 - opt.lambda_dssim) * l1_tail + opt.lambda_dssim * (1.0 - ssim_tail)
                    g = recon_tail - base_recon_loss.detach()
                    w = torch.sigmoid(tail_margin_alpha * (tail_margin_gamma - g.detach()))
                    idx = gaussians._tail_suppress_idx
                    if idx is not None and idx.numel() > 0:
                        imp_s = gaussians._importances.squeeze(-1)
                        tail_soft = gaussians.importances_activation(imp_s[idx]).mean()
                        loss_tail_margin = w * tail_soft
                        aux_loss = aux_loss + lambda_tail_margin * loss_tail_margin
                finally:
                    gaussians.clear_importance_suppress()

        if use_aux_stage and hasattr(gaussians, "gate_regularization"):
            aux_loss = aux_loss + lambda_gate_reg * gaussians.gate_regularization()

        loss = main_loss + aux_loss.detach()

        with open("loss.csv", "a") as f:
            writer = csv.writer(f)
            writer.writerow([iteration, loss.item()])

        # Backpropagate the main loss through the standard path
        # (affects densify/prune statistics).
        main_loss.backward()
        # Restrict auxiliary gradients to attribute parameters to avoid
        # perturbing gradient paths that trigger point growth (xyz/viewspace).
        if aux_loss.requires_grad:
            aux_params = [gaussians._importances]
            if getattr(gaussians, "importance_gate", None) is not None:
                aux_params.extend(list(gaussians.importance_gate.parameters()))
            aux_grads = torch.autograd.grad(aux_loss, aux_params, allow_unused=True)
            for p, g in zip(aux_params, aux_grads):
                if g is None:
                    continue
                if p.grad is None:
                    p.grad = g
                else:
                    p.grad = p.grad + g

        iter_end.record()

        # mask = gaussians.iteration_update_opacity()
        # gaussians.opacity_restore()
        # gaussians.get_gradient_importance()

        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            ema_Ll1depth_for_log = 0.4 * Ll1depth + 0.6 * ema_Ll1depth_for_log

            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.{7}f}", "Depth Loss": f"{ema_Ll1depth_for_log:.{7}f}"})
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # Log and save
            training_report(tb_writer, iteration, Ll1, loss, l1_loss, iter_start.elapsed_time(iter_end), testing_iterations, scene, render, (pipe, background, 1., SPARSE_ADAM_AVAILABLE, None, dataset.train_test_exp), dataset.train_test_exp, saving_iterations)
            # if (iteration in saving_iterations):
            #     print("\n[ITER {}] Saving Gaussians".format(iteration))
            #     scene.save(iteration)

            # Densification
            if iteration < opt.densify_until_iter:
                # Keep track of max radii in image-space for pruning
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify_and_prune(opt.densify_grad_threshold, 0.005, scene.cameras_extent, size_threshold, radii)
                
                if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                    gaussians.reset_opacity()

            # Optimizer step
            if iteration < opt.iterations:
                # gaussians.iteration_update_opacity()
                gaussians.exposure_optimizer.step()
                gaussians.exposure_optimizer.zero_grad(set_to_none = True)
                if use_sparse_adam:
                    visible = radii > 0
                    gaussians.optimizer.step(visible, radii.shape[0])
                    gaussians.optimizer.zero_grad(set_to_none = True)
                else:
                    gaussians.optimizer.step()
                    gaussians.optimizer.zero_grad(set_to_none = True)

            if (iteration in checkpoint_iterations):
                state = gaussians.capture()

                # if "importances" in state:
                    # state.pop("importances")
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                torch.save((state, iteration), scene.model_path + "/chkpnt" + str(iteration) + ".pth")

def prepare_output_and_logger(args):    
    if not args.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str=os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])
        
    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok = True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    # Create Tensorboard writer
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer

def training_report(tb_writer, iteration, Ll1, loss, l1_loss, elapsed, testing_iterations, scene : Scene, renderFunc, renderArgs, train_test_exp, saving_iterations):
    if tb_writer:
        tb_writer.add_scalar('train_loss_patches/l1_loss', Ll1.item(), iteration)
        tb_writer.add_scalar('train_loss_patches/total_loss', loss.item(), iteration)
        tb_writer.add_scalar('iter_time', elapsed, iteration)

    # Report test and samples of training set
    if iteration in testing_iterations:
        test_guassians = []
        num_gaussians = scene.gaussians.get_xyz.shape[0]
        importances = scene.gaussians._importances.detach().cpu().numpy().copy()
        # importances = scene.gaussians._opacity.detach().cpu().numpy().copy()
        norm_gaussians = num_gaussians // layer_num
        sorted_importances = np.sort(importances.flatten())
        for i in range(layer_num):
            test_guassians.append(sorted_importances[norm_gaussians * (layer_num - i - 1)])
        # test_guassians.append(sorted_importances[0])

        torch.cuda.empty_cache()
        # validation_configs = ({'name': 'test', 'cameras' : scene.getTestCameras()}, 
        #                       {'name': 'train', 'cameras' : [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(5, 30, 5)]})
        validation_configs = ({'name': 'test', 'cameras' : scene.getTestCameras()},)
        # validation_configs = ({'name': 'train', 'cameras' : [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(5, 30, 5)]},)

        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test = 0.0
                ssim_test = 0.0
                lpips_test = 0.0
                # num_gaussians = scene.gaussians.get_xyz.shape[0]
                for importance_threshold in test_guassians:
                    # scene.gaussians.filter_gaussians_by_opacity(importance_threshold)
                    scene.gaussians.filter_gaussians_by_importance(importance_threshold)

                    gau_num = scene.gaussians.get_xyz.shape[0]
                    
                    result_image_path = os.path.join(scene.model_path, f"test_{gau_num}", "ours_{}".format(iteration), "render")
                    gt_image_path = os.path.join(scene.model_path, f"test_{gau_num}", "ours_{}".format(iteration), "gt")
                    makedirs(result_image_path, exist_ok=True)
                    makedirs(gt_image_path, exist_ok=True)
                    time_list = []
                    for idx, viewpoint in enumerate(config['cameras']):
                        start_time = time.time()
                        image = torch.clamp(renderFunc(viewpoint, scene.gaussians, *renderArgs)["render"], 0.0, 1.0)
                        end_time = time.time()
                        time_list.append(end_time - start_time)
                        gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                        torchvision.utils.save_image(image, os.path.join(result_image_path, '{0:05d}'.format(idx) + ".png"))
                        torchvision.utils.save_image(gt_image, os.path.join(gt_image_path, '{0:05d}'.format(idx) + ".png"))
                        if train_test_exp:
                            image = image[..., image.shape[-1] // 2:]
                            gt_image = gt_image[..., gt_image.shape[-1] // 2:]
                        if tb_writer and (idx < 5):
                            tb_writer.add_images(config['name'] + "_view_{}/render".format(viewpoint.image_name), image[None], global_step=iteration)
                            if iteration == testing_iterations[0]:
                                tb_writer.add_images(config['name'] + "_view_{}/ground_truth".format(viewpoint.image_name), gt_image[None], global_step=iteration)
                        l1_test += l1_loss(image, gt_image).mean().double()
                        psnr_test += psnr(image, gt_image).mean().double()
                        ssim_test += ssim(image, gt_image).mean().double()
                        lpips_test += lpips(image, gt_image, net_type='vgg').mean().double()
                    print(f"Average render time: {sum(time_list) / len(config['cameras'])} seconds")
                    psnr_test /= len(config['cameras'])
                    l1_test /= len(config['cameras'])
                    ssim_test /= len(config['cameras'])
                    lpips_test /= len(config['cameras'])
                    print("\n[ITER {}] Evaluating {}: L1 {} PSNR {} SSIM {} LPIPS {}".format(iteration, config['name'], l1_test, psnr_test, ssim_test, lpips_test))
                    print("Number of Gaussians: ", scene.gaussians.get_xyz.shape[0])
                    if tb_writer:
                        tb_writer.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                        tb_writer.add_scalar(config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)
                    # if (iteration in saving_iterations):
                    #     print("\n[ITER {}] Saving Gaussians".format(iteration))
                    #     scene.save(iteration, psnr_test)

                    scene.gaussians.reset_gaussians()

        if tb_writer:
            tb_writer.add_histogram("scene/opacity_histogram", scene.gaussians.get_opacity, iteration)
            tb_writer.add_scalar('total_points', scene.gaussians.get_xyz.shape[0], iteration)
        torch.cuda.empty_cache()

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    # parser.add_argument("--test_iterations", nargs="+", type=int, default=[3000, 5000, 6000, 9000, 10000, 13000, 15000, 17000, 19000, 20000, 21000, 23000, 25000, 27000, 29000, 30_000])
    # parser.add_argument("--save_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[30_000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[30000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument('--disable_viewer', action='store_true', default=False)
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default = None)
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)
    
    print("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    # Start GUI server, configure and run training
    if not args.disable_viewer:
        network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(lp.extract(args), op.extract(args), pp.extract(args), args.test_iterations, args.save_iterations, args.checkpoint_iterations, args.start_checkpoint, args.debug_from)

    # All done
    print("\nTraining complete.")

    # plt.figure(figsize=(10, 5))
    # plt.plot(all_losses)
    # plt.xlabel("Iteration")
    # plt.ylabel("Loss")
    # plt.title("Training Loss")
    # plt.grid(True)
    # plt.savefig("loss.png")
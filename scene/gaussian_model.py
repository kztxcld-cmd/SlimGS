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

import torch
import numpy as np
from utils.general_utils import inverse_sigmoid, get_expon_lr_func, build_rotation
from torch import nn
import os
import json
from utils.system_utils import mkdir_p
from plyfile import PlyData, PlyElement
from utils.sh_utils import RGB2SH
from simple_knn._C import distCUDA2
from utils.graphics_utils import BasicPointCloud
from utils.general_utils import strip_symmetric, build_scaling_rotation
import numpy as np

try:
    from diff_gaussian_rasterization import SparseGaussianAdam
except:
    pass


class ImportanceGate(nn.Module):
    """Predict per-Gaussian offsets for adaptive thresholding.

    The network consumes per-Gaussian geometric/attribute features and a
    training-progress encoding, and outputs a scalar offset delta_i in
    [-max_delta, max_delta]. This converts a global pruning threshold into a
    spatially adaptive per-Gaussian threshold:
        threshold_i = global_threshold + warmup * delta_i

    The output layer is zero-initialized so delta ~= 0 at the start of
    training, preserving the baseline optimization behavior.
    """

    def __init__(self, hidden: int = 64, iter_embed_dim: int = 8, max_delta: float = 4.0):
        super().__init__()
        assert iter_embed_dim % 2 == 0, "iter_embed_dim must be even"
        self.max_delta = max_delta
        self.iter_embed_dim = iter_embed_dim
        # xyz(3) + log_scale(3) + log_volume(1) + opacity_raw(1) + importance_raw(1) + iter_embed
        in_dim = 3 + 3 + 1 + 1 + 1 + iter_embed_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    @staticmethod
    def make_iter_embed(iter_norm: float, dim: int, device) -> torch.Tensor:
        """Encode normalized iteration with sinusoidal features; dim must be even."""
        half = dim // 2
        freqs = (2.0 ** torch.arange(half, device=device).float()) * np.pi
        t = torch.tensor(iter_norm, device=device, dtype=torch.float32) * freqs
        return torch.cat([torch.sin(t), torch.cos(t)], dim=-1)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        raw = self.net(feat).squeeze(-1)
        return self.max_delta * torch.tanh(raw)


class GaussianModel:

    def setup_functions(self):
        def build_covariance_from_scaling_rotation(scaling, scaling_modifier, rotation):
            L = build_scaling_rotation(scaling_modifier * scaling, rotation)
            actual_covariance = L @ L.transpose(1, 2)
            symm = strip_symmetric(actual_covariance)
            return symm
        
        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log

        self.covariance_activation = build_covariance_from_scaling_rotation

        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid
        
        # Initialization for importance logits.
        self.importances_activation = torch.sigmoid
        self.inverse_importances_activation = inverse_sigmoid

        self.rotation_activation = torch.nn.functional.normalize


    def __init__(self, sh_degree, optimizer_type="default"):
        self.active_sh_degree = 0
        self.optimizer_type = optimizer_type
        self.max_sh_degree = sh_degree  
        self._xyz = torch.empty(0)
        self._features_dc = torch.empty(0)
        self._features_rest = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._opacity = torch.empty(0)
        self._importances = torch.empty(0)
        self.max_radii2D = torch.empty(0)
        self.xyz_gradient_accum = torch.empty(0)
        self.denom = torch.empty(0)
        self.optimizer = None
        self.percent_dense = 0
        self.spatial_lr_scale = 0
        self.setup_functions()

        self.pre_xyz = torch.empty(0)
        self.pre_features_dc = torch.empty(0)
        self.pre_features_rest = torch.empty(0)
        self.pre_opacity = torch.empty(0)
        self.pre_scaling = torch.empty(0)
        self.pre_rotation = torch.empty(0)
        self.pre_importances = torch.empty(0)
        self.res_opacity = torch.empty(0)
        self.mask = torch.empty(0)
        self.iteration = 0
        self.threshold_decay = 2
        self.train_or_test = 0
        self.threshold = -8
        self.random_threshold = 0
        self.threshold_list = None
        self.threshold_shift = 0.0
        # Training helper: suppress selected Gaussians in get_importances for
        # marginal-gain self-supervised rendering.
        self._importance_suppress_mask = None
        self._tail_suppress_idx = None

        # Per-Gaussian threshold-offset network (option B), initialized lazily
        # in training_setup.
        self.importance_gate = None


    def capture(self):
        gate_state = (
            self.importance_gate.state_dict() if self.importance_gate is not None else None
        )
        return (
            self.active_sh_degree,
            self._xyz,
            self._features_dc,
            self._features_rest,
            self._scaling,
            self._rotation,
            self._opacity,
            self._importances,
            self.max_radii2D,
            self.xyz_gradient_accum,
            self.denom,
            self.optimizer.state_dict(),
            self.spatial_lr_scale,
            gate_state,
        )

    def restore(self, model_args, training_args):
        # Backward-compatible with old checkpoints (13-tuple, no gate_state)
        # and current checkpoints (14-tuple).
        gate_state = None
        if len(model_args) == 14:
            (self.active_sh_degree,
             self._xyz,
             self._features_dc,
             self._features_rest,
             self._scaling,
             self._rotation,
             self._opacity,
             self._importances,
             self.max_radii2D,
             xyz_gradient_accum,
             denom,
             opt_dict,
             self.spatial_lr_scale,
             gate_state) = model_args
        else:
            (self.active_sh_degree,
             self._xyz,
             self._features_dc,
             self._features_rest,
             self._scaling,
             self._rotation,
             self._opacity,
             self._importances,
             self.max_radii2D,
             xyz_gradient_accum,
             denom,
             opt_dict,
             self.spatial_lr_scale) = model_args

        self.training_setup(training_args)
        self.xyz_gradient_accum = xyz_gradient_accum
        self.denom = denom
        self.optimizer.load_state_dict(opt_dict)
        if gate_state is not None and self.importance_gate is not None:
            self.importance_gate.load_state_dict(gate_state)

    @property
    def get_scaling(self):
        return self.scaling_activation(self._scaling)
    
    @property
    def get_rotation(self):
        return self.rotation_activation(self._rotation)
    
    @property
    def get_xyz(self):
        return self._xyz
    
    @property
    def get_features(self):
        features_dc = self._features_dc
        features_rest = self._features_rest
        return torch.cat((features_dc, features_rest), dim=1)
    
    @property
    def get_features_dc(self):
        return self._features_dc
    
    @property
    def get_features_rest(self):
        return self._features_rest
    
    @property
    def get_opacity(self):
        if self.train_or_test == 1:
            return self.opacity_activation(self._opacity) * self.importances_activation(self._importances)
        else:
            return self.opacity_activation(self._opacity) * self.get_importances
            # return self.opacity_activation(self._opacity)
    
    @property
    def get_importances(self):
        # Preserve the original global-threshold drift schedule by scaling the
        # random_threshold perturbation as threshold_decay increases.
        if self.threshold_decay <= 4:
            base_offset = self.threshold_decay * 2 / 3000 * self.random_threshold
        else:
            base_offset = (self.threshold_decay * 2 - (self.threshold_decay - 4)) / 3000 * self.random_threshold
        global_threshold = self.threshold + base_offset + self.threshold_shift  # scalar

        if self.importance_gate is not None and self._importances.numel() > 0:
            feat = self._build_gate_feat()
            delta = self.importance_gate(feat)  # (N,)
            # Warm-up: keep gate inactive for threshold_decay <= 2, then linearly
            # ramp to full effect.
            warmup = max(min((self.threshold_decay - 2) / 8.0, 1.0), 0.0)
            per_point_threshold = global_threshold + warmup * delta
            logits = self._importances.squeeze(-1) - per_point_threshold
        else:
            logits = self._importances.squeeze(-1) - global_threshold

        out = self.importances_activation(logits)
        out = (out - out.data) + out.data.round()
        if self._importance_suppress_mask is not None:
            # out has shape (N,). A mask of shape (N, 1) would broadcast to
            # (N, N) and can trigger OOM, so enforce shape (N,).
            out = out * self._importance_suppress_mask.squeeze(-1)
        return out.unsqueeze(-1)

    def _build_gate_feat(self) -> torch.Tensor:
        """Construct the feature tensor consumed by ImportanceGate, shape (N, in_dim).

        All tensors except ``_importances`` are detached so gradients flow only
        through gate parameters, avoiding unintended updates to core Gaussian
        parameters such as xyz/scaling/opacity.
        """
        xyz = self._xyz.detach()                                    # (N, 3)
        log_scale = self._scaling.detach()                          # (N, 3), already in log space
        log_volume = log_scale.sum(dim=-1, keepdim=True)            # (N, 1)
        opacity_raw = self._opacity.detach()                        # (N, 1)
        importance_raw = self._importances.detach()                 # (N, 1)

        xyz_mean = xyz.mean(dim=0, keepdim=True)
        xyz_std = xyz.std(dim=0, keepdim=True).clamp_min(1e-6)
        xyz_norm = (xyz - xyz_mean) / xyz_std

        iter_norm = float(self.iteration) / 3000.0
        iter_embed = ImportanceGate.make_iter_embed(
            iter_norm, self.importance_gate.iter_embed_dim, xyz.device
        )
        iter_embed = iter_embed.unsqueeze(0).expand(xyz.shape[0], -1)

        feat = torch.cat(
            [xyz_norm, log_scale, log_volume, opacity_raw, importance_raw, iter_embed],
            dim=-1,
        )
        return feat

    def gate_regularization(self) -> torch.Tensor:
        """L1 regularizer for gate outputs to prevent threshold over-bias.

        Recommended usage with a small weight (e.g., 1e-3):
            loss = loss + 1e-3 * gaussians.gate_regularization()
        """
        if self.importance_gate is None or self._importances.numel() == 0:
            return torch.tensor(0.0, device=self._xyz.device)
        feat = self._build_gate_feat()
        delta = self.importance_gate(feat)
        return delta.abs().mean()

    def set_threshold_shift(self, shift: float):
        """Apply a temporary additive threshold shift for robust multi-threshold training."""
        self.threshold_shift = float(shift)

    def set_importance_tail_suppress(self, frac_tail: float):
        """Mask out the lowest ``frac_tail`` fraction by ``_importances``
        during rendering."""
        self.clear_importance_suppress()
        if frac_tail <= 0 or self._importances.numel() == 0:
            return
        n = self._importances.shape[0]
        k = max(1, min(n, int(float(frac_tail) * n)))
        imp = self._importances.squeeze(-1).detach()
        _, idx = torch.topk(imp, k, largest=False)
        m = torch.ones((n, 1), device=self._importances.device, dtype=self._importances.dtype)
        m[idx] = 0.0
        self._importance_suppress_mask = m
        self._tail_suppress_idx = idx

    def clear_importance_suppress(self):
        self._importance_suppress_mask = None
        self._tail_suppress_idx = None

    
    def get_iteration(self, iteration):
        if iteration % 3000 == 0 and self.threshold_decay <= 12:
            self.threshold_decay += 2
        if (iteration == 1 or iteration % 3000 == 0):
            self.cal_threshold_3000()
        iteration = iteration % 3000
        self.random_threshold = self.threshold_list[iteration - 1]
        self.iteration = iteration
        

    def cal_threshold_3000(self):
        base_list = np.arange(0, 3000, 1).tolist()
        self.threshold_list = np.random.permutation(base_list).tolist()
        # self.threshold_list = np.arange(0, 3000, 1).tolist()

    # def cal_threshold_15000(self):
    #     base_list = np.arange(0, 1000, 1).tolist()
    #     base_list1 = np.arange(0, 5000, 5).tolist()
    #     base_list2 = np.arange(0, 2500, 2.5).tolist()

    #     self.threshold_list = base_list + base_list2 + base_list1 + base_list2 + base_list
    #     # self.threshold_list = np.random.permutation(base_list).tolist()

        
    
    @property
    def get_exposure(self):
        return self._exposure

    def get_exposure_from_name(self, image_name):
        if self.pretrained_exposures is None:
            return self._exposure[self.exposure_mapping[image_name]]
        else:
            return self.pretrained_exposures[image_name]
    
    def get_covariance(self, scaling_modifier = 1):
        return self.covariance_activation(self.get_scaling, scaling_modifier, self._rotation)

    def oneupSHdegree(self):
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1

    def create_from_pcd(self, pcd : BasicPointCloud, cam_infos : int, spatial_lr_scale : float):
        self.spatial_lr_scale = spatial_lr_scale
        fused_point_cloud = torch.tensor(np.asarray(pcd.points)).float().cuda()
        fused_color = RGB2SH(torch.tensor(np.asarray(pcd.colors)).float().cuda())
        features = torch.zeros((fused_color.shape[0], 3, (self.max_sh_degree + 1) ** 2)).float().cuda()
        features[:, :3, 0 ] = fused_color
        features[:, 3:, 1:] = 0.0

        print("Number of points at initialisation : ", fused_point_cloud.shape[0])

        dist2 = torch.clamp_min(distCUDA2(torch.from_numpy(np.asarray(pcd.points)).float().cuda()), 0.0000001)
        scales = torch.log(torch.sqrt(dist2))[...,None].repeat(1, 3)
        rots = torch.zeros((fused_point_cloud.shape[0], 4), device="cuda")
        rots[:, 0] = 1

        opacities = self.inverse_opacity_activation(0.1 * torch.ones((fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda"))

        importances = self.inverse_importances_activation(torch.rand((fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda"))
        # importances = self.inverse_importances_activation(torch.empty((fused_point_cloud.shape[0], 1),device="cuda", dtype=torch.float).uniform_(-2, 10.0))
        self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._features_dc = nn.Parameter(features[:,:,0:1].transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(features[:,:,1:].transpose(1, 2).contiguous().requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        ###########################################################################################
        self._opacity = nn.Parameter(opacities.requires_grad_(True))
        self._importances = nn.Parameter(importances.requires_grad_(True))
        ###########################################################################################
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")
        self.exposure_mapping = {cam_info.image_name: idx for idx, cam_info in enumerate(cam_infos)}
        self.pretrained_exposures = None
        exposure = torch.eye(3, 4, device="cuda")[None].repeat(len(cam_infos), 1, 1)
        self._exposure = nn.Parameter(exposure.requires_grad_(True))

    def training_setup(self, training_args):
        self.percent_dense = training_args.percent_dense
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")

        # Disabled by default to support no-gate ablation experiments.
        use_importance_gate = getattr(training_args, "use_importance_gate", False)
        if use_importance_gate and self.importance_gate is None:
            self.importance_gate = ImportanceGate(
                hidden=getattr(training_args, "gate_hidden", 64),
                iter_embed_dim=getattr(training_args, "gate_iter_embed_dim", 8),
                max_delta=getattr(training_args, "gate_max_delta", 4.0),
            ).cuda()
        if not use_importance_gate:
            self.importance_gate = None
        gate_lr = getattr(training_args, "gate_lr", 1e-4)

        l = [
            {'params': [self._xyz], 'lr': training_args.position_lr_init * self.spatial_lr_scale, "name": "xyz"},
            {'params': [self._features_dc], 'lr': training_args.feature_lr, "name": "f_dc"},
            {'params': [self._features_rest], 'lr': training_args.feature_lr / 20.0, "name": "f_rest"},
            {'params': [self._opacity], 'lr': training_args.opacity_lr, "name": "opacity"},
            ###########################################################################################
            {'params': [self._importances], 'lr': training_args.opacity_lr, "name": "importances"},
            ###########################################################################################
            {'params': [self._scaling], 'lr': training_args.scaling_lr, "name": "scaling"},
            {'params': [self._rotation], 'lr': training_args.rotation_lr, "name": "rotation"},
        ]
        if self.importance_gate is not None:
            # Gate parameters are independent of Gaussian count, so keep them in
            # a dedicated optimizer group and exclude them from point-wise
            # densify/prune slicing.
            l.append({'params': list(self.importance_gate.parameters()), 'lr': gate_lr, "name": "importance_gate"})

        if self.optimizer_type == "default":
            self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)
        elif self.optimizer_type == "sparse_adam":
            try:
                self.optimizer = SparseGaussianAdam(l, lr=0.0, eps=1e-15)
            except:
                # A special version of the rasterizer is required to enable sparse adam
                self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)

        self.exposure_optimizer = torch.optim.Adam([self._exposure])

        self.xyz_scheduler_args = get_expon_lr_func(lr_init=training_args.position_lr_init*self.spatial_lr_scale,
                                                    lr_final=training_args.position_lr_final*self.spatial_lr_scale,
                                                    lr_delay_mult=training_args.position_lr_delay_mult,
                                                    max_steps=training_args.position_lr_max_steps)
        
        self.exposure_scheduler_args = get_expon_lr_func(training_args.exposure_lr_init, training_args.exposure_lr_final,
                                                        lr_delay_steps=training_args.exposure_lr_delay_steps,
                                                        lr_delay_mult=training_args.exposure_lr_delay_mult,
                                                        max_steps=training_args.iterations)

    def update_learning_rate(self, iteration):
        ''' Learning rate scheduling per step '''
        if self.pretrained_exposures is None:
            for param_group in self.exposure_optimizer.param_groups:
                param_group['lr'] = self.exposure_scheduler_args(iteration)

        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "xyz":
                lr = self.xyz_scheduler_args(iteration)
                param_group['lr'] = lr
                return lr

    def construct_list_of_attributes(self):
        l = ['x', 'y', 'z', 'nx', 'ny', 'nz']
        # All channels except the 3 DC
        for i in range(self._features_dc.shape[1]*self._features_dc.shape[2]):
            l.append('f_dc_{}'.format(i))
        for i in range(self._features_rest.shape[1]*self._features_rest.shape[2]):
            l.append('f_rest_{}'.format(i))
        l.append('opacity')
        for i in range(self._scaling.shape[1]):
            l.append('scale_{}'.format(i))
        for i in range(self._rotation.shape[1]):
            l.append('rot_{}'.format(i))
        return l

    def save_ply(self, path):
        # xyz_grad = self._xyz.grad.clone()  # [N, 3]
        # features_dc_grad = self._features_dc.grad.clone()  # [N, 1, 3]
        # features_rest_grad = self._features_rest.grad.clone()  # [N, 15, 3]
        # opacity_grad = self._opacity.grad.clone()  # [N, 1]
        # scaling_grad = self._scaling.grad.clone()  # [N, 3]
        # rotation_grad = self._rotation.grad.clone()  # [N, 4]
        params_per_point = (
        3 +  # xyz position (3)
        3 * 1 +  # features_dc (3)
        3 * 15 +  # features_rest
        1 +  # opacity (1)
        3 +  # scaling (3)
        4    # rotation (4)
    )
        
        # Number of currently active points.
        active_points = self._xyz.shape[0]
        
        # Total parameter count.
        total_params = active_points * params_per_point
        print(f"Total parameters: {total_params}")

        mkdir_p(os.path.dirname(path))

        xyz = self._xyz.detach().cpu().numpy()
        normals = np.zeros_like(xyz)
        f_dc = self._features_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        f_rest = self._features_rest.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        opacities = self._opacity.detach().cpu().numpy()
        scale = self._scaling.detach().cpu().numpy()
        rotation = self._rotation.detach().cpu().numpy()

        dtype_full = [(attribute, 'f4') for attribute in self.construct_list_of_attributes()]

        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        attributes = np.concatenate((xyz, normals, f_dc, f_rest, opacities, scale, rotation), axis=1)
        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, 'vertex')
        PlyData([el]).write(path)

    def reset_opacity(self):
        opacities_new = self.inverse_opacity_activation(torch.min(self.get_opacity, torch.ones_like(self.get_opacity)*0.01))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "opacity")
        self._opacity = optimizable_tensors["opacity"]

    def load_ply(self, path, use_train_test_exp = False):
        plydata = PlyData.read(path)
        if use_train_test_exp:
            exposure_file = os.path.join(os.path.dirname(path), os.pardir, os.pardir, "exposure.json")
            if os.path.exists(exposure_file):
                with open(exposure_file, "r") as f:
                    exposures = json.load(f)
                self.pretrained_exposures = {image_name: torch.FloatTensor(exposures[image_name]).requires_grad_(False).cuda() for image_name in exposures}
                print(f"Pretrained exposures loaded.")
            else:
                print(f"No exposure to be loaded at {exposure_file}")
                self.pretrained_exposures = None

        xyz = np.stack((np.asarray(plydata.elements[0]["x"]),
                        np.asarray(plydata.elements[0]["y"]),
                        np.asarray(plydata.elements[0]["z"])),  axis=1)
        opacities = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis]

        features_dc = np.zeros((xyz.shape[0], 3, 1))
        features_dc[:, 0, 0] = np.asarray(plydata.elements[0]["f_dc_0"])
        features_dc[:, 1, 0] = np.asarray(plydata.elements[0]["f_dc_1"])
        features_dc[:, 2, 0] = np.asarray(plydata.elements[0]["f_dc_2"])

        extra_f_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("f_rest_")]
        extra_f_names = sorted(extra_f_names, key = lambda x: int(x.split('_')[-1]))
        assert len(extra_f_names)==3*(self.max_sh_degree + 1) ** 2 - 3
        features_extra = np.zeros((xyz.shape[0], len(extra_f_names)))
        for idx, attr_name in enumerate(extra_f_names):
            features_extra[:, idx] = np.asarray(plydata.elements[0][attr_name])
        # Reshape (P,F*SH_coeffs) to (P, F, SH_coeffs except DC)
        features_extra = features_extra.reshape((features_extra.shape[0], 3, (self.max_sh_degree + 1) ** 2 - 1))

        scale_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("scale_")]
        scale_names = sorted(scale_names, key = lambda x: int(x.split('_')[-1]))
        scales = np.zeros((xyz.shape[0], len(scale_names)))
        for idx, attr_name in enumerate(scale_names):
            scales[:, idx] = np.asarray(plydata.elements[0][attr_name])

        rot_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("rot")]
        rot_names = sorted(rot_names, key = lambda x: int(x.split('_')[-1]))
        rots = np.zeros((xyz.shape[0], len(rot_names)))
        for idx, attr_name in enumerate(rot_names):
            rots[:, idx] = np.asarray(plydata.elements[0][attr_name])

        self._xyz = nn.Parameter(torch.tensor(xyz, dtype=torch.float, device="cuda").requires_grad_(True))
        self._features_dc = nn.Parameter(torch.tensor(features_dc, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(torch.tensor(features_extra, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._opacity = nn.Parameter(torch.tensor(opacities, dtype=torch.float, device="cuda").requires_grad_(True))
        self._scaling = nn.Parameter(torch.tensor(scales, dtype=torch.float, device="cuda").requires_grad_(True))
        self._rotation = nn.Parameter(torch.tensor(rots, dtype=torch.float, device="cuda").requires_grad_(True))

        self.active_sh_degree = self.max_sh_degree

    def replace_tensor_to_optimizer(self, tensor, name):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                stored_state = self.optimizer.state.get(group['params'][0], None)
                stored_state["exp_avg"] = torch.zeros_like(tensor)
                stored_state["exp_avg_sq"] = torch.zeros_like(tensor)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def _prune_optimizer(self, mask):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            # Gate parameters are global and must not be sliced by point mask.
            if group["name"] == "importance_gate":
                continue
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter((group["params"][0][mask].requires_grad_(True)))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def prune_points(self, mask):
        valid_points_mask = ~mask
        optimizable_tensors = self._prune_optimizer(valid_points_mask)

        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        ###########################################################################################
        self._importances = optimizable_tensors["importances"]
        ###########################################################################################
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        self.xyz_gradient_accum = self.xyz_gradient_accum[valid_points_mask]

        self.denom = self.denom[valid_points_mask]
        self.max_radii2D = self.max_radii2D[valid_points_mask]
        self.tmp_radii = self.tmp_radii[valid_points_mask]

    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            # Gate parameters are global and must not be concatenated by point count.
            if group["name"] == "importance_gate":
                continue
            assert len(group["params"]) == 1
            extension_tensor = tensors_dict[group["name"]]
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:

                stored_state["exp_avg"] = torch.cat((stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=0)
                stored_state["exp_avg_sq"] = torch.cat((stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)), dim=0)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    def densification_postfix(self, new_xyz, new_features_dc, new_features_rest, new_opacities, new_importances, new_scaling, new_rotation, new_tmp_radii):
        d = {"xyz": new_xyz,
        "f_dc": new_features_dc,
        "f_rest": new_features_rest,
        "opacity": new_opacities,
        "importances": new_importances,
        "scaling" : new_scaling,
        "rotation" : new_rotation}

        optimizable_tensors = self.cat_tensors_to_optimizer(d)
        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        ###########################################################################################
        self._importances = optimizable_tensors["importances"]
        ###########################################################################################
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        self.tmp_radii = torch.cat((self.tmp_radii, new_tmp_radii))
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")

    def densify_and_split(self, grads, grad_threshold, scene_extent, N=2):
        n_init_points = self.get_xyz.shape[0]
        # Extract points that satisfy the gradient condition
        padded_grad = torch.zeros((n_init_points), device="cuda")
        padded_grad[:grads.shape[0]] = grads.squeeze()
        selected_pts_mask = torch.where(padded_grad >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(self.get_scaling, dim=1).values > self.percent_dense*scene_extent)

        stds = self.get_scaling[selected_pts_mask].repeat(N,1)
        means =torch.zeros((stds.size(0), 3),device="cuda")
        samples = torch.normal(mean=means, std=stds)
        rots = build_rotation(self._rotation[selected_pts_mask]).repeat(N,1,1)
        new_xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.get_xyz[selected_pts_mask].repeat(N, 1)
        new_scaling = self.scaling_inverse_activation(self.get_scaling[selected_pts_mask].repeat(N,1) / (0.8*N))
        new_rotation = self._rotation[selected_pts_mask].repeat(N,1)
        new_features_dc = self._features_dc[selected_pts_mask].repeat(N,1,1)
        new_features_rest = self._features_rest[selected_pts_mask].repeat(N,1,1)
        new_opacity = self._opacity[selected_pts_mask].repeat(N,1)
###########################################################################################
        new_importances = self._importances[selected_pts_mask].repeat(N,1)
###########################################################################################
        new_tmp_radii = self.tmp_radii[selected_pts_mask].repeat(N)

        self.densification_postfix(new_xyz, new_features_dc, new_features_rest, new_opacity, new_importances, new_scaling, new_rotation, new_tmp_radii)

        prune_filter = torch.cat((selected_pts_mask, torch.zeros(N * selected_pts_mask.sum(), device="cuda", dtype=bool)))
        self.prune_points(prune_filter)

    def densify_and_clone(self, grads, grad_threshold, scene_extent):
        # Extract points that satisfy the gradient condition
        selected_pts_mask = torch.where(torch.norm(grads, dim=-1) >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(self.get_scaling, dim=1).values <= self.percent_dense*scene_extent)
        
        new_xyz = self._xyz[selected_pts_mask]
        new_features_dc = self._features_dc[selected_pts_mask]
        new_features_rest = self._features_rest[selected_pts_mask]
        new_opacities = self._opacity[selected_pts_mask]
        ###########################################################################################
        new_importances = self._importances[selected_pts_mask]
        ###########################################################################################
        new_scaling = self._scaling[selected_pts_mask]
        new_rotation = self._rotation[selected_pts_mask]

        new_tmp_radii = self.tmp_radii[selected_pts_mask]

        self.densification_postfix(new_xyz, new_features_dc, new_features_rest, new_opacities, new_importances, new_scaling, new_rotation, new_tmp_radii)

    def densify_and_prune(self, max_grad, min_opacity, extent, max_screen_size, radii):
        
        grads = self.xyz_gradient_accum / self.denom
        grads[grads.isnan()] = 0.0

        self.tmp_radii = radii
        self.densify_and_clone(grads, max_grad, extent)
        self.densify_and_split(grads, max_grad, extent)

        prune_mask = (self.get_opacity < min_opacity).squeeze()
        if max_screen_size:
            big_points_vs = self.max_radii2D > max_screen_size
            big_points_ws = self.get_scaling.max(dim=1).values > 0.1 * extent
            prune_mask = torch.logical_or(torch.logical_or(prune_mask, big_points_vs), big_points_ws)
        self.prune_points(prune_mask)
        tmp_radii = self.tmp_radii
        self.tmp_radii = None

        torch.cuda.empty_cache()

    def add_densification_stats(self, viewspace_point_tensor, update_filter):
        self.xyz_gradient_accum[update_filter] += torch.norm(viewspace_point_tensor.grad[update_filter,:2], dim=-1, keepdim=True)
        self.denom[update_filter] += 1



    def filter_gaussians_by_importance(self, importance_threshold):
        self.train_or_test = 1
        importances = self._importances.clone()
        importance_threshold = torch.tensor(importance_threshold).to(importances.device)
        mask = (importances >= importance_threshold).squeeze(-1)

        self.pre_xyz = self._xyz.clone()
        self.pre_features_dc = self._features_dc.clone()
        self.pre_features_rest = self._features_rest.clone()
        self.pre_opacity = self._opacity.clone()
        self.pre_scaling = self._scaling.clone()
        self.pre_rotation = self._rotation.clone()
        self.pre_importances = self._importances.clone()

        self._xyz = self.pre_xyz[mask]
        self._features_dc = self.pre_features_dc[mask]
        self._features_rest = self.pre_features_rest[mask]
        self._opacity = self.pre_opacity[mask]
        self._scaling = self.pre_scaling[mask]
        self._rotation = self.pre_rotation[mask]
        self._importances = self.pre_importances[mask]

    def filter_gaussians_by_opacity(self, opacity_threshold):
        self.train_or_test = 1
        opacity = self._opacity.clone()
        opacity_threshold = torch.tensor(opacity_threshold).to(opacity.device)
        mask = (opacity >= opacity_threshold).squeeze(-1)
        
        self.pre_xyz = self._xyz.clone()
        self.pre_features_dc = self._features_dc.clone()
        self.pre_features_rest = self._features_rest.clone()
        self.pre_opacity = self._opacity.clone()
        self.pre_scaling = self._scaling.clone()
        self.pre_rotation = self._rotation.clone()
        self.pre_importances = self._importances.clone()

        self._xyz = self.pre_xyz[mask]
        self._features_dc = self.pre_features_dc[mask]
        self._features_rest = self.pre_features_rest[mask]
        self._opacity = self.pre_opacity[mask]
        self._scaling = self.pre_scaling[mask]
        self._rotation = self.pre_rotation[mask]
        self._importances = self.pre_importances[mask]


    def reset_gaussians(self):
        self.train_or_test = 0
        self._xyz = self.pre_xyz
        self._features_dc = self.pre_features_dc
        self._features_rest = self.pre_features_rest
        self._opacity = self.pre_opacity
        self._scaling = self.pre_scaling
        self._rotation = self.pre_rotation
        self._importances = self.pre_importances

        self.pre_xyz = torch.empty(0)
        self.pre_features_dc = torch.empty(0)
        self.pre_features_rest = torch.empty(0)
        self.pre_opacity = torch.empty(0)
        self.pre_scaling = torch.empty(0)
        self.pre_rotation = torch.empty(0)
        self.pre_importances = torch.empty(0)

    



    

    # def get_gradient_importance(self):

    #     xyz_grad = self._xyz.grad.clone()  # [N, 3]
    #     features_dc_grad = self._features_dc.grad.clone()  # [N, 1, 3]
    #     features_rest_grad = self._features_rest.grad.clone()  # [N, 15, 3]
    #     opacity_grad = self._opacity.grad.clone()  # [N, 1]
    #     scaling_grad = self._scaling.grad.clone()  # [N, 3]
    #     rotation_grad = self._rotation.grad.clone()  # [N, 4]


    #     xyz_importance = torch.norm(xyz_grad, dim=1, keepdim=True)  # [N, 1]
    #     features_dc_importance = torch.norm(features_dc_grad, dim=(1,2), keepdim=True).squeeze(-1)  # [N, 1]
    #     features_rest_importance = torch.norm(features_rest_grad, dim=(1,2), keepdim=True).squeeze(-1)  # [N, 1]
    #     # opacity_importance = torch.abs(opacity_grad)  # [N, 1]
    #     scaling_importance = torch.norm(scaling_grad, dim=1, keepdim=True)  # [N, 1]
    #     rotation_importance = torch.norm(rotation_grad, dim=1, keepdim=True)  # [N, 1]

    #     weights = {
    #         'xyz': 0.1,
    #         'features_dc': 0.1,
    #         'features_rest': 0.1,
    #         'opacity': 0.5,
    #         'scaling': 0.1,
    #         'rotation': 0.1
    #     }
        

    #     importances_grad = (
    #         weights['xyz'] * xyz_importance +
    #         weights['features_dc'] * features_dc_importance +
    #         weights['features_rest'] * features_rest_importance +
    #         weights['opacity'] * opacity_grad +
    #         weights['scaling'] * scaling_importance +
    #         weights['rotation'] * rotation_importance
    #     )

    #     self._importances.grad = importances_grad
    #     # self._importances.grad = self._opacity.grad
    #     # grads = self.xyz_gradient_accum / self.denom
    #     # grads[grads.isnan()] = 0.0
    #     # self._importances.grad = grads

    #     del xyz_grad
    #     del features_dc_grad
    #     del features_rest_grad
    #     del opacity_grad
    #     del scaling_grad
    #     del rotation_grad


    # def iteration_update_opacity(self, iteration):
    #     # Validate importance values.
    #     if self._importances.numel() == 0 or torch.all(self._importances == 0):
    #         # Reinitialize when importances are empty or degenerate.
    #         # self._importances = nn.Parameter(torch.ones_like(self._opacity, requires_grad=True) * 0.1)
    #         self._importances = self._opacity.clone()

    #     min_importance = torch.min(self._importances)
    #     max_importance = torch.max(self._importances)

    #     cycle_ratio = (iteration % 3000) / 3000
    #     random_importance = min_importance + (max_importance - min_importance) * cycle_ratio

    #     self.mask = (self._importances >= random_importance).float()
 
    #     self.res_opacity = self._opacity.clone()

    #     self._opacity = (self._opacity * self.mask).requires_grad_(True)

    #     self._opacity.retain_grad()

    # def opacity_restore(self):
    #     self.res_opacity.grad = self._opacity.grad.mul(self.mask)
    #     self._opacity = self.res_opacity
    #     # self._opacity.grad = self._opacity.grad.mul(self.mask)
    #     self.res_opacity = torch.empty(0)
    #     self.mask = torch.empty(0)

    # def opacity_grad_update(self, mask):
    #     self._opacity.grad = self._opacity.grad.mul(mask)
        
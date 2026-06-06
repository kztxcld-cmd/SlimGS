# SlimGS: Dynamic Slimmable Gaussian Splatting

This repository is built on top of the official 3D Gaussian Splatting implementation, with enhanced training strategies for Gaussian importance learning and compression stability. The goal is to reduce redundant Gaussians and improve controllable compression while preserving reconstruction quality.

## Visual Results

### Quantitative Comparison

![Chart](asset/chart.png)

### Point and Compression Comparison

![Point Compare](asset/point_compare.png)

### A/B Visual Comparison

![AB Compare](asset/ab_compare.png)

## Overview

SlimGS keeps the core 3DGS pipeline:

- Initialize 3D Gaussians from COLMAP sparse reconstruction
- Alternate optimization and densification/pruning during training
- Support post-training rendering and metric evaluation

On top of that, SlimGS introduces compression- and robustness-oriented mechanisms:

- Importance-based Gaussian filtering and layered evaluation
- Multi-threshold consistency and robust auxiliary losses
- Marginal-gain self-supervision for tail Gaussian suppression
- Optional per-Gaussian threshold gate (importance gating)

Relevant implementation files:

- Training flow: [train.py](train.py)
- Gaussian model and importance/gate logic: [scene/gaussian_model.py](scene/gaussian_model.py)

## Project Structure

Main entry points:

- Training: [train.py](train.py)
- Rendering: [render.py](render.py)
- Metrics: [metrics.py](metrics.py)
- One-click full evaluation: [full_eval.py](full_eval.py)
- COLMAP data conversion: [convert.py](convert.py)

Key modules:

- Argument definitions: [arguments/__init__.py](arguments/__init__.py)
- Scene and camera: [scene/](scene/)
- Renderer: [gaussian_renderer/](gaussian_renderer/)
- Losses and utilities: [utils/](utils/)

## Environment Setup

Conda is recommended:

1. Create environment

   conda env create --file environment.yml

2. Activate environment

   conda activate gaussian_splatting

Dependency file: [environment.yml](environment.yml)

Default environment includes:

- Python 3.7.13
- PyTorch 1.12.1
- CUDA Toolkit 11.6
- Custom extensions:
  - submodules/diff-gaussian-rasterization
  - submodules/simple-knn
  - submodules/fused-ssim

## Data Preparation

### 1) Existing COLMAP data

If your scene directory already has the following structure, you can train directly:

- images/
- sparse/0/

### 2) Convert from raw images

Put input images under <scene_path>/input, then run:

python convert.py -s <scene_path>

Common options:

- --camera: camera model, default OPENCV
- --no_gpu: disable COLMAP GPU
- --resize: additionally generate images_2/images_4/images_8

## Training

Basic training command:

python train.py -s <path_to_scene>

Common examples:

1. Specify output directory

   python train.py -s <path_to_scene> -m <output_path>

2. Enable eval split (train/test split)

   python train.py -s <path_to_scene> --eval

3. Use sparse_adam acceleration (requires accelerated rasterizer)

   python train.py -s <path_to_scene> --optimizer_type sparse_adam

4. Disable network viewer

   python train.py -s <path_to_scene> --disable_viewer

The training script appends per-iteration losses to loss.csv in the current directory.

## Rendering

Render after training:

python render.py -m <output_path>

Common options:

- --iteration: iteration to load, default -1 (latest)
- --skip_train: render only test set
- --skip_test: render only train set

Default output folders:

- <output_path>/train/ours_<iter>/renders
- <output_path>/test/ours_<iter>/renders

## Metrics

Compute SSIM/PSNR/LPIPS for one or more model folders:

python metrics.py -m <model_path_1> <model_path_2>

Evaluation outputs are written to each model folder:

- results.json
- per_view.json

## One-Click Full Evaluation

Use [full_eval.py](full_eval.py) for batch training, rendering, and metric aggregation. Example:

python full_eval.py --mipnerf360 <m360_root> --tanksandtemples <tat_root> --deepblending <db_root> --output_path ./eval

Optional flags:

- --skip_training
- --skip_rendering
- --skip_metrics
- --fast
- --aa
- --use_depth
- --use_expcomp

## SlimGS Training Strategy

SlimGS uses a two-stage training strategy in [train.py](train.py):

1. Early stage focuses on the main reconstruction loss
2. Mid/late stages progressively enable auxiliary losses with scheduled weights

Main auxiliary components include:

- Multi-threshold consistency loss
- Softmax-based robust reconstruction risk
- Target keep-ratio constraint
- Tail low-importance Gaussian suppression
- Optional gate regularization

Notes:

- Some hyperparameters are read via getattr(opt, key, default); if not registered as CLI args, default values are used
- To tune these from command line, add them to OptimizationParams in [arguments/__init__.py](arguments/__init__.py)

## Main Command-Line Arguments

Argument definitions are in: [arguments/__init__.py](arguments/__init__.py)

Common training arguments:

- -s / --source_path: input scene path
- -m / --model_path: output path
- --iterations: total iterations (default 30000)
- --eval: enable train/test split
- --lambda_dssim: L1 and SSIM blending weight
- --densify_from_iter / --densify_until_iter
- --densification_interval
- --opacity_reset_interval
- --optimizer_type: default or sparse_adam
- --disable_viewer: disable network viewer

## FAQ

1) sparse_adam is unavailable

- The accelerated diff_gaussian_rasterization backend is not installed correctly.

2) Extension build fails on Windows

- Check CUDA and PyTorch version compatibility
- Make sure MSVC build tools are installed and available

3) Out of memory

- Reduce input resolution (for example, use images_2 or images_4)
- Adjust densification-related parameters to slow Gaussian growth

## Acknowledgments

This project is developed based on Inria GRAPHDECO's 3D Gaussian Splatting implementation. Thanks to the original authors for open-sourcing their work.

If you use this repository in research, please cite both the original 3DGS paper and your corresponding SlimGS work.
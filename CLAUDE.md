# CLAUDE.md — Instructions for Claude Code

## Project Overview

This is a sim-to-real pipeline for vision-based shape estimation of a miniature continuum robot (3.2mm OD, 10 roller joints) deployed through a colonoscope working channel. The pipeline: MuJoCo simulation → synthetic dataset → DINOv2+LoRA neural network → Cosserat rod inverse for force estimation.

## Environment Setup

- **Python 3.12+** required
- **MUJOCO_GL=egl** must be set for headless rendering (no display). Always prefix MuJoCo commands with `MUJOCO_GL=egl`.
- **CUDA** is available. Check GPU with `nvidia-smi`. Use `--device auto` for training scripts.
- Install deps: `pip install -r requirements.txt`
- If system Python is PEP 668 locked, use `--user --break-system-packages` flag.

## Key Architecture Decisions

### Robot Model (sim/mujoco_robot.py)
- 10 joints with **alternating 1-DOF hinge axes**: odd joints (1,3,5,7,9) = X-axis, even joints (2,4,6,8,10) = Y-axis. Do NOT use 2-DOF joints.
- Disk height = 1mm, joint pitch = 1.5mm, ±19° joint limits (geometric overlap boundary).
- **Antagonistic tendons**: 4 tendons, pull-only (force clamped to [0, 0.16N]). Pairs 0/2 and 1/3 are antagonistic — in the viewer, ctrl[2] = -ctrl[0] and ctrl[3] = -ctrl[1].
- Endoscope camera sits on a **2-DOF scope tip** (up/down + left/right deflection, ±90°). Camera, lights, and robot all ride on the tip body.
- **Fisheye**: MuJoCo renders at 90° rectilinear, then `_apply_fisheye()` remaps to 170° equidistant projection. Use `render(fisheye=False)` for raw pinhole images.
- **Colon**: STL mesh tube ~150mm long with a 70° bend (hepatic flexure). Generated procedurally by `_generate_colon_stl()` and passed via `assets={}` dict.
- **Self-collision**: `filterparent` is enabled (default). Adjacent links don't collide (handled by ±19° joint limits). Non-adjacent links CAN collide.

### Shape Estimation (models/)
- **Backbone**: DINOv2 ViT-S/14 from `facebookresearch/dinov2` torch.hub. FROZEN. Only LoRA adapters (rank 8, targeting `attn.qkv`) are trained.
- DA2 via HuggingFace `transformers` doesn't work with current transformers version (config class mismatch). Falls back to torch.hub DINOv2 automatically.
- DA3 models exist on HuggingFace (`depth-anything/DA3-SMALL` etc.) but lack `transformers` pipeline support.
- **Primary output**: 10 joint angles. Centreline (11×3) and tip (3) derived via differentiable FK in PyTorch.
- **Loss**: MSE on joint angles + 0.5× centreline + 1.0× tip + 0.1× smoothness.

### Training (training/train.py)
- AdamW with **differential LR**: head at `lr_head`, LoRA at `lr_lora` (typically 0.1× head).
- Cosine schedule with linear warmup.
- **Batch size** depends on GPU: 16 (2GB), 64 (12GB), 128 (24GB).
- Mixed precision (AMP) on CUDA.
- Early stopping with patience=20.

### Force Estimation (force/cosserat_inverse.py)
- Joint stiffness k = 5e-4 N·m/rad is THE critical parameter.
- Tendon moment: odd joints use 90°/270° pair, even joints use 0°/180° pair.
- Both L-BFGS-B optimisation and analytical least-squares solvers available.

## Common Commands

```bash
# Generate dataset (MUST set MUJOCO_GL)
MUJOCO_GL=egl python -m sim.dataset_generator --num_samples 5000 --output_dir data --output_size 224

# Train (adjust batch_size for your GPU)
MUJOCO_GL=egl python -m training.train --data_dir data --epochs 12 --batch_size 64 --input_size 224 --device auto

# Evaluate
MUJOCO_GL=egl python -m evaluation.evaluate --checkpoint checkpoints/best.pth --data_dir data

# Interactive viewer (needs display)
python interactive_viewer.py

# Render sample images
MUJOCO_GL=egl python visualise_robot.py

# End-to-end test
MUJOCO_GL=egl python test_pipeline.py
```

## Things NOT to Change

- Joint axis alternation pattern (odd=X, even=Y)
- Joint pitch (1.5mm) and disk height (1mm)
- ±19° joint limit (geometric overlap boundary for these dimensions)
- Tendon offset (1.1mm from central axis)
- Joint stiffness (5e-4 N·m/rad) — force estimation accuracy depends on this
- ImageNet normalisation stats for DINOv2 backbone
- The FK function must match between sim (numpy) and model (pytorch) — both in mujoco_robot.py and shape_estimator.py

## File Dependencies

```
mujoco_robot.py ← dataset_generator.py ← train.py
                ← shape_estimator.py ← train.py, evaluate.py
                ← cosserat_inverse.py ← evaluate.py, test_pipeline.py
backbone.py ← shape_estimator.py
```

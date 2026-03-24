# Vision-Based Shape Estimation for Continuum Robot Palpation Probe

Sim-to-real pipeline: train a neural network to estimate the 3D shape of a 3.2mm roller-joint continuum robot from monocular endoscope (colonoscope) images. The estimated shape feeds a Cosserat rod inverse solver to compute tip contact force for tissue palpation.

## Robot

- 3.2mm OD, 15mm articulated length
- 10 discrete roller joints (1mm disks, 1.5mm pitch)
- Alternating 1-DOF hinge axes (X-Y-X-Y...), ±19° per joint
- 4 antagonistic NiTi tendons (100µm) at 90° intervals, 1.1mm offset
- Joint stiffness: 5e-4 N·m/rad

## Simulation

MuJoCo physics simulation inside a 35mm-diameter colon tube (STL mesh with a 70° flexure bend). The endoscope camera (170° fisheye FOV) has 2-DOF tip deflection (up/down, left/right). Tendons are antagonistic pull-only pairs.

## Pipeline

1. **MuJoCo simulation** — Rigid-body chain with alternating hinge joints, tendon actuation, endoscope camera + colon environment
2. **Synthetic dataset** — 5000+ images with domain randomisation (barrel distortion, vignetting, specular highlights, tissue backgrounds, motion blur, JPEG artefacts)
3. **Shape estimation** — Frozen DINOv2 ViT-S/14 backbone with LoRA (rank 8) + MLP head → 10 joint angles → differentiable FK → centreline
4. **Training** — AdamW, cosine LR schedule, multi-task loss (joint angles + centreline + tip position + smoothness)
5. **Force estimation** — Discrete Cosserat rod inverse: shape + tendon tensions → tip contact force via L-BFGS-B

## Quick Start

### Requirements

```bash
pip install -r requirements.txt
```

Needs: `mujoco>=3.0`, `torch>=2.0`, `torchvision`, `transformers`, `peft`, `opencv-python`, `numpy`, `scipy`, `matplotlib`

For headless rendering: `export MUJOCO_GL=egl`

### Interactive Viewer

```bash
python interactive_viewer.py
```

Opens the MuJoCo native viewer. 6 sliders: 4 tendons (antagonistic pairs) + 2 scope deflection. Self-collision enabled.

### Generate Dataset

```bash
MUJOCO_GL=egl python -m sim.dataset_generator --num_samples 5000 --output_dir data --output_size 224
```

### Train

```bash
MUJOCO_GL=egl python -m training.train \
  --data_dir data --epochs 12 --batch_size 64 \
  --input_size 224 --device auto
```

Adjust `--batch_size` for your GPU (16 for 2GB, 64 for 12GB, 128 for 24GB).

### Evaluate

```bash
MUJOCO_GL=egl python -m evaluation.evaluate --checkpoint checkpoints/best.pth --data_dir data
```

### Depth Anything Test

```bash
python -c "
from transformers import pipeline
from PIL import Image
pipe = pipeline('depth-estimation', model='depth-anything/Depth-Anything-V2-Small-hf', device='cuda')
result = pipe(Image.open('depth_test/some_image.png'))
"
```

### End-to-End Test

```bash
MUJOCO_GL=egl python test_pipeline.py
```

## Project Structure

```
sim/
  mujoco_robot.py          MuJoCo MJCF model, FK, colon STL mesh, fisheye camera
  dataset_generator.py     Synthetic data generation + domain randomisation
models/
  backbone.py              DINOv2 backbone with LoRA
  shape_estimator.py       Full model: backbone → MLP → joint angles → FK → centreline
training/
  train.py                 Training loop (AdamW, cosine LR, AMP, early stopping)
evaluation/
  evaluate.py              Metrics + visualisation
force/
  cosserat_inverse.py      Tip force estimation from shape + tendon tensions
interactive_viewer.py      MuJoCo native viewer with antagonistic tendon coupling
visualise_robot.py         Render endoscope + external views to PNG
test_pipeline.py           End-to-end pipeline test
paper_technical_section.md Full technical description for paper
```

## Key Numbers

| Parameter | Value |
|-----------|-------|
| Robot OD | 3.2mm |
| Joints | 10 × 1-DOF hinge (alternating X/Y) |
| Joint range | ±19° |
| Disk height | 1mm |
| Joint pitch | 1.5mm |
| Tendon offset | 1.1mm |
| Max tendon force | 160mN |
| Colon diameter | 35mm |
| Camera FOV | 170° (fisheye) |
| Backbone | DINOv2 ViT-S/14 (21.6M params, frozen) |
| LoRA | rank 8, 147K trainable params |
| Total trainable | 281K (1.26% of model) |
| Input size | 224×224 |

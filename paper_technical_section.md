# Vision-Based Shape Estimation for a Roller-Joint Continuum Robot Palpation Probe: Technical Description

## 1. System Overview

We present a sim-to-real pipeline for estimating the 3D shape of a miniature continuum robot from monocular endoscopic camera images. The robot is a 3.2 mm outer diameter roller-joint probe deployed through the working channel of a therapeutic colonoscope. Shape estimation from the endoscope's own camera enables real-time tip force estimation for tissue palpation without requiring external sensors on the sub-3 mm probe.

The pipeline comprises four stages: (i) a MuJoCo-based physics simulation of the robot inside a colon environment, (ii) synthetic training data generation with endoscopy-specific domain randomisation, (iii) a DINOv2-based neural network with LoRA fine-tuning for shape regression, and (iv) a discrete Cosserat rod inverse solver that converts the estimated shape into a tip contact force vector.

## 2. Robot Kinematics

### 2.1 Mechanical Design

The continuum robot consists of 10 discrete rolling joints arranged in series, each providing a single degree of freedom (DOF). Adjacent joints have their hinge axes rotated by 90°: odd-numbered joints (1, 3, 5, 7, 9) articulate about the local X-axis, while even-numbered joints (2, 4, 6, 8, 10) articulate about the local Y-axis. This alternating arrangement provides two-plane bending capability from single-DOF elements.

Key physical parameters:
- Outer diameter: 3.2 mm
- Disk height: 1.0 mm per joint element
- Joint pitch: 1.5 mm (centre-to-centre)
- Total articulated length: 15 mm (10 × 1.5 mm)
- Joint range: ±19° per joint (geometric overlap limit)
- Joint stiffness: 5 × 10⁻⁴ N·m/rad
- Tendons: 4 × 100 µm NiTi wire at 0°, 90°, 180°, 270°, offset 1.1 mm from central axis

### 2.2 Forward Kinematics

The robot's centreline is computed via sequential application of rotation matrices. For joint $i$ (1-indexed) with angle $\theta_i$, the cumulative transformation is:

$$\mathbf{R}_i = \mathbf{R}_{i-1} \cdot \mathbf{R}_{\text{local},i}(\theta_i)$$

where:
$$\mathbf{R}_{\text{local},i} = \begin{cases} \mathbf{R}_x(\theta_i) & \text{if } i \text{ is odd} \\ \mathbf{R}_y(\theta_i) & \text{if } i \text{ is even} \end{cases}$$

The position of joint $i$ is:
$$\mathbf{p}_i = \mathbf{p}_{i-1} + \mathbf{R}_i \cdot [0, 0, d]^\top$$

where $d = 1.5$ mm is the joint pitch. This yields 11 centreline points (base + 10 joints), fully parameterised by the 10-dimensional joint angle vector $\boldsymbol{\theta} \in \mathbb{R}^{10}$.

The forward kinematics is implemented as a differentiable PyTorch module, enabling gradient-based training with centreline-level supervision while regressing joint angles as the primary output.

### 2.3 Tendon Actuation

Four antagonistic tendon pairs provide actuation:
- **Pair 0°/180°**: Controls bending in the Y-plane (even joints). Pulling the 0° tendon with tension $T_0$ while releasing the 180° tendon ($T_2 = 0$) creates a moment $M_Y = T_0 \times r$ at each even joint, where $r = 1.1$ mm is the tendon offset.
- **Pair 90°/270°**: Controls bending in the X-plane (odd joints), analogously.

Tendons are modelled as pull-only (tension $\geq 0$) with a maximum force of 160 mN. The antagonistic coupling ensures that for each pair, increasing tension on one side automatically releases the opposing tendon.

## 3. Simulation Environment

### 3.1 MuJoCo Physics Model

The robot is simulated in MuJoCo (version 3.5) as a kinematic chain of 11 rigid bodies (1 base + 10 links) connected by hinge joints. Each link is a cylinder of 3.2 mm diameter and 1.0 mm height. The simulation uses:

- **Integrator**: `implicitfast` for stability with stiff contacts
- **Timestep**: 2 ms
- **Solver iterations**: 100
- **Gravity**: Disabled (negligible at this scale; the robot mass is on the order of milligrams)
- **Self-collision**: Enabled between non-adjacent links via MuJoCo's `filterparent` mechanism. Adjacent links are protected by the ±19° joint limits which geometrically prevent overlap of the 1 mm disks at 1.5 mm pitch.

### 3.2 Endoscope Camera Model

The endoscope camera is modelled after a therapeutic Olympus colonoscope:
- **Field of view**: 170° (equidistant fisheye projection)
- **Working channel offset**: 2.5 mm lateral, 2.0 mm inferior from optical axis
- **Tip deflection**: 2-DOF gimbal (up/down and left/right, ±90° each)
- **Lighting**: Two point-source light guides flanking the camera lens with warm-white illumination (simulating xenon light source) and distance-dependent attenuation

The MuJoCo renderer produces a 90° rectilinear image which is then remapped to a 170° equidistant fisheye projection in post-processing:

$$r_{\text{out}} = \frac{r_{\text{max}} \cdot \theta}{\theta_{\text{fish,max}}}, \quad r_{\text{in}} = f_{\text{rect}} \cdot \tan(\theta)$$

where $\theta$ is the angle from the optical axis, producing the characteristic barrel distortion of a colonoscope image.

### 3.3 Colon Environment

The scene is enclosed in a 35 mm diameter tubular environment generated as an STL mesh, representing the colonic lumen. The tube follows a gentle 3D curved centreline with subtle haustra-like radius undulation. The tissue surface uses a pink/salmon material (RGB ≈ [0.82, 0.45, 0.47]) with low specular reflection, matching the appearance of colonic mucosa under endoscopic illumination.

## 4. Synthetic Dataset Generation

### 4.1 Data Collection

For each training sample:
1. Random joint angles are sampled uniformly from $[-17°, +17°]$ per joint (within the ±19° limit, with margin for physics settling)
2. Random tendon tensions are applied (0–0.3 N)
3. The MuJoCo simulation is stepped to static equilibrium (100 steps)
4. An endoscope image is rendered with fisheye projection
5. Ground truth labels are extracted: joint angles (10), centreline points (11×3), curvature (9), tip position (3), and tendon tensions (4)

### 4.2 Domain Randomisation

Each rendered image undergoes stochastic augmentation to bridge the sim-to-real gap:

| Augmentation | Parameters | Probability |
|-------------|-----------|-------------|
| Barrel distortion | $k_1 \in [-0.4, -0.2]$, $k_2 \in [-0.1, 0]$ | 80% |
| Vignetting | strength $\in [0.3, 0.8]$ | 70% |
| Point-source lighting | random position, inverse-square falloff | 50% |
| Specular highlights | 1–4 spots, intensity $\in [100, 255]$ | 40% |
| Tissue background blend | HSV: H $\in [0, 15]$, S $\in [80, 200]$, V $\in [100, 220]$ | 60% |
| Motion blur | kernel $\in [3, 9]$, random angle | 30% |
| Gaussian noise | $\sigma \in [2, 15]$ | 50% |
| JPEG compression | quality $\in [30, 85]$ | 40% |
| Brightness/contrast | brightness $\in [0.6, 1.4]$, contrast $\in [0.7, 1.3]$ | 100% |

These augmentations specifically target endoscopic imaging artefacts: barrel distortion from the fisheye optic, vignetting from the circular aperture, specular reflections from the metallic robot surface, and the characteristic pink/red tissue colouration.

### 4.3 Dataset Statistics

The dataset comprises 5,000 samples split into training (4,000), validation (500), and test (500) sets. Images are 224×224 pixels, normalised using ImageNet statistics (mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225]).

## 5. Shape Estimation Network

### 5.1 Architecture

The network follows an encoder-head architecture:

**Backbone**: DINOv2 ViT-S/14 (21.6M parameters), pre-trained via self-supervised learning on natural images. The backbone is frozen (gradients disabled) and adapted via Low-Rank Adaptation (LoRA) applied to the query-key-value projection layers of all 12 transformer blocks.

**LoRA configuration**:
- Rank: 8
- Alpha: 16
- Dropout: 0.05
- Target modules: `attn.qkv` projections in all transformer blocks
- Trainable parameters: 147,456 (0.66% of backbone)

**Regression head**: A 3-layer MLP operating on the [CLS] token output:
```
LayerNorm(384) → Linear(384, 256) → GELU → Dropout(0.1)
                → Linear(256, 128) → GELU → Dropout(0.1)
                → Linear(128, 10)
```
The final layer is initialised with small weights (std = 0.01) to produce near-zero initial predictions, which is appropriate since the robot's rest configuration has all angles at zero.

**Total trainable parameters**: 280,970 (1.26% of the full model)

### 5.2 Output Representation

The primary output is a 10-dimensional vector of joint angles $\hat{\boldsymbol{\theta}} \in \mathbb{R}^{10}$ (radians). The centreline $\hat{\mathbf{C}} \in \mathbb{R}^{11 \times 3}$ and tip position $\hat{\mathbf{p}}_{\text{tip}} \in \mathbb{R}^3$ are derived deterministically via the differentiable forward kinematics:

$$\hat{\mathbf{C}} = \text{FK}(\hat{\boldsymbol{\theta}}), \quad \hat{\mathbf{p}}_{\text{tip}} = \hat{\mathbf{C}}_{11}$$

This parameterisation is advantageous over directly regressing 33 centreline coordinates because: (a) the output dimensionality is reduced from 33 to 10, (b) the predicted centreline is guaranteed to satisfy the robot's kinematic constraints, and (c) the joint angles are directly usable for force estimation.

### 5.3 Multi-Task Loss

The training loss is a weighted combination of four terms:

$$\mathcal{L} = \mathcal{L}_{\text{joints}} + \lambda_{\text{cl}} \mathcal{L}_{\text{centreline}} + \lambda_{\text{tip}} \mathcal{L}_{\text{tip}} + \lambda_{\text{smooth}} \mathcal{L}_{\text{smooth}}$$

where:
- $\mathcal{L}_{\text{joints}} = \text{MSE}(\hat{\boldsymbol{\theta}}, \boldsymbol{\theta}^*)$ — primary joint angle regression loss
- $\mathcal{L}_{\text{centreline}} = \text{MSE}(\hat{\mathbf{C}}, \mathbf{C}^*)$ — auxiliary geometric loss ensuring the FK-derived centreline matches ground truth ($\lambda_{\text{cl}} = 0.5$)
- $\mathcal{L}_{\text{tip}} = \text{MSE}(\hat{\mathbf{p}}_{\text{tip}}, \mathbf{p}^*_{\text{tip}})$ — tip position accuracy ($\lambda_{\text{tip}} = 1.0$)
- $\mathcal{L}_{\text{smooth}} = \frac{1}{9}\sum_{i=1}^{9}(\hat{\theta}_{i+1} - \hat{\theta}_i)^2$ — smoothness regularisation penalising large angle jumps between adjacent joints ($\lambda_{\text{smooth}} = 0.1$)

### 5.4 Training Protocol

- **Optimiser**: AdamW ($\beta_1 = 0.9$, $\beta_2 = 0.999$, weight decay = 0.01)
- **Learning rate schedule**: Linear warmup (5 epochs) followed by cosine annealing to $10^{-6}$
- **Differential learning rates**: Regression head at $10^{-3}$, LoRA parameters at $10^{-4}$ (0.1×)
- **Mixed precision**: FP16 automatic mixed precision (AMP) on GPU
- **Gradient clipping**: Max norm = 1.0
- **Batch size**: 16
- **Early stopping**: Patience = 20 epochs on validation loss
- **Data augmentation**: Random resized crop (scale 0.85–1.0), horizontal flip (p = 0.3), colour jitter (brightness ±0.2, contrast ±0.2, saturation ±0.1, hue ±0.05)

## 6. Tip Force Estimation via Cosserat Rod Inverse

### 6.1 Formulation

Given the estimated joint angles $\hat{\boldsymbol{\theta}}$ and known tendon tensions $\mathbf{T} = [T_0, T_1, T_2, T_3]^\top$ (measured from motor current), the tip contact force $\mathbf{F}_{\text{tip}} \in \mathbb{R}^3$ is estimated by solving the static equilibrium equations at each joint.

At joint $i$, the equilibrium condition is:

$$k \cdot \theta_i = M_{\text{tendon},i} + M_{\text{external},i}(\mathbf{F}_{\text{tip}})$$

where:
- $k = 5 \times 10^{-4}$ N·m/rad is the joint stiffness
- $M_{\text{tendon},i}$ is the moment due to tendon tensions at joint $i$
- $M_{\text{external},i}$ is the moment at joint $i$ due to the tip force, computed as the projection of $(\mathbf{r}_i \times \mathbf{F}_{\text{tip}})$ onto the joint axis, where $\mathbf{r}_i$ is the lever arm from joint $i$ to the tip

### 6.2 Tendon Moments

The tendon moment at joint $i$ depends on which tendon pair is aligned with that joint's bending axis:
- **Odd joints** (X-axis): The 90°/270° pair contributes moment $M_i = r_t (T_1 - T_3)$
- **Even joints** (Y-axis): The 0°/180° pair contributes moment $M_i = r_t (T_0 - T_2)$

where $r_t = 1.1$ mm is the tendon offset from the central axis.

### 6.3 Solution Method

The tip force is found by minimising the sum of squared equilibrium residuals:

$$\mathbf{F}_{\text{tip}}^* = \arg\min_{\mathbf{F}} \frac{1}{2} \sum_{i=1}^{10} \left[ k \theta_i - M_{\text{tendon},i} - M_{\text{external},i}(\mathbf{F}) \right]^2$$

This is solved using L-BFGS-B with box constraints on the force components (±1 N). An analytical least-squares solution is also available by linearising the external moment contributions:

$$\mathbf{A} \mathbf{F} = \mathbf{b}$$

where $A_{ij} = (\hat{\mathbf{a}}_i \times \mathbf{r}_i)_j$ and $b_i = k\theta_i - M_{\text{tendon},i}$, solved via $\mathbf{F} = (\mathbf{A}^\top \mathbf{A})^{-1} \mathbf{A}^\top \mathbf{b}$.

### 6.4 Sensitivity

At the nominal joint stiffness of $5 \times 10^{-4}$ N·m/rad, a 10 mN tip force produces approximately 1.7° of deflection across the robot, which is well within the shape estimation network's expected resolution. The force estimation accuracy is directly coupled to the shape estimation accuracy: a 1° error in joint angle estimation corresponds to approximately 6 mN of force estimation error.

## 7. Evaluation Metrics

The system is evaluated using the following metrics:
- **Mean joint angle error** (degrees): Average absolute difference between predicted and ground truth joint angles
- **Centreline RMSE** (mm): Root mean square error of the 11 predicted centreline points in 3D
- **Tip position error** (mm): Euclidean distance between predicted and ground truth tip positions
- **Curvature RMSE** (1/m): Discrete curvature error at the 9 interior centreline points
- **Force estimation error** (mN): End-to-end error from image to estimated tip force, evaluated on configurations with known applied forces

## 8. Implementation Details

The pipeline is implemented in Python using:
- **MuJoCo 3.5** for physics simulation and rendering (EGL backend for headless operation)
- **PyTorch 2.6** for neural network training with CUDA acceleration
- **DINOv2 ViT-S/14** backbone loaded from the `facebookresearch/dinov2` repository
- **PEFT (Parameter-Efficient Fine-Tuning)** library for LoRA adapter injection
- **SciPy** for L-BFGS-B optimisation in the Cosserat inverse solver
- **OpenCV** for image processing and fisheye projection remapping

The endoscope camera simulation uses a two-stage rendering approach: MuJoCo produces a 90° rectilinear image which is then warped to a 170° equidistant fisheye projection via pixel remapping, accurately reproducing the optical characteristics of a wide-angle colonoscope without requiring ray-tracing.

Training was conducted on an NVIDIA Quadro P620 (2 GB VRAM) with mixed-precision training. The frozen DINOv2 backbone requires approximately 1.5 GB of VRAM during training, leaving sufficient memory for the trainable LoRA adapters and regression head at batch size 16 with 224×224 input resolution.

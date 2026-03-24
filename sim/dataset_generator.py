"""
Synthetic dataset generator with endoscopic domain randomisation.

Generates image-label pairs from MuJoCo simulation with:
- Random robot configurations (joint angles + tendon tensions)
- Barrel distortion (k1 ~ -0.2 to -0.4)
- Vignetting
- Point-source lighting (endoscope-like)
- Specular highlights on metal
- Tissue-coloured backgrounds (pink/red)
- Motion blur
- JPEG compression artefacts
- Camera position/orientation jitter
- Gaussian noise
"""

import os
import numpy as np
import cv2
import json
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, asdict
import multiprocessing as mp
from functools import partial

os.environ.setdefault("MUJOCO_GL", "egl")

from sim.mujoco_robot import ContinuumRobotSim, NUM_JOINTS, forward_kinematics_batch


@dataclass
class DomainRandomisationConfig:
    """Configuration for domain randomisation parameters."""
    # Barrel distortion
    barrel_distortion_k1_range: tuple = (-0.4, -0.2)
    barrel_distortion_k2_range: tuple = (-0.1, 0.0)
    barrel_distortion_prob: float = 0.8

    # Vignetting
    vignette_strength_range: tuple = (0.3, 0.8)
    vignette_prob: float = 0.7

    # Lighting
    brightness_range: tuple = (0.6, 1.4)
    point_light_prob: float = 0.5
    specular_highlight_prob: float = 0.4

    # Background
    tissue_hue_range: tuple = (0, 15)      # red/pink hues (0-180 in OpenCV)
    tissue_sat_range: tuple = (80, 200)
    tissue_val_range: tuple = (100, 220)
    bg_texture_prob: float = 0.6

    # Motion blur
    motion_blur_kernel_range: tuple = (3, 9)
    motion_blur_prob: float = 0.3

    # Noise
    gaussian_noise_std_range: tuple = (2, 15)
    gaussian_noise_prob: float = 0.5

    # JPEG artefacts
    jpeg_quality_range: tuple = (30, 85)
    jpeg_prob: float = 0.4

    # Camera jitter
    camera_pos_jitter_std: float = 0.002   # 2mm std in position
    camera_angle_jitter_std: float = 0.05  # ~3° std in orientation

    # Robot appearance
    robot_color_jitter: float = 0.1        # random variation in robot colour

    # Image size
    render_size: int = 640
    output_size: int = 518                  # for DINOv2 input


class DomainRandomiser:
    """Applies domain randomisation augmentations to rendered images."""

    def __init__(self, config: DomainRandomisationConfig = None,
                 rng: np.random.Generator = None):
        self.config = config or DomainRandomisationConfig()
        self.rng = rng or np.random.default_rng()

    def apply_barrel_distortion(self, image: np.ndarray) -> np.ndarray:
        """Apply radial barrel distortion typical of endoscope lenses."""
        if self.rng.random() > self.config.barrel_distortion_prob:
            return image
        h, w = image.shape[:2]
        k1 = self.rng.uniform(*self.config.barrel_distortion_k1_range)
        k2 = self.rng.uniform(*self.config.barrel_distortion_k2_range)

        # Camera matrix (assume centered principal point)
        fx = fy = w * 0.8
        cx, cy = w / 2, h / 2
        camera_matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
        dist_coeffs = np.array([k1, k2, 0, 0, 0], dtype=np.float64)

        # Undistort map (we apply distortion by using initUndistortRectifyMap in reverse sense)
        map1, map2 = cv2.initUndistortRectifyMap(
            camera_matrix, dist_coeffs, None, camera_matrix, (w, h), cv2.CV_32FC1
        )
        return cv2.remap(image, map1, map2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    def apply_vignetting(self, image: np.ndarray) -> np.ndarray:
        """Apply radial vignetting (darkening towards edges)."""
        if self.rng.random() > self.config.vignette_prob:
            return image
        h, w = image.shape[:2]
        strength = self.rng.uniform(*self.config.vignette_strength_range)

        # Create radial distance map
        y, x = np.ogrid[:h, :w]
        cx, cy = w / 2, h / 2
        r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
        r_max = np.sqrt(cx ** 2 + cy ** 2)
        r_norm = r / r_max

        # Vignette mask: 1 at center, falls off towards edges
        vignette = 1.0 - strength * (r_norm ** 2)
        vignette = np.clip(vignette, 0.0, 1.0)

        # Apply to all channels
        result = image.astype(np.float32)
        for c in range(3):
            result[:, :, c] *= vignette
        return np.clip(result, 0, 255).astype(np.uint8)

    def apply_point_light(self, image: np.ndarray) -> np.ndarray:
        """Simulate endoscope point-source lighting with specular highlights."""
        if self.rng.random() > self.config.point_light_prob:
            return image
        h, w = image.shape[:2]

        # Random light position near center
        lx = self.rng.uniform(w * 0.3, w * 0.7)
        ly = self.rng.uniform(h * 0.3, h * 0.7)

        y, x = np.ogrid[:h, :w]
        dist = np.sqrt((x - lx) ** 2 + (y - ly) ** 2)
        max_dist = np.sqrt(h ** 2 + w ** 2)

        # Light falloff (inverse square approximation)
        light = 1.0 / (1.0 + (dist / (max_dist * 0.3)) ** 2)
        light = 0.5 + 0.5 * light  # base ambient + point light

        result = image.astype(np.float32)
        for c in range(3):
            result[:, :, c] *= light
        return np.clip(result, 0, 255).astype(np.uint8)

    def apply_specular_highlights(self, image: np.ndarray) -> np.ndarray:
        """Add specular highlight spots (simulating metal reflection)."""
        if self.rng.random() > self.config.specular_highlight_prob:
            return image
        h, w = image.shape[:2]
        result = image.astype(np.float32)

        n_highlights = self.rng.integers(1, 5)
        for _ in range(n_highlights):
            cx = self.rng.integers(w // 4, 3 * w // 4)
            cy = self.rng.integers(h // 4, 3 * h // 4)
            radius = self.rng.integers(5, 25)
            intensity = self.rng.uniform(100, 255)

            y, x = np.ogrid[:h, :w]
            dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
            highlight = np.clip(1.0 - dist / radius, 0, 1) ** 2 * intensity
            for c in range(3):
                result[:, :, c] += highlight

        return np.clip(result, 0, 255).astype(np.uint8)

    def apply_tissue_background(self, image: np.ndarray) -> np.ndarray:
        """Replace or blend background with tissue-coloured texture."""
        if self.rng.random() > self.config.bg_texture_prob:
            return image
        h, w = image.shape[:2]

        # Generate tissue-coloured noise
        hue = self.rng.integers(*self.config.tissue_hue_range)
        sat = self.rng.integers(*self.config.tissue_sat_range)
        val = self.rng.integers(*self.config.tissue_val_range)

        # Create base colour
        tissue_hsv = np.zeros((h, w, 3), dtype=np.uint8)
        tissue_hsv[:, :, 0] = hue
        tissue_hsv[:, :, 1] = sat
        tissue_hsv[:, :, 2] = val

        # Add Perlin-like noise via low-frequency Gaussian
        noise = self.rng.normal(0, 20, (h // 8, w // 8, 3)).astype(np.float32)
        noise = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
        tissue_hsv = np.clip(tissue_hsv.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        tissue_rgb = cv2.cvtColor(tissue_hsv, cv2.COLOR_HSV2BGR)

        # Blend with original (keep robot, add tissue where dark)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

        # Simple mask: robot is brighter than background
        mask = (gray > 30).astype(np.float32)
        mask = cv2.GaussianBlur(mask, (5, 5), 1.0)
        mask = mask[:, :, np.newaxis]

        result = image.astype(np.float32) * mask + tissue_rgb.astype(np.float32) * (1 - mask)
        return np.clip(result, 0, 255).astype(np.uint8)

    def apply_motion_blur(self, image: np.ndarray) -> np.ndarray:
        """Apply random motion blur."""
        if self.rng.random() > self.config.motion_blur_prob:
            return image
        k = self.rng.integers(*self.config.motion_blur_kernel_range)
        if k % 2 == 0:
            k += 1
        angle = self.rng.uniform(0, 360)

        # Create motion blur kernel
        kernel = np.zeros((k, k), dtype=np.float32)
        kernel[k // 2, :] = 1.0
        M = cv2.getRotationMatrix2D((k / 2, k / 2), angle, 1.0)
        kernel = cv2.warpAffine(kernel, M, (k, k))
        kernel /= kernel.sum()

        return cv2.filter2D(image, -1, kernel)

    def apply_gaussian_noise(self, image: np.ndarray) -> np.ndarray:
        """Add Gaussian noise."""
        if self.rng.random() > self.config.gaussian_noise_prob:
            return image
        std = self.rng.uniform(*self.config.gaussian_noise_std_range)
        noise = self.rng.normal(0, std, image.shape).astype(np.float32)
        return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    def apply_jpeg_artefacts(self, image: np.ndarray) -> np.ndarray:
        """Compress/decompress with JPEG to add artefacts."""
        if self.rng.random() > self.config.jpeg_prob:
            return image
        quality = int(self.rng.integers(*self.config.jpeg_quality_range))
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
        _, enc = cv2.imencode(".jpg", image, encode_param)
        return cv2.imdecode(enc, cv2.IMREAD_COLOR)

    def apply_brightness_contrast(self, image: np.ndarray) -> np.ndarray:
        """Random brightness and contrast adjustment."""
        brightness = self.rng.uniform(*self.config.brightness_range)
        contrast = self.rng.uniform(0.7, 1.3)
        result = image.astype(np.float32)
        result = contrast * (result - 128) + 128
        result *= brightness
        return np.clip(result, 0, 255).astype(np.uint8)

    def apply_all(self, image: np.ndarray) -> np.ndarray:
        """Apply all domain randomisation augmentations in sequence."""
        # Order matters: geometric first, then photometric, then compression
        image = self.apply_tissue_background(image)
        image = self.apply_barrel_distortion(image)
        image = self.apply_point_light(image)
        image = self.apply_specular_highlights(image)
        image = self.apply_vignetting(image)
        image = self.apply_brightness_contrast(image)
        image = self.apply_motion_blur(image)
        image = self.apply_gaussian_noise(image)
        image = self.apply_jpeg_artefacts(image)

        # Resize to output size
        if image.shape[0] != self.config.output_size:
            image = cv2.resize(image, (self.config.output_size, self.config.output_size),
                               interpolation=cv2.INTER_AREA)
        return image


def generate_single_sample(idx: int, sim: ContinuumRobotSim,
                           randomiser: DomainRandomiser,
                           rng: np.random.Generator) -> dict:
    """Generate a single training sample."""
    # Random configuration
    angles = sim.random_configuration(max_angle_deg=17.0, rng=rng)
    tendon_forces = sim.random_tendon_forces(max_force=0.3, rng=rng)

    # Set state and render
    sim.set_joint_angles(angles)
    sim.set_tendon_forces(tendon_forces)
    sim.step_to_equilibrium(n_steps=100)

    # Get ground truth
    actual_angles = sim.get_joint_angles()
    centerline = sim.get_centerline()
    curvature = sim.compute_curvature(centerline)
    tip_pos = sim.get_tip_position()

    # Render and augment
    raw_image = sim.render()
    aug_image = randomiser.apply_all(raw_image.copy())

    return {
        "image": aug_image,
        "raw_image": raw_image,
        "joint_angles": actual_angles,
        "centerline": centerline,
        "curvature": curvature,
        "tip_position": tip_pos,
        "tendon_forces": tendon_forces,
        "commanded_angles": angles,
    }


def generate_dataset(
    output_dir: str,
    num_samples: int = 50000,
    render_size: int = 640,
    output_size: int = 518,
    seed: int = 42,
    save_raw: bool = False,
    val_split: float = 0.1,
    test_split: float = 0.1,
):
    """
    Generate the full synthetic dataset.

    Saves:
        output_dir/
            train/
                images/       {idx:06d}.png
                labels/       {idx:06d}.npz
            val/
                ...
            test/
                ...
            metadata.json
    """
    output_dir = Path(output_dir)
    rng = np.random.default_rng(seed)

    # Split indices
    n_test = int(num_samples * test_split)
    n_val = int(num_samples * val_split)
    n_train = num_samples - n_val - n_test

    indices = rng.permutation(num_samples)
    splits = {
        "train": indices[:n_train],
        "val": indices[n_train:n_train + n_val],
        "test": indices[n_train + n_val:],
    }

    # Create directories
    for split in ["train", "val", "test"]:
        (output_dir / split / "images").mkdir(parents=True, exist_ok=True)
        (output_dir / split / "labels").mkdir(parents=True, exist_ok=True)
        if save_raw:
            (output_dir / split / "raw_images").mkdir(parents=True, exist_ok=True)

    # Config
    dr_config = DomainRandomisationConfig(render_size=render_size, output_size=output_size)
    randomiser = DomainRandomiser(dr_config, rng=rng)

    # Create simulator
    sim = ContinuumRobotSim(render_size=render_size)

    # Build reverse lookup: sample_index → (split, position_in_split)
    sample_to_split = {}
    for split, idxs in splits.items():
        for pos, global_idx in enumerate(idxs):
            sample_to_split[global_idx] = (split, pos)

    print(f"Generating {num_samples} samples: "
          f"{n_train} train, {n_val} val, {n_test} test")

    for global_idx in range(num_samples):
        # Per-sample RNG for reproducibility
        sample_rng = np.random.default_rng(seed + global_idx)
        randomiser.rng = sample_rng

        sample = generate_single_sample(global_idx, sim, randomiser, sample_rng)

        split, pos = sample_to_split[global_idx]
        fname = f"{pos:06d}"

        # Save image
        img_path = output_dir / split / "images" / f"{fname}.png"
        # OpenCV expects BGR but MuJoCo renders RGB
        cv2.imwrite(str(img_path), cv2.cvtColor(sample["image"], cv2.COLOR_RGB2BGR))

        if save_raw:
            raw_path = output_dir / split / "raw_images" / f"{fname}.png"
            cv2.imwrite(str(raw_path), cv2.cvtColor(sample["raw_image"], cv2.COLOR_RGB2BGR))

        # Save labels
        label_path = output_dir / split / "labels" / f"{fname}.npz"
        np.savez_compressed(
            str(label_path),
            joint_angles=sample["joint_angles"].astype(np.float32),
            centerline=sample["centerline"].astype(np.float32),
            curvature=sample["curvature"].astype(np.float32),
            tip_position=sample["tip_position"].astype(np.float32),
            tendon_forces=sample["tendon_forces"].astype(np.float32),
            commanded_angles=sample["commanded_angles"].astype(np.float32),
        )

        if (global_idx + 1) % 500 == 0 or global_idx == 0:
            print(f"  [{global_idx + 1}/{num_samples}] Generated sample → {split}/{fname}")

    # Save metadata
    metadata = {
        "num_samples": num_samples,
        "n_train": n_train,
        "n_val": n_val,
        "n_test": n_test,
        "render_size": render_size,
        "output_size": output_size,
        "seed": seed,
        "num_joints": NUM_JOINTS,
        "domain_randomisation": {
            "barrel_distortion_k1_range": list(dr_config.barrel_distortion_k1_range),
            "barrel_distortion_prob": dr_config.barrel_distortion_prob,
            "vignette_prob": dr_config.vignette_prob,
            "motion_blur_prob": dr_config.motion_blur_prob,
            "jpeg_prob": dr_config.jpeg_prob,
            "gaussian_noise_prob": dr_config.gaussian_noise_prob,
        },
    }
    with open(output_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    sim.close()
    print(f"\nDataset saved to {output_dir}")
    return metadata


class ContinuumRobotDataset:
    """
    PyTorch-compatible dataset for loading generated data.

    Returns (image_tensor, labels_dict) where:
        image_tensor: (3, H, W) float32, ImageNet-normalised
        labels_dict: dict of numpy arrays
    """

    def __init__(self, data_dir: str, split: str = "train",
                 input_size: int = 518,
                 augment: bool = False):
        import torch
        from torchvision import transforms

        self.data_dir = Path(data_dir) / split
        self.input_size = input_size
        self.augment = augment

        # Find all image files
        self.image_paths = sorted(list((self.data_dir / "images").glob("*.png")))
        self.label_paths = sorted(list((self.data_dir / "labels").glob("*.npz")))
        assert len(self.image_paths) == len(self.label_paths), \
            f"Mismatch: {len(self.image_paths)} images vs {len(self.label_paths)} labels"

        # Image transforms
        normalise = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )
        if augment:
            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.RandomResizedCrop(input_size, scale=(0.85, 1.0)),
                transforms.RandomHorizontalFlip(p=0.3),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05),
                transforms.ToTensor(),
                normalise,
            ])
        else:
            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((input_size, input_size)),
                transforms.ToTensor(),
                normalise,
            ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        import torch

        # Load image (BGR → RGB)
        img = cv2.imread(str(self.image_paths[idx]))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_tensor = self.transform(img)

        # Load labels
        labels = np.load(str(self.label_paths[idx]))
        labels_dict = {
            "joint_angles": torch.from_numpy(labels["joint_angles"]),
            "centerline": torch.from_numpy(labels["centerline"]),
            "curvature": torch.from_numpy(labels["curvature"]),
            "tip_position": torch.from_numpy(labels["tip_position"]),
            "tendon_forces": torch.from_numpy(labels["tendon_forces"]),
        }

        return img_tensor, labels_dict


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate synthetic continuum robot dataset")
    parser.add_argument("--num_samples", type=int, default=100,
                        help="Number of samples to generate (default 100 for testing)")
    parser.add_argument("--output_dir", type=str, default="data",
                        help="Output directory")
    parser.add_argument("--render_size", type=int, default=640)
    parser.add_argument("--output_size", type=int, default=518)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_raw", action="store_true")
    args = parser.parse_args()

    generate_dataset(
        output_dir=args.output_dir,
        num_samples=args.num_samples,
        render_size=args.render_size,
        output_size=args.output_size,
        seed=args.seed,
        save_raw=args.save_raw,
    )

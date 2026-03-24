"""
Evaluation module: metrics computation and visualisation.

Metrics:
- Centerline RMSE (mm)
- Tip position error (mm)
- Joint angle error (degrees)
- Curvature RMSE (1/m)
- Per-joint breakdown

Visualisations:
- Predicted vs GT centerlines (3D plot)
- Error distributions
- Sample predictions overlaid on images
"""

import os
import sys
import argparse
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

logger = logging.getLogger(__name__)

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.shape_estimator import ShapeEstimator, ShapeLoss, forward_kinematics_torch
from sim.dataset_generator import ContinuumRobotDataset
from sim.mujoco_robot import NUM_JOINTS, JOINT_PITCH


def compute_metrics(pred_angles: np.ndarray, gt_angles: np.ndarray,
                    pred_centerlines: np.ndarray, gt_centerlines: np.ndarray) -> dict:
    """
    Compute all evaluation metrics.

    Args:
        pred_angles: (N, 10) predicted joint angles (rad)
        gt_angles: (N, 10) ground truth joint angles (rad)
        pred_centerlines: (N, 11, 3) predicted centerlines (m)
        gt_centerlines: (N, 11, 3) ground truth centerlines (m)

    Returns:
        dict of metrics
    """
    N = pred_angles.shape[0]

    # Joint angle errors
    angle_errors_rad = np.abs(pred_angles - gt_angles)
    angle_errors_deg = np.rad2deg(angle_errors_rad)
    mean_angle_error_deg = angle_errors_deg.mean()
    per_joint_error_deg = angle_errors_deg.mean(axis=0)
    max_angle_error_deg = angle_errors_deg.max()

    # Centerline RMSE (mm)
    cl_errors = pred_centerlines - gt_centerlines  # (N, 11, 3)
    cl_point_errors = np.linalg.norm(cl_errors, axis=-1)  # (N, 11)
    centerline_rmse_mm = np.sqrt(np.mean(cl_point_errors ** 2)) * 1000
    per_point_rmse_mm = np.sqrt(np.mean(cl_point_errors ** 2, axis=0)) * 1000

    # Tip position error (mm)
    tip_errors = np.linalg.norm(pred_centerlines[:, -1] - gt_centerlines[:, -1], axis=-1)
    tip_error_mean_mm = tip_errors.mean() * 1000
    tip_error_std_mm = tip_errors.std() * 1000
    tip_error_max_mm = tip_errors.max() * 1000

    # Curvature RMSE
    pred_curvatures = compute_curvature_batch(pred_centerlines)
    gt_curvatures = compute_curvature_batch(gt_centerlines)
    curvature_rmse = np.sqrt(np.mean((pred_curvatures - gt_curvatures) ** 2))

    return {
        "mean_angle_error_deg": mean_angle_error_deg,
        "max_angle_error_deg": max_angle_error_deg,
        "per_joint_error_deg": per_joint_error_deg.tolist(),
        "centerline_rmse_mm": centerline_rmse_mm,
        "per_point_rmse_mm": per_point_rmse_mm.tolist(),
        "tip_error_mean_mm": tip_error_mean_mm,
        "tip_error_std_mm": tip_error_std_mm,
        "tip_error_max_mm": tip_error_max_mm,
        "curvature_rmse": curvature_rmse,
        "num_samples": N,
    }


def compute_curvature_batch(centerlines: np.ndarray) -> np.ndarray:
    """Compute curvature at interior points. Input (N, 11, 3), output (N, 9)."""
    N = centerlines.shape[0]
    curvatures = np.zeros((N, 9))
    for i in range(1, 10):
        v1 = centerlines[:, i] - centerlines[:, i - 1]
        v2 = centerlines[:, i + 1] - centerlines[:, i]
        l1 = np.linalg.norm(v1, axis=-1, keepdims=True)
        l2 = np.linalg.norm(v2, axis=-1, keepdims=True)
        l1 = np.maximum(l1, 1e-12)
        l2 = np.maximum(l2, 1e-12)
        v1n = v1 / l1
        v2n = v2 / l2
        cos_angle = np.clip(np.sum(v1n * v2n, axis=-1), -1.0, 1.0)
        angle = np.arccos(cos_angle)
        curvatures[:, i - 1] = angle / ((l1.squeeze() + l2.squeeze()) / 2)
    return curvatures


def plot_centerlines_3d(pred_centerlines: np.ndarray, gt_centerlines: np.ndarray,
                        indices: list = None, save_path: str = None):
    """
    Plot predicted vs ground truth centerlines in 3D.

    Args:
        pred_centerlines: (N, 11, 3) in metres
        gt_centerlines: (N, 11, 3) in metres
        indices: which samples to plot (default: first 6)
        save_path: path to save figure
    """
    if indices is None:
        indices = list(range(min(6, len(pred_centerlines))))

    n = len(indices)
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    fig = plt.figure(figsize=(5 * cols, 5 * rows))

    for plot_idx, sample_idx in enumerate(indices):
        ax = fig.add_subplot(rows, cols, plot_idx + 1, projection="3d")

        pred = pred_centerlines[sample_idx] * 1000  # to mm
        gt = gt_centerlines[sample_idx] * 1000

        ax.plot(gt[:, 0], gt[:, 1], gt[:, 2], "b-o", markersize=3,
                label="Ground truth", linewidth=2)
        ax.plot(pred[:, 0], pred[:, 1], pred[:, 2], "r--s", markersize=3,
                label="Predicted", linewidth=2)

        # Mark tip
        ax.scatter(*gt[-1], c="blue", s=50, marker="^", zorder=5)
        ax.scatter(*pred[-1], c="red", s=50, marker="^", zorder=5)

        tip_err = np.linalg.norm(pred[-1] - gt[-1])
        ax.set_title(f"Sample {sample_idx}\ntip err: {tip_err:.3f} mm", fontsize=10)
        ax.set_xlabel("X (mm)")
        ax.set_ylabel("Y (mm)")
        ax.set_zlabel("Z (mm)")
        if plot_idx == 0:
            ax.legend(fontsize=8)

        # Equal aspect ratio
        max_range = max(
            np.ptp(np.concatenate([pred, gt])[:, i]) for i in range(3)
        )
        mid = np.mean(np.concatenate([pred, gt]), axis=0)
        for i, setter in enumerate([ax.set_xlim, ax.set_ylim, ax.set_zlim]):
            setter(mid[i] - max_range / 2 - 0.5, mid[i] + max_range / 2 + 0.5)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved 3D centerline plot to {save_path}")
    plt.close()


def plot_error_distributions(pred_angles: np.ndarray, gt_angles: np.ndarray,
                             pred_tips: np.ndarray, gt_tips: np.ndarray,
                             save_path: str = None):
    """Plot error distribution histograms."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # Joint angle error distribution
    angle_errors = np.rad2deg(np.abs(pred_angles - gt_angles)).flatten()
    axes[0].hist(angle_errors, bins=50, color="steelblue", edgecolor="white", alpha=0.8)
    axes[0].set_xlabel("Joint angle error (°)")
    axes[0].set_ylabel("Count")
    axes[0].set_title(f"Angle error (mean={angle_errors.mean():.3f}°)")
    axes[0].axvline(angle_errors.mean(), color="red", linestyle="--", linewidth=1.5)

    # Per-joint error box plot
    per_joint = np.rad2deg(np.abs(pred_angles - gt_angles))
    bp = axes[1].boxplot([per_joint[:, i] for i in range(10)],
                         labels=[f"J{i+1}" for i in range(10)],
                         patch_artist=True)
    for patch in bp["boxes"]:
        patch.set_facecolor("steelblue")
        patch.set_alpha(0.7)
    axes[1].set_xlabel("Joint")
    axes[1].set_ylabel("Error (°)")
    axes[1].set_title("Per-joint error")

    # Tip error distribution
    tip_errors = np.linalg.norm(pred_tips - gt_tips, axis=-1) * 1000
    axes[2].hist(tip_errors, bins=50, color="coral", edgecolor="white", alpha=0.8)
    axes[2].set_xlabel("Tip error (mm)")
    axes[2].set_ylabel("Count")
    axes[2].set_title(f"Tip error (mean={tip_errors.mean():.3f} mm)")
    axes[2].axvline(tip_errors.mean(), color="red", linestyle="--", linewidth=1.5)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved error distribution plot to {save_path}")
    plt.close()


def plot_sample_predictions(images: np.ndarray, pred_angles: np.ndarray,
                            gt_angles: np.ndarray, indices: list = None,
                            save_path: str = None):
    """Show input images with predicted vs GT angles overlaid as text."""
    if indices is None:
        indices = list(range(min(4, len(images))))

    n = len(indices)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))
    if n == 1:
        axes = [axes]

    for ax, idx in zip(axes, indices):
        img = images[idx]
        if img.max() <= 1.0:
            img = (img * 255).astype(np.uint8)
        ax.imshow(img)
        ax.axis("off")

        pred_deg = np.rad2deg(pred_angles[idx])
        gt_deg = np.rad2deg(gt_angles[idx])
        err_deg = np.abs(pred_deg - gt_deg)

        text = f"err: {err_deg.mean():.2f}° avg\ntip: J10={pred_deg[9]:.1f}°(gt:{gt_deg[9]:.1f}°)"
        ax.set_title(text, fontsize=9)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved sample predictions to {save_path}")
    plt.close()


@torch.no_grad()
def evaluate_model(model: ShapeEstimator, dataloader: DataLoader,
                   device: torch.device) -> tuple:
    """
    Run model on entire dataset and collect predictions.

    Returns:
        pred_angles: (N, 10) numpy
        gt_angles: (N, 10) numpy
        pred_centerlines: (N, 11, 3) numpy
        gt_centerlines: (N, 11, 3) numpy
        images: (N, H, W, 3) numpy (denormalised)
    """
    model.eval()
    all_pred_angles = []
    all_gt_angles = []
    all_pred_cl = []
    all_gt_cl = []
    all_images = []

    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)

    for images, targets in dataloader:
        images_dev = images.to(device)
        predictions = model(images_dev)

        all_pred_angles.append(predictions["joint_angles"].cpu().numpy())
        all_gt_angles.append(targets["joint_angles"].numpy())
        all_pred_cl.append(predictions["centerline"].cpu().numpy())
        all_gt_cl.append(targets["centerline"].numpy())

        # Denormalise images for visualisation
        imgs_denorm = images_dev * std + mean
        imgs_denorm = imgs_denorm.clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy()
        all_images.append(imgs_denorm)

    return (
        np.concatenate(all_pred_angles),
        np.concatenate(all_gt_angles),
        np.concatenate(all_pred_cl),
        np.concatenate(all_gt_cl),
        np.concatenate(all_images),
    )


def run_evaluation(checkpoint_path: str, data_dir: str, split: str = "test",
                   output_dir: str = "eval_results", input_size: int = 518,
                   batch_size: int = 32, device_str: str = "auto"):
    """Full evaluation pipeline."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Device
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    # Load checkpoint
    logger.info(f"Loading checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = ckpt.get("config", {})

    model = ShapeEstimator(
        model_size=config.get("model_size", "small"),
        lora_rank=config.get("lora_rank", 8),
        use_lora=config.get("use_lora", True),
        input_size=config.get("input_size", input_size),
        hidden_dim=config.get("hidden_dim", 512),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)

    # Data
    dataset = ContinuumRobotDataset(data_dir, split=split, input_size=input_size)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    logger.info(f"Evaluating on {len(dataset)} {split} samples")

    # Run inference
    pred_angles, gt_angles, pred_cl, gt_cl, images = evaluate_model(model, loader, device)

    # Compute metrics
    metrics = compute_metrics(pred_angles, gt_angles, pred_cl, gt_cl)

    # Print metrics
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"Samples:              {metrics['num_samples']}")
    print(f"Mean angle error:     {metrics['mean_angle_error_deg']:.4f}°")
    print(f"Max angle error:      {metrics['max_angle_error_deg']:.4f}°")
    print(f"Centerline RMSE:      {metrics['centerline_rmse_mm']:.4f} mm")
    print(f"Tip error (mean±std): {metrics['tip_error_mean_mm']:.4f} ± {metrics['tip_error_std_mm']:.4f} mm")
    print(f"Tip error (max):      {metrics['tip_error_max_mm']:.4f} mm")
    print(f"Curvature RMSE:       {metrics['curvature_rmse']:.6f} 1/m")
    print("\nPer-joint angle error (°):")
    for i, err in enumerate(metrics["per_joint_error_deg"]):
        axis = "X" if (i + 1) % 2 == 1 else "Y"
        print(f"  Joint {i+1} ({axis}-axis): {err:.4f}°")
    print("=" * 60)

    # Generate plots
    plot_centerlines_3d(pred_cl, gt_cl,
                        save_path=str(output_dir / "centerlines_3d.png"))
    plot_error_distributions(pred_angles, gt_angles,
                             pred_cl[:, -1], gt_cl[:, -1],
                             save_path=str(output_dir / "error_distributions.png"))
    plot_sample_predictions(images, pred_angles, gt_angles,
                            save_path=str(output_dir / "sample_predictions.png"))

    # Save metrics to JSON
    import json
    # Convert numpy types to Python types for JSON
    metrics_json = {}
    for k, v in metrics.items():
        if isinstance(v, (np.floating, float)):
            metrics_json[k] = float(v)
        elif isinstance(v, list):
            metrics_json[k] = [float(x) for x in v]
        else:
            metrics_json[k] = v
    with open(output_dir / "metrics.json", "w") as f:
        json.dump(metrics_json, f, indent=2)

    logger.info(f"Results saved to {output_dir}")
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate shape estimation model")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--output_dir", type=str, default="eval_results")
    parser.add_argument("--input_size", type=int, default=518)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    run_evaluation(
        checkpoint_path=args.checkpoint,
        data_dir=args.data_dir,
        split=args.split,
        output_dir=args.output_dir,
        input_size=args.input_size,
        batch_size=args.batch_size,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()

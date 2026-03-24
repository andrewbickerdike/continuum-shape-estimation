"""
Shape estimation model: DINOv2/LoRA backbone + MLP regression head.

Primary output: 10 joint angles (one per 1-DOF hinge joint)
Auxiliary outputs: 11×3 centerline points, 3 tip position

Multi-task loss:
    L = L_joints + λ_cl * L_centerline + λ_tip * L_tip + λ_smooth * L_smoothness
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional

from models.backbone import DINOv2Backbone, build_backbone


# Forward kinematics constants (must match sim)
NUM_JOINTS = 10
JOINT_PITCH = 1.5e-3  # metres


def forward_kinematics_torch(angles: torch.Tensor) -> torch.Tensor:
    """
    Differentiable forward kinematics in PyTorch.

    Joint i (1-indexed): Rx if odd, Ry if even, then advance JOINT_PITCH along local z.

    Args:
        angles: (B, 10) joint angles in radians

    Returns:
        centerline: (B, 11, 3) positions
    """
    B = angles.shape[0]
    device = angles.device
    dtype = angles.dtype

    positions = torch.zeros(B, NUM_JOINTS + 1, 3, device=device, dtype=dtype)
    R = torch.eye(3, device=device, dtype=dtype).unsqueeze(0).expand(B, -1, -1).clone()
    pos = torch.zeros(B, 3, device=device, dtype=dtype)
    advance = torch.tensor([0.0, 0.0, JOINT_PITCH], device=device, dtype=dtype)

    positions[:, 0] = pos

    for i in range(NUM_JOINTS):
        theta = angles[:, i]  # (B,)
        c = torch.cos(theta)
        s = torch.sin(theta)
        ones = torch.ones_like(theta)
        zeros = torch.zeros_like(theta)

        joint_idx = i + 1
        if joint_idx % 2 == 1:  # Rx
            Ri = torch.stack([
                torch.stack([ones, zeros, zeros], dim=-1),
                torch.stack([zeros, c, -s], dim=-1),
                torch.stack([zeros, s, c], dim=-1),
            ], dim=-2)  # (B, 3, 3)
        else:  # Ry
            Ri = torch.stack([
                torch.stack([c, zeros, s], dim=-1),
                torch.stack([zeros, ones, zeros], dim=-1),
                torch.stack([-s, zeros, c], dim=-1),
            ], dim=-2)  # (B, 3, 3)

        R = torch.bmm(R, Ri)
        pos = pos + torch.bmm(R, advance.unsqueeze(0).expand(B, -1).unsqueeze(-1)).squeeze(-1)
        positions[:, i + 1] = pos

    return positions


class RegressionHead(nn.Module):
    """MLP regression head predicting joint angles from backbone features."""

    def __init__(self, input_dim: int, hidden_dim: int = 512,
                 num_joints: int = NUM_JOINTS, dropout: float = 0.1):
        super().__init__()
        self.num_joints = num_joints

        self.mlp = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_joints),
        )

        # Initialize last layer with small weights (angles are small)
        nn.init.normal_(self.mlp[-1].weight, std=0.01)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: (B, input_dim) backbone features

        Returns:
            angles: (B, num_joints) predicted joint angles in radians
        """
        return self.mlp(features)


class ShapeEstimator(nn.Module):
    """
    Full shape estimation model.

    Architecture:
        Image → DINOv2 (frozen + LoRA) → CLS token → MLP → joint angles
        Joint angles → FK → centerline, tip position (differentiable)
    """

    def __init__(
        self,
        model_size: str = "small",
        lora_rank: int = 8,
        use_lora: bool = True,
        input_size: int = 518,
        hidden_dim: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()

        # Backbone
        self.backbone = build_backbone(
            model_size=model_size,
            lora_rank=lora_rank,
            use_lora=use_lora,
            input_size=input_size,
        )

        # Regression head
        self.head = RegressionHead(
            input_dim=self.backbone.embed_dim,
            hidden_dim=hidden_dim,
            num_joints=NUM_JOINTS,
            dropout=dropout,
        )

        self.input_size = input_size

    def forward(self, images: torch.Tensor) -> dict:
        """
        Forward pass.

        Args:
            images: (B, 3, H, W) normalised images

        Returns:
            dict with:
                joint_angles: (B, 10)
                centerline: (B, 11, 3)
                tip_position: (B, 3)
        """
        # Extract features
        backbone_out = self.backbone(images)
        cls_token = backbone_out["cls_token"]

        # Predict joint angles
        joint_angles = self.head(cls_token)

        # Forward kinematics → centerline and tip
        centerline = forward_kinematics_torch(joint_angles)
        tip_position = centerline[:, -1, :]

        return {
            "joint_angles": joint_angles,
            "centerline": centerline,
            "tip_position": tip_position,
        }

    def get_param_groups(self, lr_head: float = 1e-3, lr_lora: float = 1e-4):
        """
        Get parameter groups with differential learning rates.

        LoRA params get 0.1× the head LR.
        """
        lora_params = []
        head_params = list(self.head.parameters())

        # Collect LoRA parameters from backbone
        for name, param in self.backbone.named_parameters():
            if param.requires_grad:
                lora_params.append(param)

        return [
            {"params": head_params, "lr": lr_head, "name": "head"},
            {"params": lora_params, "lr": lr_lora, "name": "lora"},
        ]


class ShapeLoss(nn.Module):
    """
    Multi-task loss for shape estimation.

    L = L_joints + λ_cl * L_centerline + λ_tip * L_tip + λ_smooth * L_smoothness

    All losses are MSE-based.
    """

    def __init__(
        self,
        lambda_centerline: float = 0.5,
        lambda_tip: float = 1.0,
        lambda_smoothness: float = 0.1,
    ):
        super().__init__()
        self.lambda_cl = lambda_centerline
        self.lambda_tip = lambda_tip
        self.lambda_smooth = lambda_smoothness

    def forward(self, predictions: dict, targets: dict) -> dict:
        """
        Compute multi-task loss.

        Args:
            predictions: dict from ShapeEstimator.forward()
            targets: dict with gt joint_angles (B,10), centerline (B,11,3), tip_position (B,3)

        Returns:
            dict with total_loss and individual components
        """
        # Joint angle loss (primary)
        loss_joints = nn.functional.mse_loss(
            predictions["joint_angles"], targets["joint_angles"]
        )

        # Centerline loss (auxiliary)
        loss_centerline = nn.functional.mse_loss(
            predictions["centerline"], targets["centerline"]
        )

        # Tip position loss
        loss_tip = nn.functional.mse_loss(
            predictions["tip_position"], targets["tip_position"]
        )

        # Smoothness loss: penalise large differences between consecutive angles
        angles = predictions["joint_angles"]
        angle_diffs = angles[:, 1:] - angles[:, :-1]
        loss_smooth = torch.mean(angle_diffs ** 2)

        # Total
        total = loss_joints + \
                self.lambda_cl * loss_centerline + \
                self.lambda_tip * loss_tip + \
                self.lambda_smooth * loss_smooth

        return {
            "total_loss": total,
            "loss_joints": loss_joints,
            "loss_centerline": loss_centerline,
            "loss_tip": loss_tip,
            "loss_smoothness": loss_smooth,
        }


def build_model(
    model_size: str = "small",
    lora_rank: int = 8,
    use_lora: bool = True,
    input_size: int = 518,
    hidden_dim: int = 512,
) -> ShapeEstimator:
    """Factory function."""
    return ShapeEstimator(
        model_size=model_size,
        lora_rank=lora_rank,
        use_lora=use_lora,
        input_size=input_size,
        hidden_dim=hidden_dim,
    )


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO)

    print("Building model...")
    model = build_model(model_size="small", lora_rank=8, input_size=224)

    # Count parameters
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params: {total:,}")
    print(f"Trainable params: {trainable:,} ({100*trainable/total:.2f}%)")

    # Test forward pass
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        out = model(x)
    print(f"Joint angles: {out['joint_angles'].shape}")
    print(f"Centerline: {out['centerline'].shape}")
    print(f"Tip position: {out['tip_position'].shape}")

    # Test loss
    criterion = ShapeLoss()
    targets = {
        "joint_angles": torch.randn(2, 10) * 0.1,
        "centerline": torch.randn(2, 11, 3) * 0.001,
        "tip_position": torch.randn(2, 3) * 0.001,
    }
    losses = criterion(out, targets)
    print(f"Total loss: {losses['total_loss'].item():.6f}")
    for k, v in losses.items():
        if k != "total_loss":
            print(f"  {k}: {v.item():.6f}")

    # Test FK differentiability
    angles = torch.randn(4, 10, requires_grad=True) * 0.1
    cl = forward_kinematics_torch(angles)
    loss = cl.sum()
    loss.backward()
    print(f"FK gradient shape: {angles.grad.shape}")
    print("OK")

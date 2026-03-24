"""
Training loop for the shape estimation model.

Features:
- AdamW optimiser with cosine LR schedule
- Differential learning rates: LoRA (0.1×) vs head (1×)
- Multi-task loss with configurable weights
- TensorBoard logging
- Checkpointing (best + periodic)
- Early stopping
- Mixed precision training (AMP)
"""

import os
import sys
import json
import time
import logging
import argparse
from pathlib import Path
from dataclasses import dataclass, field, asdict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.amp import GradScaler, autocast

logger = logging.getLogger(__name__)


@dataclass
class TrainConfig:
    # Data
    data_dir: str = "data"
    input_size: int = 518
    batch_size: int = 32
    num_workers: int = 4

    # Model
    model_size: str = "small"
    lora_rank: int = 8
    use_lora: bool = True
    hidden_dim: int = 512
    dropout: float = 0.1

    # Optimiser
    lr_head: float = 1e-3
    lr_lora: float = 1e-4     # 0.1× head LR
    weight_decay: float = 0.01
    betas: tuple = (0.9, 0.999)

    # Schedule
    epochs: int = 100
    warmup_epochs: int = 5
    min_lr: float = 1e-6

    # Loss weights
    lambda_centerline: float = 0.5
    lambda_tip: float = 1.0
    lambda_smoothness: float = 0.1

    # Training
    use_amp: bool = True
    grad_clip: float = 1.0
    early_stopping_patience: int = 20

    # Checkpointing
    checkpoint_dir: str = "checkpoints"
    save_every: int = 10
    log_every: int = 10          # steps between log prints
    tensorboard_dir: str = "runs"

    # Device
    device: str = "auto"


def get_device(config: TrainConfig) -> torch.device:
    if config.device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(config.device)


def warmup_cosine_schedule(optimizer, warmup_steps, total_steps, min_lr=1e-6):
    """Linear warmup then cosine decay."""
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return max(min_lr / optimizer.defaults["lr"],
                   0.5 * (1.0 + np.cos(np.pi * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_one_epoch(model, dataloader, criterion, optimizer, scheduler,
                    scaler, device, config, epoch, global_step, writer=None):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    total_samples = 0
    loss_accum = {}

    for batch_idx, (images, targets) in enumerate(dataloader):
        images = images.to(device)
        targets = {k: v.to(device) for k, v in targets.items()}

        optimizer.zero_grad()

        if config.use_amp and device.type == "cuda":
            with autocast(device_type="cuda"):
                predictions = model(images)
                losses = criterion(predictions, targets)
                loss = losses["total_loss"]
            scaler.scale(loss).backward()
            if config.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            predictions = model(images)
            losses = criterion(predictions, targets)
            loss = losses["total_loss"]
            loss.backward()
            if config.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()

        scheduler.step()
        global_step += 1

        batch_size = images.shape[0]
        total_loss += loss.item() * batch_size
        total_samples += batch_size

        # Accumulate component losses
        for k, v in losses.items():
            loss_accum[k] = loss_accum.get(k, 0) + v.item() * batch_size

        # Logging
        if (batch_idx + 1) % config.log_every == 0:
            avg = total_loss / total_samples
            lr_current = optimizer.param_groups[0]["lr"]
            logger.info(
                f"Epoch {epoch} [{batch_idx+1}/{len(dataloader)}] "
                f"loss={avg:.6f} lr={lr_current:.2e}"
            )

        # TensorBoard
        if writer is not None:
            writer.add_scalar("train/loss_step", loss.item(), global_step)
            for k, v in losses.items():
                writer.add_scalar(f"train/{k}_step", v.item(), global_step)
            writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], global_step)

    # Epoch averages
    avg_losses = {k: v / total_samples for k, v in loss_accum.items()}
    avg_losses["epoch_loss"] = total_loss / total_samples

    if writer is not None:
        for k, v in avg_losses.items():
            writer.add_scalar(f"train/{k}_epoch", v, epoch)

    return avg_losses, global_step


@torch.no_grad()
def validate(model, dataloader, criterion, device, config, epoch, writer=None):
    """Validate and compute metrics."""
    model.eval()
    total_loss = 0
    total_samples = 0
    loss_accum = {}

    all_pred_angles = []
    all_gt_angles = []
    all_pred_tips = []
    all_gt_tips = []

    for images, targets in dataloader:
        images = images.to(device)
        targets = {k: v.to(device) for k, v in targets.items()}

        predictions = model(images)
        losses = criterion(predictions, targets)

        batch_size = images.shape[0]
        total_loss += losses["total_loss"].item() * batch_size
        total_samples += batch_size

        for k, v in losses.items():
            loss_accum[k] = loss_accum.get(k, 0) + v.item() * batch_size

        all_pred_angles.append(predictions["joint_angles"].cpu())
        all_gt_angles.append(targets["joint_angles"].cpu())
        all_pred_tips.append(predictions["tip_position"].cpu())
        all_gt_tips.append(targets["tip_position"].cpu())

    avg_losses = {k: v / total_samples for k, v in loss_accum.items()}
    avg_losses["epoch_loss"] = total_loss / total_samples

    # Compute metrics
    pred_angles = torch.cat(all_pred_angles)
    gt_angles = torch.cat(all_gt_angles)
    pred_tips = torch.cat(all_pred_tips)
    gt_tips = torch.cat(all_gt_tips)

    # Angle error in degrees
    angle_error_deg = torch.rad2deg(torch.abs(pred_angles - gt_angles)).mean().item()

    # Tip error in mm
    tip_error_mm = (torch.norm(pred_tips - gt_tips, dim=-1) * 1000).mean().item()

    metrics = {
        "angle_error_deg": angle_error_deg,
        "tip_error_mm": tip_error_mm,
    }

    if writer is not None:
        for k, v in avg_losses.items():
            writer.add_scalar(f"val/{k}_epoch", v, epoch)
        writer.add_scalar("val/angle_error_deg", angle_error_deg, epoch)
        writer.add_scalar("val/tip_error_mm", tip_error_mm, epoch)

    return avg_losses, metrics


def save_checkpoint(model, optimizer, scheduler, scaler, epoch, global_step,
                    best_val_loss, config, path):
    """Save training checkpoint."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch": epoch,
        "global_step": global_step,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "best_val_loss": best_val_loss,
        "config": asdict(config) if hasattr(config, "__dataclass_fields__") else vars(config),
    }, path)


def load_checkpoint(path, model, optimizer=None, scheduler=None, scaler=None):
    """Load checkpoint and return epoch + global_step."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler and "scheduler_state_dict" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    if scaler and ckpt.get("scaler_state_dict"):
        scaler.load_state_dict(ckpt["scaler_state_dict"])
    return ckpt.get("epoch", 0), ckpt.get("global_step", 0), ckpt.get("best_val_loss", float("inf"))


def train(config: TrainConfig):
    """Main training function."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    device = get_device(config)
    logger.info(f"Device: {device}")

    # Data
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from sim.dataset_generator import ContinuumRobotDataset

    train_dataset = ContinuumRobotDataset(
        config.data_dir, split="train", input_size=config.input_size, augment=True
    )
    val_dataset = ContinuumRobotDataset(
        config.data_dir, split="val", input_size=config.input_size, augment=False
    )

    train_loader = DataLoader(
        train_dataset, batch_size=config.batch_size, shuffle=True,
        num_workers=config.num_workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config.batch_size, shuffle=False,
        num_workers=config.num_workers, pin_memory=True,
    )

    logger.info(f"Train: {len(train_dataset)} samples, Val: {len(val_dataset)} samples")

    # Model
    from models.shape_estimator import ShapeEstimator, ShapeLoss

    model = ShapeEstimator(
        model_size=config.model_size,
        lora_rank=config.lora_rank,
        use_lora=config.use_lora,
        input_size=config.input_size,
        hidden_dim=config.hidden_dim,
        dropout=config.dropout,
    ).to(device)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    logger.info(f"Model: {trainable:,} trainable / {total:,} total params")

    # Loss
    criterion = ShapeLoss(
        lambda_centerline=config.lambda_centerline,
        lambda_tip=config.lambda_tip,
        lambda_smoothness=config.lambda_smoothness,
    )

    # Optimiser with differential LR
    param_groups = model.get_param_groups(lr_head=config.lr_head, lr_lora=config.lr_lora)
    optimizer = torch.optim.AdamW(
        param_groups,
        weight_decay=config.weight_decay,
        betas=config.betas,
    )

    # Scheduler
    total_steps = config.epochs * len(train_loader)
    warmup_steps = config.warmup_epochs * len(train_loader)
    scheduler = warmup_cosine_schedule(optimizer, warmup_steps, total_steps, config.min_lr)

    # AMP scaler
    scaler = GradScaler() if config.use_amp and device.type == "cuda" else None

    # TensorBoard
    writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(config.tensorboard_dir)
    except ImportError:
        logger.warning("TensorBoard not available. Skipping logging.")

    # Training loop
    best_val_loss = float("inf")
    patience_counter = 0
    global_step = 0

    Path(config.checkpoint_dir).mkdir(parents=True, exist_ok=True)

    for epoch in range(1, config.epochs + 1):
        t0 = time.time()

        # Train
        train_losses, global_step = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler,
            scaler, device, config, epoch, global_step, writer
        )

        # Validate
        val_losses, metrics = validate(
            model, val_loader, criterion, device, config, epoch, writer
        )

        elapsed = time.time() - t0
        logger.info(
            f"Epoch {epoch}/{config.epochs} ({elapsed:.1f}s) | "
            f"train_loss={train_losses['epoch_loss']:.6f} | "
            f"val_loss={val_losses['epoch_loss']:.6f} | "
            f"angle_err={metrics['angle_error_deg']:.3f}° | "
            f"tip_err={metrics['tip_error_mm']:.3f}mm"
        )

        # Best model
        if val_losses["epoch_loss"] < best_val_loss:
            best_val_loss = val_losses["epoch_loss"]
            patience_counter = 0
            save_checkpoint(
                model, optimizer, scheduler, scaler, epoch, global_step,
                best_val_loss, config,
                os.path.join(config.checkpoint_dir, "best.pth")
            )
            logger.info(f"  → New best model saved (val_loss={best_val_loss:.6f})")
        else:
            patience_counter += 1

        # Periodic save
        if epoch % config.save_every == 0:
            save_checkpoint(
                model, optimizer, scheduler, scaler, epoch, global_step,
                best_val_loss, config,
                os.path.join(config.checkpoint_dir, f"epoch_{epoch:03d}.pth")
            )

        # Early stopping
        if patience_counter >= config.early_stopping_patience:
            logger.info(f"Early stopping after {epoch} epochs (patience={config.early_stopping_patience})")
            break

    # Save final
    save_checkpoint(
        model, optimizer, scheduler, scaler, epoch, global_step,
        best_val_loss, config,
        os.path.join(config.checkpoint_dir, "final.pth")
    )

    if writer:
        writer.close()

    logger.info(f"Training complete. Best val loss: {best_val_loss:.6f}")
    return model


def main():
    parser = argparse.ArgumentParser(description="Train shape estimation model")
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr_head", type=float, default=1e-3)
    parser.add_argument("--lr_lora", type=float, default=1e-4)
    parser.add_argument("--model_size", type=str, default="small",
                        choices=["small", "base", "large"])
    parser.add_argument("--lora_rank", type=int, default=8)
    parser.add_argument("--input_size", type=int, default=518)
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--lambda_centerline", type=float, default=0.5)
    parser.add_argument("--lambda_tip", type=float, default=1.0)
    parser.add_argument("--lambda_smoothness", type=float, default=0.1)
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser.add_argument("--tensorboard_dir", type=str, default="runs")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--use_amp", action="store_true", default=True)
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    config = TrainConfig(
        data_dir=args.data_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr_head=args.lr_head,
        lr_lora=args.lr_lora,
        model_size=args.model_size,
        lora_rank=args.lora_rank,
        input_size=args.input_size,
        hidden_dim=args.hidden_dim,
        lambda_centerline=args.lambda_centerline,
        lambda_tip=args.lambda_tip,
        lambda_smoothness=args.lambda_smoothness,
        checkpoint_dir=args.checkpoint_dir,
        tensorboard_dir=args.tensorboard_dir,
        num_workers=args.num_workers,
        use_amp=args.use_amp and not args.no_amp,
        device=args.device,
    )

    train(config)


if __name__ == "__main__":
    main()

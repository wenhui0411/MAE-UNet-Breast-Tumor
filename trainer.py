"""
Training engine for BUSI U-Net segmentation + classification.
Supports:
  - Multi-task loss (segmentation + classification)
  - Mixed-precision (AMP) training
  - Learning rate scheduling (ReduceLROnPlateau or CosineAnnealing)
  - Checkpoint saving (best Dice + last epoch)
  - TensorBoard logging
  - Early stopping
"""

import os
import time
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from metrics import SegmentationMetricTracker


# ──────────────────────────────────────────────
# Early stopping
# ──────────────────────────────────────────────

class EarlyStopping:
    def __init__(self, patience: int = 15, delta: float = 1e-4):
        self.patience = patience
        self.delta    = delta
        self.counter  = 0
        self.best     = None
        self.stop     = False

    def __call__(self, metric: float):
        if self.best is None or metric > self.best + self.delta:
            self.best    = metric
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.stop = True


# ──────────────────────────────────────────────
# One epoch (train or val)
# ──────────────────────────────────────────────

def run_epoch(
    model:     nn.Module,
    loader,
    criterion: nn.Module,
    optimizer,
    scaler,
    device:    torch.device,
    phase:     str = "train",
    scheduler=None,
) -> dict:
    """
    Run one epoch.

    Dataset yields (images, masks, labels, paths) — 4-tuple.
    Model returns (seg_logit, cls_logit) — tuple.
    Criterion must accept (outputs_tuple, seg_targets, cls_targets).

    Returns:
        dict of averaged metrics for the epoch
    """
    is_train = (phase == "train")
    model.train() if is_train else model.eval()
    tracker = SegmentationMetricTracker()

    pbar = tqdm(loader, desc=f"  {phase:5s}", leave=False, unit="batch")

    with torch.set_grad_enabled(is_train):
        for images, masks, labels, _ in pbar:
            images = images.to(device, non_blocking=True)
            masks  = masks.to(device,  non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=(scaler is not None)):
                outputs = model(images)   # (seg_logit, cls_logit)
                loss    = criterion(outputs, masks, labels)

            if is_train:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()

            seg_logit, cls_logit = outputs
            tracker.update(
                seg_logit.detach(), masks.detach(), loss.item(),
                cls_preds=cls_logit.detach(), cls_targets=labels.detach(),
            )
            pbar.set_postfix(loss=f"{loss.item():.4f}")

    epoch_metrics = tracker.compute()

    if scheduler is not None and not is_train:
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(epoch_metrics["dice"])

    return epoch_metrics


# ──────────────────────────────────────────────
# Main trainer
# ──────────────────────────────────────────────

def train(
    model,
    dataloaders:    dict,
    criterion:      nn.Module,
    optimizer,
    scheduler,
    device:         torch.device,
    num_epochs:     int = 100,
    checkpoint_dir: str = "checkpoints",
    log_dir:        str = "runs",
    use_amp:        bool = True,
    patience:       int = 20,
    model_config:   dict = None,
):
    """
    Full training loop.

    Args:
        dataloaders   : dict with keys 'train' and 'val'
        checkpoint_dir: directory for .pth checkpoints
        log_dir       : TensorBoard logs directory
    Returns:
        model with best weights loaded, history dict
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    writer  = SummaryWriter(log_dir=log_dir)
    scaler  = torch.cuda.amp.GradScaler() if use_amp and device.type == "cuda" else None
    stopper = EarlyStopping(patience=patience)
    model_config = model_config or {}

    best_dice  = float("-inf")
    history    = {"train": [], "val": []}
    start_time = time.time()

    print(f"\n{'='*60}")
    print(f"Training on {device} | AMP: {scaler is not None} | Epochs: {num_epochs}")
    print(f"{'='*60}\n")

    for epoch in range(1, num_epochs + 1):
        print(f"Epoch [{epoch:03d}/{num_epochs}]")

        train_metrics = run_epoch(
            model, dataloaders["train"], criterion, optimizer,
            scaler, device, phase="train",
        )
        val_metrics = run_epoch(
            model, dataloaders["val"], criterion, optimizer=None,
            scaler=None, device=device, phase="val", scheduler=scheduler,
        )

        history["train"].append(train_metrics)
        history["val"].append(val_metrics)

        if isinstance(scheduler, torch.optim.lr_scheduler.CosineAnnealingLR):
            scheduler.step()

        lr = optimizer.param_groups[0]["lr"]
        for phase, mets in [("train", train_metrics), ("val", val_metrics)]:
            for k, v in mets.items():
                writer.add_scalar(f"{phase}/{k}", v, epoch)
        writer.add_scalar("lr", lr, epoch)

        cls_str_train = (
            f"  cls_acc: {train_metrics['cls_accuracy']:.4f}"
            if "cls_accuracy" in train_metrics else ""
        )
        cls_str_val = (
            f"  cls_acc: {val_metrics['cls_accuracy']:.4f}"
            if "cls_accuracy" in val_metrics else ""
        )
        print(
            f"  Train → loss: {train_metrics['loss']:.4f}"
            f"  dice: {train_metrics['dice']:.4f}"
            f"  iou: {train_metrics['iou']:.4f}{cls_str_train}"
        )
        print(
            f"  Val   → loss: {val_metrics['loss']:.4f}"
            f"  dice: {val_metrics['dice']:.4f}"
            f"  iou: {val_metrics['iou']:.4f}"
            f"  lr: {lr:.2e}{cls_str_val}"
        )

        val_dice = val_metrics["dice"]
        if val_dice > best_dice:
            best_dice = val_dice
            ckpt_path = os.path.join(checkpoint_dir, "best_model.pth")
            torch.save(
                {
                    "epoch":        epoch,
                    "state_dict":   model.state_dict(),
                    "optimizer":    optimizer.state_dict(),
                    "model_config": model_config,
                    "val_dice":     val_dice,
                    "val_iou":      val_metrics["iou"],
                },
                ckpt_path,
            )
            print(f"  ✓ Best model saved (Dice={best_dice:.4f})")

        torch.save(
            {
                "epoch":        epoch,
                "state_dict":   model.state_dict(),
                "optimizer":    optimizer.state_dict(),
                "model_config": model_config,
                "val_dice":     val_dice,
                "val_iou":      val_metrics["iou"],
            },
            os.path.join(checkpoint_dir, "last_model.pth"),
        )

        stopper(val_dice)
        if stopper.stop:
            print(f"\n[Early stopping] No improvement for {patience} epochs. Stopping.")
            break

        print()

    elapsed = time.time() - start_time
    print(f"\nTraining complete in {elapsed/60:.1f} min | Best Val Dice: {best_dice:.4f}")

    best_ckpt = torch.load(
        os.path.join(checkpoint_dir, "best_model.pth"),
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(best_ckpt["state_dict"])
    writer.close()
    return model, history

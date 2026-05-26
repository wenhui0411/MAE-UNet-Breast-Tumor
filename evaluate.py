"""
Evaluation script — runs inference on the test set and:
  1. Computes segmentation metrics (Dice, IoU, Accuracy, Sensitivity, Specificity, HD95)
  2. Computes classification accuracy (benign / malignant)
  3. Saves visual overlays: image | GT mask | prediction | Grad-CAM
  4. Prints a summary table and saves metrics.csv
"""

import csv
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from gradcam import GradCAM
from metrics import (
    dice_coefficient, hausdorff_distance, iou_score,
    pixel_accuracy, precision, sensitivity, specificity,
)

CLASS_NAMES = {0: "Benign", 1: "Malignant", -1: "Unknown"}


def denormalise(tensor, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
    """Convert normalised image tensor back to HWC uint8 RGB."""
    img = tensor.cpu().permute(1, 2, 0).numpy()
    img = img * np.array(std) + np.array(mean)
    return np.clip(img * 255, 0, 255).astype(np.uint8)


def overlay_mask(image_rgb: np.ndarray, mask: np.ndarray, color=(255, 0, 0), alpha=0.4):
    """Blend a binary mask over an RGB image."""
    overlay = image_rgb.copy()
    overlay[mask > 0] = (
        overlay[mask > 0] * (1 - alpha) + np.array(color) * alpha
    ).astype(np.uint8)
    return overlay


def evaluate(
    model,
    test_loader,
    device: torch.device,
    output_dir:    str   = "results",
    threshold:     float = 0.5,
    save_images:   bool  = True,
    max_save:      int   = 50,
    save_gradcam:  bool  = True,
):
    """
    Full evaluation on the test set.

    Args:
        model        : trained model (best weights already loaded)
        test_loader  : DataLoader yielding (images, masks, labels, paths)
        output_dir   : where to save visualisations and CSV
        threshold    : binarisation threshold for segmentation
        save_images  : whether to save grid images
        max_save     : maximum number of grid images to save
        save_gradcam : whether to generate and save Grad-CAM overlays
    Returns:
        dict of aggregate metrics
    """
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "grids"), exist_ok=True)

    # Initialise Grad-CAM (hooks stay active for the full evaluation)
    cam_engine = GradCAM(model, model.cam_layer) if save_gradcam else None

    model.eval()
    seg_metrics   = {k: [] for k in ["dice", "iou", "accuracy", "sensitivity",
                                      "specificity", "precision", "hd95"]}
    cls_correct   = 0
    cls_total     = 0

    saved = 0
    with torch.no_grad() if not save_gradcam else torch.enable_grad():
        for i, (images, masks, labels, paths) in enumerate(
            tqdm(test_loader, desc="Evaluating")
        ):
            images = images.to(device)
            masks  = masks.to(device)
            labels = labels.to(device)

            outputs = model(images)
            seg_logit, cls_logit = outputs

            # ── Per-image segmentation metrics ──
            for b in range(images.size(0)):
                lgt = seg_logit[b:b+1]
                msk = masks[b:b+1]
                seg_metrics["dice"].append(dice_coefficient(lgt, msk, threshold))
                seg_metrics["iou"].append(iou_score(lgt, msk, threshold))
                seg_metrics["accuracy"].append(pixel_accuracy(lgt, msk, threshold))
                seg_metrics["sensitivity"].append(sensitivity(lgt, msk, threshold))
                seg_metrics["specificity"].append(specificity(lgt, msk, threshold))
                seg_metrics["precision"].append(precision(lgt, msk, threshold))
                hd = hausdorff_distance(lgt, msk, threshold)
                if not np.isnan(hd):
                    seg_metrics["hd95"].append(hd)

            # ── Classification accuracy ──
            valid_mask = labels >= 0
            if valid_mask.any():
                cls_pred = (torch.sigmoid(cls_logit[valid_mask]).squeeze(1) > 0.5).float()
                cls_correct += (cls_pred == labels[valid_mask]).sum().item()
                cls_total   += valid_mask.sum().item()

            # ── Save visualisation grids ──
            if save_images and saved < max_save:
                for b in range(images.size(0)):
                    if saved >= max_save:
                        break

                    # Generate Grad-CAM for this single image
                    cam_img = None
                    if cam_engine is not None:
                        single = images[b:b+1].detach().requires_grad_(True)
                        cam_arr = cam_engine(single, use_seg=False)
                        img_rgb = denormalise(images[b])
                        cam_img = cam_engine.overlay(cam_arr, img_rgb, alpha=0.5)

                    _save_grid(
                        images[b], masks[b], seg_logit[b],
                        cls_logit[b], labels[b],
                        paths[b], threshold,
                        os.path.join(output_dir, "grids", f"sample_{saved:04d}.png"),
                        cam_overlay=cam_img,
                    )
                    saved += 1

    if cam_engine is not None:
        cam_engine.remove_hooks()

    # ── Aggregate segmentation ──
    agg = {k: float(np.mean(v)) for k, v in seg_metrics.items() if v}

    # ── Classification accuracy ──
    cls_acc = cls_correct / cls_total if cls_total > 0 else float("nan")

    # ── Print summary ──
    print("\n" + "═" * 55)
    print(f"{'Metric':<25} {'Value':>10}")
    print("─" * 55)
    print(f"{'Dice (F1)':<25} {agg['dice']:>10.4f}")
    print(f"{'IoU (Jaccard)':<25} {agg['iou']:>10.4f}")
    print(f"{'Pixel Accuracy':<25} {agg['accuracy']:>10.4f}")
    print(f"{'Sensitivity (Recall)':<25} {agg['sensitivity']:>10.4f}")
    print(f"{'Specificity':<25} {agg['specificity']:>10.4f}")
    print(f"{'Precision':<25} {agg['precision']:>10.4f}")
    if "hd95" in agg:
        print(f"{'HD95 (pixels)':<25} {agg['hd95']:>10.2f}")
    if cls_total > 0:
        print(f"{'Classification Acc.':<25} {cls_acc:>10.4f}  ({cls_correct}/{cls_total})")
    print("═" * 55)

    agg["cls_accuracy"] = cls_acc

    # ── Save CSV ──
    csv_path = os.path.join(output_dir, "metrics.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for k, v in agg.items():
            writer.writerow([k, f"{v:.6f}"])
    print(f"\nMetrics saved  → {csv_path}")
    print(f"Grid images    → {output_dir}/grids/\n")

    return agg


def _save_grid(
    image_t, mask_t, logit_t, cls_logit_t, label_t,
    img_path, threshold, save_path,
    cam_overlay=None,
):
    """Save a visualisation grid: image | GT | prediction | seg-overlay | Grad-CAM."""
    img  = denormalise(image_t.cpu())
    gt   = (mask_t.cpu().squeeze().numpy() > 0.5).astype(np.uint8) * 255
    pred = (torch.sigmoid(logit_t).cpu().squeeze().numpy() > threshold).astype(np.uint8) * 255
    ov   = overlay_mask(img, pred > 127, color=(255, 80, 0), alpha=0.45)

    # Classification annotation
    cls_prob  = torch.sigmoid(cls_logit_t).item()
    cls_pred  = int(cls_prob > 0.5)
    cls_true  = int(label_t.item()) if label_t.item() >= 0 else -1
    correct   = "✓" if cls_pred == cls_true else "✗"
    cls_label = f"Pred: {CLASS_NAMES[cls_pred]} ({cls_prob:.2f}) {correct if cls_true >= 0 else ''}"

    panels = [img, gt, pred, ov]
    titles = ["Input image", "Ground truth", "Prediction", "Seg overlay"]

    if cam_overlay is not None:
        panels.append(cam_overlay)
        titles.append("Grad-CAM")

    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(3.5 * n, 4))
    cmaps = ["gray" if a.ndim == 2 else None for a in panels]

    for ax, title, im, cmap in zip(axes, titles, panels, cmaps):
        ax.imshow(im, cmap=cmap)
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    fname = os.path.basename(str(img_path))
    fig.suptitle(f"{fname}\n{cls_label}", fontsize=8, color="gray", y=0.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(history: dict, save_path: str = "results/training_curves.png"):
    """Plot loss, Dice, IoU curves for train and val phases."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    epochs = range(1, len(history["train"]) + 1)

    # Always plot loss / dice / iou; add cls_accuracy if present
    metrics_to_plot = ["loss", "dice", "iou"]
    if "cls_accuracy" in history["train"][0]:
        metrics_to_plot.append("cls_accuracy")

    fig, axes = plt.subplots(1, len(metrics_to_plot), figsize=(5 * len(metrics_to_plot), 4))
    if len(metrics_to_plot) == 1:
        axes = [axes]

    for metric, ax in zip(metrics_to_plot, axes):
        for phase in ["train", "val"]:
            vals = [ep.get(metric, float("nan")) for ep in history[phase]]
            ax.plot(epochs, vals, label=phase, linewidth=1.8)
        ax.set_title(metric.replace("_", " ").capitalize(), fontsize=12)
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.suptitle("Training curves", fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Training curves saved → {save_path}")

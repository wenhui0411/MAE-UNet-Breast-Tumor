"""
predict.py — Run inference on a single image or a folder of images.

Usage:
  # Single image
  python predict.py --checkpoint checkpoints/best_model.pth \
                    --input path/to/image.png

  # Folder of images
  python predict.py --checkpoint checkpoints/best_model.pth \
                    --input path/to/folder/ --output predictions/

  # With Grad-CAM
  python predict.py --checkpoint checkpoints/best_model.pth \
                    --input image.png --gradcam
"""

import argparse
import os
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2

from gradcam import GradCAM
from model import build_model

MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

CLASS_NAMES = {0: "Benign", 1: "Malignant"}


def preprocess(image_bgr: np.ndarray, img_size: int = 256) -> torch.Tensor:
    """Convert a BGR OpenCV image to a normalised tensor [1, 3, H, W]."""
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    transform = A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(mean=MEAN, std=STD),
        ToTensorV2(),
    ])
    return transform(image=image_rgb)["image"].unsqueeze(0)


def postprocess(
    seg_logit:     torch.Tensor,
    original_size: tuple,
    threshold:     float = 0.5,
) -> np.ndarray:
    """
    Convert segmentation logit to a binary mask [H, W] uint8 (0 or 255)
    resized to the original image dimensions.
    """
    prob = torch.sigmoid(seg_logit).squeeze().cpu().numpy()
    mask = (prob >= threshold).astype(np.uint8) * 255
    return cv2.resize(
        mask,
        (original_size[1], original_size[0]),
        interpolation=cv2.INTER_NEAREST,
    )


def overlay_prediction(image_bgr: np.ndarray, mask: np.ndarray, alpha: float = 0.4):
    """Highlight the predicted tumour region in red with a contour outline."""
    overlay    = image_bgr.copy()
    red_layer  = np.zeros_like(image_bgr)
    red_layer[:, :, 2] = 255
    mask_bool  = mask > 127
    overlay[mask_bool] = cv2.addWeighted(image_bgr, 1 - alpha, red_layer, alpha, 0)[mask_bool]
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (0, 0, 255), 2)
    return overlay


def predict_single(
    model:      torch.nn.Module,
    image_path: str,
    device:     torch.device,
    img_size:   int   = 256,
    threshold:  float = 0.5,
    output_dir: str   = "predictions",
    show:       bool  = False,
    gradcam:    bool  = False,
):
    """Run inference on one image and save results."""
    os.makedirs(output_dir, exist_ok=True)

    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    original_size = image_bgr.shape[:2]

    tensor = preprocess(image_bgr, img_size).to(device)

    model.eval()
    with torch.no_grad():
        outputs = model(tensor)

    seg_logit, cls_logit = outputs   # ([1,1,H,W], [1,1])

    mask    = postprocess(seg_logit[0], original_size, threshold)
    overlay = overlay_prediction(image_bgr, mask)

    # Classification
    cls_prob  = torch.sigmoid(cls_logit).item()
    cls_idx   = int(cls_prob > 0.5)
    cls_name  = CLASS_NAMES[cls_idx]
    conf_pct  = cls_prob * 100 if cls_idx == 1 else (1 - cls_prob) * 100

    # Coverage
    tumour_area  = (mask > 127).sum()
    coverage_pct = 100.0 * tumour_area / mask.size
    tumour_found = tumour_area > 0

    stem = Path(image_path).stem
    cv2.imwrite(os.path.join(output_dir, f"{stem}_mask.png"),    mask)
    cv2.imwrite(os.path.join(output_dir, f"{stem}_overlay.png"), overlay)

    print(
        f"  {'✓ Tumour' if tumour_found else '✗ No tumour':12s}  "
        f"Coverage: {coverage_pct:5.2f}%  "
        f"Class: {cls_name} ({conf_pct:.1f}%)"
    )

    # Grad-CAM
    if gradcam:
        cam_engine = GradCAM(model, model.cam_layer)
        cam_arr    = cam_engine(tensor, use_seg=False)   # classification CAM
        img_rgb    = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        cam_vis    = cam_engine.overlay(cam_arr, img_rgb, alpha=0.5)
        cam_bgr    = cv2.cvtColor(cam_vis, cv2.COLOR_RGB2BGR)
        cv2.imwrite(os.path.join(output_dir, f"{stem}_gradcam.png"), cam_bgr)
        cam_engine.remove_hooks()

    if show:
        cv2.imshow("Overlay", overlay)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return {
        "mask":          mask,
        "overlay":       overlay,
        "coverage_pct":  coverage_pct,
        "cls_name":      cls_name,
        "cls_prob":      cls_prob,
    }


def load_model(
    checkpoint_path: str,
    device:          torch.device,
    model_name:      str  = None,
    features:        int  = None,
    bilinear:        bool = None,
):
    """Load model architecture and weights from a checkpoint file."""
    ckpt   = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = ckpt.get("model_config", {})

    model_name   = config.get("model_name",  model_name or "unet")
    features     = config.get("features",    features if features is not None else 64)
    bilinear     = config.get("bilinear",    True if bilinear is None else bilinear)
    in_channels  = config.get("in_channels",  3)
    out_channels = config.get("out_channels", 1)

    model = build_model(
        model_name,
        in_channels=in_channels,
        out_channels=out_channels,
        features=features,
        bilinear=bilinear,
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    model.model_config = {
        **config,
        "model_name":   model_name,
        "in_channels":  in_channels,
        "out_channels": out_channels,
        "features":     features,
        "bilinear":     bilinear,
    }
    print(f"Loaded {model_name} checkpoint (features={features}, bilinear={bilinear})")
    return model


def parse_args():
    p = argparse.ArgumentParser(description="Breast Tumour Segmentation — Inference")
    p.add_argument("--checkpoint", type=str, required=True,
                   help="Path to model checkpoint (.pth)")
    p.add_argument("--input",      type=str, required=True,
                   help="Path to image file or folder")
    p.add_argument("--output",     type=str, default="predictions")
    p.add_argument("--model",      type=str, default=None,
                   choices=["unet", "attention_unet", "mae_unet",
                             "attention_unet_multiscale"])
    p.add_argument("--features",   type=int,  default=None,
                   help="Base feature channels; checkpoint config overrides this")
    p.add_argument("--bilinear",   action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--img_size",   type=int,  default=None)
    p.add_argument("--threshold",  type=float, default=0.5)
    p.add_argument("--gradcam",    action="store_true",
                   help="Save Grad-CAM heatmap alongside predictions")
    p.add_argument("--show",       action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = load_model(args.checkpoint, device, args.model, args.features, args.bilinear)
    img_size = args.img_size or getattr(model, "model_config", {}).get("img_size", 256)

    input_path = Path(args.input)

    if input_path.is_file():
        predict_single(
            model, str(input_path), device,
            img_size, args.threshold, args.output, args.show, args.gradcam,
        )
    elif input_path.is_dir():
        exts   = {".png", ".jpg", ".jpeg", ".bmp"}
        images = [
            f for f in sorted(input_path.iterdir())
            if f.suffix.lower() in exts and "_mask" not in f.stem
        ]
        print(f"\nRunning inference on {len(images)} images…\n")
        for img_path in images:
            predict_single(
                model, str(img_path), device,
                img_size, args.threshold, args.output, args.show, args.gradcam,
            )
        print(f"\nDone. Results in: {args.output}")
    else:
        raise ValueError(f"--input must be a file or directory: {args.input}")

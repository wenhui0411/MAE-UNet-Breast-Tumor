"""
Gradient-weighted Class Activation Mapping (Grad-CAM) for multi-task U-Net models.

Usage:
    cam = GradCAM(model, model.cam_layer)
    heatmap = cam(img_tensor)                 # CAM from classification score
    heatmap = cam(img_tensor, use_seg=True)   # CAM from segmentation score
    vis     = cam.overlay(heatmap, image_rgb)
    cam.remove_hooks()
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F


class GradCAM:
    """
    Hook-based Grad-CAM that works with models returning (seg_logit, cls_logit).

    Args:
        model        : trained model
        target_layer : nn.Module to capture activations / gradients from
                       (use model.cam_layer for the recommended layer)
    """

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._hooks: list = []
        self._register_hooks()

    # ── Hook registration ──────────────────────────────────────────────────

    def _register_hooks(self):
        def fwd_hook(_, __, output):
            self._activations = output.detach().clone()

        def bwd_hook(_, __, grad_output):
            self._gradients = grad_output[0].detach().clone()

        self._hooks.append(self.target_layer.register_forward_hook(fwd_hook))
        self._hooks.append(
            self.target_layer.register_full_backward_hook(bwd_hook)
        )

    def remove_hooks(self):
        """Remove registered hooks; call when done to avoid memory leaks."""
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    # ── CAM generation ─────────────────────────────────────────────────────

    def __call__(
        self,
        input_tensor: torch.Tensor,
        use_seg: bool = False,
    ) -> np.ndarray:
        """
        Generate a Grad-CAM heatmap for a single image.

        Args:
            input_tensor : [1, C, H, W] float tensor on the model's device
            use_seg      : if True, backprop through mean segmentation logit
                           (shows WHERE the tumour is);
                           if False, backprop through classification logit
                           (shows WHAT drives benign/malignant decision)
        Returns:
            heatmap : float32 ndarray [H', W'] normalised to [0, 1]
                      (spatial size of target_layer output, not the input)
        """
        self.model.eval()
        x = input_tensor.clone().requires_grad_(True)

        outputs = self.model(x)
        if isinstance(outputs, tuple):
            seg_logit, cls_logit = outputs
            score = seg_logit.mean() if use_seg else cls_logit.squeeze()
        else:
            score = outputs.mean()

        self.model.zero_grad()
        score.backward()

        # Grad-CAM formula: weight activation maps by mean gradient
        weights = self._gradients.mean(dim=[2, 3], keepdim=True)  # [B, C, 1, 1]
        cam = F.relu(
            (weights * self._activations).sum(dim=1, keepdim=True)
        )  # [B, 1, H', W']
        cam = cam.squeeze().cpu().numpy()

        # Normalise to [0, 1]
        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())

        return cam.astype(np.float32)

    # ── Visualisation helper ────────────────────────────────────────────────

    def overlay(
        self,
        cam: np.ndarray,
        image_rgb: np.ndarray,
        alpha: float = 0.5,
    ) -> np.ndarray:
        """
        Blend the Grad-CAM heatmap over an RGB image.

        Args:
            cam       : float32 [H', W'] array in [0, 1] from __call__
            image_rgb : uint8 [H, W, 3] RGB image (any spatial size)
            alpha     : heatmap opacity (0 = only image, 1 = only heatmap)
        Returns:
            blended   : uint8 [H, W, 3] RGB image
        """
        h, w = image_rgb.shape[:2]
        cam_up = cv2.resize(cam, (w, h), interpolation=cv2.INTER_LINEAR)
        heatmap_bgr = cv2.applyColorMap(
            (cam_up * 255).astype(np.uint8), cv2.COLORMAP_JET
        )
        heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
        blended = (
            image_rgb.astype(np.float32) * (1 - alpha)
            + heatmap_rgb.astype(np.float32) * alpha
        ).clip(0, 255).astype(np.uint8)
        return blended

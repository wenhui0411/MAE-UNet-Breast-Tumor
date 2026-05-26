"""
Loss functions for binary segmentation and multi-task training:
  - BCEWithLogitsLoss      : standard binary cross-entropy
  - DiceLoss               : overlap-based loss, robust to class imbalance
  - DiceBCELoss            : combined (best of both)
  - FocalLoss              : down-weights easy negatives
  - TverskyLoss            : asymmetric Dice (penalise FN more than FP)
  - FocalTverskyLoss       : Focal variant of Tversky
  - MultiTaskLoss          : wraps any seg loss + adds classification BCE
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """Dice loss for binary segmentation. Expects raw logits."""

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs   = torch.sigmoid(logits).view(-1)
        targets = targets.view(-1)
        intersection = (probs * targets).sum()
        dice = (2.0 * intersection + self.smooth) / (
            probs.sum() + targets.sum() + self.smooth
        )
        return 1.0 - dice


class DiceBCELoss(nn.Module):
    """Dice + Binary Cross-Entropy combined loss."""

    def __init__(self, alpha: float = 0.5, smooth: float = 1.0, pos_weight=None):
        super().__init__()
        self.alpha = alpha
        self.dice  = DiceLoss(smooth)
        self.bce   = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    def forward(self, logits, targets):
        return self.alpha * self.dice(logits, targets) + (1 - self.alpha) * self.bce(logits, targets)


class FocalLoss(nn.Module):
    """Focal loss to address class imbalance. gamma=2 is the paper default."""

    def __init__(self, alpha: float = 0.8, gamma: float = 2.0, reduction: str = "mean"):
        super().__init__()
        self.alpha     = alpha
        self.gamma     = gamma
        self.reduction = reduction

    def forward(self, logits, targets):
        bce          = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs        = torch.sigmoid(logits)
        pt           = probs * targets + (1 - probs) * (1 - targets)
        focal_weight = self.alpha * (1 - pt) ** self.gamma
        loss         = focal_weight * bce
        return loss.mean() if self.reduction == "mean" else loss.sum()


class TverskyLoss(nn.Module):
    """
    Tversky loss — generalised Dice with asymmetric FP/FN weighting.
    alpha=0.3, beta=0.7 penalises missed tumours more than false alarms.
    """

    def __init__(self, alpha: float = 0.3, beta: float = 0.7, smooth: float = 1.0):
        super().__init__()
        self.alpha  = alpha
        self.beta   = beta
        self.smooth = smooth

    def forward(self, logits, targets):
        probs   = torch.sigmoid(logits).view(-1)
        targets = targets.view(-1)
        TP = (probs * targets).sum()
        FP = ((1 - targets) * probs).sum()
        FN = (targets * (1 - probs)).sum()
        tversky = (TP + self.smooth) / (
            TP + self.alpha * FP + self.beta * FN + self.smooth
        )
        return 1.0 - tversky


class FocalTverskyLoss(nn.Module):
    """Focal variant of Tversky — amplifies difficult examples."""

    def __init__(
        self,
        alpha: float = 0.3,
        beta:  float = 0.7,
        gamma: float = 0.75,
        smooth: float = 1.0,
    ):
        super().__init__()
        self.tversky = TverskyLoss(alpha, beta, smooth)
        self.gamma   = gamma

    def forward(self, logits, targets):
        return self.tversky(logits, targets) ** self.gamma


# ──────────────────────────────────────────────
# Multi-task loss (segmentation + classification)
# ──────────────────────────────────────────────

class MultiTaskLoss(nn.Module):
    """
    Combines a segmentation loss with a binary classification BCE loss.

    Args:
        seg_loss  : any segmentation loss module (DiceLoss, DiceBCELoss, …)
        seg_weight: scalar weight for the segmentation component
        cls_weight: scalar weight for the classification component
                    set to 0.0 to disable classification loss entirely

    forward(outputs, seg_targets, cls_targets):
        outputs     : (seg_logit [B,1,H,W], cls_logit [B,1]) from the model
        seg_targets : [B, 1, H, W] ground-truth mask
        cls_targets : [B] float — 0=benign, 1=malignant, -1=skip (no label)
    """

    def __init__(
        self,
        seg_loss:   nn.Module,
        seg_weight: float = 1.0,
        cls_weight: float = 0.5,
    ):
        super().__init__()
        self.seg_loss   = seg_loss
        self.seg_weight = seg_weight
        self.cls_weight = cls_weight
        self.cls_bce    = nn.BCEWithLogitsLoss()

    def forward(
        self,
        outputs,            # (seg_logit, cls_logit) tuple
        seg_targets,        # [B, 1, H, W]
        cls_targets=None,   # [B] float, -1 = unlabelled
    ) -> torch.Tensor:
        seg_logit, cls_logit = outputs
        loss = self.seg_weight * self.seg_loss(seg_logit, seg_targets)

        if (
            self.cls_weight > 0
            and cls_targets is not None
            and cls_logit is not None
        ):
            valid = cls_targets >= 0
            if valid.any():
                loss = loss + self.cls_weight * self.cls_bce(
                    cls_logit[valid].squeeze(1),
                    cls_targets[valid],
                )

        return loss


# ──────────────────────────────────────────────
# Factory
# ──────────────────────────────────────────────

def get_loss(name: str = "dice_bce", **kwargs) -> nn.Module:
    """Return a plain segmentation loss by name. Wrap with MultiTaskLoss in train.py."""
    losses = {
        "bce":           lambda: nn.BCEWithLogitsLoss(**kwargs),
        "dice":          lambda: DiceLoss(**kwargs),
        "dice_bce":      lambda: DiceBCELoss(**kwargs),
        "focal":         lambda: FocalLoss(**kwargs),
        "tversky":       lambda: TverskyLoss(**kwargs),
        "focal_tversky": lambda: FocalTverskyLoss(**kwargs),
    }
    if name not in losses:
        raise ValueError(f"Unknown loss '{name}'. Available: {list(losses)}")
    return losses[name]()

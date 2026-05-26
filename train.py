"""
main entry point: train.py
Run:
  python train.py --data_dir path/to/Dataset_BUSI_with_GT --epochs 100
  python train.py --data_dir ... --model mae_unet --cls_weight 0.5
"""

import argparse
import os
import torch
import torch.optim as optim

from dataset  import get_dataloaders
from losses   import MultiTaskLoss, get_loss
from model    import build_model
from trainer  import train
from evaluate import evaluate, plot_training_curves


DEFAULT_CHECKPOINT_ROOT = "checkpoints"
DEFAULT_LOG_ROOT        = "runs"
DEFAULT_RESULTS_ROOT    = "results"


def parse_args():
    p = argparse.ArgumentParser(description="BUSI Breast Tumor Segmentation — U-Net")

    # ── Data ──
    p.add_argument("--data_dir",   type=str, required=True,
                   help="Path to Dataset_BUSI_with_GT folder")
    p.add_argument("--classes",    nargs="+", default=["benign", "malignant"],
                   help="Class folders to include (benign / malignant / normal)")
    p.add_argument("--img_size",   type=int, default=256)
    p.add_argument("--val_split",  type=float, default=0.15)
    p.add_argument("--test_split", type=float, default=0.15)

    # ── Model ──
    p.add_argument("--model",    type=str, default="unet",
                   choices=["unet", "attention_unet", "mae_unet",
                             "attention_unet_multiscale"])
    p.add_argument("--features", type=int, default=64)
    p.add_argument("--bilinear", action=argparse.BooleanOptionalAction, default=True)

    # ── Loss ──
    p.add_argument("--loss",       type=str, default="dice_bce",
                   choices=["bce", "dice", "dice_bce", "focal", "tversky", "focal_tversky"])
    p.add_argument("--cls_weight", type=float, default=0.5,
                   help="Weight for the classification BCE loss (0 = seg only)")

    # ── Optimiser ──
    p.add_argument("--lr",           type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-5)
    p.add_argument("--batch_size",   type=int,   default=8)

    # ── Scheduler ──
    p.add_argument("--scheduler", type=str, default="plateau",
                   choices=["plateau", "cosine", "none"])

    # ── Training ──
    p.add_argument("--epochs",   type=int,  default=100)
    p.add_argument("--patience", type=int,  default=20)
    p.add_argument("--amp",      action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--seed",     type=int,  default=42)

    # ── I/O ──
    p.add_argument("--checkpoint_dir", type=str, default=None)
    p.add_argument("--log_dir",        type=str, default=None)
    p.add_argument("--results_dir",    type=str, default=None)
    p.add_argument("--num_workers",    type=int, default=4)

    return p.parse_args()


def main():
    args = parse_args()
    if args.checkpoint_dir is None:
        args.checkpoint_dir = os.path.join(DEFAULT_CHECKPOINT_ROOT, args.model)
    if args.log_dir is None:
        args.log_dir = os.path.join(DEFAULT_LOG_ROOT, args.model)
    if args.results_dir is None:
        args.results_dir = os.path.join(DEFAULT_RESULTS_ROOT, args.model)

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")

    # ── Data ──
    loaders = get_dataloaders(
        root_dir    = args.data_dir,
        classes     = args.classes,
        img_size    = args.img_size,
        batch_size  = args.batch_size,
        val_split   = args.val_split,
        test_split  = args.test_split,
        num_workers = args.num_workers,
        seed        = args.seed,
    )

    # ── Model ──
    model = build_model(
        model_name   = args.model,
        in_channels  = 3,
        out_channels = 1,
        features     = args.features,
        bilinear     = args.bilinear,
    ).to(device)
    model_config = {
        "model_name":  args.model,
        "in_channels": 3,
        "out_channels": 1,
        "features":    args.features,
        "bilinear":    args.bilinear,
        "img_size":    args.img_size,
    }
    print(f"Model: {args.model.upper()}  |  Parameters: {model.count_parameters()/1e6:.2f} M\n")

    # ── Loss (segmentation wrapped with classification) ──
    seg_criterion = get_loss(args.loss).to(device)
    criterion = MultiTaskLoss(
        seg_loss   = seg_criterion,
        seg_weight = 1.0,
        cls_weight = args.cls_weight,
    ).to(device)
    print(f"Loss: {args.loss} + classification BCE (weight={args.cls_weight})")

    # ── Optimiser ──
    optimizer = optim.AdamW(
        model.parameters(),
        lr           = args.lr,
        weight_decay = args.weight_decay,
    )

    # ── Scheduler ──
    if args.scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=7, min_lr=1e-7
        )
    elif args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=1e-7
        )
    else:
        scheduler = None

    # ── Train ──
    model, history = train(
        model           = model,
        dataloaders     = {"train": loaders["train"], "val": loaders["val"]},
        criterion       = criterion,
        optimizer       = optimizer,
        scheduler       = scheduler,
        device          = device,
        num_epochs      = args.epochs,
        checkpoint_dir  = args.checkpoint_dir,
        log_dir         = args.log_dir,
        use_amp         = args.amp,
        patience        = args.patience,
        model_config    = model_config,
    )

    # ── Plot curves ──
    plot_training_curves(
        history,
        save_path=os.path.join(args.results_dir, "training_curves.png"),
    )

    # ── Evaluate on test set ──
    print("\n" + "─" * 55)
    print("Evaluating on test set …")
    test_metrics = evaluate(
        model        = model,
        test_loader  = loaders["test"],
        device       = device,
        output_dir   = args.results_dir,
        save_images  = True,
        max_save     = 50,
        save_gradcam = True,
    )

    return test_metrics


if __name__ == "__main__":
    main()

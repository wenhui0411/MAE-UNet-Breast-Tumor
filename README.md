# AI-Automated Breast Tumor Segmentation with U-Net
**Final Year Project** — Binary segmentation of breast tumours from ultrasound images using the BUSI dataset.

---

## Project structure

```
busi_unet/
├── dataset.py        # BUSI dataset loader + augmentation pipeline
├── model.py          # U-Net & Attention U-Net architectures
├── losses.py         # Dice, BCE, Focal, Tversky loss functions
├── metrics.py        # Evaluation metrics + MetricTracker
├── trainer.py        # Training engine (AMP, early stopping, TensorBoard)
├── evaluate.py       # Test evaluation, visualisation, CSV export
├── train.py          # Main entry point
├── predict.py        # Inference on single images or folders
├── notebook.ipynb    # Exploratory notebook
└── requirements.txt
```

---

## Dataset setup

1. Download the **BUSI** dataset from Kaggle:
   `https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset`

2. Extract to:
   ```
   data/
   └── Dataset_BUSI_with_GT/
       ├── benign/
       ├── malignant/
       └── normal/
   ```

---

## Installation

Images with multiple BUSI masks such as `*_mask.png` and `*_mask_1.png` are merged into one binary training target.

```bash
pip install -r requirements.txt
```

Requires Python ≥ 3.9 and PyTorch ≥ 2.0. A CUDA GPU is strongly recommended.

---

## Training

```bash
python train.py \
  --data_dir  data/Dataset_BUSI_with_GT \
  --classes   benign malignant \
  --model     unet \
  --loss      dice_bce \
  --epochs    100 \
  --batch_size 8 \
  --lr        1e-4 \
  --scheduler plateau \
  --patience  20
```

### Key arguments

| Argument | Default | Description |
|---|---|---|
| `--data_dir` | required | Path to BUSI dataset root |
| `--classes` | benign malignant | Class folders to include |
| `--model` | unet | `unet`, `attention_unet`, or `attention_unet_multiscale` |
| `--loss` | dice_bce | `bce` / `dice` / `dice_bce` / `focal` / `tversky` / `focal_tversky` |
| `--img_size` | 256 | Resize target (square) |
| `--batch_size` | 8 | Batch size |
| `--lr` | 1e-4 | Learning rate (AdamW) |
| `--scheduler` | plateau | `plateau` / `cosine` / `none` |
| `--epochs` | 100 | Max training epochs |
| `--patience` | 20 | Early stopping patience |
| `--features` | 64 | Base feature channels |
| `--bilinear` / `--no-bilinear` | True | Use bilinear upsampling or ConvTranspose |
| `--amp` / `--no-amp` | True | Mixed-precision training toggle |
| `--checkpoint_dir` | checkpoints/<model> | Checkpoint output folder |
| `--log_dir` | runs/<model> | TensorBoard log folder |
| `--results_dir` | results/<model> | Metrics, curves, and prediction visualisations |

---

## Inference

```bash
# Single image
python predict.py \
  --checkpoint checkpoints/best_model.pth \
  --input      data/Dataset_BUSI_with_GT/benign/benign\ \(1\).png

# Entire folder
python predict.py \
  --checkpoint checkpoints/best_model.pth \
  --input      data/Dataset_BUSI_with_GT/benign/ \
  --output     predictions/
```

Outputs per image:

New checkpoints save the model architecture config, so `predict.py` can reload non-default feature sizes and upsampling modes automatically.

- `*_mask.png`    — binary segmentation mask
- `*_overlay.png` — tumour region highlighted in red over original

---

## TensorBoard

```bash
tensorboard --logdir runs/
```

Tracks: `train/loss`, `val/loss`, `train/dice`, `val/dice`, `train/iou`, `val/iou`, `lr`.

---

## Metrics reported

| Metric | Description |
|---|---|
| **Dice (F1)** | Primary segmentation metric |
| **IoU** | Intersection over Union (Jaccard) |
| **Pixel accuracy** | Fraction of correct pixels |
| **Sensitivity** | True positive rate (recall) |
| **Specificity** | True negative rate |
| **Precision** | Positive predictive value |
| **HD95** | 95th-percentile surface Hausdorff distance |

---

## Architecture overview

```
Input [3×256×256]
     │
 Enc1 64ch  ──────────────────────── skip ──┐
     │ MaxPool                               │
 Enc2 128ch ─────────────── skip ──┐        │
     │ MaxPool                     │        │
 Enc3 256ch ──────── skip ──┐      │        │
     │ MaxPool               │      │        │
 Enc4 512ch ─ skip ──┐      │      │        │
     │ MaxPool        │      │      │        │
Bottleneck 1024ch    │      │      │        │
     │ UpSample       │      │      │        │
 Dec4 512ch ←────────┘      │      │        │
     │ UpSample             │      │        │
 Dec3 256ch ←───────────────┘      │        │
     │ UpSample                    │        │
 Dec2 128ch ←───────────────────────┘       │
     │ UpSample                             │
 Dec1 64ch  ←──────────────────────────────┘
     │
 1×1 Conv → Sigmoid
     │
Output mask [1×256×256]
```

Attention U-Net adds soft attention gates on each skip connection. `attention_unet_multiscale` keeps those gates and replaces the plain bottleneck with parallel 3x3, 5x5, and dilated 3x3 branches fused by a 1x1 convolution.

---

## Recommended hyperparameters (from literature)

| Setting | Value |
|---|---|
| Loss | `dice_bce` (α=0.5) or `focal_tversky` for small tumours |
| Optimiser | AdamW, lr=1e-4, weight_decay=1e-5 |
| Scheduler | ReduceLROnPlateau (factor=0.5, patience=7) |
| Image size | 256×256 |
| Batch size | 8 (16 if GPU memory allows) |

---

## Expected results (BUSI — benign + malignant)

| Model | Dice | IoU |
|---|---|---|
| U-Net (baseline) | ~0.72–0.78 | ~0.62–0.68 |
| Attention U-Net | ~0.74–0.80 | ~0.64–0.70 |

Results vary with random seed, augmentation strength, and loss choice.

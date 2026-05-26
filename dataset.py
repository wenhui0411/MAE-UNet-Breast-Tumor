"""
BUSI Dataset Loader
Dataset: Breast Ultrasound Images (BUSI) from Kaggle
Classes: benign, malignant, normal

Each image can have zero, one, or multiple mask files:
  image.png
  image_mask.png
  image_mask_1.png
"""

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
from pathlib import Path


# Binary classification labels (-1 = no label / not applicable)
CLASS_LABELS: dict[str, int] = {
    "benign":    0,
    "malignant": 1,
    "normal":   -1,
}


class BUSIDataset(Dataset):
    """
    BUSI dataset structure expected:
    data/
      Dataset_BUSI_with_GT/
        benign/
          benign (1).png
          benign (1)_mask.png
          ...
        malignant/
          malignant (1).png
          malignant (1)_mask.png
          ...
        normal/
          normal (1).png
          normal (1)_mask.png  (empty mask)
          ...

    __getitem__ returns:
        image  : FloatTensor [3, H, W]
        mask   : FloatTensor [1, H, W]  binary (0 / 1)
        label  : FloatTensor scalar — 0=benign, 1=malignant, -1=unknown
        path   : str  absolute path to the image file
    """

    def __init__(
        self,
        root_dir: str,
        classes: list = None,
        img_size: int = 256,
        transform=None,
        mode: str = "train",
        samples: list = None,
    ):
        """
        Args:
            root_dir  : path to Dataset_BUSI_with_GT folder
            classes   : which class folders to include
            img_size  : resize target
            transform : albumentations transform (if None, defaults are applied)
            mode      : 'train' | 'val' | 'test'
            samples   : optional precomputed list of (image_path, mask_paths, label)
        """
        self.root_dir = Path(root_dir)
        self.classes = classes or ["benign", "malignant"]
        self.img_size = img_size
        self.mode = mode

        if samples is None:
            self.samples = self._collect_samples()
        else:
            self.samples = samples

        if len(self.samples) == 0:
            raise RuntimeError(
                f"No images found in {root_dir} for classes {self.classes}"
            )

        self.transform = transform or BUSIDataset._default_transform(mode, img_size)
        print(f"[{mode.upper()}] Loaded {len(self.samples)} samples from {self.classes}")

    def _collect_samples(self):
        """
        Returns list of (image_path: str, mask_paths: tuple[str], label: int).
        label is from CLASS_LABELS; -1 for unknown classes.
        """
        samples = []
        for cls in self.classes:
            cls_dir = self.root_dir / cls
            if not cls_dir.exists():
                raise FileNotFoundError(f"Class directory not found: {cls_dir}")

            label = CLASS_LABELS.get(cls, -1)
            for image_path in sorted(cls_dir.glob("*.png")):
                if "_mask" in image_path.stem:
                    continue
                mask_paths = sorted(cls_dir.glob(f"{image_path.stem}_mask*.png"))
                samples.append(
                    (str(image_path), tuple(str(mp) for mp in mask_paths), label)
                )
        return samples

    @staticmethod
    def _default_transform(mode: str, img_size: int = 256):
        if mode == "train":
            return A.Compose(
                [
                    A.Resize(img_size, img_size),
                    A.HorizontalFlip(p=0.5),
                    A.VerticalFlip(p=0.3),
                    A.Rotate(limit=30, p=0.5),
                    A.RandomBrightnessContrast(
                        brightness_limit=0.2, contrast_limit=0.2, p=0.4
                    ),
                    A.GaussNoise(p=0.3),
                    A.ElasticTransform(alpha=1, sigma=50, p=0.3),
                    A.GridDistortion(p=0.2),
                    A.Normalize(
                        mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225],
                    ),
                    ToTensorV2(),
                ]
            )
        return A.Compose(
            [
                A.Resize(img_size, img_size),
                A.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
                ToTensorV2(),
            ]
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, mask_paths, label = self.samples[idx]

        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(f"Cannot read image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        for mask_path in mask_paths:
            mask_part = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask_part is None:
                raise FileNotFoundError(f"Cannot read mask: {mask_path}")
            if mask_part.shape != image.shape[:2]:
                mask_part = cv2.resize(
                    mask_part,
                    (image.shape[1], image.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
            mask = np.maximum(mask, mask_part)

        mask = (mask > 127).astype(np.uint8)

        augmented = self.transform(image=image, mask=mask)
        image = augmented["image"]                          # [3, H, W]
        mask  = augmented["mask"].unsqueeze(0).float()      # [1, H, W]
        label_tensor = torch.tensor(label, dtype=torch.float32)

        return image, mask, label_tensor, img_path


def get_dataloaders(
    root_dir: str,
    classes: list = None,
    img_size: int = 256,
    batch_size: int = 8,
    val_split: float = 0.15,
    test_split: float = 0.15,
    num_workers: int = 4,
    seed: int = 42,
):
    """
    Creates train / val / test DataLoaders from the BUSI dataset.

    Returns:
        dict with keys 'train', 'val', 'test' containing DataLoader objects
        and 'sizes' with sample counts
    """
    torch.manual_seed(seed)

    classes = classes or ["benign", "malignant"]
    base_dataset = BUSIDataset(root_dir, classes, img_size, mode="train")
    n = len(base_dataset)
    n_test = int(n * test_split)
    n_val  = int(n * val_split)
    n_train = n - n_test - n_val

    indices = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).tolist()
    train_indices = indices[:n_train]
    val_indices   = indices[n_train:n_train + n_val]
    test_indices  = indices[n_train + n_val:]

    def subset_samples(split_indices):
        return [base_dataset.samples[i] for i in split_indices]

    train_set = BUSIDataset(
        root_dir, classes, img_size, mode="train", samples=subset_samples(train_indices)
    )
    val_set = BUSIDataset(
        root_dir, classes, img_size, mode="val", samples=subset_samples(val_indices)
    )
    test_set = BUSIDataset(
        root_dir, classes, img_size, mode="test", samples=subset_samples(test_indices)
    )

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    print(f"\nDataset split — Train: {n_train} | Val: {n_val} | Test: {n_test}\n")

    return {
        "train": train_loader,
        "val":   val_loader,
        "test":  test_loader,
        "sizes": {"train": n_train, "val": n_val, "test": n_test},
    }

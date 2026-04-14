"""
Vaidya-RAD: Data Pipeline (Phase 5 — Ensemble Edition)
=========================================================
- Heavy clinical augmentations for robust pathology learning
- 5-Fold Stratified Cross Validation via MultilabelStratifiedKFold
- RAM-cached dataset for maximum GPU utilization
"""
import os
import glob
import cv2
import torch
import numpy as np
import pandas as pd
import kagglehub
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
from config import (
    IMAGE_SIZE, BATCH_SIZE, NUM_WORKERS,
    IMAGENET_MEAN, IMAGENET_STD, PATHOLOGIES, N_FOLDS
)


class RAMCachedMedicalDataset(Dataset):
    """Pre-loads all images into system RAM for maximum GPU utilization."""
    def __init__(self, image_paths, labels, transform):
        self.labels = labels
        self.transform = transform
        self.images = []
        self.paths = image_paths

        for path in tqdm(image_paths, desc='  RAM Caching', ncols=80, leave=False):
            img = cv2.imread(path)
            if img is not None:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
            else:
                img = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
            self.images.append(img)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        augmented = self.transform(image=self.images[idx])
        return augmented['image'], self.labels[idx]

    def get_raw_image(self, idx):
        """Return un-augmented image for GradCAM visualization."""
        return self.images[idx].copy()


def build_transforms(is_train=True):
    """
    Medical imaging augmentations — clinically grounded.

    HEAVY train augmentations (Phase 5 upgrade):
    - RandomResizedCrop: forces scale-invariant pathology detection (critical for nodules)
    - ElasticTransform: simulates breath-hold variance
    - GridDistortion: simulates X-ray table angle variation
    - Kept: HFlip, Rotation, BrightnessContrast, GaussNoise, CLAHE

    NOT used (clinically invalid):
    - Vertical flip (non-physiological)
    - Cutout/Erasing (could erase the pathology)
    - Color jitter (X-rays carry no color)
    """
    if is_train:
        return A.Compose([
            A.RandomResizedCrop(
                size=(IMAGE_SIZE, IMAGE_SIZE),
                scale=(0.8, 1.0), ratio=(0.9, 1.1), p=0.5
            ),
            A.HorizontalFlip(p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.06, scale_limit=0.12,
                rotate_limit=12, border_mode=cv2.BORDER_CONSTANT, p=0.5
            ),
            A.OneOf([
                A.ElasticTransform(alpha=1, sigma=10, p=1.0),
                A.GridDistortion(num_steps=5, distort_limit=0.1, p=1.0),
            ], p=0.3),
            A.RandomBrightnessContrast(
                brightness_limit=0.2, contrast_limit=0.2, p=0.5
            ),
            A.GaussNoise(var_limit=(5.0, 25.0), p=0.25),
            A.CLAHE(clip_limit=3.0, p=0.4),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ])
    else:
        return A.Compose([
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ])


def compute_pos_weights(labels_tensor):
    """
    Per-class positive weights for Focal Loss.
    Clamped to [1.0, 50.0] to prevent extreme weights on ultra-rare classes (Hernia).
    """
    pos_counts = labels_tensor.sum(dim=0)
    neg_counts = len(labels_tensor) - pos_counts
    pos_weights = neg_counts / (pos_counts + 1e-5)
    return torch.clamp(pos_weights, min=1.0, max=50.0)


def load_all_data():
    """
    Download NIH Chest X-ray dataset and return the full unaltered dataset.
    Splitting is now handled by get_cv_fold() for cross-validation.

    Returns: all_imgs (list), all_lbls (tensor)
    """
    print('[STEP 1] Downloading NIH Chest X-ray dataset...')
    path = kagglehub.dataset_download('nih-chest-xrays/sample')
    print(f'  Dataset path: {path}')

    print('[STEP 2] Loading images and labels...')
    img_paths = glob.glob(os.path.join(path, '**', '*.png'), recursive=True)
    df_meta = pd.read_csv(os.path.join(path, 'sample_labels.csv'))

    label_map = {}
    for _, row in df_meta.iterrows():
        label_map[row['Image Index']] = [
            1 if p in str(row['Finding Labels']) else 0
            for p in PATHOLOGIES
        ]

    all_imgs = [p for p in img_paths if os.path.basename(p) in label_map]
    all_lbls = torch.tensor([label_map[os.path.basename(p)] for p in all_imgs]).float()
    print(f'  Total matched: {len(all_imgs)} images')

    label_counts = all_lbls.sum(dim=0).int()
    print(f'  Label distribution:')
    for i, p in enumerate(PATHOLOGIES):
        bar = '#' * int(label_counts[i] / 50)
        print(f'    {p:22s}: {label_counts[i]:4d}  {bar}')

    return all_imgs, all_lbls


def get_cv_fold(all_imgs, all_lbls, fold_idx):
    """
    Returns train and val DataLoaders for one fold of 5-Fold CV.

    Uses MultilabelStratifiedKFold to keep rare pathology ratios
    consistent across all 5 folds (critical for Hernia, Emphysema, etc.)
    """
    mskf = MultilabelStratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    labels_np = all_lbls.numpy()

    splits = list(mskf.split(all_imgs, labels_np))
    train_idx, val_idx = splits[fold_idx]

    train_imgs = [all_imgs[i] for i in train_idx]
    train_lbls = all_lbls[train_idx]
    val_imgs   = [all_imgs[i] for i in val_idx]
    val_lbls   = all_lbls[val_idx]

    train_ds = RAMCachedMedicalDataset(train_imgs, train_lbls, build_transforms(is_train=True))
    val_ds   = RAMCachedMedicalDataset(val_imgs,   val_lbls,   build_transforms(is_train=False))

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True
    )

    print(f'  [Fold {fold_idx+1}/{N_FOLDS}] Train: {len(train_ds)} | Val: {len(val_ds)} | Batch: {BATCH_SIZE}')
    return train_loader, val_loader, val_ds, val_imgs, train_lbls


# Keep backward compat for fraud/audit stages that need a single loader
def load_dataset():
    """Legacy single-split loader used only for non-CV stages (fraud training)."""
    all_imgs, all_lbls = load_all_data()
    return get_cv_fold(all_imgs, all_lbls, fold_idx=0)

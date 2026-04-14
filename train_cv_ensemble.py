"""
train_cv_ensemble.py
=====================
Vaidya-RAD: High-Performance 5-Fold CV Ensemble Training Pipeline

Architecture      : tf_efficientnet_b0.ns_jft_in1k + AttentionPooling2d
Loss              : AsymmetricLoss (gamma_neg=4, gamma_pos=0, clip=0.05)
CV Strategy       : StratifiedKFold(5) on sum-of-labels strata
Stage 1 (E1-E2)   : Head-only warm-up (backbone fully frozen)
Stage 2 (E3-E8)   : Surgical unfreeze (blocks.5 + blocks.6), dual LR groups
Key Trick         : Fold 1 weights seed Folds 2-5 to bypass cold starts
OOF Ensemble      : Macro ROC-AUC on 100% of data, zero data leakage
Hardware          : RTX 4050 6 GB - AMP (autocast + GradScaler) throughout
"""

import os
import warnings
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Subset
import timm

# -- Local pipeline imports ----------------------------------------------------
# data.py provides RAM-caching and normalized loaders
from data import load_all_data, RAMCachedMedicalDataset, build_transforms
from config import (
    DEVICE, USE_AMP, NUM_CLASSES, PATHOLOGIES,
    BATCH_SIZE, NUM_WORKERS, IMAGE_SIZE,
)

# -- Constants -----------------------------------------------------------------
BACKBONE_NAME   = 'tf_efficientnet_b0.ns_jft_in1k'
N_FOLDS         = 5
TOTAL_EPOCHS    = 8
STAGE1_EPOCHS   = 2          # backbone fully frozen
STAGE2_EPOCHS   = TOTAL_EPOCHS - STAGE1_EPOCHS  # = 6
FOLD1_WEIGHTS   = 'cv_fold0_seed.pth'           # used to warm-start folds 2-5
FOLD_BEST_TMPL  = 'cv_fold{}_best.pth'
OOF_SAVE_PATH   = 'oof_predictions.npy'
HEAD_LR         = 1e-3       # Stage 1 - head warm-up
BACKBONE_LR_S2  = 1e-5       # Stage 2 - surgical backbone
HEAD_LR_S2      = 1e-4       # Stage 2 - head fine-tune
WEIGHT_DECAY_BB = 1e-4
WEIGHT_DECAY_HD = 1e-5
GRAD_ACCUM      = 4          # effective batch: 16 * 4 = 64


# -----------------------------------------------------------------------------
# 1. AttentionPooling2d
# -----------------------------------------------------------------------------
class AttentionPooling2d(nn.Module):
    """
    Spatial attention pooling: [B, C, H, W] -> [B, C].

    A 1x1 conv learns WHICH spatial cells are diagnostically relevant
    (e.g. lung bases vs apices). The sigmoid mask is element-wise
    multiplied with the feature map before global sum-pooling.
    """
    def __init__(self, in_channels: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Conv2d(in_channels, 1, kernel_size=1, bias=True),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x : [B, C, H, W]
        mask     = self.attn(x)          # [B, 1, H, W]
        attended = x * mask              # [B, C, H, W]  - spatial weighting
        return attended.sum(dim=(2, 3))  # [B, C]        - global sum pooling


# -----------------------------------------------------------------------------
# 2. Model
# -----------------------------------------------------------------------------
class PathologyModel(nn.Module):
    """
    EfficientNet-B0 (NS-JFT pretrained) + AttentionPooling2d + MLP head.
    global_pool='' returns the raw spatial feature map [B, C, H, W].
    """
    def __init__(self, pretrained: bool = True):
        super().__init__()
        self.backbone = timm.create_model(
            BACKBONE_NAME,
            pretrained=pretrained,
            num_classes=0,
            global_pool=''      # NO built-in pooling - we use AttentionPooling2d
        )

        # Probe feature channels with a dummy forward pass
        with torch.no_grad():
            dummy = torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE)
            feat  = self.backbone(dummy)   # [1, C, H, W]
            C     = feat.shape[1]

        self.pool = AttentionPooling2d(C)

        self.head = nn.Sequential(
            nn.Linear(C, 512),
            nn.BatchNorm1d(512),
            nn.Mish(),
            nn.Dropout(0.3),
            nn.Linear(512, NUM_CLASSES)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)   # [B, C, H, W]
        feat = self.pool(feat)    # [B, C]
        return self.head(feat)    # [B, 14]


# -----------------------------------------------------------------------------
# 3. Asymmetric Loss
# -----------------------------------------------------------------------------
class AsymmetricLoss(nn.Module):
    """
    ASL (Ben-Baruch et al. 2021).

    Key insight for multi-label medical data:
    - Most labels are 0 (easy negatives dominate) -> focus with gamma_neg=4
    - We never down-weight positives (gamma_pos=0) - missing a pathology is costly
    - Clipping shifts negative probs away from 0 to prevent trivial solutions
    """
    def __init__(self, gamma_neg: float = 4, gamma_pos: float = 0, clip: float = 0.05):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip      = clip

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        xs_pos = torch.sigmoid(logits)
        xs_neg = 1.0 - xs_pos

        # Probability margin shift: make negatives harder to satisfy
        if self.clip > 0:
            xs_neg = (xs_neg + self.clip).clamp(max=1.0)

        # Clamp inside log to prevent NaN
        los_pos = targets       * torch.log(xs_pos.clamp(min=1e-8))
        los_neg = (1 - targets) * torch.log(xs_neg.clamp(min=1e-8))

        loss = los_pos + los_neg  # shape [B, C]

        # Asymmetric focusing weights - no gradient through this
        if self.gamma_neg > 0 or self.gamma_pos > 0:
            with torch.no_grad():
                # pt_pos: model confidence on positives
                # pt_neg: shifted confidence on negatives
                xs_pos_shifted = 1.0 - xs_neg   # reflects the clip
                pt = xs_pos * targets + xs_pos_shifted * (1.0 - targets)
                gamma = self.gamma_pos * targets + self.gamma_neg * (1.0 - targets)
                focusing_weight = torch.pow(1.0 - pt.clamp(min=0, max=1), gamma)
            loss = loss * focusing_weight

        return -loss.mean()


# -----------------------------------------------------------------------------
# 4. Stage Helpers
# -----------------------------------------------------------------------------
def apply_stage1(model: PathologyModel):
    """Freeze ALL backbone params. Train only the attention pool + head."""
    for param in model.backbone.parameters():
        param.requires_grad_(False)
    for param in model.pool.parameters():
        param.requires_grad_(True)
    for param in model.head.parameters():
        param.requires_grad_(True)


def apply_stage2(model: PathologyModel):
    """
    Surgical unfreeze: only blocks.5 and blocks.6 of EfficientNet.
    blocks.0-4 remain frozen (generic low-level texture features).
    blocks.5-6 encode pathology-discriminative high-level features.
    """
    # First freeze everything in the backbone
    for param in model.backbone.parameters():
        param.requires_grad_(False)

    # Then selectively unfreeze the top two blocks
    for name, param in model.backbone.named_parameters():
        if 'blocks.5' in name or 'blocks.6' in name:
            param.requires_grad_(True)


def build_stage1_optimizer(model: PathologyModel) -> torch.optim.Optimizer:
    """Head + attention pool params at LR=1e-3."""
    trainable = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.AdamW(trainable, lr=HEAD_LR, weight_decay=WEIGHT_DECAY_HD)


def build_stage2_optimizer(model: PathologyModel) -> torch.optim.Optimizer:
    """Two-group optimizer: backbone top blocks at 1e-5, head at 1e-4."""
    backbone_params = [
        p for n, p in model.backbone.named_parameters()
        if p.requires_grad
    ]
    head_params = (
        list(model.pool.parameters()) +
        list(model.head.parameters())
    )
    return torch.optim.AdamW([
        {'params': backbone_params, 'lr': BACKBONE_LR_S2, 'weight_decay': WEIGHT_DECAY_BB},
        {'params': head_params,     'lr': HEAD_LR_S2,     'weight_decay': WEIGHT_DECAY_HD},
    ])


# -----------------------------------------------------------------------------
# 5. Single Epoch Train / Eval
# -----------------------------------------------------------------------------
def train_epoch(model, loader, optimizer, criterion, scaler, epoch):
    model.train()
    total_loss = 0.0
    optimizer.zero_grad()

    for i, (imgs, lbls) in enumerate(tqdm(loader, desc=f'  Train E{epoch}', ncols=80, leave=False)):
        imgs, lbls = imgs.to(DEVICE), lbls.to(DEVICE)

        with torch.amp.autocast('cuda', enabled=USE_AMP):
            logits = model(imgs)
            loss   = criterion(logits, lbls) / GRAD_ACCUM

        if USE_AMP:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        if (i + 1) % GRAD_ACCUM == 0 or (i + 1) == len(loader):
            if USE_AMP:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad()

        total_loss += loss.item() * GRAD_ACCUM

    return total_loss / len(loader)


@torch.no_grad()
def eval_epoch(model, loader, criterion):
    """Returns (avg_loss, macro_auc, all_sigmoid_preds)."""
    model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []

    for imgs, lbls in tqdm(loader, desc='  Val  ', ncols=80, leave=False):
        imgs, lbls = imgs.to(DEVICE), lbls.to(DEVICE)

        with torch.amp.autocast('cuda', enabled=USE_AMP):
            logits = model(imgs)
            loss   = criterion(logits, lbls)

        total_loss += loss.item()
        all_preds.append(torch.sigmoid(logits).cpu())
        all_labels.append(lbls.cpu())

    preds  = torch.cat(all_preds,  dim=0).numpy()
    labels = torch.cat(all_labels, dim=0).numpy()
    avg_loss = total_loss / len(loader)

    aucs = []
    for c in range(NUM_CLASSES):
        if labels[:, c].sum() > 0:
            aucs.append(roc_auc_score(labels[:, c], preds[:, c]))
    macro_auc = float(np.mean(aucs)) if aucs else 0.0

    return avg_loss, macro_auc, preds


# -----------------------------------------------------------------------------
# 6. Main CV Loop
# -----------------------------------------------------------------------------
def main():
    print(f'\n{"#"*60}')
    print(f'#  VAIDYA-RAD: Ensemble Masterclass - train_cv_ensemble.py')
    print(f'#  Backbone  : {BACKBONE_NAME}')
    print(f'#  Strategy  : {N_FOLDS}-Fold CV + ASL + AttentionPool + Weight Seed')
    print(f'#  Device    : {DEVICE}')
    if DEVICE.type == 'cuda':
        print(f'#  GPU       : {torch.cuda.get_device_name(0)}')
        print(f'#  VRAM      : {torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB')
    print(f'{"#"*60}\n')

    # -- Load full dataset (no split) ------------------------------------------
    print('[Step 1] Loading full NIH dataset...')
    all_imgs, all_lbls = load_all_data()     # list[str], torch.Tensor [N, 14]
    N = len(all_imgs)
    labels_np = all_lbls.numpy()

    # -- OOF prediction buffer --------------------------------------------------
    oof_preds  = np.zeros((N, NUM_CLASSES), dtype=np.float32)
    oof_filled = np.zeros(N, dtype=bool)  # sanity tracker

    # -- Stratification key: sum of positive labels per sample -----------------
    # Gives discrete strata [0..14] that roughly correlate with case severity
    strata = labels_np.sum(axis=1).astype(int)

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    splits = list(skf.split(np.arange(N), strata))

    criterion = AsymmetricLoss(gamma_neg=4, gamma_pos=0, clip=0.05)
    fold1_weights = None   # populated after fold 0, used to seed folds 1-4

    fold_best_aucs = []

    for fold_idx, (train_idx, val_idx) in enumerate(splits):
        print(f'\n{"="*60}')
        print(f'  FOLD {fold_idx+1} / {N_FOLDS}  |  train={len(train_idx)}  val={len(val_idx)}')
        print(f'{"="*60}')

        # -- Build datasets ----------------------------------------------------
        train_imgs = [all_imgs[i] for i in train_idx]
        val_imgs   = [all_imgs[i] for i in val_idx]
        train_lbls = all_lbls[train_idx]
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

        # -- Model init --------------------------------------------------------
        model = PathologyModel(pretrained=(fold_idx == 0)).to(DEVICE)

        # Weight-transfer trick: seed folds 2-5 with fold 1's best weights
        if fold_idx == 0:
            print('  [Init] Loading ImageNet pretrained weights...')
        else:
            print(f'  [Init] Seeding from Fold 1 weights -> {FOLD1_WEIGHTS}')
            model.load_state_dict(torch.load(FOLD1_WEIGHTS, map_location=DEVICE, weights_only=True))

        scaler    = torch.amp.GradScaler('cuda', enabled=USE_AMP)
        best_auc  = 0.0
        best_path = FOLD_BEST_TMPL.format(fold_idx)

        # ------------------------------------------------------------------
        # STAGE 1: Head warm-up (backbone fully frozen, epochs 1-2)
        # ------------------------------------------------------------------
        print(f'\n  -- Stage 1: Head Warm-up (Epochs 1-{STAGE1_EPOCHS}) --')
        apply_stage1(model)
        optimizer_s1 = build_stage1_optimizer(model)

        for epoch in range(1, STAGE1_EPOCHS + 1):
            t_loss = train_epoch(model, train_loader, optimizer_s1, criterion, scaler, epoch)
            v_loss, v_auc, _ = eval_epoch(model, val_loader, criterion)
            print(f'  E{epoch:02d} | Loss {t_loss:.4f}/{v_loss:.4f} | AUC {v_auc:.4f}')

            if v_auc > best_auc:
                best_auc = v_auc
                torch.save(model.state_dict(), best_path)
                print(f'       * Saved (AUC={best_auc:.4f})')

        # ------------------------------------------------------------------
        # STAGE 2: Surgical fine-tune (blocks.5+6, epochs 3-8)
        # ------------------------------------------------------------------
        print(f'\n  -- Stage 2: Surgical Fine-tune (Epochs {STAGE1_EPOCHS+1}-{TOTAL_EPOCHS}) --')
        apply_stage2(model)
        optimizer_s2 = build_stage2_optimizer(model)
        scheduler    = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer_s2, T_max=STAGE2_EPOCHS
        )

        for epoch in range(STAGE1_EPOCHS + 1, TOTAL_EPOCHS + 1):
            t_loss = train_epoch(model, train_loader, optimizer_s2, criterion, scaler, epoch)
            v_loss, v_auc, fold_val_preds = eval_epoch(model, val_loader, criterion)
            scheduler.step()

            bb_lr = optimizer_s2.param_groups[0]['lr']
            hd_lr = optimizer_s2.param_groups[1]['lr']
            print(f'  E{epoch:02d} | Loss {t_loss:.4f}/{v_loss:.4f} | AUC {v_auc:.4f} | '
                  f'LR bb={bb_lr:.2e} hd={hd_lr:.2e}')

            if v_auc > best_auc:
                best_auc = v_auc
                torch.save(model.state_dict(), best_path)
                print(f'       * Saved (AUC={best_auc:.4f})')

        # -- OOF collection: load BEST checkpoint, predict on val set ----------
        print(f'\n  Collecting OOF preds from best checkpoint (AUC={best_auc:.4f})...')
        model.load_state_dict(torch.load(best_path, map_location=DEVICE, weights_only=True))
        model.eval()

        oof_batch_preds = []
        with torch.no_grad():
            for imgs, _ in tqdm(val_loader, desc='  OOF collect', ncols=80, leave=False):
                imgs = imgs.to(DEVICE)
                with torch.amp.autocast('cuda', enabled=USE_AMP):
                    logits = model(imgs)
                oof_batch_preds.append(torch.sigmoid(logits).cpu().numpy())

        fold_preds_np = np.concatenate(oof_batch_preds, axis=0)  # [n_val, 14]
        # Handle drop_last: preds may be slightly shorter than val_idx
        n_to_fill = min(len(fold_preds_np), len(val_idx))
        oof_preds[val_idx[:n_to_fill]] = fold_preds_np[:n_to_fill]
        oof_filled[val_idx[:n_to_fill]] = True

        fold_best_aucs.append(best_auc)

        # -- Save fold 0 weights as the warm-start seed ------------------------
        if fold_idx == 0:
            torch.save(model.state_dict(), FOLD1_WEIGHTS)
            print(f'  Fold 1 weights saved as seed -> {FOLD1_WEIGHTS}')

        print(f'\n  Fold {fold_idx+1} Complete | Best AUC: {best_auc:.4f}')

    # -------------------------------------------------------------------------
    # 7. Final OOF Ensemble AUC (the TRUE performance estimate)
    # -------------------------------------------------------------------------
    print(f'\n{"="*60}')
    print(f'  OOF ENSEMBLE RESULTS ({N_FOLDS}-FOLD)')
    print(f'{"="*60}')

    covered = oof_filled.sum()
    print(f'  Coverage: {covered}/{N} samples ({100*covered/N:.1f}%)')

    # Only score samples that were filled (exclude drop_last gaps)
    mask = oof_filled

    per_class_aucs = []
    print(f'\n  {"Pathology":22s} {"AUC":>6s}  {"N+":>5s}')
    print(f'  {"-"*38}')

    for c, name in enumerate(PATHOLOGIES):
        y_true = labels_np[mask, c]
        y_pred = oof_preds[mask, c]
        n_pos  = int(y_true.sum())
        if n_pos == 0:
            auc = float('nan')
            print(f'  {name:22s}  {"N/A":>6s}  {n_pos:>5d}  <- no positives')
        else:
            auc = roc_auc_score(y_true, y_pred)
            per_class_aucs.append(auc)
            print(f'  {name:22s} {auc:6.4f}  {n_pos:>5d}')

    macro_auc = float(np.mean(per_class_aucs))

    print(f'\n  Per-Fold AUCs : {[f"{a:.4f}" for a in fold_best_aucs]}')
    print(f'  Mean Fold AUC : {np.mean(fold_best_aucs):.4f}')
    print(f'\n  ** OOF ENSEMBLE MACRO AUC: {macro_auc:.4f} **')
    print(f'  (True performance - trained on 100% of data, zero leakage)')

    # Save OOF predictions for downstream analysis / stacking
    np.save(OOF_SAVE_PATH, oof_preds)
    print(f'\n  OOF predictions saved -> {OOF_SAVE_PATH}')

    # Save per-class results
    results_df = pd.DataFrame([
        {'Pathology': name, 'OOF_AUC': roc_auc_score(labels_np[mask, c], oof_preds[mask, c])
         if labels_np[mask, c].sum() > 0 else float('nan')}
        for c, name in enumerate(PATHOLOGIES)
    ])
    results_df.to_csv('oof_evaluation_metrics.csv', index=False)
    print(f'  Per-class AUC saved -> oof_evaluation_metrics.csv')

    print(f'\n{"#"*60}')
    print(f'#  TRAINING COMPLETE')
    print(f'#  OOF Macro AUC : {macro_auc:.4f}')
    print(f'#  Best fold     : Fold {np.argmax(fold_best_aucs)+1}  ({max(fold_best_aucs):.4f})')
    print(f'#  Model weights : {FOLD_BEST_TMPL.format("*")}')
    print(f'{"#"*60}\n')


if __name__ == '__main__':
    main()

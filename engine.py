"""
Vaidya-RAD: Training & Evaluation Engine (Surgical B2 Implementation)
========================================================================
- Stage-wise fine-tuning (Freeze -> Unfreeze) for maximum stability
- AMP-aware training loop with high-accumulation gradients (Batch 64)
- Per-pathology AUC-ROC computation
- Youden's J threshold calibration
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from tqdm.auto import tqdm
from sklearn.metrics import roc_auc_score, roc_curve
from config import (
    DEVICE, USE_AMP, PATHOLOGY_EPOCHS, PATHOLOGY_LR,
    PATHOLOGY_LR_BACKBONE, WEIGHT_DECAY, PATHOLOGIES, NUM_CLASSES,
    PATHOLOGY_WEIGHTS, TRAINING_PLOT, AUC_PLOT, METRICS_CSV,
    GRADIENT_ACCUMULATION_STEPS
)
from data import compute_pos_weights

def train_pathology_model(model, train_loader, val_loader, device=DEVICE):
    """
    Two-Stage Training Workflow:
    - Stage 1 (Epoch 1-2): Global feature alignment (Backbone frozen)
    - Stage 2 (Epoch 3-5): Clinical fine-tuning (Backbone unfrozen @ 1e-5)
    """
    
    # Compute class-imbalance weights once
    all_labels = []
    print("  Calculating positive weights for Focal Loss...")
    for _, lbl in train_loader:
        all_labels.append(lbl)
    all_labels = torch.cat(all_labels, dim=0)
    pos_weights = compute_pos_weights(all_labels).to(device)
    
    class FocalLoss(nn.Module):
        def __init__(self, alpha=1.0, gamma=2.0, pos_weight=None):
            super().__init__()
            self.alpha = alpha
            self.gamma = gamma
            self.pos_weight = pos_weight

        def forward(self, inputs, targets):
            bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none', pos_weight=self.pos_weight)
            pt = torch.exp(-bce_loss)
            focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
            return focal_loss.mean()

    criterion = FocalLoss(pos_weight=pos_weights)
    scaler = torch.amp.GradScaler(device.type) if USE_AMP else None

    train_losses, val_losses, val_aucs = [], [], []
    best_val_loss = float('inf')

    print(f'\n{"="*60}')
    print(f'  STAGE-WISE PATHOLOGY TRAINING (EFF-B2)')
    print(f'  Batch Size: Simulated 64 (Accumulation: {GRADIENT_ACCUMULATION_STEPS})')
    print(f'{"="*60}')

    for epoch in range(PATHOLOGY_EPOCHS):
        # --- Stage Management ---
        if epoch < 2:
            # Stage 1: Freeze Backbone
            print(f"\n  [Stage 1] Warming up head (Backbone Frozen)")
            for name, param in model.backbone.named_parameters():
                param.requires_grad = False
        else:
            # Stage 2: Unfreeze Backbone
            print(f"\n  [Stage 2] Surgical Fine-tuning (Backbone Unfrozen)")
            for name, param in model.backbone.named_parameters():
                param.requires_grad = True

        # Re-initialize optimizer each epoch to handle param freezing shifts and new LRs
        backbone_params = [p for n, p in model.named_parameters() if p.requires_grad and 'backbone' in n]
        head_params = [p for n, p in model.named_parameters() if p.requires_grad and 'backbone' not in n]
        
        optimizer = torch.optim.AdamW([
            {'params': backbone_params, 'lr': PATHOLOGY_LR_BACKBONE},
            {'params': head_params, 'lr': PATHOLOGY_LR}
        ], weight_decay=WEIGHT_DECAY)

        model.train()
        epoch_loss = 0
        optimizer.zero_grad()
        
        for i, (imgs, lbls) in enumerate(tqdm(train_loader, desc=f'  Epoch {epoch+1}/{PATHOLOGY_EPOCHS}', ncols=80)):
            imgs, lbls = imgs.to(device), lbls.to(device)
            
            if USE_AMP:
                with torch.amp.autocast(device.type):
                    logits = model(imgs)
                    loss = criterion(logits, lbls) / GRADIENT_ACCUMULATION_STEPS
                scaler.scale(loss).backward()
                
                if (i + 1) % GRADIENT_ACCUMULATION_STEPS == 0 or (i + 1) == len(train_loader):
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
            else:
                logits = model(imgs)
                loss = criterion(logits, lbls) / GRADIENT_ACCUMULATION_STEPS
                loss.backward()
                
                if (i + 1) % GRADIENT_ACCUMULATION_STEPS == 0 or (i + 1) == len(train_loader):
                    optimizer.step()
                    optimizer.zero_grad()

            epoch_loss += loss.item() * GRADIENT_ACCUMULATION_STEPS

        avg_train = epoch_loss / len(train_loader)
        train_losses.append(avg_train)

        # --- Validation ---
        avg_val, epoch_auc = evaluate_model(model, val_loader, criterion, device)
        val_losses.append(avg_val)
        val_aucs.append(epoch_auc)

        print(f'  -> Loss: {avg_train:.4f} (T) / {avg_val:.4f} (V) | AUC: {epoch_auc:.4f}')

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_auc': epoch_auc,
            }, PATHOLOGY_WEIGHTS)
            print(f'  + Best model saved')

    plot_training_curves(train_losses, val_losses, val_aucs)
    return train_losses, val_losses, val_aucs

def evaluate_model(model, val_loader, criterion, device=DEVICE):
    model.eval()
    val_loss = 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for imgs, lbls in val_loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            # 5-View TTA: original + hflip + vshift + brighter + CLAHE-like
            views = [
                imgs,
                torch.flip(imgs, dims=[3]),                         # H-flip
                torch.roll(imgs, shifts=8, dims=[2]),               # Slight vertical shift
                torch.clamp(imgs * 1.15, -3, 3),                    # Brighter
                torch.clamp(imgs * 0.85, -3, 3),                    # Darker
            ]
            if USE_AMP:
                with torch.amp.autocast(device.type):
                    logits = torch.stack([model(v) for v in views]).mean(0)
                    loss = criterion(logits, lbls)
            else:
                logits = torch.stack([model(v) for v in views]).mean(0)
                loss = criterion(logits, lbls)
            val_loss += loss.item()
            all_preds.append(torch.sigmoid(logits).cpu().numpy())
            all_labels.append(lbls.cpu().numpy())
    
    avg_val = val_loss / len(val_loader)
    all_preds = np.concatenate(all_preds, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    
    aucs = []
    for i in range(NUM_CLASSES):
        if all_labels[:, i].sum() > 0:
            try:
                aucs.append(roc_auc_score(all_labels[:, i], all_preds[:, i]))
            except:
                aucs.append(0.5)
        else:
            aucs.append(0.5)
    return avg_val, np.mean(aucs)

def full_evaluation(model, val_loader, device=DEVICE):
    print(f'\n{"="*60}\n  COMPREHENSIVE FINAL EVALUATION\n{"="*60}')
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for imgs, lbls in tqdm(val_loader, desc='  Predicting (5-View TTA)', ncols=80):
            imgs = imgs.to(device)
            views = [
                imgs,
                torch.flip(imgs, dims=[3]),
                torch.roll(imgs, shifts=8, dims=[2]),
                torch.clamp(imgs * 1.15, -3, 3),
                torch.clamp(imgs * 0.85, -3, 3),
            ]
            if USE_AMP:
                with torch.amp.autocast(device.type):
                    logits = torch.stack([model(v) for v in views]).mean(0)
            else:
                logits = torch.stack([model(v) for v in views]).mean(0)
            all_preds.append(torch.sigmoid(logits).cpu().numpy())
            all_labels.append(lbls.numpy())

    all_preds = np.concatenate(all_preds, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    results = []
    thresholds_map = {}
    
    print(f'\n  {"Pathology":22s} {"AUC":>6s} {"Thresh":>7s} {"N+":>5s}')
    print(f'  {"-"*45}')
    for i, name in enumerate(PATHOLOGIES):
        n_pos = int(all_labels[:, i].sum())
        if n_pos < 1:
            auc, opt_thresh, sens, spec = 0.5, 0.5, 0.0, 1.0
        else:
            auc = roc_auc_score(all_labels[:, i], all_preds[:, i])
            fpr, tpr, thresholds = roc_curve(all_labels[:, i], all_preds[:, i])
            j_scores = tpr - fpr
            best_idx = np.argmax(j_scores)
            opt_thresh = float(thresholds[best_idx])
            sens = float(tpr[best_idx])
            spec = float(1 - fpr[best_idx])
        
        thresholds_map[name] = opt_thresh
        results.append({
            'Pathology': name, 'AUC': auc, 'Threshold': opt_thresh, 
            'Sensitivity': sens, 'Specificity': spec, 'N_Positive': n_pos
        })
        print(f'  {name:22s} {auc:6.3f} {opt_thresh:7.3f} {sens:5.3f} {n_pos:5d}')

    pd.DataFrame(results).to_csv(METRICS_CSV, index=False)
    plot_auc_chart(results)
    return results, thresholds_map, all_preds, all_labels

def plot_training_curves(train, val, aucs):
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1); plt.plot(train, label='Train'); plt.plot(val, label='Val'); plt.title('Loss'); plt.legend()
    plt.subplot(1, 2, 2); plt.plot(aucs, label='AUC', color='green'); plt.title('Macro AUC-ROC'); plt.legend()
    plt.savefig(TRAINING_PLOT); plt.close()

def plot_auc_chart(results):
    names = [r['Pathology'] for r in results]
    aucs = [r['AUC'] for r in results]
    plt.figure(figsize=(10, 6))
    plt.barh(names, aucs, color='skyblue')
    plt.axvline(x=0.8, color='red', linestyle='--')
    plt.title('Per-Pathology AUC-ROC')
    plt.savefig(AUC_PLOT); plt.close()

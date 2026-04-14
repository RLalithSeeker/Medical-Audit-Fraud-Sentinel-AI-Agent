"""
Vaidya-RAD: Fraud Detection Engine
=====================================
Two-layer fraud detection:
1. Rule-based scoring: Cross-references detected pathologies against claimed billing package
2. ML-based scoring: GatedFraudFusion trained on synthetic fraud pairs

Synthetic fraud generation strategy:
- Take real (image, label) pairs
- "Fraudulent" = assign wrong package to an image (e.g., healthy scan claimed as Pneumonia)
- "Legitimate" = assign correct package matching actual findings
"""
import torch
import torch.nn as nn
import numpy as np
from tqdm.auto import tqdm
from config import (
    DEVICE, USE_AMP, PATHOLOGIES, PACKAGE_MAPPING,
    FRAUD_EPOCHS, FRAUD_LR, FRAUD_WEIGHTS, FEATURE_DIM, TEXT_DIM,
    SENSITIVITY_THRESHOLD, QUALITY_GATE, FRAUD_ALERT_THRESHOLD
)
from utils import CLINICAL_TO_PLAIN_ENGLISH


def compute_fraud_score(pathology_probs, claimed_package=None, optimal_thresholds=None):
    """
    Rule-based fraud scoring calibrated to NHA thresholds.
    
    Scoring logic:
    1. Quality Gate: max_conf < 0.15 → Yellow flag (can't assess)
    2. No claim: just validate image quality
    3. With claim: cross-reference detected pathologies vs expected for package
    
    Returns: (score, flag, detected_list, reason_string)
    """
    # Use calibrated thresholds if available, else default 0.15
    if optimal_thresholds:
        detected = [
            PATHOLOGIES[i] for i, p in enumerate(pathology_probs)
            if p > optimal_thresholds.get(PATHOLOGIES[i], SENSITIVITY_THRESHOLD)
        ]
    else:
        detected = [
            PATHOLOGIES[i] for i, p in enumerate(pathology_probs)
            if p > SENSITIVITY_THRESHOLD
        ]

    max_conf = max(pathology_probs) if len(pathology_probs) > 0 else 0

    # Quality gate
    if max_conf < QUALITY_GATE:
        return 0.50, 'YELLOW', detected, 'Poor Exposure / Not Assessable'

    # No package claimed
    if claimed_package is None or claimed_package not in PACKAGE_MAPPING:
        if len(detected) > 0:
            return 0.10, 'GREEN', detected, 'Pathology detected, no claim to verify'
        else:
            return 0.05, 'GREEN', detected, 'No finding — consistent with healthy scan'

    # Cross-reference vs claimed package
    expected = PACKAGE_MAPPING[claimed_package]
    matches = [p for p in expected if p in detected]
    match_ratio = len(matches) / len(expected)

    if match_ratio >= 0.5:
        score = 0.05 + (1 - match_ratio) * 0.15
        return score, 'GREEN', detected, f'Consistent ({len(matches)}/{len(expected)} match)'
    elif match_ratio > 0:
        score = 0.35 + (1 - match_ratio) * 0.30
        return score, 'YELLOW', detected, f'Partial mismatch ({len(matches)}/{len(expected)})'
    else:
        score = 0.75 + (1 - max_conf) * 0.20
        return score, 'RED', detected, f'No findings for {claimed_package}'


def _generate_synthetic_report_text(labels_tensor):
    """
    Generate synthetic, structured clinical reports from binary label tensors.
    """
    reports = []
    for lbl in labels_tensor:
        # Get active pathologies 
        active = [PATHOLOGIES[i] for i in range(14) if lbl[i] == 1]
        if not active:
            reports.append("The lungs are clear bilaterally. No focal consolidation, pneumothorax, or pleural effusion. The cardiomediastinal silhouette is unremarkable.")
            continue
            
        sentences = []
        for p in active:
            sentences.append(f"Findings are consistent with {CLINICAL_TO_PLAIN_ENGLISH.get(p, p)}.")
            
        reports.append(" ".join(sentences))
    return reports

def generate_synthetic_fraud_pairs(model, text_encoder, dataloader, n_pairs=500, device=DEVICE):
    """
    Generate synthetic fraud training data from the pathology model and NLP encoder.
    """
    print(f'  Generating {n_pairs} synthetic fraud pairs...')
    model.eval()
    text_encoder.eval()

    all_features = []
    all_labels = []

    with torch.no_grad():
        for imgs, lbls in tqdm(dataloader, desc='  Extracting features', ncols=80, leave=False):
            imgs = imgs.to(device)
            if USE_AMP:
                with torch.amp.autocast(device.type):
                    feats = model.extract_features(imgs)
            else:
                feats = model.extract_features(imgs)
            all_features.append(feats.cpu())
            all_labels.append(lbls)

    all_features = torch.cat(all_features, dim=0)  # [N, 1280]
    all_labels = torch.cat(all_labels, dim=0)        # [N, 14]

    n_samples = len(all_features)
    pairs_per_class = n_pairs // 2

    # Legitimate pairs
    legit_idx = torch.randint(0, n_samples, (pairs_per_class,))
    legit_img_feats = all_features[legit_idx]
    
    legit_text = _generate_synthetic_report_text(all_labels[legit_idx])
    # Encode real text
    legit_txt_feats = text_encoder(legit_text, device).cpu()
    legit_targets = torch.zeros(pairs_per_class, 1)

    # Fraudulent pairs (image features + WRONG label embedding)
    fraud_idx = torch.randint(0, n_samples, (pairs_per_class,))
    wrong_idx = torch.randint(0, n_samples, (pairs_per_class,))
    for i in range(pairs_per_class):
        while torch.equal(all_labels[fraud_idx[i]], all_labels[wrong_idx[i]]):
            wrong_idx[i] = torch.randint(0, n_samples, (1,)).item()

    fraud_img_feats = all_features[fraud_idx]
    fraud_text = _generate_synthetic_report_text(all_labels[wrong_idx])
    fraud_txt_feats = text_encoder(fraud_text, device).cpu()
    fraud_targets = torch.ones(pairs_per_class, 1)

    # Combine
    img_feats = torch.cat([legit_img_feats, fraud_img_feats], dim=0)
    txt_feats = torch.cat([legit_txt_feats, fraud_txt_feats], dim=0)
    targets = torch.cat([legit_targets, fraud_targets], dim=0)

    # Shuffle
    perm = torch.randperm(len(targets))
    return img_feats[perm], txt_feats[perm], targets[perm]


def train_fraud_model(fraud_net, pathology_model, text_encoder, train_loader, device=DEVICE):
    """
    Train the GatedFraudFusion on synthetic fraud pairs.
    """
    print(f'\n{"="*60}')
    print(f'  FRAUD SENTINEL TRAINING')
    print(f'  Epochs: {FRAUD_EPOCHS} | LR: {FRAUD_LR}')
    print(f'{"="*60}')

    # Generate data
    img_feats, txt_feats, targets = generate_synthetic_fraud_pairs(
        pathology_model, text_encoder, train_loader, n_pairs=1000, device=device
    )
    print(f'  Generated {len(targets)} pairs ({int(targets.sum())} fraud / {int(len(targets) - targets.sum())} legit)')

    # Train
    fraud_net.train()
    optimizer = torch.optim.Adam(fraud_net.parameters(), lr=FRAUD_LR)
    criterion = nn.BCEWithLogitsLoss()

    batch_size = 64
    n_batches = len(targets) // batch_size

    for epoch in range(FRAUD_EPOCHS):
        perm = torch.randperm(len(targets))
        epoch_loss = 0
        correct = 0

        for b in range(n_batches):
            idx = perm[b * batch_size: (b + 1) * batch_size]
            b_img = img_feats[idx].to(device)
            b_txt = txt_feats[idx].to(device)
            b_tgt = targets[idx].to(device)

            optimizer.zero_grad()
            logits = fraud_net(b_img, b_txt)
            loss = criterion(logits, b_tgt)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            preds = (torch.sigmoid(logits) > 0.5).float()
            correct += (preds == b_tgt).sum().item()

        acc = correct / (n_batches * batch_size) * 100
        print(f'  Epoch {epoch+1}/{FRAUD_EPOCHS} | Loss: {epoch_loss/n_batches:.4f} | Acc: {acc:.1f}%')

    torch.save(fraud_net.state_dict(), FRAUD_WEIGHTS)
    print(f'  + Fraud model saved: {FRAUD_WEIGHTS}')

    return fraud_net

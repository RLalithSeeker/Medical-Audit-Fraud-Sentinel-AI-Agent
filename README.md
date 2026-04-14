# Medical Audit & Fraud Sentinel AI Agent

## 1. Dataset Details
This project utilizes the **NIH Chest X-ray sample dataset** located at `/kaggle/input/sample`. It consists of 1,000 selected images with ground-truth labels for 14 distinct pathologies.

## 2. Architectural Overview
- **Multi-Task Pathology Detection**: Built on an **EfficientNet-B0** backbone, fine-tuned to predict 14 radiological findings simultaneously.
- **Gated Fraud Sentinel**: A multi-modal fusion model (`GatedFraudFusion`) that integrates 1280-dimension image features with 768-dimension clinical report embeddings to detect inconsistencies between billing claims and visual evidence.

## 3. Key Thresholds
- **0.15 'Sweet Spot'**: The primary sensitivity threshold used for both pathology detection and image quality gating.
- **Quality Gate**: If the maximum confidence across all categories is < 0.15, the image is flagged as **'Poor Exposure / Not Assessable'** (Yellow Flag).
- **Audit Precision**: Thresholds up to 0.50 are utilized for high-confidence insurance claim verification.

## 4. Hardware Setup Instructions (Optimized for RTX 4050/5050)
To run this pipeline on laptop GPUs with limited VRAM (6GB+):
- **RAM-Caching**: All images are pre-loaded into system RAM using the `RAMCachedMedicalDataset` class to eliminate SSD latency and maximize GPU throughput.
- **Mixed-Precision (AMP)**: Training utilizes `torch.amp` to reduce memory footprint and accelerate compute cycles on Tensor cores.
- **Batching**: Batch sizes are optimized for 16-32 depending on available VRAM.

## 5. File Output Descriptions
- **.pth Weights**: Saved model states for both the Pathology AI (`medical_ai_v1.pth`) and the Fraud Sentinel (`fraud_sentinel_v1.pth`).
- **PDF Audit Reports**: Automatically generated via `FPDF`, containing the X-ray image, detected findings, fraud probability, and color-coded Action Flags (Red/Yellow/Green).
- **Audit Logs**: CSV-formatted logs of all processed images with timestamps and findings.

## 6. Setup Instructions

### Prerequisites
- Python 3.10+
- NVIDIA GPU with CUDA support (recommended)

### Installation
```bash
# Create and activate virtual environment
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux/Mac
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Running the Pipeline
```bash
python main.py
```

## 7. Project Structure
```
X-RAY/
├── .venv/                  # Virtual environment
├── main.py                 # Main pipeline script
├── requirements.txt        # Python dependencies
├── README.md               # This file
└── final_master_audit.pdf  # Generated audit report (after running)
```

## 8. Model Architecture Summary

### Pathology Detection (MultiTaskMedicalAI)
- **Backbone**: EfficientNet-B0 (pretrained on ImageNet)
- **Head**: 1280 → 512 → 14 (multi-label classification)
- **Activation**: Sigmoid per-label for multi-label detection

### Fraud Sentinel (GatedFraudFusion)
- **Image Branch**: 1280-dim features from EfficientNet-B0
- **Text Branch**: 768-dim embeddings from LSTM encoder
- **Fusion**: Gated attention mechanism
- **Output**: Single fraud probability score

## 9. 14 Detectable Pathologies
1. Atelectasis
2. Cardiomegaly
3. Effusion
4. Infiltration
5. Mass
6. Nodule
7. Pneumonia
8. Pneumothorax
9. Consolidation
10. Edema
11. Emphysema
12. Fibrosis
13. Pleural Thickening
14. Hernia

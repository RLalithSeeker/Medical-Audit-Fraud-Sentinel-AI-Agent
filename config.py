"""
Vaidya-RAD: Central Configuration
==================================
All hyperparameters, thresholds, and constants in one place.
Tuned for RTX 4050 (6GB VRAM) with mixed-precision.
"""
import torch

# --- Hardware ---
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
USE_AMP = DEVICE.type == 'cuda'

# --- Data ---
IMAGE_SIZE = 224
BATCH_SIZE = 16 if DEVICE.type == 'cuda' else 4
NUM_WORKERS = 0  # Windows compatibility
VAL_SPLIT = 0.2
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# --- Pathology Detection ---
PATHOLOGIES = [
    'Atelectasis', 'Cardiomegaly', 'Effusion', 'Infiltration',
    'Mass', 'Nodule', 'Pneumonia', 'Pneumothorax',
    'Consolidation', 'Edema', 'Emphysema', 'Fibrosis',
    'Pleural_Thickening', 'Hernia'
]
NUM_CLASSES = len(PATHOLOGIES)
BACKBONE = 'efficientnet_b2'
FEATURE_DIM = 1408  # EfficientNet-B2 output dim

# --- Training ---
PATHOLOGY_EPOCHS = 8            # Per fold
PATHOLOGY_LR = 2e-4
PATHOLOGY_LR_BACKBONE = 1e-5
WEIGHT_DECAY = 1e-4
GRADIENT_ACCUMULATION_STEPS = 4  # Effective batch = 64
FREEZE_BLOCKS = 0
N_FOLDS = 5                       # 5-Fold Cross Validation
FOLD_WEIGHTS_PATTERN = 'medical_ai_fold{}.pth'

# --- Fraud Detection ---
FRAUD_EPOCHS = 3
FRAUD_LR = 1e-3
TEXT_DIM = 768
FRAUD_BATCH_SIZE = 32

# --- Clinical Thresholds ---
SENSITIVITY_THRESHOLD = 0.15   # Primary detection gate
QUALITY_GATE = 0.15            # Below this = poor exposure
HIGH_CONFIDENCE = 0.50         # For insurance claim verification
FRAUD_ALERT_THRESHOLD = 0.60   # Above this = red flag

# --- Package-to-Pathology Mapping (NHA billing codes) ---
PACKAGE_MAPPING = {
    'Heart_Failure_Package':      ['Cardiomegaly', 'Edema', 'Effusion'],
    'Pneumonia_Protocol':         ['Pneumonia', 'Infiltration', 'Consolidation'],
    'Acute_Respiratory_Distress': ['Edema', 'Infiltration', 'Consolidation'],
    'COPD_Management':            ['Emphysema', 'Fibrosis', 'Pleural_Thickening'],
    'Trauma_Package':             ['Pneumothorax', 'Effusion', 'Atelectasis'],
    'Oncology_Screening':         ['Mass', 'Nodule', 'Atelectasis'],
}

# --- Output Paths ---
PATHOLOGY_WEIGHTS = 'medical_ai_v1.pth'
FRAUD_WEIGHTS = 'fraud_sentinel_v1.pth'
AUDIT_PDF = 'final_master_audit.pdf'
TRAINING_PLOT = 'training_curve.png'
AUC_PLOT = 'auc_per_pathology.png'
GRADCAM_DIR = 'gradcam_outputs'
METRICS_CSV = 'evaluation_metrics.csv'

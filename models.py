"""
Vaidya-RAD: Model Architectures (HD V4 Implementation)
=========================================================
- High-Definition EfficientNet-B4 Backbone
- Activation Checkpointing enabled for 6GB VRAM support
- Channel-wise Attention for refined pathology detection
- Gated Image+Text fusion for fraud sentinel
"""
import torch
import torch.nn as nn
import timm
from config import BACKBONE, FEATURE_DIM, NUM_CLASSES, TEXT_DIM

class MedicalFeatureExtractor(nn.Module):
    """
    EfficientNet backbone with Activation Checkpointing.
    Enables training larger models (B4) at high resolutions (448px)
    on limited VRAM (6GB) by trading compute for memory.
    """
    def __init__(self, pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(
            BACKBONE, pretrained=pretrained,
            num_classes=0, global_pool='avg'
        )
        self.feature_dim = self.backbone.num_features

        # Enable Gradient Checkpointing (Activation Checkpointing)
        if hasattr(self.backbone, 'set_grad_checkpointing'):
            self.backbone.set_grad_checkpointing(True)

    def forward(self, x):
        return self.backbone(x)

    def get_last_conv_layer(self):
        """Return the last convolutional layer context for GradCAM regardless of backbone."""
        if hasattr(self.backbone, 'features'):
            return self.backbone.features  # DenseNet standard
        elif hasattr(self.backbone, 'conv_head'):
            return self.backbone.conv_head # EfficientNet
        else:
            # Fallback for other timm models
            return list(self.backbone.children())[-2]

class MultiTaskMedicalAI(nn.Module):
    """
    Refined HD Architecture:
    1. EfficientNet-B4 Backbone (448px)
    2. Self-Attention Refinement Layer
    3. Multi-label Pathology Head
    """
    def __init__(self, feature_dim=FEATURE_DIM):
        super().__init__()
        self.backbone = MedicalFeatureExtractor()
        
        # Self-Attention Pool: Weighs spatial features before classification
        self.attention = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 2),
            nn.ReLU(),
            nn.Linear(feature_dim // 2, feature_dim),
            nn.Sigmoid()
        )
        
        self.heads = nn.ModuleDict({
            'chest': nn.Sequential(
                nn.Linear(feature_dim, 512),
                nn.BatchNorm1d(512),
                nn.ReLU(),
                nn.Dropout(0.4),
                nn.Linear(512, 256),
                nn.BatchNorm1d(256),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(256, NUM_CLASSES)
            )
        })

    def forward(self, x, modality='chest'):
        features = self.backbone(x)
        
        # Refine features using channel-wise attention
        attn_weights = self.attention(features)
        refined_features = features * attn_weights
        
        return self.heads[modality](refined_features)

    def extract_features(self, x):
        """Used for downstream fraud fusion."""
        return self.backbone(x)


from transformers import AutoModel, AutoTokenizer

class TransformerTextEncoder(nn.Module):
    """Extracts 768-D features from clinical reports using DistilBERT."""
    def __init__(self, model_name='distilbert-base-uncased'):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name)
        
        # Freeze encoder to maximize VRAM for the image model
        for param in self.encoder.parameters():
            param.requires_grad = False
            
    def forward(self, text_list, device):
        inputs = self.tokenizer(
            text_list, padding=True, truncation=True, 
            max_length=64, return_tensors='pt'
        ).to(device)
        with torch.no_grad():
            outputs = self.encoder(**inputs)
        return outputs.last_hidden_state[:, 0, :]

class GatedFraudFusion(nn.Module):
    """Gated multi-modal fusion for detection of documentary fraud."""
    def __init__(self, image_dim=FEATURE_DIM, text_dim=768):
        super().__init__()
        combined_dim = image_dim + text_dim
        self.gate = nn.Sequential(
            nn.Linear(combined_dim, combined_dim),
            nn.LayerNorm(combined_dim),
            nn.Sigmoid()
        )
        self.classifier = nn.Sequential(
            nn.Linear(combined_dim, 512),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Dropout(0.4),
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1)
        )

    def forward(self, img_feat, txt_feat):
        combined = torch.cat([img_feat, txt_feat], dim=1)
        gated = combined * self.gate(combined)
        return self.classifier(gated)

"""
Vaidya-RAD: GradCAM Explainability
=====================================
Gradient-weighted Class Activation Mapping for EfficientNet-B0.

Why GradCAM is non-negotiable in medical AI:
- Doctors need to see WHERE the model is looking to trust its prediction
- Regulatory bodies (FDA, CDSCO) require explainability for AI-assisted diagnosis
- GradCAM helps detect if the model learned shortcuts (e.g., looking at patient ID labels)
"""
import os
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
from config import DEVICE, USE_AMP, PATHOLOGIES, GRADCAM_DIR, IMAGENET_MEAN, IMAGENET_STD, IMAGE_SIZE


class GradCAM:
    """
    GradCAM implementation for EfficientNet-B0.
    
    How it works:
    1. Forward pass through the model
    2. Hook the last convolutional layer's activations
    3. Backward pass from the target class logit
    4. Compute importance weights = global_avg_pool(gradients)
    5. Weighted sum of activation maps = heatmap
    6. ReLU to keep only positive influence
    """
    def __init__(self, model, target_layer=None):
        self.model = model
        self.target_layer = target_layer or model.backbone.get_last_conv_layer()
        self.activations = None
        self.gradients = None

        # Register hooks
        self.target_layer.register_forward_hook(self._save_activation)
        self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor, class_idx):
        """
        Generate GradCAM heatmap for a specific class.
        
        Args:
            input_tensor: [1, 3, IMAGE_SIZE, IMAGE_SIZE] normalized image
            class_idx: pathology index (0-13)
        Returns:
            heatmap: [IMAGE_SIZE, IMAGE_SIZE] numpy array in range [0, 1]
        """
        self.model.eval()

        # Forward
        output = self.model(input_tensor)
        
        # Zero all gradients
        self.model.zero_grad()

        # Backward from target class
        target = output[0, class_idx]
        target.backward(retain_graph=True)

        # Compute GradCAM
        weights = self.gradients.mean(dim=[2, 3], keepdim=True)  # Global avg pool
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam)  # Only positive influence
        cam = cam.squeeze().cpu().numpy()

        # Normalize to [0, 1]
        if cam.max() > 0:
            cam = (cam - cam.min()) / (cam.max() - cam.min())

        # Resize to input resolution
        cam = cv2.resize(cam, (IMAGE_SIZE, IMAGE_SIZE))
        return cam


def generate_gradcam_overlays(model, dataset, val_paths, optimal_thresholds, n_samples=10, device=DEVICE):
    """
    Generate GradCAM heatmap overlays for top-N validation samples.
    Saves annotated images showing where the model focuses for each detected pathology.
    """
    os.makedirs(GRADCAM_DIR, exist_ok=True)
    gradcam = GradCAM(model)

    print(f'\n{"="*60}')
    print(f'  GENERATING GRADCAM HEATMAPS ({n_samples} samples)')
    print(f'{"="*60}')

    saved_paths = []

    for idx in range(min(n_samples, len(dataset))):
        img_tensor, label = dataset[idx]
        img_tensor = img_tensor.unsqueeze(0).to(device)

        # Get predictions
        model.eval()
        with torch.no_grad():
            if USE_AMP:
                with torch.amp.autocast(device.type):
                    logits = model(img_tensor)
            else:
                logits = model(img_tensor)
            probs = torch.sigmoid(logits).cpu().numpy()[0]

        # Find detected pathologies using calibrated thresholds
        detected = []
        for i, name in enumerate(PATHOLOGIES):
            thresh = optimal_thresholds.get(name, 0.15)
            if probs[i] > thresh:
                detected.append((i, name, probs[i]))

        if not detected:
            # If nothing detected, show top-2 predictions anyway
            top_indices = np.argsort(probs)[::-1][:2]
            detected = [(i, PATHOLOGIES[i], probs[i]) for i in top_indices]

        # Get original image for overlay
        raw_img = dataset.get_raw_image(idx)

        # Create figure with subplots
        n_cols = min(len(detected) + 1, 5)
        fig, axes = plt.subplots(1, n_cols, figsize=(4 * n_cols, 4))
        if n_cols == 1:
            axes = [axes]

        # Original X-ray
        axes[0].imshow(raw_img, cmap='gray')
        axes[0].set_title('Original', fontsize=10, fontweight='bold')
        axes[0].axis('off')

        # GradCAM for each detected pathology
        # Need to re-enable gradients for GradCAM backward pass
        img_grad = img_tensor.clone().requires_grad_(True)

        for col, (cls_idx, cls_name, confidence) in enumerate(detected[:n_cols-1]):
            try:
                # Re-forward with gradients enabled
                model.zero_grad()
                output = model(img_grad)
                output[0, cls_idx].backward(retain_graph=True)

                # Manual GradCAM computation
                grads = gradcam.gradients
                acts = gradcam.activations
                if grads is not None and acts is not None:
                    weights = grads.mean(dim=[2, 3], keepdim=True)
                    cam = (weights * acts).sum(dim=1, keepdim=True)
                    cam = torch.relu(cam).squeeze().cpu().numpy()
                    if cam.max() > 0:
                        cam = (cam - cam.min()) / (cam.max() - cam.min())
                    cam = cv2.resize(cam, (IMAGE_SIZE, IMAGE_SIZE))
                else:
                    cam = np.zeros((IMAGE_SIZE, IMAGE_SIZE))

                # Overlay
                heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
                heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
                overlay = np.float32(heatmap) / 255 * 0.5 + np.float32(raw_img) / 255 * 0.5

                axes[col + 1].imshow(overlay)
                axes[col + 1].set_title(f'{cls_name}\n({confidence:.2f})', fontsize=9, fontweight='bold')
                axes[col + 1].axis('off')
            except Exception as e:
                axes[col + 1].text(0.5, 0.5, f'Error:\n{str(e)[:30]}',
                                   ha='center', va='center', transform=axes[col + 1].transAxes)
                axes[col + 1].axis('off')

        filename = os.path.basename(val_paths[idx]).replace('.png', '')
        fig_path = os.path.join(GRADCAM_DIR, f'gradcam_{filename}.png')
        plt.suptitle(f'GradCAM: {os.path.basename(val_paths[idx])}', fontsize=11, y=1.02)
        plt.tight_layout()
        plt.savefig(fig_path, dpi=120, bbox_inches='tight')
        plt.close()

        saved_paths.append(fig_path)
        print(f'  [{idx+1}/{n_samples}] {os.path.basename(val_paths[idx])} -> {len(detected)} findings')

    print(f'  GradCAM outputs saved to: {GRADCAM_DIR}/')
    return saved_paths

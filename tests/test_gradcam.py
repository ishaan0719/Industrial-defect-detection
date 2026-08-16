import torch
import numpy as np
from src.classification.model import DefectClassifier
from src.explainability.gradcam import GradCAM, apply_heatmap_overlay

def test_gradcam_generation():
    # Instantiate model and freeze backbone
    model = DefectClassifier(model_name="resnet18", num_classes=6, pretrained=False)
    target_layer = model.backbone.layer4[-1]
    
    # Initialize GradCAM
    gc = GradCAM(model, target_layer)
    
    # Mock input image tensor (1, C, H, W)
    x = torch.randn(1, 3, 224, 224, requires_grad=True)
    
    # Generate heatmap for class 0
    heatmap, pred_idx = gc.generate(x, class_idx=0)
    
    # Verify heatmap properties
    assert isinstance(heatmap, np.ndarray)
    assert heatmap.ndim == 2, f"Expected 2D array, got {heatmap.ndim}D"
    assert heatmap.shape == (7, 7), f"Expected shape matching ResNet18 layer4 feature map (7, 7), got {heatmap.shape}"
    
    # Verify values normalized in [0, 1]
    assert heatmap.min() >= 0.0
    assert heatmap.max() <= 1.0
    
    # Verify target prediction matches class_idx
    assert pred_idx == 0
    
    # Test apply heatmap overlay
    dummy_bgr = np.zeros((224, 224, 3), dtype=np.uint8)
    colored_heatmap, overlay = apply_heatmap_overlay(dummy_bgr, heatmap, alpha=0.4)
    
    assert colored_heatmap.shape == (224, 224, 3)
    assert overlay.shape == (224, 224, 3)
    
    # Clean hooks
    gc.cleanup()

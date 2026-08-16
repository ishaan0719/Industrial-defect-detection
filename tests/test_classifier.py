import torch
import pytest
from src.classification.model import DefectClassifier
from src.classification.inference import ClassificationInference

def test_classifier_instantiation():
    model = DefectClassifier(model_name="resnet18", num_classes=6, pretrained=False)
    assert model.model_name == "resnet18"
    assert model.num_classes == 6
    
    # Test forward pass with mock batch
    x = torch.randn(2, 3, 224, 224)
    logits = model(x)
    assert logits.shape == (2, 6), f"Expected output logits shape (2, 6), got {logits.shape}"

def test_classifier_freezing():
    model = DefectClassifier(model_name="resnet18", num_classes=6, pretrained=False)
    
    # Freeze
    model.freeze_backbone()
    
    # Check backbone parameter requires_grad is False
    assert not model.backbone.conv1.weight.requires_grad
    # Check head parameter requires_grad is True
    # In resnet18, head is fc
    assert model.backbone.fc[1].weight.requires_grad
    
    # Unfreeze
    model.unfreeze_backbone()
    assert model.backbone.conv1.weight.requires_grad
    assert model.backbone.fc[1].weight.requires_grad

def test_classifier_inference_wrapper():
    # If weights are trained, we can test loading them
    import os
    model_path = "models/classifier/best.pth"
    if os.path.exists(model_path):
        inference = ClassificationInference(model_path=model_path, model_name="resnet18")
        
        # Test on dummy input tensor image (as PIL)
        from PIL import Image
        img = Image.new("RGB", (224, 224), color="red")
        
        res = inference.predict(img)
        assert "class" in res
        assert "confidence" in res
        assert "probabilities" in res
        assert len(res["probabilities"]) == 6
        assert isinstance(res["confidence"], float)
    else:
        pytest.skip("Trained classifier weights best.pth not found, skipping inference test.")

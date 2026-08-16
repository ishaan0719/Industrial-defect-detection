import os
import torch
from pathlib import Path
from src.data.dataset import IndustrialClassificationDataset
from src.data.augmentation import get_val_test_transforms

def test_dataset_loading():
    # Use the validation set for testing dataset logic
    val_dir = Path("data/val")
    assert val_dir.exists(), "Validation directory must exist for unit tests to run."
    
    transform = get_val_test_transforms()
    dataset = IndustrialClassificationDataset(val_dir, transform=transform)
    
    # Verify length
    assert len(dataset) > 0, "Dataset should contain loaded samples."
    
    # Retrieve first item
    img_tensor, label, img_path = dataset[0]
    
    # Verify types
    assert isinstance(img_tensor, torch.Tensor)
    assert isinstance(label, int)
    assert isinstance(img_path, str)
    
    # Verify shape (CHW layout from torchvision transform)
    assert img_tensor.shape == (3, 224, 224), f"Expected shape (3, 224, 224), got {img_tensor.shape}"
    
    # Verify label bounds
    assert 0 <= label < 6, f"Label {label} must be within class bounds (0-5)"
    assert Path(img_path).exists(), f"Image path {img_path} must point to a real file"

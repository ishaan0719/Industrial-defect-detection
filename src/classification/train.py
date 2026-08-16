import os
import copy
import time
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.optim.lr_scheduler import ReduceLROnPlateau
from src.data.dataset import IndustrialClassificationDataset
from src.data.augmentation import get_train_transforms, get_val_test_transforms
from src.classification.model import DefectClassifier

def calculate_class_weights(dataset):
    """
    Computes class weights inversely proportional to class frequencies.
    """
    labels = dataset.get_labels()
    class_counts = {}
    for label in labels:
        class_counts[label] = class_counts.get(label, 0) + 1
        
    num_classes = len(class_counts)
    total_samples = len(labels)
    
    # Sort by label ID
    sorted_counts = [class_counts[i] for i in range(num_classes)]
    weights = [total_samples / (num_classes * count) for count in sorted_counts]
    return torch.tensor(weights, dtype=torch.float)

def train_classifier(
    data_dir="data",
    model_name="resnet18",
    batch_size=32,
    epochs_head=5,
    epochs_fine_tune=10,
    lr_head=1e-3,
    lr_fine_tune=1e-4,
    use_sampler=True,
    patience=5,
    device=None
):
    print("=== STARTING CNN CLASSIFIER TRAINING ===")
    
    # Device setup
    if device is None:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
            
    print(f"Using device: {device}")
    
    # Paths
    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")
    
    # Datasets
    train_dataset = IndustrialClassificationDataset(train_dir, transform=get_train_transforms())
    val_dataset = IndustrialClassificationDataset(val_dir, transform=get_val_test_transforms())
    
    num_classes = len(set(train_dataset.get_labels()))
    print(f"Number of classes: {num_classes}")
    
    # Sampler setup
    if use_sampler:
        print("Using WeightedRandomSampler for training...")
        weights = calculate_class_weights(train_dataset)
        sample_weights = [weights[label] for label in train_dataset.get_labels()]
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler, num_workers=2)
    else:
        print("Using standard random shuffle sampling...")
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
        
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    # Initialize Model
    model = DefectClassifier(model_name=model_name, num_classes=num_classes, pretrained=True)
    model = model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    
    # Target directory for checkpoints
    model_save_dir = Path("models/classifier")
    model_save_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = model_save_dir / "best.pth"
    last_model_path = model_save_dir / "last.pth"
    
    # Track statistics
    best_loss = float("inf")
    best_acc = 0.0
    history = {
        "train_loss": [], "train_acc": [],
        "val_loss": [], "val_acc": []
    }
    
    # Stage 1: Train classification head only
    print("\n--- Phase 1: Training Classification Head (Backbone Frozen) ---")
    model.freeze_backbone()
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr_head, weight_decay=1e-4)
    
    model, history, best_loss, best_acc = run_epochs(
        model, train_loader, val_loader, criterion, optimizer, epochs_head, 
        device, history, best_loss, best_acc, best_model_path, patience
    )
    
    # Stage 2: Fine-tune backbone
    print("\n--- Phase 2: Fine-Tuning Backbone (Unfrozen Last N Layers) ---")
    model.unfreeze_last_n_layers(n=2) # Fine-tune last two block groups
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr_fine_tune, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)
    
    model, history, best_loss, best_acc = run_epochs(
        model, train_loader, val_loader, criterion, optimizer, epochs_fine_tune, 
        device, history, best_loss, best_acc, best_model_path, patience, scheduler
    )
    
    # Save the final last model
    torch.save(model.state_dict(), last_model_path)
    print(f"\nTraining complete. Best Val Accuracy: {best_acc:.4f}")
    print(f"Best model saved to {best_model_path}")
    print(f"Last model saved to {last_model_path}")
    
    return model, history

def run_epochs(
    model, train_loader, val_loader, criterion, optimizer, epochs, 
    device, history, best_loss, best_acc, best_model_path, patience, scheduler=None
):
    early_stop_counter = 0
    
    for epoch in range(epochs):
        epoch_start = time.time()
        
        # Training loop
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for inputs, labels, _ in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            train_correct += torch.sum(preds == labels.data).item()
            train_total += inputs.size(0)
            
        epoch_train_loss = train_loss / train_total
        epoch_train_acc = train_correct / train_total
        
        # Validation loop
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for inputs, labels, _ in val_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)
                
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item() * inputs.size(0)
                _, preds = torch.max(outputs, 1)
                val_correct += torch.sum(preds == labels.data).item()
                val_total += inputs.size(0)
                
        epoch_val_loss = val_loss / val_total
        epoch_val_acc = val_correct / val_total
        
        # Log to history
        history["train_loss"].append(epoch_train_loss)
        history["train_acc"].append(epoch_train_acc)
        history["val_loss"].append(epoch_val_loss)
        history["val_acc"].append(epoch_val_acc)
        
        if scheduler:
            # Scheduler step based on validation loss
            if isinstance(scheduler, ReduceLROnPlateau):
                scheduler.step(epoch_val_loss)
            else:
                scheduler.step()
                
        epoch_time = time.time() - epoch_start
        print(f"Epoch {epoch+1}/{epochs} | "
              f"Train Loss: {epoch_train_loss:.4f} Acc: {epoch_train_acc:.4f} | "
              f"Val Loss: {epoch_val_loss:.4f} Acc: {epoch_val_acc:.4f} | "
              f"Time: {epoch_time:.1f}s")
              
        # Checkpoint if we improved validation loss or validation accuracy
        # Usually checking val loss is better for generalizability
        if epoch_val_loss < best_loss:
            best_loss = epoch_val_loss
            best_acc = epoch_val_acc
            # Save state dict
            torch.save(model.state_dict(), best_model_path)
            print(f"  --> Saved new best model checkpoint (Val Loss: {best_loss:.4f}, Val Acc: {best_acc:.4f})")
            early_stop_counter = 0
        else:
            early_stop_counter += 1
            
        if early_stop_counter >= patience:
            print(f"Early stopping triggered after {patience} epochs without improvement.")
            break
            
    return model, history, best_loss, best_acc

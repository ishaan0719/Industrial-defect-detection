import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from torch.utils.data import DataLoader
from src.data.dataset import IndustrialClassificationDataset
from src.data.augmentation import get_val_test_transforms
from src.classification.model import DefectClassifier

def evaluate_classifier(
    data_dir="data",
    model_name="resnet18",
    model_path="models/classifier/best.pth",
    batch_size=32,
    device=None,
    output_dir="outputs"
):
    print("\n=== STARTING CLASSIFICATION EVALUATION ===")
    
    # Device setup
    if device is None:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
            
    print(f"Using device: {device}")
    
    # Path
    test_dir = os.path.join(data_dir, "test")
    test_dataset = IndustrialClassificationDataset(test_dir, transform=get_val_test_transforms())
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    # Labels mapping
    class_names = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
    num_classes = len(class_names)
    
    # Load Model
    model = DefectClassifier(model_name=model_name, num_classes=num_classes, pretrained=False)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Trained classifier checkpoint not found at {model_path}")
        
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []
    
    print("Running inference on test split...")
    with torch.no_grad():
        for inputs, labels, _ in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())
            
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    # Metrics
    accuracy = np.mean(all_preds == all_labels)
    
    print("\n--- CLASSIFICATION REPORT ---")
    report_dict = classification_report(all_labels, all_preds, target_names=class_names, output_dict=True)
    print(classification_report(all_labels, all_preds, target_names=class_names))
    
    # ROC-AUC calculation (One-vs-Rest)
    try:
        roc_auc = roc_auc_score(all_labels, all_probs, multi_class='ovr', average='macro')
        print(f"ROC-AUC Score (One-vs-Rest Macro): {roc_auc:.4f}")
    except Exception as e:
        print(f"Warning: ROC-AUC calculation failed: {e}")
        roc_auc = 0.0
        
    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    
    # Plot and save confusion matrix
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    cm_img_path = out_path / "classification_confusion_matrix.png"
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.title("Classification Confusion Matrix")
    plt.ylabel("Actual Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(cm_img_path)
    plt.close()
    
    print(f"Saved confusion matrix visualization to {cm_img_path}")
    
    metrics_summary = {
        "accuracy": accuracy,
        "precision_macro": report_dict["macro avg"]["precision"],
        "recall_macro": report_dict["macro avg"]["recall"],
        "f1_macro": report_dict["macro avg"]["f1-score"],
        "f1_weighted": report_dict["weighted avg"]["f1-score"],
        "roc_auc": roc_auc,
        "confusion_matrix": cm.tolist()
    }
    
    return metrics_summary

if __name__ == "__main__":
    # Test execution
    evaluate_classifier()

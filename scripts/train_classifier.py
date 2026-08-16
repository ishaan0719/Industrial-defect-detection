import argparse
import sys
import os
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

# Bypass SSL verification for torchvision model downloads on macOS
import ssl
ssl._create_default_https_context = ssl._create_unverified_context

from src.classification.train import train_classifier
from src.classification.evaluate import evaluate_classifier

def main():
    parser = argparse.ArgumentParser(description="Train CNN Classifier for Industrial Defect Detection")
    parser.add_argument("--model", type=str, default="resnet18", choices=["resnet18", "resnet50", "efficientnet_b0"],
                        help="Model backbone architecture (default: resnet18)")
    parser.add_argument("--batch_size", type=int, default=32, help="DataLoader batch size (default: 32)")
    parser.add_argument("--epochs_head", type=int, default=5, help="Epochs for training classifier head (default: 5)")
    parser.add_argument("--epochs_fine_tune", type=int, default=10, help="Epochs for full fine-tuning (default: 10)")
    parser.add_argument("--lr_head", type=float, default=1e-3, help="Learning rate for head (default: 1e-3)")
    parser.add_argument("--lr_fine_tune", type=float, default=1e-4, help="Learning rate for fine-tuning (default: 1e-4)")
    parser.add_argument("--no_sampler", action="store_true", help="Disable WeightedRandomSampler")
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience (default: 5)")
    parser.add_argument("--device", type=str, default=None, help="Device to train on (cuda, mps, cpu)")
    
    args = parser.parse_args()
    
    # Run training
    model, history = train_classifier(
        data_dir="data",
        model_name=args.model,
        batch_size=args.batch_size,
        epochs_head=args.epochs_head,
        epochs_fine_tune=args.epochs_fine_tune,
        lr_head=args.lr_head,
        lr_fine_tune=args.lr_fine_tune,
        use_sampler=not args.no_sampler,
        patience=args.patience,
        device=args.device
    )
    
    # Run evaluation immediately on test set
    try:
        metrics = evaluate_classifier(
            data_dir="data",
            model_name=args.model,
            model_path="models/classifier/best.pth",
            batch_size=args.batch_size,
            device=args.device
        )
        print("\n=== CLASSIFIER TRAINING AND EVALUATION COMPLETED SUCCESSFULLY ===")
        print(f"Final Test Accuracy: {metrics['accuracy'] * 100:.2f}%")
        print(f"Final Test Macro F1: {metrics['f1_macro'] * 100:.2f}%")
    except Exception as e:
        print(f"Error during post-training evaluation: {e}")

if __name__ == "__main__":
    main()

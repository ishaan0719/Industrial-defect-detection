import argparse
import sys
import os
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

# Bypass SSL verification for model downloads on macOS
import ssl
ssl._create_default_https_context = ssl._create_unverified_context

from src.detection.train import train_detector
from src.detection.evaluate import evaluate_detector

def main():
    parser = argparse.ArgumentParser(description="Train YOLO Detector for Industrial Defect Detection")
    parser.add_argument("--model_size", type=str, default="n", choices=["n", "s", "m"],
                        help="YOLO model size: n (nano), s (small), m (medium) (default: n)")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs (default: 15)")
    parser.add_argument("--batch_size", type=int, default=16, help="Training batch size (default: 16)")
    parser.add_argument("--lr", type=float, default=0.01, help="Initial learning rate (default: 0.01)")
    parser.add_argument("--device", type=str, default=None, help="Device (cpu, cuda, mps, or index e.g. 0)")
    
    args = parser.parse_args()
    
    # Train detector
    best_weights_path = train_detector(
        data_yaml="data/processed/dataset.yaml",
        model_size=args.model_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        img_size=640,
        lr0=args.lr,
        device=args.device
    )
    
    # Run evaluation immediately on test set
    try:
        metrics = evaluate_detector(
            data_yaml="data/processed/dataset.yaml",
            model_path=str(best_weights_path),
            device=args.device
        )
        print("\n=== DETECTOR TRAINING AND EVALUATION COMPLETED SUCCESSFULLY ===")
        print(f"Final Test mAP@50: {metrics['mAP50'] * 100:.2f}%")
        print(f"Final Test mAP@50:95: {metrics['mAP50_95'] * 100:.2f}%")
    except Exception as e:
        print(f"Error during post-training evaluation: {e}")

if __name__ == "__main__":
    main()

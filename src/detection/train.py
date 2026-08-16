import os
import shutil
from pathlib import Path
from ultralytics import YOLO
import torch

def train_detector(
    data_yaml="data/processed/dataset.yaml",
    model_size="n", # 'n' = nano, 's' = small, 'm' = medium
    epochs=15,
    batch_size=16,
    img_size=640,
    lr0=0.01,
    device=None
):
    print("=== STARTING YOLO DETECTOR TRAINING ===")
    
    # Device setup
    if device is None:
        if torch.cuda.is_available():
            device = "0" # use GPU 0
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
            
    print(f"Using device: {device}")
    
    # Load model
    model_weights = f"yolov8{model_size}.pt"
    print(f"Loading pretrained weights: {model_weights}")
    model = YOLO(model_weights)
    
    # Setup paths
    project_dir = Path("models/detector_runs")
    project_dir.mkdir(parents=True, exist_ok=True)
    
    # Train
    print("Launching YOLOv8 training loop...")
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        batch=batch_size,
        imgsz=img_size,
        lr0=lr0,
        device=device,
        project=str(project_dir),
        name="yolov8_defect",
        exist_ok=True,
        workers=2
    )
    
    # Copy best.pt and last.pt to models/detector/
    run_weights_dir = project_dir / "yolov8_defect" / "weights"
    target_weights_dir = Path("models/detector")
    target_weights_dir.mkdir(parents=True, exist_ok=True)
    
    best_src = run_weights_dir / "best.pt"
    last_src = run_weights_dir / "last.pt"
    
    best_dest = target_weights_dir / "best.pt"
    last_dest = target_weights_dir / "last.pt"
    
    if best_src.exists():
        shutil.copy2(best_src, best_dest)
        print(f"Copied best detector checkpoint to {best_dest}")
    else:
        print("Warning: best.pt weights not found in training run output directory.")
        
    if last_src.exists():
        shutil.copy2(last_src, last_dest)
        print(f"Copied last detector checkpoint to {last_dest}")
        
    print("YOLO Detector training completed successfully!")
    return best_dest

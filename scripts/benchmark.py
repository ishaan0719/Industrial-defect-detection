import os
import sys
import time
import numpy as np
from pathlib import Path

# Add project root to sys path
sys.path.append(str(Path(__file__).parent.parent))

from src.inference_pipeline import DefectInferencePipeline
from src.classification.evaluate import evaluate_classifier
from src.detection.evaluate import evaluate_detector

def run_latency_benchmark(pipeline, test_images, mode="explainable", num_runs=50):
    """
    Benchmarks latency for a list of test images.
    """
    if not test_images:
        print("No test images available to benchmark.")
        return None
        
    # Warmup
    print(f"Warming up pipeline for {mode} mode...")
    for _ in range(5):
        pipeline.predict(test_images[0], mode=mode)
        
    latencies = {
        "preprocessing": [],
        "classification": [],
        "detection": [],
        "gradcam": [],
        "total": []
    }
    
    print(f"Running latency benchmark over {num_runs} iterations...")
    for i in range(num_runs):
        img_path = test_images[i % len(test_images)]
        
        # We time the operations manually to get detailed metrics
        t_start = time.time()
        
        # Unified prediction run
        res = pipeline.predict(img_path, mode=mode)
        
        lat = res["latency"]
        
        latencies["classification"].append(lat["classification_ms"])
        latencies["detection"].append(lat["detection_ms"])
        latencies["gradcam"].append(lat["gradcam_ms"])
        latencies["total"].append(lat["total_ms"])
        
        # Preprocessing is total - sum of models
        prep_ms = lat["total_ms"] - (lat["classification_ms"] + lat["detection_ms"] + lat["gradcam_ms"])
        latencies["preprocessing"].append(max(0.0, prep_ms))
        
    results = {}
    for key, vals in latencies.items():
        arr = np.array(vals)
        results[key] = {
            "avg": float(np.mean(arr)),
            "p50": float(np.percentile(arr, 50)),
            "p95": float(np.percentile(arr, 95))
        }
    return results

def main():
    print("====================================================")
    print("=== INDUSTRIAL DEFECT DETECTION BENCHMARK SUITE ===")
    print("====================================================")
    
    # 1. Check if models are available
    classifier_path = os.getenv("CLASSIFIER_PATH", "models/classifier/best.pth")
    detector_path = os.getenv("DETECTOR_PATH", "models/detector/best.pt")
    
    if not os.path.exists(classifier_path) or not os.path.exists(detector_path):
        print("Error: Models are not fully trained yet.")
        print(f"Please train the classifier ({classifier_path}) and detector ({detector_path}) first.")
        sys.exit(1)
        
    # Initialize pipeline
    pipeline = DefectInferencePipeline(
        classifier_path=classifier_path,
        detector_path=detector_path
    )
    
    # Collect test images
    test_dir = Path("data/processed/images/test")
    test_images = list(test_dir.glob("*.jpg"))
    print(f"Collected {len(test_images)} test images for evaluation and benchmark.")
    
    # 2. Run Classification Evaluation on test split
    clf_metrics = evaluate_classifier(
        data_dir="data",
        model_name="resnet18",
        model_path=classifier_path
    )
    
    # 3. Run Detection Evaluation on test split
    det_metrics = evaluate_detector(
        data_yaml="data/processed/dataset.yaml",
        model_path=detector_path
    )
    
    # 4. Run Latency Benchmarking (Fast Mode vs Explainable Mode)
    print("\n--- Latency Benchmarking: Fast Mode ---")
    fast_latencies = run_latency_benchmark(pipeline, test_images, mode="fast", num_runs=50)
    
    print("\n--- Latency Benchmarking: Explainable Mode ---")
    exp_latencies = run_latency_benchmark(pipeline, test_images, mode="explainable", num_runs=50)
    
    # Render final report to console
    print("\n")
    print("====================================================")
    print("       INDUSTRIAL DEFECT DETECTION BENCHMARK")
    print("====================================================")
    print(f"Dataset:")
    print(f"  Test Images: {len(test_images)}")
    print(f"  Classes:     6 classes (crazing, inclusion, patches, pitted_surface, rolled-in_scale, scratches)")
    print("\nClassification Pipeline (ResNet18)")
    print(f"  Accuracy:    {clf_metrics['accuracy'] * 100:.1f}%")
    print(f"  Macro F1:    {clf_metrics['f1_macro'] * 100:.1f}%")
    print(f"  Precision:   {clf_metrics['precision_macro'] * 100:.1f}%")
    print(f"  Recall:      {clf_metrics['recall_macro'] * 100:.1f}%")
    print(f"  ROC-AUC:     {clf_metrics['roc_auc'] * 100:.1f}%")
    print("\nDetection Pipeline (YOLOv8)")
    print(f"  mAP@50:      {det_metrics['mAP50'] * 100:.1f}%")
    print(f"  mAP@50:95:   {det_metrics['mAP50_95'] * 100:.1f}%")
    print(f"  Precision:   {det_metrics['precision'] * 100:.1f}%")
    print(f"  Recall:      {det_metrics['recall'] * 100:.1f}%")
    print("\nInference Latency (Explainable Mode)")
    print(f"  Average:     {exp_latencies['total']['avg']:.1f} ms")
    print(f"  P50:         {exp_latencies['total']['p50']:.1f} ms")
    print(f"  P95:         {exp_latencies['total']['p95']:.1f} ms")
    print(f"  FPS:         {1000.0 / exp_latencies['total']['avg']:.1f}")
    print("\nInference Latency (Fast Mode)")
    print(f"  Average:     {fast_latencies['total']['avg']:.1f} ms")
    print(f"  P50:         {fast_latencies['total']['p50']:.1f} ms")
    print(f"  P95:         {fast_latencies['total']['p95']:.1f} ms")
    print(f"  FPS:         {1000.0 / fast_latencies['total']['avg']:.1f}")
    print("====================================================")
    
    # Save benchmark report to models/benchmark_report.txt for reference
    report_path = Path("outputs/benchmark_report.txt")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        f.write("INDUSTRIAL DEFECT DETECTION BENCHMARK\n")
        f.write("=====================================\n\n")
        f.write(f"Dataset:\n  Images: {len(test_images) * 100 // 15} total (approx)\n\n")
        f.write("Classification\n--------------\n")
        f.write(f"Accuracy: {clf_metrics['accuracy'] * 100:.1f}%\n")
        f.write(f"Macro F1: {clf_metrics['f1_macro'] * 100:.1f}%\n")
        f.write(f"Precision: {clf_metrics['precision_macro'] * 100:.1f}%\n")
        f.write(f"Recall: {clf_metrics['recall_macro'] * 100:.1f}%\n\n")
        f.write("Detection\n---------\n")
        f.write(f"mAP@50: {det_metrics['mAP50'] * 100:.1f}%\n")
        f.write(f"mAP@50:95: {det_metrics['mAP50_95'] * 100:.1f}%\n")
        f.write(f"Precision: {det_metrics['precision'] * 100:.1f}%\n")
        f.write(f"Recall: {det_metrics['recall'] * 100:.1f}%\n\n")
        f.write("Inference (Explainable Mode)\n---------\n")
        f.write(f"Average: {exp_latencies['total']['avg']:.1f} ms\n")
        f.write(f"P50: {exp_latencies['total']['p50']:.1f} ms\n")
        f.write(f"P95: {exp_latencies['total']['p95']:.1f} ms\n")
        f.write(f"FPS: {1000.0 / exp_latencies['total']['avg']:.1f}\n\n")
        f.write("Inference (Fast Mode)\n---------\n")
        f.write(f"Average: {fast_latencies['total']['avg']:.1f} ms\n")
        f.write(f"P50: {fast_latencies['total']['p50']:.1f} ms\n")
        f.write(f"P95: {fast_latencies['total']['p95']:.1f} ms\n")
        f.write(f"FPS: {1000.0 / fast_latencies['total']['avg']:.1f}\n")
        
    print(f"Saved text report to {report_path}")

if __name__ == "__main__":
    main()

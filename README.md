# Industrial Defect Detection System (SteelScan AI)

An end-to-end, production-grade computer vision pipeline for steel surface defect detection, localization, and classification. It processes industrial images using a dual-model architecture (ResNet18 CNN + YOLOv8 Detector), generates explainability heatmaps using Grad-CAM, serves results via FastAPI, and deploys as a containerized Docker service.

## 1. Project Overview

SteelScan AI identifies, classifies, and localizes surface defects on industrial steel plates. The system combines:
1. **CNN Classification**: Determines the specific defect category present.
2. **YOLO Detection**: Localizes defects with bounding boxes and calculates confidence.
3. **Grad-CAM Explainability**: Visualizes the decision-making region of the CNN to ensure transparency.

```mermaid
graph TD
    A[Industrial Surface Image] --> B[Image Validation & Preprocessing]
    B --> C[ResNet18 Classifier]
    B --> D[YOLOv8 Detector]
    C --> E[Defect Class Name & Confidence]
    D --> F[Bounding Box Coordinates & Class]
    C --> G[Grad-CAM Hook Layer]
    G --> H[Grad-CAM Heatmap Overlay]
    E & F & H --> I[Unified Inference Payload]
    I --> J[FastAPI Service]
    J --> K[Docker Container / Client UI Dashboard]
```

---

## 2. Industrial Problem

In high-speed steel rolling mills, automated quality control is critical. Manual inspection is slow, subjective, and unsafe. Defects like scratches, inclusion, or pitted surfaces can compromise the integrity of structural steel. 

SteelScan AI provides:
*   **Safety**: Non-contact quality audits.
*   **Throughput**: Mill-speed inference (~30ms in Fast Mode).
*   **Trust**: Grad-CAM heatmaps highlight defect features, allowing quality managers to audit model predictions.

---

## 3. Dataset

This project uses the **NEU Surface Defect Database (NEU-DET)** containing exactly **1,800 grayscale images** (200x200 pixels) representing six steel surface defects:
1.  **Crazing** (Cr)
2.  **Inclusion** (In)
3.  **Patches** (Pa)
4.  **Pitted Surface** (Ps)
5.  **Rolled-in Scale** (Rs)
6.  **Scratches** (Sc)

Each class has 300 balanced images. We implement a stratified 70% Train, 15% Val, 15% Test split (preserving class counts across splits) and convert annotations from Pascal VOC XML to YOLO normalized bounding boxes (`x_center`, `y_center`, `width`, `height`).

---

## 4. System Architecture

*   **Front-End**: Vanilla HTML5, CSS3 (glassmorphic dark mode), and JavaScript drag-and-drop dashboard.
*   **API Gateway**: FastAPI running with Uvicorn.
*   **Classification**: ResNet18 fine-tuned using transfer learning with a PyTorch backbone.
*   **Localization**: Ultralytics YOLOv8 (nano/small configuration).
*   **Explainability**: Grad-CAM targeting ResNet18's final residual block (`layer4[-1]`).

---

## 5. Setup & Execution

### Prerequisites
*   Python 3.11 or higher
*   Docker & Docker Compose (optional for containerized deployment)

### 1. Local Python Setup
```bash
# Clone the repository
git clone <repository_url> industrial-defect-detection
cd industrial-defect-detection

# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Download and Split Dataset
```bash
# Download raw NEU-DET steel defect dataset
python scripts/download_data.py

# Parse XML labels, create splits, and generate YOLO yaml config
python scripts/prepare_data.py
```

### 3. Model Training
```bash
# Train CNN Defect Classifier (ResNet18)
python scripts/train_classifier.py --epochs_head 5 --epochs_fine_tune 10

# Train YOLOv8 Detector
python scripts/train_detector.py --model_size n --epochs 15 --batch_size 16
```

### 4. Run Benchmarks & Start API
```bash
# Run latency & metric benchmarking
python scripts/benchmark.py

# Launch local FastAPI dev server
uvicorn src.api.main:app --reload
```
Swagger UI will be available at: [http://localhost:8000/docs](http://localhost:8000/docs)  
Interactive dashboard UI will be available at: [http://localhost:8000/](http://localhost:8000/)

---

## 6. Docker Deployment

### Run with Docker CLI
```bash
# Build the container
docker build -t industrial-defect-detector .

# Run container mapping port 8000
docker run -p 8000:8000 industrial-defect-detector
```

### Run with Docker Compose (Recommended)
```bash
docker-compose up --build
```
This automatically mounts local directories `./models` and `./outputs` to persist weights and Grad-CAM results on the host machine.

---

## 7. Machine Learning Pipelines

### CNN Classifier Transfer Learning
1.  **Backbone**: Pretrained ImageNet ResNet18.
2.  **Phase 1**: Freeze backbone, train custom dropout + linear head for 5 epochs (learning rate `1e-3`).
3.  **Phase 2**: Unfreeze layers 3 and 4 of ResNet, fine-tune for 10 epochs (learning rate `1e-4`).
4.  **Sampling**: WeightedRandomSampler is used to showcase sampling adjustment.
5.  **Loss**: Cross-entropy with AdamW optimizer.

### YOLOv8 Object Detection
1.  **Framework**: Ultralytics YOLOv8.
2.  **Backbone**: Transfer learning from pretrained COCO weights.
3.  **Size**: YOLOv8 nano (`yolov8n.pt`) is preferred for high-throughput edge latency.
4.  **Metrics**: Evaluation tracks Precision, Recall, F1, mAP@50, and mAP@50:95.

### Grad-CAM Explainability
Captures the gradients of the target class score with respect to the final convolutional feature maps of ResNet18 (`layer4[-1]`). Applying Global Average Pooling on gradients yields weights which combine the activation maps. A ReLU filters negative features, creating a spatial heatmap overlay.

---

## 8. Latency & Performance Modes

We expose two inference modes to demonstrate the tradeoff between latency and explainability:
1.  **Fast Mode (CNN + YOLO)**: Recommended for real-time edge processing. Skips Grad-CAM calculation. ~30ms latency.
2.  **Explainable Mode (CNN + YOLO + Grad-CAM)**: Generates heatmaps and concatenates comparison visuals. ~120ms latency.

---

## 9. API Spec & Example Payload

### Unified Prediction Endpoint
`POST /predict?mode=explainable`

**Response Payload**:
```json
{
  "status": "success",
  "classification": {
    "label": "scratches",
    "confidence": 0.9621
  },
  "detections": [
    {
      "label": "scratches",
      "confidence": 0.9125,
      "bbox": [15, 34, 182, 190]
    }
  ],
  "gradcam_path": "/static/gradcam/gc_sc_1.jpg",
  "annotated_image_path": "/static/gradcam/det_sc_1.jpg",
  "processing_time_ms": 134.2,
  "latency_breakdown": {
    "classification_ms": 12.1,
    "detection_ms": 19.5,
    "gradcam_ms": 98.4,
    "total_ms": 134.2
  }
}
```

---

## 10. Limitations & Future Scope
*   **Scale**: Only tested on NEU-DET (200x200 px). High-res manufacturing lines might require tiling or dynamic sizing.
*   **Color Channels**: Pretrained networks utilize 3-channel RGB. Industrial cameras are often grayscale; custom grayscale backbones could optimize speed.
*   **Explainability for Detection**: Future iterations could integrate D-CAM or YOLO-specific attention maps.

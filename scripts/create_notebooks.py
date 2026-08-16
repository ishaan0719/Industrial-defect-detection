import os
import json
from pathlib import Path

def create_notebook(filename, cells):
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }
    
    # Ensure notebooks directory exists
    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    
    with open(filename, "w") as f:
        json.dump(notebook, f, indent=1)
    print(f"Created notebook: {filename}")

def main():
    print("=== CREATING JUPYTER NOTEBOOKS ===")
    
    # 1. 01_eda.ipynb
    cells_eda = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# 01. Exploratory Data Analysis (EDA)\n",
                "This notebook analyzes the NEU-DET industrial surface defect database: counts images, checks split balances, dimensions, classes, and visualizes defect bounding boxes."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import os\n",
                "import cv2\n",
                "import matplotlib.pyplot as plt\n",
                "from pathlib import Path\n",
                "import xml.etree.ElementTree as ET\n",
                "import pandas as pd\n",
                "import seaborn as sns\n",
                "\n",
                "# Set path\n",
                "raw_images_dir = Path(\"../data/raw/IMAGES\")\n",
                "raw_annos_dir = Path(\"../data/raw/ANNOTATIONS\")\n",
                "\n",
                "print(f\"Found {len(list(raw_images_dir.glob('*.jpg')))} raw images.\")\n",
                "print(f\"Found {len(list(raw_annos_dir.glob('*.xml')))} annotations.\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### Analyze Class Distribution"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "class_counts = {}\n",
                "for xml_path in raw_annos_dir.glob(\"*.xml\"):\n",
                "    tree = ET.parse(xml_path)\n",
                "    root = tree.getroot()\n",
                "    for obj in root.findall(\"object\"):\n",
                "        cls_name = obj.find(\"name\").text.strip().lower()\n",
                "        class_counts[cls_name] = class_counts.get(cls_name, 0) + 1\n",
                "\n",
                "df_classes = pd.DataFrame(list(class_counts.items()), columns=[\"Class\", \"Defect Count\"])\n",
                "plt.figure(figsize=(8, 4))\n",
                "sns.barplot(data=df_classes, x=\"Class\", y=\"Defect Count\", palette=\"viridis\")\n",
                "plt.title(\"Defect Class Frequencies in Bounding Boxes\")\n",
                "plt.xticks(rotation=15)\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### Display Sample Images for each class"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "classes = [\"crazing\", \"inclusion\", \"patches\", \"pitted_surface\", \"rolled-in_scale\", \"scratches\"]\n",
                "fig, axes = plt.subplots(2, 3, figsize=(12, 8))\n",
                "\n",
                "for i, cls in enumerate(classes):\n",
                "    ax = axes[i // 3, i % 3]\n",
                "    # Find first image for this class based on prefix match\n",
                "    prefix = \"cr\" if cls == \"crazing\" else cls[:2]\n",
                "    match_img = next(raw_images_dir.glob(f\"{prefix}_*.jpg\"))\n",
                "    \n",
                "    img = cv2.imread(str(match_img))\n",
                "    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)\n",
                "    \n",
                "    ax.imshow(img)\n",
                "    ax.set_title(cls.upper())\n",
                "    ax.axis(\"off\")\n",
                "\n",
                "plt.tight_layout()\n",
                "plt.show()"
            ]
        }
    ]
    
    # 2. 02_classification.ipynb
    cells_clf = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# 02. CNN Defect Classification Pipeline\n",
                "This notebook demonstrates fine-tuning a PyTorch ResNet18 model to classify manufacturing defects on industrial surfaces."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import os\n",
                "import sys\n",
                "from pathlib import Path\n",
                "import torch\n",
                "from torch.utils.data import DataLoader\n",
                "\n",
                "# Add project root to sys path\n",
                "sys.path.append(str(Path(\"..\")))\n",
                "\n",
                "from src.data.dataset import IndustrialClassificationDataset\n",
                "from src.data.augmentation import get_train_transforms, get_val_test_transforms\n",
                "from src.classification.model import DefectClassifier\n",
                "\n",
                "# Set paths\n",
                "train_dir = \"../data/train\"\n",
                "val_dir = \"../data/val\"\n",
                "test_dir = \"../data/test\""
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### Load and Inspect Dataset"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "train_dataset = IndustrialClassificationDataset(train_dir, transform=get_train_transforms())\n",
                "val_dataset = IndustrialClassificationDataset(val_dir, transform=get_val_test_transforms())\n",
                "test_dataset = IndustrialClassificationDataset(test_dir, transform=get_val_test_transforms())\n",
                "\n",
                "print(f'Train samples: {len(train_dataset)}')\n",
                "print(f'Validation samples: {len(val_dataset)}')\n",
                "print(f'Test samples: {len(test_dataset)}')\n"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### Initialize and Load Pretrained Model"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "device = torch.device(\"cuda\" if torch.cuda.is_available() else (\"mps\" if torch.backends.mps.is_available() else \"cpu\"))\n",
                "print(f\"Using device: {device}\")\n",
                "\n",
                "model = DefectClassifier(model_name=\"resnet18\", num_classes=6, pretrained=True)\n",
                "model = model.to(device)\n",
                "\n",
                "print(model)"
            ]
        }
    ]
    
    # 3. 03_detection.ipynb
    cells_det = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# 03. YOLOv8 Defect Object Detection Pipeline\n",
                "This notebook implements industrial surface defect localization using a YOLOv8 detector."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import os\n",
                "import sys\n",
                "import cv2\n",
                "import matplotlib.pyplot as plt\n",
                "from pathlib import Path\n",
                "from ultralytics import YOLO\n",
                "\n",
                "# Add project root to sys path\n",
                "sys.path.append(str(Path(\"..\")))\n",
                "\n",
                "# Load model\n",
                "model_path = \"../models/detector/best.pt\"\n",
                "if os.path.exists(model_path):\n",
                "    model = YOLO(model_path)\n",
                "    print(\"Loaded trained YOLOv8 model!\")\n",
                "else:\n",
                "    print(\"Warning: Trained detector weights not found. Loading generic YOLOv8n.\")\n",
                "    model = YOLO(\"yolov8n.pt\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### Run Object Detection Inference on a test image"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "test_images = list(Path(\"../data/processed/images/test\").glob(\"*.jpg\"))\n",
                "if test_images:\n",
                "    test_img = str(test_images[0])\n",
                "    print(f\"Running inference on: {test_img}\")\n",
                "    \n",
                "    results = model.predict(source=test_img, conf=0.25, iou=0.45)\n",
                "    res_img = results[0].plot() # plots boxes and returns numpy BGR array\n",
                "    res_img = cv2.cvtColor(res_img, cv2.COLOR_BGR2RGB)\n",
                "    \n",
                "    plt.figure(figsize=(6, 6))\n",
                "    plt.imshow(res_img)\n",
                "    plt.axis(\"off\")\n",
                "    plt.title(\"YOLOv8 Detection Overlays\")\n",
                "    plt.show()"
            ]
        }
    ]
    
    # 4. 04_gradcam.ipynb
    cells_gc = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# 04. Grad-CAM CNN Explainability\n",
                "This notebook runs Grad-CAM overlay visualization to inspect which regions of the steel surface influenced the CNN classifier's decision."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import os\n",
                "import sys\n",
                "import cv2\n",
                "import matplotlib.pyplot as plt\n",
                "import torch\n",
                "from pathlib import Path\n",
                "from PIL import Image\n",
                "\n",
                "# Add project root to sys path\n",
                "sys.path.append(str(Path(\"..\")))\n",
                "\n",
                "from src.classification.inference import ClassificationInference\n",
                "from src.explainability.gradcam import GradCAM, apply_heatmap_overlay\n",
                "\n",
                "# Check classification weights exist\n",
                "model_path = \"../models/classifier/best.pth\"\n",
                "if os.path.exists(model_path):\n",
                "    clf = ClassificationInference(model_path=model_path, model_name=\"resnet18\")\n",
                "    print('Loaded classification engine successfully!')\n",
                "else:\n",
                "    print('Warning: Trained classifier weights not found.')"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### Run Grad-CAM on a sample test defect"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "test_images = list(Path(\"../data/test/scratches\").glob(\"*.jpg\"))\n",
                "if not test_images:\n",
                "    # Fallback to train\n",
                "    test_images = list(Path(\"../data/train/scratches\").glob(\"*.jpg\"))\n",
                "\n",
                "if test_images and os.path.exists(model_path):\n",
                "    img_path = test_images[0]\n",
                "    img_pil = Image.open(img_path).convert(\"RGB\")\n",
                "    img_bgr = cv2.imread(str(img_path))\n",
                "    \n",
                "    # Get prediction\n",
                "    pred = clf.predict(img_pil)\n",
                "    print(f\"Predicted Class: {pred.get('class')} with Confidence: {pred.get('confidence')*100:.1f}%\")\n",
                "    \n",
                "    # Set up Grad-CAM targeting final layer4 block of ResNet18\n",
                "    gc = GradCAM(clf.model, clf.model.backbone.layer4[-1])\n",
                "    \n",
                "    # Preprocess image into tensor\n",
                "    img_tensor = clf.transform(img_pil).unsqueeze(0).to(clf.device)\n",
                "    \n",
                "    # Generate raw activation heatmap\n",
                "    heatmap, _ = gc.generate(img_tensor, class_idx=pred['class_id'])\n",
                "    \n",
                "    # Compute color overlay\n",
                "    colored_heatmap, overlay = apply_heatmap_overlay(img_bgr, heatmap, alpha=0.4)\n",
                "    \n",
                "    # Plot side-by-side\n",
                "    fig, axes = plt.subplots(1, 3, figsize=(15, 5))\n",
                "    axes[0].imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))\n",
                "    axes[0].set_title(\"Original Image\")\n",
                "    axes[0].axis(\"off\")\n",
                "    \n",
                "    axes[1].imshow(cv2.cvtColor(colored_heatmap, cv2.COLOR_BGR2RGB))\n",
                "    axes[1].set_title(\"Grad-CAM Heatmap\")\n",
                "    axes[1].axis(\"off\")\n",
                "    \n",
                "    axes[2].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))\n",
                "    axes[2].set_title(\"Overlay Explanation\")\n",
                "    axes[2].axis(\"off\")\n",
                "    \n",
                "    plt.show()\n",
                "    gc.cleanup()"
            ]
        }
    ]
    
    create_notebook("notebooks/01_eda.ipynb", cells_eda)
    create_notebook("notebooks/02_classification.ipynb", cells_clf)
    create_notebook("notebooks/03_detection.ipynb", cells_det)
    create_notebook("notebooks/04_gradcam.ipynb", cells_gc)
    print("All notebooks created successfully!")

if __name__ == "__main__":
    main()

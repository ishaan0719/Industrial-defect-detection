import os
import time
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import torch

from src.classification.inference import ClassificationInference
from src.detection.inference import DetectionInference
from src.explainability.gradcam import GradCAM, apply_heatmap_overlay
from src.utils.visualization import draw_detections, create_gradcam_comparison_image

class DefectInferencePipeline:
    """
    Unified real-time inference pipeline combining classification,
    object detection, and Grad-CAM explainability.
    """
    def __init__(self, classifier_path=None, detector_path=None, device=None):
        # Read from environment variables if not provided
        self.classifier_path = classifier_path or os.getenv("CLASSIFIER_PATH", "models/classifier/best.pth")
        self.detector_path = detector_path or os.getenv("DETECTOR_PATH", "models/detector/best.pt")
        
        # Device setup
        if device is None:
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = device

        # Load models
        print(f"Initializing Unified Inference Pipeline on device: {self.device}")
        
        self.classifier_wrapper = ClassificationInference(
            model_path=self.classifier_path,
            model_name="resnet18",
            device=self.device
        )
        
        self.detector_wrapper = DetectionInference(
            model_path=self.detector_path,
            device=self.device
        )
        
        # Target layer for ResNet18 Grad-CAM: final convolutional layer (layer4[-1])
        # We hook into the classifier's backbone layer4[-1]
        self.gradcam_engine = GradCAM(
            model=self.classifier_wrapper.model,
            target_layer=self.classifier_wrapper.model.backbone.layer4[-1]
        )
        
        # Load thresholds from env
        self.classifier_conf_threshold = float(os.getenv("CLASSIFIER_CONF_THRESHOLD", 0.5))
        self.detector_conf_threshold = float(os.getenv("DETECTOR_CONF_THRESHOLD", 0.25))
        self.iou_threshold = float(os.getenv("IOU_THRESHOLD", 0.45))
        
        # Create output dirs
        self.output_dir = Path(os.getenv("OUTPUT_DIR", "outputs/gradcam/"))
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def predict(self, image_input, mode="explainable"):
        """
        Runs unified prediction pipeline on a single image.
        image_input: image path (str/Path), PIL Image, or BGR OpenCV array
        mode: "fast" (only Classification + Detection) or "explainable" (Classification + Detection + Grad-CAM)
        """
        t_start = time.time()
        
        # 1. Load original image as BGR NumPy array (for draw/CV2 actions) and PIL (for Torch transforms)
        img_bgr = None
        img_pil = None
        img_name = f"predict_{int(time.time() * 1000)}.jpg"
        
        if isinstance(image_input, (str, os.PathLike)):
            img_path = Path(image_input)
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                raise ValueError(f"Could not load image at {image_input}")
            img_pil = Image.open(img_path).convert("RGB")
            img_name = img_path.name
        elif isinstance(image_input, Image.Image):
            img_pil = image_input.convert("RGB")
            img_bgr = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
        elif isinstance(image_input, np.ndarray):
            img_bgr = image_input.copy()
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            img_pil = Image.fromarray(img_rgb)
        else:
            raise TypeError("Unsupported image input type. Use file path, PIL Image, or OpenCV NumPy array.")

        # Latency breakdown
        latency_breakdown = {}
        
        # 2. Run Classification
        t_class = time.time()
        cls_res = self.classifier_wrapper.predict(img_pil)
        latency_breakdown["classification_ms"] = (time.time() - t_class) * 1000
        
        # 3. Run YOLO Detection
        t_det = time.time()
        det_res = self.detector_wrapper.predict(
            img_bgr, 
            conf_threshold=self.detector_conf_threshold, 
            iou_threshold=self.iou_threshold
        )
        latency_breakdown["detection_ms"] = (time.time() - t_det) * 1000
        
        # Draw bounding boxes on output BGR image
        # This will contain the visual result
        visual_bgr = draw_detections(img_bgr, det_res)
        
        # 4. Run Grad-CAM (if explainable mode is active)
        gradcam_path = None
        latency_breakdown["gradcam_ms"] = 0.0
        
        if mode == "explainable":
            t_cam = time.time()
            try:
                # Preprocess PIL image into tensor (1, C, H, W)
                img_tensor = self.classifier_wrapper.transform(img_pil).unsqueeze(0).to(self.device)
                
                # Generate heatmap for the predicted class
                target_cls_idx = cls_res["class_id"]
                heatmap, _ = self.gradcam_engine.generate(img_tensor, class_idx=target_cls_idx)
                
                # Apply overlay on the original BGR image
                _, overlay_bgr = apply_heatmap_overlay(img_bgr, heatmap, alpha=0.4)
                
                # Create side-by-side comparison (original, raw heatmap, overlay)
                comparison_img = create_gradcam_comparison_image(img_bgr, heatmap, overlay_bgr)
                
                # Save the visual outputs
                gradcam_path = self.output_dir / f"gc_{img_name}"
                cv2.imwrite(str(gradcam_path), comparison_img)
                gradcam_path = str(gradcam_path.resolve())
            except Exception as e:
                print(f"Warning: Grad-CAM generation failed: {e}")
                
            latency_breakdown["gradcam_ms"] = (time.time() - t_cam) * 1000

        total_ms = (time.time() - t_start) * 1000
        latency_breakdown["total_ms"] = total_ms
        
        # Save prediction image with bounding boxes drawn
        pred_img_path = self.output_dir / f"det_{img_name}"
        cv2.imwrite(str(pred_img_path), visual_bgr)

        return {
            "classification": {
                "label": cls_res["class"],
                "confidence": cls_res["confidence"]
            },
            "detections": det_res,
            "gradcam_path": gradcam_path,
            "annotated_image_path": str(pred_img_path.resolve()),
            "latency": latency_breakdown
        }

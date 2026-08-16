import os
import torch
import numpy as np
import cv2
from PIL import Image
from ultralytics import YOLO

class DetectionInference:
    """
    Wrapper for running single-image inference with the YOLOv8 detector.
    """
    def __init__(self, model_path="models/detector/best.pt", device=None):
        # Device setup
        if device is None:
            if torch.cuda.is_available():
                self.device = "0"
            elif torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        else:
            self.device = device
            
        # Class mapping in NEU-DET
        self.class_names = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Detector weights not found at {model_path}")
            
        self.model = YOLO(model_path)

    def predict(self, image_input, conf_threshold=0.25, iou_threshold=0.45):
        """
        Runs object detection on a single image.
        image_input: Can be a filepath (str/Path), a PIL Image, or a NumPy ndarray (BGR).
        Returns a list of dicts: [{"label": class_name, "confidence": float, "bbox": [x1, y1, x2, y2]}]
        """
        img_source = None
        if isinstance(image_input, (str, os.PathLike)):
            if not os.path.exists(image_input):
                raise FileNotFoundError(f"Image file not found: {image_input}")
            img_source = str(image_input)
        elif isinstance(image_input, Image.Image):
            # Convert PIL to BGR numpy array because YOLO works best with it internally
            img_source = cv2.cvtColor(np.array(image_input), cv2.COLOR_RGB2BGR)
        elif isinstance(image_input, np.ndarray):
            img_source = image_input
        else:
            raise TypeError("Unsupported image input type. Use file path, PIL Image, or OpenCV NumPy array.")

        # Run prediction
        results = self.model.predict(
            source=img_source,
            conf=conf_threshold,
            iou=iou_threshold,
            device=self.device,
            verbose=False
        )
        
        detections = []
        for r in results:
            boxes = r.boxes
            for box in boxes:
                # Get coordinates: [x1, y1, x2, y2]
                xyxy = box.xyxy[0].cpu().numpy()
                x1, y1, x2, y2 = float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])
                
                conf = float(box.conf[0].cpu().numpy())
                cls_idx = int(box.cls[0].cpu().numpy())
                label = self.class_names[cls_idx]
                
                detections.append({
                    "label": label,
                    "confidence": conf,
                    "bbox": [x1, y1, x2, y2]
                })
                
        return detections

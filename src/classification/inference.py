import os
import torch
import numpy as np
from PIL import Image
from src.classification.model import DefectClassifier
from src.data.augmentation import get_val_test_transforms

class ClassificationInference:
    """
    Wrapper for running single-image inference with the defect classifier.
    """
    def __init__(self, model_path="models/classifier/best.pth", model_name="resnet18", device=None):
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
            
        self.class_names = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
        
        # Initialize and load model
        self.model = DefectClassifier(model_name=model_name, num_classes=len(self.class_names), pretrained=False)
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Classifier weights not found at {model_path}")
            
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # Load standard transform (uses ImageNet stats by default)
        self.transform = get_val_test_transforms()

    def predict(self, image_input):
        """
        Predicts defect class for a single input image.
        image_input: Can be a filepath (str/Path), a PIL Image, or a NumPy ndarray (BGR).
        Returns a dict: {"class": class_name, "class_id": id, "confidence": float, "probabilities": dict}
        """
        img = None
        if isinstance(image_input, (str, os.PathLike)):
            if not os.path.exists(image_input):
                raise FileNotFoundError(f"Image file not found: {image_input}")
            img = Image.open(image_input).convert("RGB")
        elif isinstance(image_input, Image.Image):
            img = image_input.convert("RGB")
        elif isinstance(image_input, np.ndarray):
            # OpenCV image (normally BGR, convert to RGB PIL)
            import cv2
            img_rgb = cv2.cvtColor(image_input, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(img_rgb)
        else:
            raise TypeError("Unsupported image input type. Use file path, PIL Image, or OpenCV NumPy array.")

        # Apply transformation
        img_tensor = self.transform(img).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(img_tensor)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]
            
        max_idx = int(np.argmax(probs))
        pred_class = self.class_names[max_idx]
        confidence = float(probs[max_idx])
        
        prob_dict = {self.class_names[i]: float(probs[i]) for i in range(len(self.class_names))}
        
        return {
            "class": pred_class,
            "class_id": max_idx,
            "confidence": confidence,
            "probabilities": prob_dict
        }

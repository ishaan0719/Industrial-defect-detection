import os
import pytest
from src.detection.inference import DetectionInference

def test_detector_inference_wrapper():
    model_path = "models/detector/best.pt"
    if os.path.exists(model_path):
        detector = DetectionInference(model_path=model_path)
        
        # Test on dummy black image (represented as numpy array)
        import numpy as np
        img_dummy = np.zeros((640, 640, 3), dtype=np.uint8)
        
        # Predict
        detections = detector.predict(img_dummy, conf_threshold=0.25)
        
        assert isinstance(detections, list)
        if len(detections) > 0:
            det = detections[0]
            assert "label" in det
            assert "confidence" in det
            assert "bbox" in det
            assert len(det["bbox"]) == 4
            assert isinstance(det["confidence"], float)
    else:
        pytest.skip("Trained detector weights best.pt not found, skipping detection test.")

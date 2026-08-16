import os
from pathlib import Path
from fastapi.testclient import TestClient
import pytest

from src.api.main import app

client = TestClient(app)

def test_api_health():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "classifier_loaded" in data
    assert "detector_loaded" in data

def test_api_model_info():
    response = client.get("/model-info")
    # If models are not trained yet, it returns 503 service unavailable
    # If trained, it returns 200
    assert response.status_code in [200, 503]

def test_api_predict_missing_image():
    response = client.post("/predict")
    # Missing file parameter returns 422 Unprocessable Entity
    assert response.status_code == 422

def test_api_predict_invalid_image_type():
    # Send a text file instead of an image
    file_content = b"Not a real image file."
    files = {"image": ("test.txt", file_content, "text/plain")}
    response = client.post("/predict", files=files)
    assert response.status_code == 400
    assert "Unsupported file format" in response.json()["detail"]

def test_api_predict_corrupt_image():
    # Send an invalid empty file disguised as .jpg
    file_content = b""
    files = {"image": ("test.jpg", file_content, "image/jpeg")}
    response = client.post("/predict", files=files)
    assert response.status_code in [400, 422] # 400 file size zero, or 422 unprocessable

def test_api_predict_valid_image():
    classifier_path = "models/classifier/best.pth"
    detector_path = "models/detector/best.pt"
    
    if not os.path.exists(classifier_path) or not os.path.exists(detector_path):
        pytest.skip("Models not fully trained yet, skipping prediction API integration test.")
        
    test_images = list(Path("data/processed/images/test").glob("*.jpg"))
    if not test_images:
        pytest.skip("No test images available to run prediction test.")
        
    img_path = test_images[0]
    with open(img_path, "rb") as f:
        file_bytes = f.read()
        
    files = {"image": (img_path.name, file_bytes, "image/jpeg")}
    response = client.post("/predict?mode=explainable", files=files)
    
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert "classification" in data
    assert "detections" in data
    assert "gradcam_path" in data
    assert "annotated_image_path" in data
    assert "processing_time_ms" in data
    
    # Check structure
    assert "label" in data["classification"]
    assert "confidence" in data["classification"]
    assert isinstance(data["detections"], list)

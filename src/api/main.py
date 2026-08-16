import os
import time
import shutil
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, Query, HTTPException, Depends
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from src.api.schemas import HealthResponse, ModelInfoResponse, PredictResponse
from src.inference_pipeline import DefectInferencePipeline

app = FastAPI(
    title="Industrial Defect Detection System",
    description="Unified API combining CNN classification, YOLOv8 object detection, and Grad-CAM explainability",
    version="1.0.0"
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Ensure outputs directories exist
OUTPUTS_DIR = Path("outputs")
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
(OUTPUTS_DIR / "gradcam").mkdir(parents=True, exist_ok=True)

# Mount outputs for serving images
app.mount("/static", StaticFiles(directory="outputs"), name="static")

# Lazy loading of inference pipeline to prevent startup crash when models are not trained yet
pipeline_instance = None

def get_pipeline():
    global pipeline_instance
    if pipeline_instance is None:
        classifier_path = os.getenv("CLASSIFIER_PATH", "models/classifier/best.pth")
        detector_path = os.getenv("DETECTOR_PATH", "models/detector/best.pt")
        
        # Check if model files exist
        if not os.path.exists(classifier_path) or not os.path.exists(detector_path):
            raise HTTPException(
                status_code=503,
                detail=f"Models are not fully trained or ready. "
                       f"Please run classification/detection training scripts first. "
                       f"Expected paths: Classifier={classifier_path}, Detector={detector_path}"
            )
        try:
            pipeline_instance = DefectInferencePipeline(
                classifier_path=classifier_path,
                detector_path=detector_path
            )
        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"Failed to load machine learning models: {str(e)}"
            )
    return pipeline_instance

@app.get("/health", response_model=HealthResponse, tags=["Diagnostics"])
def health():
    classifier_path = os.getenv("CLASSIFIER_PATH", "models/classifier/best.pth")
    detector_path = os.getenv("DETECTOR_PATH", "models/detector/best.pt")
    
    import torch
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
        
    return {
        "status": "healthy",
        "device": device,
        "classifier_loaded": os.path.exists(classifier_path),
        "detector_loaded": os.path.exists(detector_path)
    }

@app.get("/model-info", response_model=ModelInfoResponse, tags=["Diagnostics"])
def model_info():
    pipeline = get_pipeline()
    return {
        "classifier_path": pipeline.classifier_path,
        "detector_path": pipeline.detector_path,
        "classifier_threshold": pipeline.classifier_conf_threshold,
        "detector_threshold": pipeline.detector_conf_threshold,
        "iou_threshold": pipeline.iou_threshold,
        "device": str(pipeline.device)
    }

@app.post("/predict", response_model=PredictResponse, tags=["Inference"])
async def predict(
    image: UploadFile = File(..., description="Industrial surface image (JPEG/PNG)"),
    mode: str = Query("explainable", enum=["explainable", "fast"], description="Pipeline execution mode")
):
    # 1. Validate image presence
    if not image:
        raise HTTPException(status_code=400, detail="No image file provided")
        
    # 2. Validate image format extension
    ext = Path(image.filename).suffix.lower()
    if ext not in [".jpg", ".jpeg", ".png"]:
        raise HTTPException(status_code=400, detail=f"Unsupported file format {ext}. Use JPG, JPEG, or PNG.")
        
    # Save Uploaded file to outputs/temp
    temp_dir = OUTPUTS_DIR / "temp"
    temp_dir.mkdir(exist_ok=True)
    temp_file_path = temp_dir / f"uploaded_{int(time.time() * 1000)}{ext}"
    
    try:
        with open(temp_file_path, "wb") as buffer:
            shutil.copyfileobj(image.file, buffer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to write uploaded file: {str(e)}")
        
    # 3. Check image validity (OpenCV test)
    import cv2
    img_check = cv2.imread(str(temp_file_path))
    if img_check is None:
        temp_file_path.unlink()
        raise HTTPException(status_code=422, detail="Uploaded file is corrupt or not a valid image.")
        
    # 4. Run pipeline inference
    pipeline = get_pipeline()
    try:
        results = pipeline.predict(str(temp_file_path), mode=mode)
    except Exception as e:
        temp_file_path.unlink()
        raise HTTPException(status_code=500, detail=f"Error running model prediction: {str(e)}")
        
    # Remove temp uploaded file
    temp_file_path.unlink()
    
    # 5. Build clean static URLs
    # Convert absolute paths in results into relative static web paths
    gradcam_url = None
    if results["gradcam_path"]:
        gradcam_url = "/static/gradcam/" + Path(results["gradcam_path"]).name
        
    annotated_url = None
    if results["annotated_image_path"]:
        annotated_url = "/static/gradcam/" + Path(results["annotated_image_path"]).name

    return {
        "status": "success",
        "classification": results["classification"],
        "detections": results["detections"],
        "gradcam_path": gradcam_url,
        "annotated_image_path": annotated_url,
        "processing_time_ms": results["latency"]["total_ms"],
        "latency_breakdown": results["latency"]
    }

@app.get("/", response_class=HTMLResponse, tags=["Dashboard"])
def dashboard():
    html_content = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Industrial Defect Detection Dashboard</title>
        <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap" rel="stylesheet">
        <style>
            :root {
                --bg-gradient: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
                --glass-bg: rgba(30, 41, 59, 0.45);
                --glass-border: rgba(255, 255, 255, 0.08);
                --text-primary: #f8fafc;
                --text-secondary: #94a3b8;
                --accent-primary: #6366f1;
                --accent-hover: #4f46e5;
                --emerald: #10b981;
                --rose: #f43f5e;
                --amber: #f59e0b;
                --cyan: #06b6d4;
                --pink: #ec4899;
                --violet: #8b5cf6;
            }

            * {
                box-sizing: border-box;
                margin: 0;
                padding: 0;
            }

            body {
                font-family: 'Outfit', sans-serif;
                background: var(--bg-gradient);
                color: var(--text-primary);
                min-height: 100vh;
                display: flex;
                flex-direction: column;
                overflow-x: hidden;
            }

            header {
                backdrop-filter: blur(12px);
                background: rgba(15, 23, 42, 0.6);
                border-bottom: 1px solid var(--glass-border);
                padding: 1.25rem 2rem;
                display: flex;
                justify-content: space-between;
                align-items: center;
                position: sticky;
                top: 0;
                z-index: 100;
            }

            .logo-section h1 {
                font-size: 1.5rem;
                font-weight: 700;
                letter-spacing: -0.025em;
                background: linear-gradient(to right, #818cf8, #e0e7ff);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
            }

            .logo-section p {
                font-size: 0.8rem;
                color: var(--text-secondary);
                margin-top: 2px;
            }

            .status-badge {
                display: flex;
                align-items: center;
                gap: 8px;
                background: rgba(16, 185, 129, 0.1);
                border: 1px solid rgba(16, 185, 129, 0.2);
                color: var(--emerald);
                padding: 6px 12px;
                border-radius: 9999px;
                font-size: 0.85rem;
                font-weight: 500;
            }

            .status-dot {
                width: 8px;
                height: 8px;
                background-color: var(--emerald);
                border-radius: 50%;
                box-shadow: 0 0 10px var(--emerald);
            }

            main {
                flex: 1;
                max-width: 1400px;
                width: 100%;
                margin: 2rem auto;
                padding: 0 2rem;
                display: grid;
                grid-template-columns: 350px 1fr;
                gap: 2rem;
            }

            .sidebar-card {
                background: var(--glass-bg);
                backdrop-filter: blur(16px);
                border: 1px solid var(--glass-border);
                border-radius: 16px;
                padding: 1.5rem;
                display: flex;
                flex-direction: column;
                gap: 1.5rem;
                box-shadow: 0 10px 30px rgba(0, 0, 0, 0.2);
                height: fit-content;
            }

            .card-title {
                font-size: 1.15rem;
                font-weight: 600;
                border-left: 3px solid var(--accent-primary);
                padding-left: 10px;
                margin-bottom: 0.5rem;
            }

            .dropzone {
                border: 2px dashed rgba(99, 102, 241, 0.3);
                border-radius: 12px;
                padding: 2.5rem 1.5rem;
                text-align: center;
                cursor: pointer;
                transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
                background: rgba(99, 102, 241, 0.02);
            }

            .dropzone:hover {
                border-color: var(--accent-primary);
                background: rgba(99, 102, 241, 0.05);
                transform: translateY(-2px);
            }

            .dropzone svg {
                width: 48px;
                height: 48px;
                color: var(--accent-primary);
                margin-bottom: 1rem;
            }

            .dropzone p {
                font-size: 0.9rem;
                color: var(--text-secondary);
                margin-bottom: 0.5rem;
            }

            .dropzone span {
                font-size: 0.75rem;
                color: rgba(148, 163, 184, 0.6);
            }

            .input-group {
                display: flex;
                flex-direction: column;
                gap: 8px;
            }

            .input-group label {
                font-size: 0.85rem;
                font-weight: 500;
                color: var(--text-secondary);
            }

            .select-mode {
                background: rgba(15, 23, 42, 0.8);
                border: 1px solid var(--glass-border);
                color: var(--text-primary);
                padding: 10px 14px;
                border-radius: 8px;
                font-family: inherit;
                font-size: 0.9rem;
                outline: none;
                cursor: pointer;
                transition: border-color 0.2s;
            }

            .select-mode:focus {
                border-color: var(--accent-primary);
            }

            .btn-analyze {
                background: var(--accent-primary);
                color: white;
                border: none;
                padding: 12px;
                border-radius: 8px;
                font-family: inherit;
                font-weight: 600;
                cursor: pointer;
                transition: all 0.2s;
                display: flex;
                justify-content: center;
                align-items: center;
                gap: 8px;
            }

            .btn-analyze:hover {
                background: var(--accent-hover);
                box-shadow: 0 4px 14px rgba(99, 102, 241, 0.4);
            }

            .btn-analyze:disabled {
                background: var(--text-secondary);
                cursor: not-allowed;
                box-shadow: none;
                opacity: 0.6;
            }

            .dashboard-main {
                display: flex;
                flex-direction: column;
                gap: 2rem;
            }

            .results-grid {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
                gap: 1.25rem;
            }

            .stat-card {
                background: var(--glass-bg);
                backdrop-filter: blur(16px);
                border: 1px solid var(--glass-border);
                border-radius: 12px;
                padding: 1.25rem;
                box-shadow: 0 4px 20px rgba(0, 0, 0, 0.1);
            }

            .stat-label {
                font-size: 0.8rem;
                color: var(--text-secondary);
                text-transform: uppercase;
                letter-spacing: 0.05em;
            }

            .stat-value {
                font-size: 1.6rem;
                font-weight: 700;
                margin-top: 4px;
                color: var(--text-primary);
            }

            .stat-extra {
                font-size: 0.75rem;
                margin-top: 6px;
                color: var(--emerald);
                display: flex;
                align-items: center;
                gap: 4px;
            }

            .visual-panels {
                display: grid;
                grid-template-columns: 1fr 1fr;
                gap: 1.5rem;
            }

            .visual-card {
                background: var(--glass-bg);
                backdrop-filter: blur(16px);
                border: 1px solid var(--glass-border);
                border-radius: 16px;
                padding: 1.25rem;
                display: flex;
                flex-direction: column;
                gap: 1rem;
                box-shadow: 0 10px 30px rgba(0, 0, 0, 0.15);
            }

            .img-container {
                aspect-ratio: 1 / 1;
                width: 100%;
                border-radius: 8px;
                background: rgba(15, 23, 42, 0.5);
                border: 1px solid var(--glass-border);
                display: flex;
                justify-content: center;
                align-items: center;
                overflow: hidden;
                position: relative;
            }

            .img-container img {
                max-width: 100%;
                max-height: 100%;
                object-fit: contain;
            }

            .img-placeholder {
                color: var(--text-secondary);
                text-align: center;
                padding: 2rem;
                font-size: 0.9rem;
            }

            .img-placeholder svg {
                width: 64px;
                height: 64px;
                opacity: 0.25;
                margin-bottom: 1rem;
            }

            .table-container {
                background: var(--glass-bg);
                backdrop-filter: blur(16px);
                border: 1px solid var(--glass-border);
                border-radius: 16px;
                padding: 1.25rem;
                box-shadow: 0 10px 30px rgba(0, 0, 0, 0.15);
            }

            table {
                width: 100%;
                border-collapse: collapse;
                text-align: left;
                font-size: 0.9rem;
            }

            th, td {
                padding: 12px;
                border-bottom: 1px solid rgba(255, 255, 255, 0.05);
            }

            th {
                color: var(--text-secondary);
                font-weight: 500;
            }

            tr:last-child td {
                border-bottom: none;
            }

            .badge-class {
                padding: 4px 8px;
                border-radius: 4px;
                font-size: 0.75rem;
                font-weight: 600;
                text-transform: uppercase;
            }

            .class-crazing { background: rgba(244, 63, 94, 0.15); color: var(--rose); border: 1px solid rgba(244, 63, 94, 0.3); }
            .class-inclusion { background: rgba(139, 92, 246, 0.15); color: var(--violet); border: 1px solid rgba(139, 92, 246, 0.3); }
            .class-patches { background: rgba(6, 182, 212, 0.15); color: var(--cyan); border: 1px solid rgba(6, 182, 212, 0.3); }
            .class-pitted { background: rgba(16, 185, 129, 0.15); color: var(--emerald); border: 1px solid rgba(16, 185, 129, 0.3); }
            .class-rolled { background: rgba(245, 158, 11, 0.15); color: var(--amber); border: 1px solid rgba(245, 158, 11, 0.3); }
            .class-scratches { background: rgba(236, 72, 153, 0.15); color: var(--pink); border: 1px solid rgba(236, 72, 153, 0.3); }

            .spinner {
                border: 3px solid rgba(255, 255, 255, 0.1);
                width: 24px;
                height: 24px;
                border-radius: 50%;
                border-left-color: white;
                animation: spin 1s linear infinite;
                display: none;
            }

            @keyframes spin {
                0% { transform: rotate(0deg); }
                100% { transform: rotate(360deg); }
            }

            #preview-file {
                max-width: 100%;
                max-height: 100%;
                display: none;
            }

            .confidence-bar-bg {
                background: rgba(255, 255, 255, 0.05);
                height: 6px;
                width: 100%;
                border-radius: 3px;
                margin-top: 8px;
                overflow: hidden;
            }

            .confidence-bar-fill {
                background: var(--accent-primary);
                height: 100%;
                border-radius: 3px;
                width: 0%;
                transition: width 0.5s ease;
            }
        </style>
    </head>
    <body>
        <header>
            <div class="logo-section">
                <h1>STEELSCAN AI</h1>
                <p>Industrial Defect Detection & Explainability System</p>
            </div>
            <div class="status-badge">
                <div class="status-dot"></div>
                API: Active
            </div>
        </header>

        <main>
            <div class="sidebar-card">
                <div>
                    <h2 class="card-title">Upload Image</h2>
                    <p style="font-size: 0.8rem; color: var(--text-secondary); margin-bottom: 1rem;">
                        Select or drag and drop a surface image for real-time inference.
                    </p>
                    <div class="dropzone" id="dropzone" onclick="document.getElementById('file-input').click()">
                        <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke-width="1.5" stroke="currentColor">
                            <path stroke-linecap="round" stroke-linejoin="round" d="M12 16.5V9.75m0 0l3 3m-3-3l-3 3M6.75 19.5a4.5 4.5 0 01-1.41-8.775 5.25 5.25 0 0110.233-2.33 3 3 0 013.758 3.848A3.752 3.752 0 0118 19.5H6.75z" />
                        </svg>
                        <p>Click to browse files</p>
                        <span>Supports JPG, JPEG, PNG</span>
                        <input type="file" id="file-input" style="display: none;" accept="image/*" onchange="handleFileSelect(this)">
                    </div>
                </div>

                <div class="input-group">
                    <label for="pipeline-mode">Inference Mode</label>
                    <select id="pipeline-mode" class="select-mode">
                        <option value="explainable">Explainable Mode (CNN + YOLO + Grad-CAM)</option>
                        <option value="fast">Fast Mode (CNN + YOLO)</option>
                    </select>
                </div>

                <button class="btn-analyze" id="btn-analyze" onclick="runInference()" disabled>
                    <span id="btn-text">Run Defect Analysis</span>
                    <div class="spinner" id="btn-spinner"></div>
                </button>
            </div>

            <div class="dashboard-main">
                <div class="results-grid">
                    <div class="stat-card">
                        <div class="stat-label">Classification</div>
                        <div class="stat-value" id="res-class">-</div>
                        <div class="confidence-bar-bg">
                            <div class="confidence-bar-fill" id="res-class-bar"></div>
                        </div>
                        <div class="stat-extra" id="res-class-conf">Conf: -</div>
                    </div>

                    <div class="stat-card">
                        <div class="stat-label">Defects Detected</div>
                        <div class="stat-value" id="res-det-count">-</div>
                        <div class="stat-extra" id="res-det-info" style="color: var(--text-secondary)">No bounding boxes</div>
                    </div>

                    <div class="stat-card">
                        <div class="stat-label">Total Latency</div>
                        <div class="stat-value" id="res-latency">-</div>
                        <div class="stat-extra" id="res-fps" style="color: var(--accent-primary)">FPS: -</div>
                    </div>
                </div>

                <div class="visual-panels">
                    <div class="visual-card">
                        <h2 class="card-title">Localization (YOLOv8)</h2>
                        <div class="img-container">
                            <div class="img-placeholder" id="placeholder-det">
                                <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke-width="1.5" stroke="currentColor">
                                    <path stroke-linecap="round" stroke-linejoin="round" d="M2.25 15.75l5.159-5.159a2.25 2.25 0 013.182 0l5.159 5.159m-1.5-1.5l1.409-1.409a2.25 2.25 0 013.182 0l2.909 2.909m-18 3.75h16.5a1.5 1.5 0 001.5-1.5V6a1.5 1.5 0 00-1.5-1.5H3.75A1.5 1.5 0 002.25 6v12a1.5 1.5 0 001.5 1.5zm10.5-11.25h.008v.008h-.008V8.25zm.375 0a.375.375 0 11-.75 0 .375.375 0 01.75 0z" />
                                </svg>
                                <p>Upload and analyze an image to view localized bounding boxes.</p>
                            </div>
                            <img id="img-det" src="" alt="Detection result" style="display: none;">
                        </div>
                    </div>

                    <div class="visual-card">
                        <h2 class="card-title">Grad-CAM Heatmap</h2>
                        <div class="img-container">
                            <div class="img-placeholder" id="placeholder-gc">
                                <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke-width="1.5" stroke="currentColor">
                                    <path stroke-linecap="round" stroke-linejoin="round" d="M15.042 9.152c.582.448 1.148.89 1.676 1.345m-1.676-1.345c-.582-.449-1.148-.89-1.676-1.345m3.352 2.69c.527.456 1.015.917 1.46 1.378m-1.46-1.378a16.892 16.892 0 01-3.352-2.69m4.812 4.068a18.57 18.57 0 01-1.46-1.378m0 0c-.544-.564-1.043-1.11-1.487-1.63m1.487 1.63a18.57 18.57 0 01-1.487-1.63m-1.802-1.968a16.896 16.896 0 01-1.487-1.63M9.75 21V16.5M9.75 16.5h4.5M9.75 16.5l-3-3m0 0l-3 3m3-3V3" />
                                </svg>
                                <p>Heatmap overlay will highlight features driving the CNN classification decision.</p>
                            </div>
                            <img id="img-gc" src="" alt="Grad-CAM comparison" style="display: none;">
                        </div>
                    </div>
                </div>

                <div class="table-container">
                    <h2 class="card-title" style="margin-bottom: 1rem;">Defect Bounding Boxes (YOLOv8)</h2>
                    <table>
                        <thead>
                            <tr>
                                <th>Class</th>
                                <th>Confidence</th>
                                <th>Bounding Box [X1, Y1, X2, Y2]</th>
                            </tr>
                        </thead>
                        <tbody id="detections-table-body">
                            <tr>
                                <td colspan="3" style="text-align: center; color: var(--text-secondary); padding: 2rem;">
                                    No detections to show. Run analysis to populate.
                                </td>
                            </tr>
                        </tbody>
                    </table>
                </div>
            </div>
        </main>

        <script>
            let selectedFile = null;

            function handleFileSelect(input) {
                if (input.files && input.files[0]) {
                    selectedFile = input.files[0];
                    document.getElementById('btn-analyze').disabled = false;
                    
                    // Show a text visual change inside dropzone
                    const dropzone = document.getElementById('dropzone');
                    dropzone.style.borderColor = 'var(--emerald)';
                    dropzone.style.background = 'rgba(16, 185, 129, 0.02)';
                    
                    const p = dropzone.querySelector('p');
                    p.innerText = "Selected: " + selectedFile.name;
                    p.style.color = 'var(--emerald)';
                }
            }

            // Drag and drop handlers
            const dropzone = document.getElementById('dropzone');
            
            ['dragenter', 'dragover'].forEach(eventName => {
                dropzone.addEventListener(eventName, (e) => {
                    e.preventDefault();
                    dropzone.style.borderColor = 'var(--accent-primary)';
                    dropzone.style.background = 'rgba(99, 102, 241, 0.05)';
                }, false);
            });

            ['dragleave', 'drop'].forEach(eventName => {
                dropzone.addEventListener(eventName, (e) => {
                    e.preventDefault();
                    if (eventName === 'drop') {
                        if (e.dataTransfer.files && e.dataTransfer.files[0]) {
                            selectedFile = e.dataTransfer.files[0];
                            document.getElementById('btn-analyze').disabled = false;
                            
                            dropzone.style.borderColor = 'var(--emerald)';
                            dropzone.style.background = 'rgba(16, 185, 129, 0.02)';
                            
                            const p = dropzone.querySelector('p');
                            p.innerText = "Selected: " + selectedFile.name;
                            p.style.color = 'var(--emerald)';
                        }
                    }
                }, false);
            });

            async function runInference() {
                if (!selectedFile) return;

                const btn = document.getElementById('btn-analyze');
                const btnText = document.getElementById('btn-text');
                const spinner = document.getElementById('btn-spinner');
                
                btn.disabled = true;
                btnText.innerText = "Analyzing Surface...";
                spinner.style.display = 'block';

                const mode = document.getElementById('pipeline-mode').value;
                const formData = new FormData();
                formData.append('image', selectedFile);

                try {
                    const response = await fetch(`/predict?mode=${mode}`, {
                        method: 'POST',
                        body: formData
                    });

                    const data = await response.json();
                    
                    if (response.ok) {
                        displayResults(data);
                    } else {
                        alert("Error: " + (data.detail || "Inference failed. Check console."));
                        console.error(data);
                    }
                } catch (e) {
                    alert("Network error running inference: " + e.message);
                    console.error(e);
                } finally {
                    btn.disabled = false;
                    btnText.innerText = "Run Defect Analysis";
                    spinner.style.display = 'none';
                }
            }

            function displayResults(data) {
                // Class styling helper
                const getClassBadge = (cls) => {
                    const normCls = cls.toLowerCase();
                    if (normCls.includes("crazing")) return 'badge-class class-crazing';
                    if (normCls.includes("inclusion")) return 'badge-class class-inclusion';
                    if (normCls.includes("patches")) return 'badge-class class-patches';
                    if (normCls.includes("pitted")) return 'badge-class class-pitted';
                    if (normCls.includes("rolled")) return 'badge-class class-rolled';
                    return 'badge-class class-scratches';
                };

                // 1. Classification Card
                const cls_label = data.classification.label;
                const cls_conf = data.classification.confidence;
                
                document.getElementById('res-class').innerHTML = `<span class="${getClassBadge(cls_label)}">${cls_label}</span>`;
                document.getElementById('res-class-conf').innerText = `Confidence: ${(cls_conf * 100).toFixed(1)}%`;
                
                const fillBar = document.getElementById('res-class-bar');
                fillBar.style.width = (cls_conf * 100) + '%';
                // Color bar based on confidence level
                if (cls_conf > 0.85) {
                    fillBar.style.backgroundColor = 'var(--emerald)';
                } else if (cls_conf > 0.5) {
                    fillBar.style.backgroundColor = 'var(--amber)';
                } else {
                    fillBar.style.backgroundColor = 'var(--rose)';
                }

                // 2. Detection count
                const num_dets = data.detections.length;
                document.getElementById('res-det-count').innerText = num_dets;
                document.getElementById('res-det-info').innerText = num_dets === 1 ? '1 bounding box' : `${num_dets} bounding boxes`;

                // 3. Latency
                const lat = data.processing_time_ms;
                document.getElementById('res-latency').innerText = `${lat.toFixed(0)} ms`;
                const fps = (1000 / lat).toFixed(1);
                document.getElementById('res-fps').innerText = `Throughput: ${fps} FPS`;

                // 4. Images
                // Annotated image (YOLO)
                if (data.annotated_image_path) {
                    document.getElementById('placeholder-det').style.display = 'none';
                    const imgDet = document.getElementById('img-det');
                    imgDet.src = data.annotated_image_path + '?t=' + new Date().getTime(); // break cache
                    imgDet.style.display = 'block';
                }

                // Grad-CAM image
                if (data.gradcam_path) {
                    document.getElementById('placeholder-gc').style.display = 'none';
                    const imgGc = document.getElementById('img-gc');
                    imgGc.src = data.gradcam_path + '?t=' + new Date().getTime();
                    imgGc.style.display = 'block';
                } else {
                    // Hidden if fast mode
                    document.getElementById('placeholder-gc').style.display = 'flex';
                    document.getElementById('placeholder-gc').querySelector('p').innerText = "Explainability disabled in Fast Mode.";
                    document.getElementById('img-gc').style.display = 'none';
                }

                // 5. Table
                const tableBody = document.getElementById('detections-table-body');
                tableBody.innerHTML = '';
                
                if (data.detections.length === 0) {
                    tableBody.innerHTML = `
                        <tr>
                            <td colspan="3" style="text-align: center; color: var(--text-secondary); padding: 2rem;">
                                No defects detected on the steel surface.
                            </td>
                        </tr>
                    `;
                } else {
                    data.detections.forEach(det => {
                        const bbox_str = `[${det.bbox.map(v => Math.round(v)).join(', ')}]`;
                        tableBody.innerHTML += `
                            <tr>
                                <td><span class="${getClassBadge(det.label)}">${det.label}</span></td>
                                <td style="font-weight: 600;">${(det.confidence * 100).toFixed(1)}%</td>
                                <td style="font-family: monospace; color: var(--text-secondary);">${bbox_str}</td>
                            </tr>
                        `;
                    });
                }
            }
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)

def start_server():
    port = int(os.getenv("PORT", 8000))
    host = os.getenv("HOST", "0.0.0.0")
    uvicorn.run("src.api.main:app", host=host, port=port, reload=True)

if __name__ == "__main__":
    start_server()

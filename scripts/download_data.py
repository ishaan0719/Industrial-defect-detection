import os
import zipfile
import subprocess
from pathlib import Path

def main():
    print("=== INDUSTRIAL DEFECT DETECTION: DATA DOWNLOAD ===")
    
    # Paths
    raw_dir = Path("data/raw")
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / "NEU-DET.zip"
    
    # Public Google Drive File ID for NEU-DET
    # Standard NEU-DET file ID containing IMAGES and ANNOTATIONS folders
    file_id = "1qrdZlaDi272eA79b0uCwwqPrm2Q_WI3k"
    
    print(f"Downloading NEU-DET dataset zip...")
    if not zip_path.exists():
        try:
            import gdown
            print(f"Downloading Google Drive file ID: {file_id} to {zip_path}")
            gdown.download(id=file_id, output=str(zip_path), quiet=False)
        except Exception as e:
            print(f"gdown download failed: {e}")
            print("Please ensure gdown is installed and internet connection is active.")
            return
    else:
        print("Dataset zip already exists. Skipping download.")
        
    print(f"Extracting dataset to {raw_dir}...")
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(raw_dir)
        print("Extraction complete!")
    except Exception as e:
        print(f"Extraction failed: {e}")
        return
        
    # Verify expected directories
    images_dir = raw_dir / "IMAGES"
    annotations_dir = raw_dir / "ANNOTATIONS"
    
    # Sometimes datasets unzip into a nested folder, e.g., raw_dir / "NEU-DET"
    nested_dir = raw_dir / "NEU-DET"
    if nested_dir.exists() and nested_dir.is_dir():
        print("Detected nested NEU-DET folder, moving files up...")
        for item in nested_dir.iterdir():
            dest = raw_dir / item.name
            if dest.exists():
                if dest.is_dir():
                    import shutil
                    shutil.rmtree(dest)
                else:
                    dest.unlink()
            item.rename(dest)
        nested_dir.rmdir()
        
    # Check images and annotations exist
    images_dir = raw_dir / "IMAGES"
    annotations_dir = raw_dir / "ANNOTATIONS"
    
    if images_dir.exists() and annotations_dir.exists():
        num_images = len(list(images_dir.glob("*.jpg")))
        num_annos = len(list(annotations_dir.glob("*.xml")))
        print(f"Dataset verified successfully!")
        print(f"Found {num_images} images and {num_annos} annotation XMLs in {raw_dir}.")
    else:
        # Check if the folder names are slightly different (e.g. lowercase)
        print("Warning: Could not verify default IMAGES and ANNOTATIONS directories.")
        print(f"Contents of {raw_dir}: {[f.name for f in raw_dir.iterdir()]}")

if __name__ == "__main__":
    main()

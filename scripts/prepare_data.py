import os
import xml.etree.ElementTree as ET
import shutil
from pathlib import Path
from sklearn.model_selection import train_test_split

# Define class name to class ID mapping
CLASS_MAPPING = {
    "crazing": 0,
    "inclusion": 1,
    "patches": 2,
    "pitted_surface": 3,
    "rolled-in_scale": 4,
    "scratches": 5
}

# Mapping of file prefix to class name
PREFIX_MAPPING = {
    "cr": "crazing",
    "in": "inclusion",
    "pa": "patches",
    "ps": "pitted_surface",
    "rs": "rolled-in_scale",
    "sc": "scratches"
}

def get_class_from_filename(filename):
    filename = filename.lower()
    for class_name in CLASS_MAPPING.keys():
        if class_name in filename:
            return class_name
    return None

def parse_xml_to_yolo(xml_path, image_width=200, image_height=200):
    """
    Parses Pascal VOC XML file and returns labels in YOLO format.
    """
    labels = []
    if not os.path.exists(xml_path):
        return labels
        
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        
        # Get actual dimensions if specified in XML
        size_node = root.find("size")
        if size_node is not None:
            width_node = size_node.find("width")
            height_node = size_node.find("height")
            if width_node is not None and height_node is not None:
                image_width = int(width_node.text)
                image_height = int(height_node.text)
                
        if image_width == 0 or image_height == 0:
            image_width, image_height = 200, 200 # fallback for NEU-DET
            
        for obj in root.findall("object"):
            class_name = obj.find("name").text.strip().lower()
            # Handle slight spelling variants if any
            if class_name not in CLASS_MAPPING:
                # Try finding in mapping keys
                found = False
                for k in CLASS_MAPPING.keys():
                    if k in class_name or class_name in k:
                        class_name = k
                        found = True
                        break
                if not found:
                    continue
            
            class_id = CLASS_MAPPING[class_name]
            bndbox = obj.find("bndbox")
            
            xmin = float(bndbox.find("xmin").text)
            ymin = float(bndbox.find("ymin").text)
            xmax = float(bndbox.find("xmax").text)
            ymax = float(bndbox.find("ymax").text)
            
            # Convert to YOLO format (normalized center x, center y, width, height)
            x_center = (xmin + xmax) / (2.0 * image_width)
            y_center = (ymin + ymax) / (2.0 * image_height)
            width = (xmax - xmin) / image_width
            height = (ymax - ymin) / image_height
            
            # Clip values to [0.0, 1.0]
            x_center = max(0.0, min(1.0, x_center))
            y_center = max(0.0, min(1.0, y_center))
            width = max(0.0, min(1.0, width))
            height = max(0.0, min(1.0, height))
            
            labels.append(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
    except Exception as e:
        print(f"Error parsing XML {xml_path}: {e}")
        
    return labels

def main():
    print("=== INDUSTRIAL DEFECT DETECTION: DATA PREPARATION ===")
    
    raw_dir = Path("data/raw")
    raw_images_dir = raw_dir / "IMAGES"
    raw_annos_dir = raw_dir / "ANNOTATIONS"
    
    if not raw_images_dir.exists() or not raw_annos_dir.exists():
        print(f"Error: Raw folders not found at {raw_images_dir} or {raw_annos_dir}.")
        print("Please run scripts/download_data.py first.")
        return
        
    # Get all images
    all_images = list(raw_images_dir.glob("*.jpg"))
    print(f"Found {len(all_images)} raw images.")
    
    # Filter and group images by class for stratified splitting
    data_items = []
    for img_path in all_images:
        class_name = get_class_from_filename(img_path.name)
        if class_name:
            data_items.append((img_path, class_name))
            
    print(f"Successfully mapped {len(data_items)} images to defect classes.")
    
    # Split: 70% Train, 15% Val, 15% Test
    images_only = [item[0] for item in data_items]
    classes_only = [item[1] for item in data_items]
    
    # First split off train (70%)
    train_imgs, temp_imgs, train_cls, temp_cls = train_test_split(
        images_only, classes_only, test_size=0.30, random_state=42, stratify=classes_only
    )
    
    # Split the remaining 30% equally into val (15% total) and test (15% total)
    val_imgs, test_imgs, val_cls, test_cls = train_test_split(
        temp_imgs, temp_cls, test_size=0.50, random_state=42, stratify=temp_cls
    )
    
    print(f"Split results:")
    print(f"  Train: {len(train_imgs)} images")
    print(f"  Val:   {len(val_imgs)} images")
    print(f"  Test:  {len(test_imgs)} images")
    
    # Create target directories
    # 1. Detection format
    det_dir = Path("data/processed")
    for split in ["train", "val", "test"]:
        (det_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (det_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
        
    # 2. Classification format
    cls_dir = Path("data")
    for split in ["train", "val", "test"]:
        for class_name in CLASS_MAPPING.keys():
            (cls_dir / split / class_name).mkdir(parents=True, exist_ok=True)
            
    # Process splits
    splits = {
        "train": train_imgs,
        "val": val_imgs,
        "test": test_imgs
    }
    
    for split_name, image_paths in splits.items():
        print(f"Processing {split_name} split...")
        for img_path in image_paths:
            # 1. Copy image for detection
            det_img_dest = det_dir / "images" / split_name / img_path.name
            shutil.copy2(img_path, det_img_dest)
            
            # 2. Convert and save XML label for detection
            xml_name = img_path.stem + ".xml"
            xml_path = raw_annos_dir / xml_name
            yolo_labels = parse_xml_to_yolo(xml_path)
            
            label_dest = det_dir / "labels" / split_name / (img_path.stem + ".txt")
            with open(label_dest, "w") as f:
                f.write("\n".join(yolo_labels) + "\n")
                
            # 3. Copy image for classification
            class_name = get_class_from_filename(img_path.name)
            cls_img_dest = cls_dir / split_name / class_name / img_path.name
            shutil.copy2(img_path, cls_img_dest)
            
    # Write YOLO dataset.yaml configuration file
    dataset_yaml_content = f"""path: {det_dir.resolve()}
train: images/train
val: images/val
test: images/test

names:
  0: crazing
  1: inclusion
  2: patches
  3: pitted_surface
  4: rolled-in_scale
  5: scratches
"""
    yaml_dest = det_dir / "dataset.yaml"
    with open(yaml_dest, "w") as f:
        f.write(dataset_yaml_content)
        
    print(f"Wrote YOLO dataset configuration to {yaml_dest}")
    print("Data preparation completed successfully!")

if __name__ == "__main__":
    main()

import cv2
import numpy as np

# Premium color palette for each class (BGR format)
# Colors: Rose, Violet, Cyan, Emerald, Amber, Pink
CLASS_COLORS = {
    "crazing": (94, 63, 244),         # #F43F5E
    "inclusion": (246, 92, 139),       # #8B5CF6
    "patches": (212, 182, 6),          # #06B6D4
    "pitted_surface": (129, 185, 16),  # #10B981
    "rolled-in_scale": (11, 158, 245), # #F59E0B
    "scratches": (153, 72, 236)        # #EC4899
}

def draw_detections(image, detections, line_thickness=2):
    """
    Draws bounding boxes and label cards on the image.
    image: NumPy array (BGR)
    detections: List of dicts [{"label": str, "confidence": float, "bbox": [x1, y1, x2, y2]}]
    """
    img_draw = image.copy()
    
    for det in detections:
        label = det["label"]
        conf = det["confidence"]
        x1, y1, x2, y2 = map(int, det["bbox"])
        
        # Determine color for class
        color = CLASS_COLORS.get(label, (255, 255, 255))
        
        # Draw bounding box
        cv2.rectangle(img_draw, (x1, y1), (x2, y2), color, line_thickness)
        
        # Draw label card above bounding box
        label_text = f"{label} ({conf*100:.1f}%)"
        
        # Get text size
        (text_width, text_height), baseline = cv2.getTextSize(
            label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1
        )
        
        # Draw background rectangle for text
        cv2.rectangle(
            img_draw, 
            (x1, y1 - text_height - 6), 
            (x1 + text_width + 4, y1), 
            color, 
            -1
        )
        
        # Put text
        cv2.putText(
            img_draw, 
            label_text, 
            (x1 + 2, y1 - 4), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            0.45, 
            (255, 255, 255), 
            1, 
            cv2.LINE_AA
        )
        
    return img_draw

def create_gradcam_comparison_image(original_image, heatmap, overlay):
    """
    Combines original image, raw heatmap, and overlay into a side-by-side layout.
    """
    # Resize heatmap to match original size (in 3 channels)
    heatmap_resized = cv2.resize(heatmap, (original_image.shape[1], original_image.shape[0]))
    heatmap_bgr = np.uint8(255 * heatmap_resized)
    heatmap_bgr = cv2.applyColorMap(heatmap_bgr, cv2.COLORMAP_JET)
    
    # Check dimensions match
    assert original_image.shape == heatmap_bgr.shape == overlay.shape
    
    # Horizontal concatenation
    comparison = np.hstack((original_image, heatmap_bgr, overlay))
    
    return comparison

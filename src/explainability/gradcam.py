import cv2
import numpy as np
import torch

class GradCAM:
    """
    Grad-CAM implementation for visual explanations of CNN classifier decisions.
    Supports modern PyTorch hooks (register_full_backward_hook).
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self.forward_hook = self.target_layer.register_forward_hook(self._save_activations)
        # Using register_full_backward_hook for modern PyTorch compatibility
        self.backward_hook = self.target_layer.register_full_backward_hook(self._save_gradients)

    def _save_activations(self, module, input, output):
        self.activations = output

    def _save_gradients(self, module, grad_input, grad_output):
        # grad_output is a tuple; get the first element which corresponds to output gradients
        self.gradients = grad_output[0]

    def generate(self, input_tensor, class_idx=None):
        """
        Generates raw 2D Grad-CAM heatmap.
        input_tensor: Preprocessed tensor (1, C, H, W)
        class_idx: Specific target class index (defaults to model's predicted class if None)
        """
        self.model.zero_grad()
        
        # Forward pass
        outputs = self.model(input_tensor)
        
        if class_idx is None:
            class_idx = torch.argmax(outputs, dim=1).item()
            
        # Target score
        score = outputs[0, class_idx]
        
        # Backward pass
        score.backward(retain_graph=True)
        
        if self.gradients is None or self.activations is None:
            raise RuntimeError("Gradients or Activations were not captured by hooks. Check the target layer.")
            
        # Get tensors as numpy arrays
        gradients = self.gradients.cpu().data.numpy()[0]
        activations = self.activations.cpu().data.numpy()[0]
        
        # Global Average Pooling of gradients (weights)
        weights = np.mean(gradients, axis=(1, 2))
        
        # Weighted combination of activation maps
        cam = np.zeros(activations.shape[1:], dtype=np.float32)
        for i, w in enumerate(weights):
            cam += w * activations[i]
            
        # Apply ReLU to retain positive features contributing to target class
        cam = np.maximum(cam, 0)
        
        # Normalize between [0, 1]
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)
            
        return cam, class_idx

    def cleanup(self):
        """
        Remove hooks to avoid memory leaks.
        """
        self.forward_hook.remove()
        self.backward_hook.remove()

def apply_heatmap_overlay(original_image, heatmap, alpha=0.4):
    """
    Overlays a heat map on the original image.
    original_image: NumPy array in BGR (or RGB, returns corresponding channel layout)
    heatmap: 2D NumPy array in [0, 1] range
    """
    # Resize heatmap to match original image size
    heatmap_resized = cv2.resize(heatmap, (original_image.shape[1], original_image.shape[0]))
    
    # Scale heatmap to [0, 255] and convert to uint8
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    
    # Apply JET colormap (returns BGR)
    colored_heatmap = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    
    # OpenCV uses BGR, but check format (assuming BGR input)
    # Merging overlay
    overlay = cv2.addWeighted(original_image, 1.0 - alpha, colored_heatmap, alpha, 0)
    
    return colored_heatmap, overlay

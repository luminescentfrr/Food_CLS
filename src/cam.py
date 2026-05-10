"""
Grad-CAM visualization for Food-101 classification
"""
import os
import yaml
import argparse
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from PIL import Image
import numpy as np
import cv2
import matplotlib.pyplot as plt

from datasets.food101 import Food101Dataset, get_transforms
from models.backbones import build_backbone


class GradCAM:
    """Grad-CAM implementation"""
    
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self.hook_layers()
    
    def hook_layers(self):
        """Register forward and backward hooks"""
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0]
        
        def forward_hook(module, input, output):
            self.activations = output
        
        # Find target layer
        target_layer = self._find_layer(self.model, self.target_layer)
        
        # If layer not found and not already trying 'last', fallback to automatic detection
        if target_layer is None:
            if self.target_layer != 'last' and self.target_layer != 'last_conv':
                print(f'Warning: Target layer "{self.target_layer}" not found. Trying automatic detection...')
                target_layer = self._find_last_layer(self.model)
                if target_layer is None:
                    # List available layers for debugging
                    print('\nAvailable layer names (first 20):')
                    all_modules = list(self.model.named_modules())
                    for i, (name, _) in enumerate(all_modules):
                        if i < 20:
                            print(f'  {name}')
                        else:
                            print(f'  ... (total {len(all_modules)} layers)')
                            break
                    raise ValueError(f'Target layer "{self.target_layer}" not found and automatic detection failed')
            else:
                raise ValueError(f'Could not find target layer (automatic detection failed)')
        
        target_layer.register_forward_hook(forward_hook)
        target_layer.register_full_backward_hook(backward_hook)
    
    def _find_layer(self, module, layer_name):
        """Find layer by name"""
        # Special case: find last layer automatically
        if layer_name == 'last' or layer_name == 'last_conv':
            return self._find_last_layer(module)
        
        for name, layer in module.named_modules():
            if name == layer_name or layer_name in name:
                return layer
        return None
    
    def _find_last_layer(self, module):
        """Automatically find the last convolutional/feature layer before classifier"""
        # Common patterns for different model architectures
        # Try to find features/backbone module first
        features_module = None
        
        # Check for common feature module names (order matters - check timm models first)
        if hasattr(module, 'blocks'):  # EfficientNet from timm
            features_module = module.blocks
        elif hasattr(module, 'stages'):  # ConvNeXt, some architectures
            features_module = module.stages
        elif hasattr(module, 'features'):  # MobileNet, torchvision EfficientNet
            features_module = module.features
        elif hasattr(module, 'layer4'):  # ResNet
            features_module = module.layer4
        
        if features_module is not None:
            # Find the last submodule in features
            if isinstance(features_module, torch.nn.Sequential):
                # Return the last module in Sequential
                return features_module[-1]
            elif isinstance(features_module, torch.nn.ModuleList):
                # Return the last module in ModuleList
                return features_module[-1]
            else:
                # Get all submodules and return the last one
                submodules = list(features_module.children())
                if submodules:
                    return submodules[-1]
        
        # Fallback: find the last convolutional layer in the entire model
        # (excluding classifier/head/fc)
        last_conv = None
        for name, layer in module.named_modules():
            # Skip classifier/head/fc layers
            if 'classifier' in name or 'head' in name or 'fc' in name:
                continue
            # Check if it's a convolutional layer or a module containing conv layers
            if isinstance(layer, (torch.nn.Conv2d, torch.nn.ConvTranspose2d)):
                last_conv = layer
            elif isinstance(layer, torch.nn.Sequential) or isinstance(layer, torch.nn.ModuleList):
                # Check if this module contains conv layers
                for sublayer in layer.modules():
                    if isinstance(sublayer, (torch.nn.Conv2d, torch.nn.ConvTranspose2d)):
                        last_conv = layer
                        break
        
        if last_conv is not None:
            return last_conv
        
        # Last resort: return the last non-classifier module
        all_modules = list(module.named_modules())
        for name, layer in reversed(all_modules):
            if 'classifier' not in name and 'head' not in name and 'fc' not in name:
                if name:  # Skip empty name (root module)
                    return layer
        
        raise ValueError('Could not find a suitable target layer for Grad-CAM')
    
    def generate_cam(self, input_tensor, class_idx=None):
        """Generate Grad-CAM heatmap"""
        self.model.eval()
        
        # Forward pass
        output = self.model(input_tensor)
        
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()
        
        # Backward pass
        self.model.zero_grad()
        score = output[0, class_idx]  # Get score for the specific class
        score.backward()
        
        # Get gradients and activations
        gradients = self.gradients[0].cpu().data.numpy()
        activations = self.activations[0].cpu().data.numpy()
        
        # Handle different activation shapes
        # Gradients shape: [C, H, W] or [B, C, H, W]
        # Activations shape: [C, H, W] or [B, C, H, W]
        if len(gradients.shape) == 4:
            gradients = gradients[0]  # Remove batch dimension
        if len(activations.shape) == 4:
            activations = activations[0]  # Remove batch dimension
        
        # Calculate weights (global average pooling of gradients)
        weights = np.mean(gradients, axis=(1, 2))  # [C]
        
        # Generate CAM
        cam = np.zeros(activations.shape[1:], dtype=np.float32)
        for i, w in enumerate(weights):
            cam += w * activations[i]
        
        # Apply ReLU
        cam = np.maximum(cam, 0)
        
        # Normalize
        cam = cam / (cam.max() + 1e-8)
        
        return cam, output


def visualize_cam(image, cam, pred_class, true_class, class_name, save_path):
    """Visualize Grad-CAM result - only save overlay"""
    # Resize CAM to image size using high-quality interpolation
    # Use INTER_CUBIC for better quality when upsampling (better than INTER_LINEAR)
    # INTER_LANCZOS4 is even better but slower, INTER_CUBIC is a good balance
    cam_resized = cv2.resize(cam, (image.width, image.height), interpolation=cv2.INTER_CUBIC)
    cam_resized = np.uint8(255 * cam_resized)
    heatmap = cv2.applyColorMap(cam_resized, cv2.COLORMAP_JET)
    
    # Convert PIL image to numpy
    img_array = np.array(image)
    
    # Overlay heatmap
    overlay = cv2.addWeighted(img_array, 0.6, heatmap, 0.4, 0)
    
    # Save only overlay image
    overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
    overlay_pil = Image.fromarray(overlay_rgb)
    overlay_pil.save(save_path, dpi=(300, 300))


def main():
    parser = argparse.ArgumentParser(description='Grad-CAM Visualization for Food-101')
    parser.add_argument('--config', type=str, default='configs/food101_mobilenet.yaml',
                        help='Path to config file')
    parser.add_argument('--checkpoint', type=str, default=r'E:/InceptionNext/food101_cls/src/best.pth',
                        help='Path to checkpoint file')
    parser.add_argument('--target-layer', type=str, default=None,
                       help='Target layer for Grad-CAM (default: "last" for automatic detection)')
    # Removed --num-samples: we only process first image from first 3 classes
    parser.add_argument('--save-dir', type=str, default='E:/InceptionNext/food101_cls/results/mobilenet_v2/cam_results_1',
                        help='Directory to save results')
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Build model
    print('Building model...')
    model = build_backbone(
        backbone_name=config['model']['backbone'],
        num_classes=config['data']['num_classes'],
        pretrained=False,
        dropout=config['model'].get('dropout', 0.2)
    )
    model = model.to(device)
    
    # Load checkpoint
    print(f'Loading checkpoint from {args.checkpoint}...')
    checkpoint = torch.load(args.checkpoint, map_location=device)
    
    # Support both regular training and CrossKD training checkpoints
    if 'student_model_state_dict' in checkpoint:
        # CrossKD training checkpoint
        print('Detected CrossKD checkpoint format (student_model_state_dict)')
        model.load_state_dict(checkpoint['student_model_state_dict'])
    elif 'model_state_dict' in checkpoint:
        # Regular training checkpoint
        print('Detected regular training checkpoint format (model_state_dict)')
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        raise KeyError(
            'Checkpoint must contain either "model_state_dict" or "student_model_state_dict". '
            f'Available keys: {list(checkpoint.keys())}'
        )
    
    # Determine target layer (default to 'last' for automatic detection)
    target_layer = args.target_layer or config.get('cam', {}).get('target_layer', 'last')
    
    # Initialize Grad-CAM
    print(f'Initializing Grad-CAM with target layer: {target_layer}')
    grad_cam = GradCAM(model, target_layer)
    
    # Data loader
    print('Loading test dataset...')
    val_transform = get_transforms(config, split='val')
    dataset = Food101Dataset(
        root_dir=config['data']['root'],
        split='test',
        transform=None  # We'll apply transform manually
    )
    
    # Get class names
    class_names = [dataset.get_class_name(i) for i in range(config['data']['num_classes'])]
    
    # Create save directory
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Find first image from first 3 classes (class 0, 1, 2)
    print('Finding first image from first 3 classes...')
    selected_indices = []
    found_classes = set()
    
    for i, (image_path, label) in enumerate(dataset.samples):
        if label < 3 and label not in found_classes:
            selected_indices.append((i, label))
            found_classes.add(label)
            if len(found_classes) == 3:
                break
    
    if len(selected_indices) < 3:
        print(f'Warning: Only found {len(selected_indices)} classes')
    
    # Process selected samples
    print(f'Processing {len(selected_indices)} samples (first image from classes 0, 1, 2)...')
    for idx, (sample_idx, label) in enumerate(selected_indices):
        # Get sample
        image_path, label = dataset.samples[sample_idx]
        image = Image.open(image_path).convert('RGB')
        
        # Transform
        input_tensor = val_transform(image).unsqueeze(0).to(device)
        
        # Generate CAM
        cam, output = grad_cam.generate_cam(input_tensor)
        pred_class = output.argmax(dim=1).item()
        
        # Visualize (only overlay)
        save_path = os.path.join(args.save_dir, f'class_{label:02d}_{class_names[label]}.png')
        visualize_cam(image, cam, pred_class, label, class_names, save_path)
        
        print(f'Class {label} ({class_names[label]}): '
              f'True={class_names[label]}, Pred={class_names[pred_class]}')
    
    print(f'\nResults saved to {args.save_dir}')


if __name__ == '__main__':
    main()


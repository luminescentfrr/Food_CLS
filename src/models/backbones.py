"""
Backbone Models for Food-101 Classification
Supports: EfficientNet, MobileNet, ViT, ConvNeXt, InceptionNeXt
"""
import torch
import torch.nn as nn
import torchvision.models as models
from timm import create_model
import warnings
import os
# Import network-related exceptions
try:
    from huggingface_hub.errors import LocalEntryNotFoundError
    from requests.exceptions import ConnectTimeout, ConnectionError as RequestsConnectionError
    NETWORK_ERRORS = (LocalEntryNotFoundError, ConnectTimeout, RequestsConnectionError, TimeoutError, OSError)
except ImportError:
    NETWORK_ERRORS = (TimeoutError, OSError, ConnectionError)


def load_local_weights(model, weight_path, num_classes=101):
    """
    Load pretrained weights from local file and modify classifier head
    
    Args:
        model: Model instance
        weight_path: Path to local weight file (.pth or .pth.tar)
        num_classes: Target number of classes (default: 101 for Food-101)
    
    Returns:
        model: Model with loaded weights (classifier head modified)
    """
    if not os.path.exists(weight_path):
        raise FileNotFoundError(f'Weight file not found: {weight_path}')
    
    print(f'Loading weights from local file: {weight_path}')
    checkpoint = torch.load(weight_path, map_location='cpu')
    
    # Handle different checkpoint formats
    if isinstance(checkpoint, dict):
        # Check if it's a state_dict or a checkpoint dict
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        elif 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint
    
    # Remove classifier/head keys that have wrong number of classes
    # Original ImageNet models have 1000 classes
    keys_to_remove = []
    for key in state_dict.keys():
        if 'classifier' in key or 'head' in key or 'fc' in key:
            # Check if this is the final classification layer
            if 'weight' in key or 'bias' in key:
                weight_shape = state_dict[key].shape
                # If it's the output layer (usually last dimension is 1000)
                if len(weight_shape) > 0 and weight_shape[0] == 1000:
                    keys_to_remove.append(key)
    
    for key in keys_to_remove:
        del state_dict[key]
        print(f'  Removed {key} (1000 classes -> {num_classes} classes)')
    
    # Load weights (strict=False to allow missing classifier keys)
    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
    
    if missing_keys:
        print(f'  Missing keys (will use random init): {len(missing_keys)}')
    if unexpected_keys:
        print(f'  Unexpected keys (ignored): {len(unexpected_keys)}')
    
    # Modify classifier head for target number of classes
    # Different models have different classifier head names
    if hasattr(model, 'classifier'):
        if isinstance(model.classifier, nn.Sequential):
            # Find the last linear layer
            for i in range(len(model.classifier) - 1, -1, -1):
                if isinstance(model.classifier[i], nn.Linear):
                    in_features = model.classifier[i].in_features
                    model.classifier[i] = nn.Linear(in_features, num_classes)
                    print(f'  Modified classifier[{i}] to {num_classes} classes')
                    break
        elif isinstance(model.classifier, nn.Linear):
            in_features = model.classifier.in_features
            model.classifier = nn.Linear(in_features, num_classes)
            print(f'  Modified classifier to {num_classes} classes')
    elif hasattr(model, 'head'):
        if isinstance(model.head, nn.Linear):
            in_features = model.head.in_features
            model.head = nn.Linear(in_features, num_classes)
            print(f'  Modified head to {num_classes} classes')
        elif isinstance(model.head, nn.Sequential):
            for i in range(len(model.head) - 1, -1, -1):
                if isinstance(model.head[i], nn.Linear):
                    in_features = model.head[i].in_features
                    model.head[i] = nn.Linear(in_features, num_classes)
                    print(f'  Modified head[{i}] to {num_classes} classes')
                    break
    elif hasattr(model, 'fc'):
        if isinstance(model.fc, nn.Linear):
            in_features = model.fc.in_features
            model.fc = nn.Linear(in_features, num_classes)
            print(f'  Modified fc to {num_classes} classes')
    
    print(f'  ✓ Successfully loaded weights and modified to {num_classes} classes')
    return model


def get_efficientnet(num_classes=101, pretrained=True, model_name='efficientnet_b1', pretrained_path=None):
    """
    Get EfficientNet model
    
    Args:
        num_classes: Number of classes
        pretrained: Use pretrained weights (from network or local file)
        model_name: Model variant (b0-b7, default: b1-small)
        pretrained_path: Path to local pretrained weight file (.pth or .pth.tar)
    
    Returns:
        model: EfficientNet model
    """
    # Create model without pretrained weights first
    try:
        model = create_model(model_name, pretrained=False, num_classes=num_classes)
    except Exception:
        # Fallback to torchvision (only supports b0)
        if model_name == 'efficientnet_b0':
            model = models.efficientnet_b0(pretrained=False)
            model.classifier = nn.Sequential(
                nn.Dropout(p=0.2, inplace=True),
                nn.Linear(model.classifier[1].in_features, num_classes)
            )
        else:
            raise ValueError(f'Unsupported EfficientNet variant: {model_name}. '
                           f'Only efficientnet_b0 is supported in torchvision fallback.')
        return model
    
    # Load weights from local file if provided
    if pretrained_path:
        print(f'Loading EfficientNet weights from local file: {pretrained_path}')
        model = load_local_weights(model, pretrained_path, num_classes)
        print(f'  ✓ Successfully loaded weights from local file: {pretrained_path}')
        return model
    
    # Try to load from network if pretrained=True
    if pretrained:
        try:
            model = create_model(model_name, pretrained=True, num_classes=num_classes)
            return model
        except NETWORK_ERRORS as e:
            warnings.warn(f'Failed to download pretrained weights for {model_name} due to network error: {e}. '
                         f'Using model without pretrained weights.', UserWarning)
        except Exception as e:
            warnings.warn(f'Failed to load pretrained {model_name}: {e}. Using model without pretrained weights.', UserWarning)
    
    return model


def get_mobilenet(num_classes=101, pretrained=True, model_name='mobilenet_v2', pretrained_path=None):
    """
    Get MobileNet model
    
    Args:
        num_classes: Number of classes
        pretrained: Use pretrained weights (from network or local file)
        model_name: Model variant
        pretrained_path: Path to local pretrained weight file (.pth or .pth.tar)
    
    Returns:
        model: MobileNet model
    """
    if model_name == 'mobilenet_v2':
        # Create model without pretrained weights first
        model = models.mobilenet_v2(pretrained=False)
        model.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(model.last_channel, num_classes)
        )
        
        # Load weights from local file if provided
        if pretrained_path:
            model = load_local_weights(model, pretrained_path, num_classes)
            print(f'  Loaded weights from local file: {pretrained_path}')
            return model
        
        # Try to load from network if pretrained=True
        if pretrained:
            try:
                pretrained_model = models.mobilenet_v2(pretrained=True)
                # Get pretrained state dict
                pretrained_state_dict = pretrained_model.state_dict()
                # Filter out classifier linear layer weights (classifier.1.weight and classifier.1.bias)
                # to avoid size mismatch errors (1000 classes vs 101 classes)
                filtered_state_dict = {}
                for key, value in pretrained_state_dict.items():
                    # Skip classifier.1.weight and classifier.1.bias (they have wrong number of classes)
                    # Keep classifier.0 (Dropout) and all backbone weights
                    if not (key == 'classifier.1.weight' or key == 'classifier.1.bias'):
                        filtered_state_dict[key] = value
                
                # Load filtered weights (backbone only, excluding classifier)
                model.load_state_dict(filtered_state_dict, strict=False)
                # Re-apply classifier for correct num_classes
                model.classifier = nn.Sequential(
                    nn.Dropout(0.2),
                    nn.Linear(model.last_channel, num_classes)
                )
                print(f'  ✓ Loaded pretrained MobileNet-V2 backbone weights (ImageNet)')
            except Exception as e:
                warnings.warn(f'Failed to load pretrained MobileNet-V2: {e}. Using model without pretrained weights.', UserWarning)
    else:
        raise ValueError(f'Unsupported MobileNet variant: {model_name}')
    
    return model


def get_resnet(num_classes=101, pretrained=True, model_name='resnet50', pretrained_path=None):
    """
    Get ResNet model
    
    Args:
        num_classes: Number of classes
        pretrained: Use pretrained weights (from network or local file)
        model_name: Model variant (resnet18, resnet34, resnet50, resnet101, resnet152)
        pretrained_path: Path to local pretrained weight file (.pth or .pth.tar)
    
    Returns:
        model: ResNet model
    """
    # Map model names to torchvision models
    resnet_models = {
        'resnet18': models.resnet18,
        'resnet34': models.resnet34,
        'resnet50': models.resnet50,
        'resnet101': models.resnet101,
        'resnet152': models.resnet152,
    }
    
    if model_name not in resnet_models:
        raise ValueError(f'Unsupported ResNet variant: {model_name}. '
                        f'Supported: {list(resnet_models.keys())}')
    
    # Create model without pretrained weights first
    model = resnet_models[model_name](pretrained=False)
    # Modify classifier head
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    
    # Load weights from local file if provided
    if pretrained_path:
        model = load_local_weights(model, pretrained_path, num_classes)
        print(f'  Loaded weights from local file: {pretrained_path}')
        return model
    
    # Try to load from network if pretrained=True
    if pretrained:
        try:
            pretrained_model = resnet_models[model_name](pretrained=True)
            # Copy backbone weights (excluding fc)
            model.load_state_dict(pretrained_model.state_dict(), strict=False)
            # Re-apply fc for correct num_classes
            model.fc = nn.Linear(model.fc.in_features, num_classes)
        except Exception as e:
            warnings.warn(f'Failed to load pretrained {model_name}: {e}. Using model without pretrained weights.', UserWarning)
    
    return model


def get_vit(num_classes=101, pretrained=True, model_name='vit_small_patch16_224', pretrained_path=None):
    """
    Get Vision Transformer model
    
    Args:
        num_classes: Number of classes
        pretrained: Use pretrained weights (from network or local file)
        model_name: Model variant (default: small)
        pretrained_path: Path to local pretrained weight file (.pth or .pth.tar)
    
    Returns:
        model: ViT model
    """
    # Create model without pretrained weights first
    model = create_model(model_name, pretrained=False, num_classes=num_classes)
    
    # Load weights from local file if provided
    if pretrained_path:
        model = load_local_weights(model, pretrained_path, num_classes)
        return model
    
    # Try to load from network if pretrained=True
    if pretrained:
        try:
            model = create_model(model_name, pretrained=True, num_classes=num_classes)
            return model
        except NETWORK_ERRORS as e:
            warnings.warn(f'Failed to download pretrained weights for {model_name} due to network error: {e}. '
                         f'Using model without pretrained weights.', UserWarning)
        except Exception as e:
            warnings.warn(f'Failed to load pretrained {model_name}: {e}. Using model without pretrained weights.', UserWarning)
    
    return model


def get_convnext(num_classes=101, pretrained=True, model_name='convnext_small', pretrained_path=None):
    """
    Get ConvNeXt model
    
    Args:
        num_classes: Number of classes
        pretrained: Use pretrained weights (from network or local file)
        model_name: Model variant (default: small)
        pretrained_path: Path to local pretrained weight file (.pth or .pth.tar)
    
    Returns:
        model: ConvNeXt model
    """
    # Create model without pretrained weights first
    model = create_model(model_name, pretrained=False, num_classes=num_classes)
    
    # Load weights from local file if provided
    if pretrained_path:
        model = load_local_weights(model, pretrained_path, num_classes)
        return model
    
    # Try to load from network if pretrained=True
    if pretrained:
        try:
            model = create_model(model_name, pretrained=True, num_classes=num_classes)
            return model
        except NETWORK_ERRORS as e:
            warnings.warn(f'Failed to download pretrained weights for {model_name} due to network error: {e}. '
                         f'Using model without pretrained weights.', UserWarning)
        except Exception as e:
            warnings.warn(f'Failed to load pretrained {model_name}: {e}. Using model without pretrained weights.', UserWarning)
    
    return model


def get_inceptionnext(num_classes=101, pretrained=True, model_name='inception_next_small', pretrained_path=None):
    """
    Get InceptionNeXt model
    
    Args:
        num_classes: Number of classes
        pretrained: Use pretrained weights (from network or local file)
        model_name: Model variant (default: small)
        pretrained_path: Path to local pretrained weight file (.pth or .pth.tar)
    
    Returns:
        model: InceptionNeXt model
    """
    # Create model without pretrained weights first
    model = create_model(model_name, pretrained=False, num_classes=num_classes)
    
    # Load weights from local file if provided
    if pretrained_path:
        print(f'Loading InceptionNeXt weights from local file: {pretrained_path}')
        model = load_local_weights(model, pretrained_path, num_classes)
        print(f'  ✓ Successfully loaded weights from local file: {pretrained_path}')
        return model
    
    # Try to load from network if pretrained=True
    if pretrained:
        try:
            model = create_model(model_name, pretrained=True, num_classes=num_classes)
            return model
        except NETWORK_ERRORS as e:
            warnings.warn(f'Failed to download pretrained weights for {model_name} due to network error: {e}. '
                         f'Using model without pretrained weights.', UserWarning)
        except Exception as e:
            warnings.warn(f'Failed to load pretrained {model_name}: {e}. Using model without pretrained weights.', UserWarning)
    
    return model


def build_backbone(backbone_name, num_classes=101, pretrained=True, dropout=0.2, pretrained_path=None):
    """
    Build backbone model by name (all models default to small variant)
    
    Args:
        backbone_name: Name of backbone (efficientnet_b1, mobilenet_v2, vit_small, convnext_small, inception_next_small)
        num_classes: Number of classes
        pretrained: Use pretrained weights (from network or local file)
        dropout: Dropout rate
        pretrained_path: Path to local pretrained weight file (.pth or .pth.tar)
                       If provided, will load from local file instead of downloading
    
    Returns:
        model: Backbone model
    """
    backbone_name = backbone_name.lower()
    
    if 'efficientnet' in backbone_name:
        # Default to b1 (small) if not specified
        if backbone_name == 'efficientnet' or backbone_name == 'efficientnet_small':
            model_name = 'efficientnet_b1'
        else:
            model_name = backbone_name
        model = get_efficientnet(num_classes, pretrained, model_name, pretrained_path)
    elif 'mobilenet' in backbone_name:
        # MobileNet v2 is already the small version
        model = get_mobilenet(num_classes, pretrained, backbone_name, pretrained_path)
    elif 'resnet' in backbone_name:
        # Map common names to torchvision names, default to resnet50
        if backbone_name == 'resnet' or backbone_name == 'resnet_small':
            model_name = 'resnet50'
        elif backbone_name in ['resnet18', 'resnet34', 'resnet50', 'resnet101', 'resnet152']:
            model_name = backbone_name
        else:
            model_name = 'resnet50'  # Default
        model = get_resnet(num_classes, pretrained, model_name, pretrained_path)
    elif 'vit' in backbone_name or 'vision_transformer' in backbone_name:
        # Map common names to timm names, default to small
        if backbone_name == 'vit' or backbone_name == 'vit_small':
            model_name = 'vit_small_patch16_224'
        elif backbone_name == 'vit_base':
            model_name = 'vit_base_patch16_224'
        elif backbone_name == 'vit_large':
            model_name = 'vit_large_patch16_224'
        else:
            model_name = backbone_name
        model = get_vit(num_classes, pretrained, model_name, pretrained_path)
    elif 'convnext' in backbone_name:
        # Map common names to timm names, default to small
        if backbone_name == 'convnext' or backbone_name == 'convnext_small':
            model_name = 'convnext_small'
        elif backbone_name == 'convnext_tiny':
            model_name = 'convnext_tiny'
        elif backbone_name == 'convnext_base':
            model_name = 'convnext_base'
        else:
            model_name = backbone_name
        model = get_convnext(num_classes, pretrained, model_name, pretrained_path)
    elif 'inceptionnext' in backbone_name or 'inception_next' in backbone_name:
        # Map common names to timm names, default to small
        if backbone_name == 'inceptionnext' or backbone_name == 'inception_next' or backbone_name == 'inceptionnext_small' or backbone_name == 'inception_next_small':
            model_name = 'inception_next_small'
        elif backbone_name == 'inceptionnext_base' or backbone_name == 'inception_next_base':
            model_name = 'inception_next_base'
        else:
            model_name = backbone_name.replace('inceptionnext', 'inception_next')
        model = get_inceptionnext(num_classes, pretrained, model_name, pretrained_path)
    else:
        raise ValueError(f'Unsupported backbone: {backbone_name}')
    
    # Apply dropout if model supports it
    if hasattr(model, 'classifier') and isinstance(model.classifier, nn.Sequential):
        for module in model.classifier:
            if isinstance(module, nn.Dropout):
                module.p = dropout
    
    return model


if __name__ == '__main__':
    # Test backbones (all small versions)
    print('Testing EfficientNet-B1 (small)...')
    model = build_backbone('efficientnet_b1', num_classes=101)
    print(f'Model: {type(model)}')
    print(f'Parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M')
    
    print('\nTesting MobileNet-V2...')
    model = build_backbone('mobilenet_v2', num_classes=101)
    print(f'Model: {type(model)}')
    print(f'Parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M')
    
    print('\nTesting ViT-Small...')
    model = build_backbone('vit_small', num_classes=101)
    print(f'Model: {type(model)}')
    print(f'Parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M')
    
    print('\nTesting ConvNeXt-Small...')
    model = build_backbone('convnext_small', num_classes=101)
    print(f'Model: {type(model)}')
    print(f'Parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M')
    
    print('\nTesting InceptionNeXt-Small...')
    model = build_backbone('inception_next_small', num_classes=101)
    print(f'Model: {type(model)}')
    print(f'Parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M')


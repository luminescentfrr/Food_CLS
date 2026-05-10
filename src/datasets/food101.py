"""
Food-101 Dataset Implementation
"""
import os
import json
import warnings
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class Food101Dataset(Dataset):
    """
    Food-101 Dataset
    
    Dataset structure:
        images/
            <class_name>/
                <image_id>.jpg
        meta/
            train.txt  # Format: class_name/image_id
            test.txt
    """
    
    def __init__(self, root_dir, split='train', transform=None):
        """
        Args:
            root_dir: Root directory of food-101 dataset
            split: 'train' or 'test'
            transform: Optional transform to be applied on a sample
        """
        self.root_dir = root_dir
        self.split = split
        self.transform = transform
        
        # Load image paths and labels
        meta_file = os.path.join(root_dir, 'meta', f'{split}.txt')
        self.samples = []
        self.class_to_idx = {}
        self.idx_to_class = {}
        
        # Load class names
        classes_file = os.path.join(root_dir, 'meta', 'classes.txt')
        with open(classes_file, 'r') as f:
            classes = [line.strip() for line in f.readlines()]
        
        # Create class mapping
        for idx, class_name in enumerate(classes):
            self.class_to_idx[class_name] = idx
            self.idx_to_class[idx] = class_name
        
        # Load image paths
        with open(meta_file, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    class_name, image_id = line.split('/')
                    image_path = os.path.join(root_dir, 'images', class_name, f'{image_id}.jpg')
                    if os.path.exists(image_path):
                        label = self.class_to_idx[class_name]
                        self.samples.append((image_path, label))
        
        print(f'Loaded {len(self.samples)} {split} samples from {len(classes)} classes')
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        image_path, label = self.samples[idx]
        
        # Load image
        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            print(f'Error loading image {image_path}: {e}')
            # Return a black image as fallback
            image = Image.new('RGB', (224, 224), (0, 0, 0))
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        return image, label
    
    def get_class_name(self, idx):
        """Get class name by index"""
        return self.idx_to_class.get(idx, 'unknown')


def get_transforms(config, split='train'):
    """
    Get data transforms based on config
    
    Args:
        config: Configuration dict with augmentation settings
        split: 'train' or 'val'
    
    Returns:
        transform: torchvision transforms
    """
    aug_config = config['augmentation'][split]
    normalize = aug_config['normalize']
    
    if split == 'train':
        transform_list = []
        
        if aug_config.get('random_resized_crop', False):
            transform_list.append(transforms.RandomResizedCrop(
                config['data']['image_size'],
                scale=(0.8, 1.0)
            ))
        else:
            transform_list.append(transforms.Resize(256))
            transform_list.append(transforms.RandomCrop(config['data']['image_size']))
        
        if aug_config.get('random_horizontal_flip', False):
            transform_list.append(transforms.RandomHorizontalFlip())
        
        if 'color_jitter' in aug_config:
            cj = aug_config['color_jitter']
            # Clamp all ColorJitter parameters to valid ranges
            # brightness, contrast, saturation: non-negative values
            # hue: Disabled due to overflow bug in some torchvision versions
            brightness = max(0.0, cj.get('brightness', 0))
            contrast = max(0.0, cj.get('contrast', 0))
            saturation = max(0.0, cj.get('saturation', 0))
            hue_raw = cj.get('hue', 0)
            
            # Disable hue to avoid overflow error in ColorJitter
            # This is a known issue in some torchvision versions
            if hue_raw > 0:
                warnings.warn(f'Hue adjustment ({hue_raw}) is disabled due to potential overflow issues '
                            f'in ColorJitter. Using brightness, contrast, and saturation only.')
            
            # Only add ColorJitter if at least one parameter is non-zero
            if brightness > 0 or contrast > 0 or saturation > 0:
                transform_list.append(transforms.ColorJitter(
                    brightness=brightness,
                    contrast=contrast,
                    saturation=saturation,
                    hue=0  # Always set to 0 to avoid overflow bug
                ))
        
        transform_list.append(transforms.ToTensor())
        transform_list.append(transforms.Normalize(
            mean=normalize['mean'],
            std=normalize['std']
        ))
        
    else:  # val/test
        transform_list = [
            transforms.Resize(aug_config.get('resize', 256)),
            transforms.CenterCrop(aug_config.get('center_crop', 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=normalize['mean'],
                std=normalize['std']
            )
        ]
    
    return transforms.Compose(transform_list)


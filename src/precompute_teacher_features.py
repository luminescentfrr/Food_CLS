"""
Precompute Teacher Logits Script for CrossKD Knowledge Distillation
Precomputes CLIP teacher logits for training and validation sets to speed up CrossKD training
"""
import os

# Set Hugging Face cache directory to E drive BEFORE importing open_clip
# This must be done before any huggingface_hub imports
default_cache_dir = '/home/user/公共的/FoodCLS/.cache/huggingface'
os.environ['HF_HOME'] = default_cache_dir
os.environ['HUGGINGFACE_HUB_CACHE'] = os.path.join(default_cache_dir, 'hub')
os.makedirs(default_cache_dir, exist_ok=True)
os.makedirs(os.path.join(default_cache_dir, 'hub'), exist_ok=True)

# Now safe to import open_clip
import argparse
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import pickle
from datetime import datetime

import open_clip

from datasets.food101 import Food101Dataset
from eval_zeroshot import load_clip_model, load_prompts, encode_text_prompts
from PIL import Image


def precompute_teacher_logits(teacher_model, teacher_preprocess, text_features, dataset, device, batch_size=1, logger=None):
    """
    Precompute CLIP teacher logits for all images in dataset
    
    Args:
        teacher_model: CLIP teacher model (frozen)
        teacher_preprocess: CLIP preprocessing function
        text_features: Precomputed text features tensor [101, feature_dim]
        dataset: Dataset instance
        device: Device
        batch_size: Batch size for processing (default: 1 for sequential processing)
        logger: Logger instance (optional)
    
    Returns:
        teacher_logits_dict: Dictionary mapping sample index to CLIP logits [101]
    """
    teacher_model.eval()
    teacher_logits_dict = {}
    
    if logger:
        logger.log(f'Precomputing CLIP logits for {len(dataset)} images...')
    else:
        print(f'Precomputing CLIP logits for {len(dataset)} images...')
    
    with torch.no_grad():
        for idx in tqdm(range(len(dataset)), desc='Precomputing logits'):
            image, _ = dataset[idx]
            
            # Apply CLIP preprocessing
            if isinstance(image, Image.Image):
                image_tensor = teacher_preprocess(image).unsqueeze(0).to(device)
            else:
                image_tensor = image.unsqueeze(0).to(device)
            
            # Extract CLIP image features
            image_features = teacher_model.encode_image(image_tensor)
            image_features = F.normalize(image_features, p=2, dim=1)
            
            # Compute logits via similarity with text features
            logits = image_features @ text_features.T  # [1, 101]
            logits = logits * 100.0  # Temperature scaling
            
            # Store logits (move to CPU to save GPU memory)
            # Squeeze batch dimension to save as [101] instead of [1, 101]
            teacher_logits_dict[idx] = logits.cpu().squeeze(0)  # [101]
    
    if logger:
        logger.log(f'✓ Precomputed CLIP logits for {len(teacher_logits_dict)} images')
    else:
        print(f'✓ Precomputed CLIP logits for {len(teacher_logits_dict)} images')
    
    return teacher_logits_dict


def save_logits(logits_dict, save_path):
    """
    Save precomputed logits to disk
    
    Args:
        logits_dict: Dictionary mapping index to logits
        save_path: Path to save the logits file
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'wb') as f:
        pickle.dump(logits_dict, f)
    print(f'✓ Saved logits to {save_path}')
    print(f'  Total logits: {len(logits_dict)}')
    if len(logits_dict) > 0:
        sample_logit = list(logits_dict.values())[0]
        print(f'  Logit shape: {sample_logit.shape}')


def load_logits(load_path):
    """
    Load precomputed logits from disk
    
    Args:
        load_path: Path to load the logits file
    
    Returns:
        logits_dict: Dictionary mapping index to logits
    """
    with open(load_path, 'rb') as f:
        logits_dict = pickle.load(f)
    print(f'✓ Loaded logits from {load_path}')
    print(f'  Total logits: {len(logits_dict)}')
    if len(logits_dict) > 0:
        sample_logit = list(logits_dict.values())[0]
        print(f'  Logit shape: {sample_logit.shape}')
    return logits_dict


def main():
    parser = argparse.ArgumentParser(description='Precompute CLIP Teacher Logits for CrossKD Knowledge Distillation')
    
    # Data related arguments
    parser.add_argument('--data-root', type=str, 
                       default='/home/user/公共的/FoodCLS/data/food-101',
                       help='Root directory of food-101 dataset')
    
    # Teacher model arguments
    parser.add_argument('--teacher-model-name', type=str, default='ViT-H-14',
                       help='CLIP teacher model name')
    parser.add_argument('--teacher-pretrained', type=str, default='laion2b_s32b_b79k',
                       help='CLIP teacher pretrained weights name')
    parser.add_argument('--prompts-csv', type=str,
                       default='/home/user/公共的/FoodCLS/data/food-101/food_prompts.csv',
                       help='Path to prompts CSV file')
    
    # Output arguments
    parser.add_argument('--output-dir', type=str,
                       default='/home/user/公共的/FoodCLS/data/teacher_logits',
                       help='Directory to save precomputed logits')
    parser.add_argument('--train-logits-file', type=str, default='train_logits.pkl',
                       help='Filename for training set logits')
    parser.add_argument('--val-logits-file', type=str, default='val_logits.pkl',
                       help='Filename for validation set logits')
    
    # Processing arguments
    parser.add_argument('--split', type=str, choices=['train', 'test', 'both'], default='both',
                       help='Which split to precompute (train, test, or both)')
    parser.add_argument('--batch-size', type=int, default=1,
                       help='Batch size for processing (default: 1 for sequential)')
    parser.add_argument('--text-batch-size', type=int, default=32,
                       help='Batch size for text encoding (default: 32)')
    
    # Other arguments
    parser.add_argument('--device', type=str, default=None,
                       help='Device to use (cuda or cpu), auto-detect if None')
    parser.add_argument('--overwrite', action='store_true',
                       help='Overwrite existing logits files')
    
    args = parser.parse_args()
    
    # Set device
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print('='*80)
    print('Teacher Logits Precomputation')
    print('='*80)
    print(f'Using device: {device}')
    print(f'Teacher Model: {args.teacher_model_name} ({args.teacher_pretrained})')
    print(f'Data Root: {args.data_root}')
    print(f'Output Directory: {args.output_dir}')
    print(f'Split: {args.split}')
    print('='*80)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load CLIP teacher model
    print('Loading CLIP teacher model...')
    teacher_model, teacher_preprocess, tokenizer = load_clip_model(
        args.teacher_model_name, args.teacher_pretrained, device
    )
    # Freeze teacher model
    for param in teacher_model.parameters():
        param.requires_grad = False
    teacher_model.eval()
    print(f'✓ Teacher model loaded and frozen')
    
    # Load and encode text prompts
    print('Loading and encoding text prompts...')
    prompts, class_names = load_prompts(args.prompts_csv)
    print(f'Loaded {len(prompts)} prompts')
    text_features = encode_text_prompts(teacher_model, tokenizer, prompts, device, args.text_batch_size)
    # Normalize text features
    text_features = F.normalize(text_features, p=2, dim=1)
    print(f'✓ Text features encoded: {text_features.shape}')
    
    # Precompute logits for training set
    if args.split in ['train', 'both']:
        train_logits_path = os.path.join(args.output_dir, args.train_logits_file)
        
        # Check if file exists
        if os.path.exists(train_logits_path) and not args.overwrite:
            print(f'\nTraining logits already exist at {train_logits_path}')
            print('Use --overwrite to recompute')
        else:
            print('\n' + '='*80)
            print('Precomputing logits for TRAINING set...')
            print('='*80)
            
            train_dataset = Food101Dataset(
                root_dir=args.data_root,
                split='train',
                transform=None  # Use CLIP preprocessing in the function
            )
            
            train_logits = precompute_teacher_logits(
                teacher_model, teacher_preprocess, text_features, train_dataset, device,
                batch_size=args.batch_size
            )
            
            save_logits(train_logits, train_logits_path)
    
    # Precompute logits for validation set
    if args.split in ['test', 'both']:
        val_logits_path = os.path.join(args.output_dir, args.val_logits_file)
        
        # Check if file exists
        if os.path.exists(val_logits_path) and not args.overwrite:
            print(f'\nValidation logits already exist at {val_logits_path}')
            print('Use --overwrite to recompute')
        else:
            print('\n' + '='*80)
            print('Precomputing logits for VALIDATION set...')
            print('='*80)
            
            val_dataset = Food101Dataset(
                root_dir=args.data_root,
                split='test',
                transform=None  # Use CLIP preprocessing in the function
            )
            
            val_logits = precompute_teacher_logits(
                teacher_model, teacher_preprocess, text_features, val_dataset, device,
                batch_size=args.batch_size
            )
            
            save_logits(val_logits, val_logits_path)
    
    print('\n' + '='*80)
    print('Precomputation completed!')
    print('='*80)
    print(f'Logits saved to: {args.output_dir}')
    if args.split in ['train', 'both']:
        print(f'  Training: {os.path.join(args.output_dir, args.train_logits_file)}')
    if args.split in ['test', 'both']:
        print(f'  Validation: {os.path.join(args.output_dir, args.val_logits_file)}')
    print('='*80)


if __name__ == '__main__':
    main()


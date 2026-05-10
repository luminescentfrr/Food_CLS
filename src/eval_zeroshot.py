"""
Zero-shot evaluation script for Food-101 classification using OpenCLIP
"""
import os

# Set Hugging Face cache directory to E drive BEFORE importing open_clip
# This must be done before any huggingface_hub imports
default_cache_dir = 'E:/InceptionNext/food101_cls/.cache/huggingface'
os.environ['HF_HOME'] = default_cache_dir
os.environ['HUGGINGFACE_HUB_CACHE'] = os.path.join(default_cache_dir, 'hub')
os.makedirs(default_cache_dir, exist_ok=True)
os.makedirs(os.path.join(default_cache_dir, 'hub'), exist_ok=True)

# Now safe to import open_clip
import csv
import json
import yaml
import argparse
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt

import open_clip

from datasets.food101 import Food101Dataset


def load_prompts(csv_path):
    """
    Load prompts from CSV file
    
    Args:
        csv_path: Path to food_prompts.csv file
    
    Returns:
        prompts: List of prompts sorted by classidx (101 strings)
        class_names: List of class names sorted by classidx (101 strings)
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f'Prompt CSV file not found: {csv_path}')
    
    prompts_dict = {}
    class_names_dict = {}
    
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            classidx = int(row['classidx'])
            prompts_dict[classidx] = row['prompt']
            class_names_dict[classidx] = row['classname']
    
    # Sort by classidx (0-100)
    prompts = [prompts_dict[i] for i in range(101)]
    class_names = [class_names_dict[i] for i in range(101)]
    
    return prompts, class_names


def load_clip_model(model_name, pretrained_name, device):
    """
    Load OpenCLIP model, preprocessing function, and tokenizer
    
    Args:
        model_name: Model name string (e.g., 'ViT-H-14')
        pretrained_name: Pretrained weights name (e.g., 'laion2b_s32b_b79k')
        device: torch.device
    
    Returns:
        model: OpenCLIP model (moved to device, in eval mode)
        preprocess: Image preprocessing function
        tokenizer: Text tokenizer
    """
    print(f'Loading OpenCLIP model: {model_name} with weights {pretrained_name}...')
    try:
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name, 
            pretrained=pretrained_name
        )
        tokenizer = open_clip.get_tokenizer(model_name)
        
        model = model.to(device)
        model.eval()
        
        print(f'✓ Successfully loaded model')
        return model, preprocess, tokenizer
    except Exception as e:
        raise RuntimeError(f'Failed to load OpenCLIP model: {e}. '
                          f'Please check your network connection and model name.')


def encode_text_prompts(model, tokenizer, prompts, device, batch_size=32):
    """
    Encode all text prompts in batches
    
    Args:
        model: OpenCLIP model
        tokenizer: Text tokenizer
        prompts: List of prompt strings (101 strings)
        device: torch.device
        batch_size: Batch size for processing (default: 32)
    
    Returns:
        text_features: Normalized text feature tensor (shape: [101, feature_dim])
    """
    print(f'Encoding {len(prompts)} text prompts...')
    
    # Tokenize all prompts
    text_tokens = tokenizer(prompts).to(device)
    
    # Encode in batches
    all_text_features = []
    with torch.no_grad():
        for i in range(0, len(prompts), batch_size):
            batch_tokens = text_tokens[i:i+batch_size]
            batch_features = model.encode_text(batch_tokens)
            # Normalize features (L2 normalization)
            batch_features = batch_features / batch_features.norm(dim=-1, keepdim=True)
            all_text_features.append(batch_features)
    
    # Concatenate all batches
    text_features = torch.cat(all_text_features, dim=0)
    
    print(f'✓ Encoded {len(prompts)} text prompts')
    return text_features


def collate_fn_pil(batch):
    """
    Custom collate function for PIL Images
    Returns images and labels as lists (not tensors)
    This is needed when transform=None in the dataset
    """
    images, labels = zip(*batch)
    return list(images), list(labels)


def evaluate_zeroshot(model, preprocess, dataloader, text_features, device, class_names=None):
    """
    Perform zero-shot classification evaluation
    
    Args:
        model: OpenCLIP model
        preprocess: Image preprocessing function
        dataloader: DataLoader instance (Food101Dataset)
        text_features: Normalized text features tensor ([101, feature_dim])
        device: torch.device
        class_names: List of class names (optional, for reporting)
    
    Returns:
        Dictionary with:
            'accuracy': Overall accuracy (float, percentage)
            'top5_accuracy': Top-5 accuracy (float, percentage)
            'predictions': Prediction indices array (numpy array)
            'labels': True label indices array (numpy array)
            'per_class_accuracy': Per-class accuracy dict ({class_name: accuracy})
    """
    model.eval()
    all_preds = []
    all_labels = []
    all_similarities = []  # Store similarities for Top-5 calculation
    
    print('Evaluating zero-shot classification...')
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc='Processing images'):
            # images is a list of PIL Images (when transform=None)
            # We need to process each image individually since we're using CLIP's preprocess
            batch_preds = []
            batch_labels = []
            batch_similarities = []
            
            for image, label in zip(images, labels):
                # image is already a PIL Image (when transform=None)
                # Preprocess image
                image_tensor = preprocess(image).unsqueeze(0).to(device)
                
                # Encode image
                image_features = model.encode_image(image_tensor)
                # Normalize image features (L2 normalization)
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                
                # Compute similarity with all text features
                # text_features shape: [101, feature_dim]
                # image_features shape: [1, feature_dim]
                similarity = (100.0 * image_features @ text_features.T)
                
                # Get predicted class (argmax)
                pred_class = similarity.argmax(dim=1).item()
                
                # Save similarity scores for Top-5 calculation
                batch_similarities.append(similarity.cpu().numpy().flatten())
                batch_preds.append(pred_class)
                batch_labels.append(label.item() if isinstance(label, torch.Tensor) else label)
            
            all_preds.extend(batch_preds)
            all_labels.extend(batch_labels)
            all_similarities.extend(batch_similarities)
    
    # Convert to numpy arrays
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_similarities = np.array(all_similarities)  # Shape: [num_samples, 101]
    
    # Calculate overall accuracy (Top-1)
    accuracy = 100.0 * (all_preds == all_labels).sum() / len(all_labels)
    
    # Calculate Top-5 accuracy
    top5_correct = 0
    for i in range(len(all_labels)):
        # Get top-5 predictions for this sample
        top5_preds = np.argsort(all_similarities[i])[-5:][::-1]
        # Check if true label is in top-5
        if all_labels[i] in top5_preds:
            top5_correct += 1
    top5_accuracy = 100.0 * top5_correct / len(all_labels)
    
    # Calculate per-class accuracy
    per_class_acc = {}
    if class_names:
        for i, class_name in enumerate(class_names):
            mask = all_labels == i
            if mask.sum() > 0:
                per_class_acc[class_name] = 100.0 * (all_preds[mask] == all_labels[mask]).sum() / mask.sum()
    
    return {
        'accuracy': accuracy,
        'top5_accuracy': top5_accuracy,
        'predictions': all_preds,
        'labels': all_labels,
        'per_class_accuracy': per_class_acc
    }


def main():
    parser = argparse.ArgumentParser(description='Zero-shot evaluation using OpenCLIP')
    parser.add_argument('--config', type=str, default=None, required=False,
                        help='Path to config file (optional, can use --data-root instead)')
    parser.add_argument('--data-root', type=str, default="E:/InceptionNext/food101_cls/data/food-101",
                        help='Root directory of food-101 dataset')
    parser.add_argument('--num-workers', type=int, default=None,
                        help='Number of DataLoader worker processes (default: 4 or from config)')
    parser.add_argument('--prompts-csv', type=str, default='E:/InceptionNext/food101_cls/data/food-101/food_prompts.csv',
                        help='Path to prompts CSV file')
    parser.add_argument('--split', type=str, default='test', choices=['train', 'test'],
                        help='Dataset split to evaluate')
    parser.add_argument('--model-name', type=str, default='ViT-H-14',
                        help='OpenCLIP model name')
    parser.add_argument('--pretrained', type=str, default='laion2b_s32b_b79k',
                        help='Pretrained weights name')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Image batch size')
    parser.add_argument('--text-batch-size', type=int, default=32,
                        help='Text encoding batch size')
    parser.add_argument('--save-report', type=str, default="E:/InceptionNext/food101_cls/results/zeroshot_report.json",
                        help='Path to save classification report')
    parser.add_argument('--save-confusion-matrix', type=str, default="E:/InceptionNext/food101_cls/results/zeroshot_confusion_matrix.png",
                        help='Path to save confusion matrix image')
    parser.add_argument('--cache-dir', type=str, default='E:/InceptionNext/food101_cls/.cache/huggingface',
                        help='Hugging Face cache directory (default: E:/InceptionNext/food101_cls/.cache/huggingface)')
    args = parser.parse_args()
    
    # Check if user provided a different cache directory
    # Note: Environment variables are set at module import time, so changing them here
    # may not affect already-imported libraries. The default cache directory is set
    # at the top of this file before importing open_clip.
    if args.cache_dir != default_cache_dir:
        print(f'Warning: Cache directory was set to {default_cache_dir} at import time.')
        print(f'To use a different cache directory ({args.cache_dir}), modify the default_cache_dir')
        print(f'variable at the top of this file and restart the script.')
    
    # Display current cache directory settings
    print(f'Hugging Face cache directory: {os.environ.get("HF_HOME", "not set")}')
    print(f'Hugging Face hub cache: {os.environ.get("HUGGINGFACE_HUB_CACHE", "not set")}')
    
    # Load config (optional)
    config = None
    if args.config:
        print(f'Loading config from: {args.config}')
        try:
            with open(args.config, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
        except Exception as e:
            print(f'Warning: Failed to load config file: {e}')
            print('Will use command line arguments instead')
            config = None
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Load prompts
    print(f'Loading prompts from: {args.prompts_csv}')
    prompts, class_names = load_prompts(args.prompts_csv)
    print(f'Loaded {len(prompts)} prompts')
    
    # Load CLIP model
    model, preprocess, tokenizer = load_clip_model(args.model_name, args.pretrained, device)
    
    # Calculate model parameters
    num_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f'Model parameters: {num_params:.2f}M')
    
    # Encode text prompts
    text_features = encode_text_prompts(model, tokenizer, prompts, device, args.text_batch_size)
    
    # Load dataset
    print(f'Loading {args.split} dataset...')
    # Determine dataset root directory
    if args.data_root:
        data_root = args.data_root
    elif config and 'data' in config and 'root' in config['data']:
        data_root = config['data']['root']
    else:
        raise ValueError('Dataset root directory not specified. '
                        'Please provide --data-root or --config with data.root in config file.')
    
    dataset = Food101Dataset(
        root_dir=data_root,
        split=args.split,
        transform=None  # Use CLIP's preprocess instead
    )
    
    # Determine num_workers (command line argument takes priority)
    if args.num_workers is not None:
        num_workers = args.num_workers
    elif config and 'eval' in config and 'num_workers' in config['eval']:
        num_workers = config['eval']['num_workers']
    else:
        num_workers = 4  # Default value
    
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_fn_pil  # Custom collate function for PIL Images
    )
    
    # Evaluate
    results = evaluate_zeroshot(model, preprocess, dataloader, text_features, device, class_names)
    
    # Get classification report with dict output for Macro-F1
    report_dict = classification_report(
        results['labels'],
        results['predictions'],
        target_names=class_names,
        output_dict=True,
        digits=4
    )
    
    # Extract Macro-F1
    macro_f1 = report_dict['macro avg']['f1-score'] * 100  # Convert to percentage
    
    # Calculate confusion matrix
    cm = confusion_matrix(results['labels'], results['predictions'])
    
    # Print results
    print('\n' + '='*50)
    print('Zero-Shot Evaluation Results')
    print('='*50)
    print(f'Dataset: {args.split}')
    print(f'Model: {args.model_name} ({args.pretrained})')
    print(f'Parameters: {num_params:.2f}M')
    print(f'Top-1 Accuracy: {results["accuracy"]:.2f}%')
    print(f'Top-5 Accuracy: {results["top5_accuracy"]:.2f}%')
    print(f'Macro-F1: {macro_f1:.2f}%')
    print('='*50)
    
    # Classification report
    print('\nClassification Report:')
    print(classification_report(
        results['labels'],
        results['predictions'],
        target_names=class_names,
        digits=4
    ))
    
    # Per-class accuracy (top 10 worst and best)
    if results['per_class_accuracy']:
        sorted_classes = sorted(
            results['per_class_accuracy'].items(),
            key=lambda x: x[1]
        )
        print('\nTop 10 Worst Performing Classes:')
        for class_name, acc in sorted_classes[:10]:
            print(f'  {class_name}: {acc:.2f}%')
        
        print('\nTop 10 Best Performing Classes:')
        for class_name, acc in sorted_classes[-10:]:
            print(f'  {class_name}: {acc:.2f}%')
    
    # Save confusion matrix if requested
    if args.save_confusion_matrix:
        # Create directory if it doesn't exist
        save_dir = os.path.dirname(args.save_confusion_matrix)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        
        print(f'\nSaving confusion matrix to {args.save_confusion_matrix}...')
        plt.figure(figsize=(12, 10))
        plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        plt.title('Confusion Matrix', fontsize=16)
        plt.colorbar()
        tick_marks = np.arange(len(class_names))
        plt.xticks(tick_marks, class_names, rotation=90, fontsize=6)
        plt.yticks(tick_marks, class_names, fontsize=6)
        
        # Add text annotations
        thresh = cm.max() / 2.
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                plt.text(j, i, format(cm[i, j], 'd'),
                        horizontalalignment="center",
                        color="white" if cm[i, j] > thresh else "black",
                        fontsize=4)
        
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()
        plt.savefig(args.save_confusion_matrix, dpi=300, bbox_inches='tight')
        plt.close()
        print(f'Confusion matrix saved to {args.save_confusion_matrix}')
    
    # Save report if requested
    if args.save_report:
        # Create directory if it doesn't exist
        save_dir = os.path.dirname(args.save_report)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        
        report_save = classification_report(
            results['labels'],
            results['predictions'],
            target_names=class_names,
            output_dict=True
        )
        
        report_data = {
            'model': args.model_name,
            'pretrained': args.pretrained,
            'num_parameters_M': round(num_params, 2),
            'overall_accuracy': round(results['accuracy'], 2),
            'top5_accuracy': round(results['top5_accuracy'], 2),
            'macro_f1': round(macro_f1, 2),
            'per_class_accuracy': results['per_class_accuracy'],
            'classification_report': report_save
        }
        
        # Add confusion matrix if computed
        if args.save_confusion_matrix or True:  # Always include in JSON
            report_data['confusion_matrix'] = cm.tolist()
        
        with open(args.save_report, 'w') as f:
            json.dump(report_data, f, indent=2)
        print(f'\nReport saved to {args.save_report}')


if __name__ == '__main__':
    main()


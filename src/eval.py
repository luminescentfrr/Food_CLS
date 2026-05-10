"""
Evaluation script for Food-101 classification
"""
import os
import yaml
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

from datasets.food101 import Food101Dataset, get_transforms
from models.backbones import build_backbone


def evaluate(model, dataloader, criterion, device, class_names=None):
    """Evaluate the model"""
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    all_logits = []  # Store all logits for Top-5 calculation
    
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            # Store logits for Top-5 calculation
            all_logits.append(outputs.cpu().numpy())
    
    # Calculate metrics
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_logits = np.vstack(all_logits)  # Shape: [num_samples, num_classes]
    
    # Top-1 accuracy
    top1_accuracy = 100. * (all_preds == all_labels).sum() / len(all_labels)
    
    # Top-5 accuracy
    top5_correct = 0
    for i in range(len(all_labels)):
        # Get top-5 predictions for this sample
        top5_preds = np.argsort(all_logits[i])[-5:][::-1]
        # Check if true label is in top-5
        if all_labels[i] in top5_preds:
            top5_correct += 1
    top5_accuracy = 100. * top5_correct / len(all_labels)
    
    avg_loss = running_loss / len(dataloader)
    
    # Per-class accuracy
    per_class_acc = {}
    if class_names:
        for i, class_name in enumerate(class_names):
            mask = all_labels == i
            if mask.sum() > 0:
                per_class_acc[class_name] = 100. * (all_preds[mask] == all_labels[mask]).sum() / mask.sum()
    
    return {
        'loss': avg_loss,
        'top1_accuracy': top1_accuracy,
        'top5_accuracy': top5_accuracy,
        'predictions': all_preds,
        'labels': all_labels,
        'per_class_accuracy': per_class_acc
    }


def main():
    parser = argparse.ArgumentParser(description='Evaluate Food-101 Classification')
    parser.add_argument('--config', type=str, default='configs/food101_mobilenet.yaml',
                        help='Path to config file')
    parser.add_argument('--checkpoint', type=str, default='E:/InceptionNext/food101_cls/src/best.pth',
                        help='Path to checkpoint file')
    parser.add_argument('--split', type=str, default='test', choices=['train', 'test'],
                        help='Dataset split to evaluate')
    parser.add_argument('--save-report', type=str, default=None,
                        help='Path to save classification report')                                                                                                                                                                                                                                                                                                                                                                                                                                           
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
        pretrained=False,  # Don't load pretrained when loading checkpoint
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
    
    print(f'Loaded checkpoint from epoch {checkpoint.get("epoch", "unknown")}')
    if 'best_acc' in checkpoint:
        print(f'Best accuracy during training: {checkpoint["best_acc"]:.2f}%')
    
    # Data loader
    print(f'Loading {args.split} dataset...')
    val_transform = get_transforms(config, split='val')
    dataset = Food101Dataset(
        root_dir=config['data']['root'],
        split=args.split,
        transform=val_transform
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=config['eval']['batch_size'],
        shuffle=False,
        num_workers=config['eval']['num_workers'],
        pin_memory=True
    )
    
    # Get class names
    class_names = [dataset.get_class_name(i) for i in range(config['data']['num_classes'])]
    
    # Evaluate
    print('Evaluating...')
    criterion = nn.CrossEntropyLoss()
    results = evaluate(model, dataloader, criterion, device, class_names)
    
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
    
    # Print results
    print('\n' + '='*50)
    print('Evaluation Results')
    print('='*50)
    print(f'Dataset: {args.split}')
    print(f'Loss: {results["loss"]:.4f}')
    print(f'Top-1 Accuracy: {results["top1_accuracy"]:.2f}%')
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
    
    # Per-class accuracy (top 10 worst)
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
    
    # Save report if requested
    if args.save_report:
        report = classification_report(
            results['labels'],
            results['predictions'],
            target_names=class_names,
            output_dict=True
        )
        
        import json
        with open(args.save_report, 'w') as f:
            json.dump({
                'top1_accuracy': results['top1_accuracy'],
                'top5_accuracy': results['top5_accuracy'],
                'macro_f1': macro_f1,
                'loss': results['loss'],
                'per_class_accuracy': results['per_class_accuracy'],
                'classification_report': report
            }, f, indent=2)
        print(f'\nReport saved to {args.save_report}')


if __name__ == '__main__':
    main()


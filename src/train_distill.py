"""
CrossKD Knowledge Distillation Training Script for Food-101 Classification
Uses CLIP ViT-H-14 as teacher model with CrossKD strategy
Student features are decoded by frozen teacher head
"""
import os

# Set Hugging Face cache directory
default_cache_dir = '/home/user/公共的/FoodCLS/.cache/huggingface'
os.environ['HF_HOME'] = default_cache_dir
os.environ['HUGGINGFACE_HUB_CACHE'] = os.path.join(default_cache_dir, 'hub')
os.makedirs(default_cache_dir, exist_ok=True)
os.makedirs(os.path.join(default_cache_dir, 'hub'), exist_ok=True)

import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import time
import random
import numpy as np
from datetime import datetime
import pickle

import open_clip

from datasets.food101 import Food101Dataset
from models.backbones import build_backbone, get_mobilenet
from eval_zeroshot import load_clip_model, load_prompts, encode_text_prompts, collate_fn_pil
from PIL import Image


class IndexedDataset:
    """Wrapper dataset that returns (index, image, label)"""
    def __init__(self, dataset):
        self.dataset = dataset
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        image, label = self.dataset[idx]
        return idx, image, label


def collate_fn_pil_with_indices(batch):
    """Custom collate function for PIL Images with indices"""
    indices, images, labels = zip(*batch)
    return list(images), list(labels), list(indices)


def extract_mobilenet_features(model, images):
    """
    Extract features from MobileNet v2 before classifier
    
    Args:
        model: MobileNet v2 model instance
        images: Input image tensor [B, C, H, W]
    
    Returns:
        features: Feature tensor [B, 1280]
    """
    features = model.features(images)  # [B, 1280, H, W]
    features = F.adaptive_avg_pool2d(features, (1, 1))  # [B, 1280, 1, 1]
    features = features.view(features.size(0), -1)  # [B, 1280]
    return features


def create_feature_projector(in_dim, out_dim):
    """
    Create feature projection layer for CrossKD
    Maps student features to teacher feature space
    
    Args:
        in_dim: Input dimension (1280 for MobileNet)
        out_dim: Output dimension (1024 for CLIP)
    
    Returns:
        projector: Linear projection layer
    """
    return nn.Linear(in_dim, out_dim)


class CrossKDHead(nn.Module):
    """
    CrossKD Head: Uses frozen teacher text features as classifier
    Student features are projected and matched against teacher text embeddings
    """
    def __init__(self, text_features):
        """
        Args:
            text_features: Precomputed teacher text embeddings [num_classes, feature_dim]
        """
        super().__init__()
        # Register text features as buffer (frozen, not trained)
        self.register_buffer('text_features', text_features)
        # Normalize text features
        self.text_features = F.normalize(self.text_features, p=2, dim=1)
        
    def forward(self, features):
        """
        Args:
            features: Projected student features [B, feature_dim]
        
        Returns:
            logits: Classification logits [B, num_classes]
        """
        # Normalize input features
        features = F.normalize(features, p=2, dim=1)
        
        # Compute similarity with text features (cosine similarity)
        # logits = features @ text_features.T
        logits = features @ self.text_features.T  # [B, num_classes]
        
        # Scale logits (temperature scaling, typical value: 100 for CLIP)
        logits = logits * 100.0
        
        return logits


def compute_crosskd_loss(student_features, teacher_logits, projector, 
                         teacher_head, loss_type='kl', temperature=4.0):
    """
    Compute CrossKD distillation loss
    
    Core idea:
    1. Project student features to teacher space
    2. Pass through frozen teacher head to get student_logits_via_teacher
    3. Align student_logits_via_teacher with teacher_logits
    
    Args:
        student_features: Student model features [B, 1280]
        teacher_logits: Teacher model predictions [B, num_classes]
        projector: Feature projection layer
        teacher_head: Frozen teacher classification head
        loss_type: Loss type ('kl' or 'mse')
        temperature: Temperature for KL divergence
    
    Returns:
        loss: CrossKD distillation loss
    """
    # 1. Project student features to teacher space
    student_proj = projector(student_features)  # [B, 1024]
    
    # 2. Pass through frozen teacher head
    student_logits_via_teacher = teacher_head(student_proj)  # [B, 101]
    
    # 3. Compute distillation loss
    if loss_type == 'kl':
        # KL divergence with temperature scaling
        student_log_probs = F.log_softmax(student_logits_via_teacher / temperature, dim=1)
        teacher_probs = F.softmax(teacher_logits / temperature, dim=1)
        loss = F.kl_div(student_log_probs, teacher_probs, reduction='batchmean')
        # Scale by temperature^2 to maintain gradient magnitude
        loss = loss * (temperature ** 2)
    elif loss_type == 'mse':
        # MSE between logits
        loss = F.mse_loss(student_logits_via_teacher, teacher_logits)
    else:
        raise ValueError(f'Unsupported loss_type: {loss_type}')
    
    return loss


class Logger:
    """Logger class to write both to console and file"""
    def __init__(self, log_file_path):
        self.log_file = open(log_file_path, 'w', encoding='utf-8')
        self.log_file.write(f'Training log started at {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}\n')
        self.log_file.write('='*80 + '\n')
        self.log_file.flush()
    
    def log(self, message):
        """Print to console and write to file"""
        print(message)
        self.log_file.write(message + '\n')
        self.log_file.flush()
    
    def close(self):
        """Close log file"""
        self.log_file.write('='*80 + '\n')
        self.log_file.write(f'Training log ended at {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}\n')
        self.log_file.close()


def load_precomputed_logits(load_path, logger=None):
    """
    Load precomputed teacher logits from disk
    
    Args:
        load_path: Path to the logits file
        logger: Logger instance (optional)
    
    Returns:
        teacher_logits_dict: Dictionary mapping sample index to teacher logits
    """
    if logger:
        logger.log(f'Loading precomputed logits from {load_path}...')
    else:
        print(f'Loading precomputed logits from {load_path}...')
    
    with open(load_path, 'rb') as f:
        logits_dict = pickle.load(f)
    
    if logger:
        logger.log(f'✓ Loaded logits: {len(logits_dict)} samples')
        if len(logits_dict) > 0:
            sample_logit = list(logits_dict.values())[0]
            logger.log(f'  Logit shape: {sample_logit.shape}')
    else:
        print(f'✓ Loaded logits: {len(logits_dict)} samples')
    
    return logits_dict


def precompute_teacher_logits(teacher_model, teacher_preprocess, text_features,
                              dataset, device, batch_size=32, logger=None):
    """
    Precompute teacher model predictions (logits) for all images
    
    Args:
        teacher_model: CLIP teacher model (frozen)
        teacher_preprocess: CLIP preprocessing function
        text_features: Encoded text features [num_classes, feature_dim]
        dataset: Dataset instance
        device: Device
        batch_size: Batch size for processing
        logger: Logger instance (optional)
    
    Returns:
        teacher_logits_dict: Dictionary mapping sample index to teacher logits [num_classes]
    """
    teacher_model.eval()
    teacher_logits_dict = {}
    
    # Normalize text features
    text_features = F.normalize(text_features, p=2, dim=1)
    
    if logger:
        logger.log(f'Precomputing teacher logits for {len(dataset)} images...')
    else:
        print(f'Precomputing teacher logits for {len(dataset)} images...')
    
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
            logits = image_features @ text_features.T  # [1, num_classes]
            logits = logits * 100.0  # Temperature scaling
            
            # Store logits (move to CPU to save GPU memory)
            teacher_logits_dict[idx] = logits.cpu().squeeze(0)
    
    if logger:
        logger.log(f'✓ Precomputed teacher logits for {len(teacher_logits_dict)} images')
    else:
        print(f'✓ Precomputed teacher logits for {len(teacher_logits_dict)} images')
    
    return teacher_logits_dict


def get_lr_scheduler(optimizer, scheduler_type, epochs, **kwargs):
    """Get learning rate scheduler"""
    if scheduler_type == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs
        )
    elif scheduler_type == 'step':
        step_size = kwargs.get('step_size', 30)
        gamma = kwargs.get('gamma', 0.1)
        scheduler = optim.lr_scheduler.StepLR(
            optimizer, step_size=step_size, gamma=gamma
        )
    elif scheduler_type == 'plateau':
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5
        )
    elif scheduler_type == 'none' or scheduler_type is None:
        scheduler = None
    else:
        raise ValueError(f'Unsupported scheduler type: {scheduler_type}')
    
    return scheduler


def train_epoch_crosskd(teacher_logits_dict, student_model, projector, 
                        teacher_head, dataloader, criterion_ce, optimizer, 
                        device, epoch, crosskd_loss_weight, ce_loss_weight,
                        crosskd_loss_type, temperature, print_freq=50, 
                        teacher_preprocess=None):
    """
    Train for one epoch with CrossKD
    
    Args:
        teacher_logits_dict: Dictionary mapping sample index to teacher logits
        student_model: MobileNet student model
        projector: Feature projection layer
        teacher_head: Frozen CrossKD head (uses teacher text features)
        dataloader: Training data loader
        criterion_ce: Cross-entropy loss function
        optimizer: Optimizer
        device: Device
        epoch: Current epoch number
        crosskd_loss_weight: Weight for CrossKD loss (α)
        ce_loss_weight: Weight for cross-entropy loss (β)
        crosskd_loss_type: CrossKD loss type ('kl' or 'mse')
        temperature: Temperature for KL divergence
        print_freq: Print frequency
        teacher_preprocess: CLIP preprocessing function
    
    Returns:
        epoch_loss: Average total loss
        epoch_acc: Average accuracy
        crosskd_loss_avg: Average CrossKD loss
        ce_loss_avg: Average CE loss
    """
    student_model.train()
    projector.train()
    teacher_head.eval()  # Teacher head is frozen
    
    running_loss = 0.0
    running_crosskd_loss = 0.0
    running_ce_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(enumerate(dataloader), total=len(dataloader), desc=f'Epoch {epoch}')
    for batch_idx, (images, labels, indices) in pbar:
        # Convert labels to tensor
        if isinstance(labels, list):
            labels = torch.tensor(labels, dtype=torch.long)
        labels = labels.to(device)
        
        # Get precomputed teacher logits for this batch
        teacher_logits_list = []
        for idx in indices:
            teacher_logits_list.append(teacher_logits_dict[idx])
        teacher_logits = torch.stack(teacher_logits_list).to(device)  # [B, 101]
        
        # Apply CLIP preprocessing to images
        if isinstance(images, list):
            images_clip = []
            for img in images:
                img_tensor = teacher_preprocess(img).unsqueeze(0)
                images_clip.append(img_tensor)
            images_clip = torch.cat(images_clip, dim=0).to(device)
        else:
            images_clip = images.to(device)
        
        # Student forward pass
        student_features = extract_mobilenet_features(student_model, images_clip)  # [B, 1280]
        
        # Get student's own classification logits (for CE loss)
        student_logits = student_model.classifier(student_features)  # [B, 101]
        
        # Compute CrossKD loss
        crosskd_loss = compute_crosskd_loss(
            student_features, teacher_logits, projector, 
            teacher_head, crosskd_loss_type, temperature
        )
        
        # Compute CE loss (student's own predictions vs ground truth)
        ce_loss = criterion_ce(student_logits, labels)
        
        # Combine losses
        total_loss = (crosskd_loss_weight * crosskd_loss + 
                     ce_loss_weight * ce_loss)
        
        # Backward pass
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        
        # Statistics
        running_loss += total_loss.item()
        running_crosskd_loss += crosskd_loss.item()
        running_ce_loss += ce_loss.item()
        
        _, predicted = student_logits.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        # Update progress bar
        if (batch_idx + 1) % print_freq == 0:
            pbar.set_postfix({
                'loss': f'{running_loss/(batch_idx+1):.4f}',
                'ckd': f'{running_crosskd_loss/(batch_idx+1):.4f}',
                'ce': f'{running_ce_loss/(batch_idx+1):.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
    
    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100. * correct / total
    crosskd_loss_avg = running_crosskd_loss / len(dataloader)
    ce_loss_avg = running_ce_loss / len(dataloader)
    
    return epoch_loss, epoch_acc, crosskd_loss_avg, ce_loss_avg


def validate_crosskd(teacher_logits_dict, student_model, projector,
                    teacher_head, dataloader, criterion_ce, device,
                    crosskd_loss_weight, ce_loss_weight, crosskd_loss_type,
                    temperature, teacher_preprocess):
    """
    Validate the model with CrossKD
    
    Returns:
        val_loss: Average validation loss
        val_acc: Average validation accuracy (using student's own classifier)
        val_acc_teacher: Accuracy using teacher head on projected features
    """
    student_model.eval()
    projector.eval()
    teacher_head.eval()
    
    running_loss = 0.0
    correct = 0
    correct_teacher = 0
    total = 0
    
    with torch.no_grad():
        for images, labels, indices in tqdm(dataloader, desc='Validating'):
            # Convert labels to tensor
            if isinstance(labels, list):
                labels = torch.tensor(labels, dtype=torch.long)
            labels = labels.to(device)
            
            # Get precomputed teacher logits
            teacher_logits_list = []
            for idx in indices:
                teacher_logits_list.append(teacher_logits_dict[idx])
            teacher_logits = torch.stack(teacher_logits_list).to(device)
            
            # Apply CLIP preprocessing
            if isinstance(images, list):
                images_clip = []
                for img in images:
                    img_tensor = teacher_preprocess(img).unsqueeze(0)
                    images_clip.append(img_tensor)
                images_clip = torch.cat(images_clip, dim=0).to(device)
            else:
                images_clip = images.to(device)
            
            # Student forward
            student_features = extract_mobilenet_features(student_model, images_clip)
            student_logits = student_model.classifier(student_features)
            
            # Compute CrossKD loss
            crosskd_loss = compute_crosskd_loss(
                student_features, teacher_logits, projector,
                teacher_head, crosskd_loss_type, temperature
            )
            ce_loss = criterion_ce(student_logits, labels)
            
            total_loss = (crosskd_loss_weight * crosskd_loss + 
                         ce_loss_weight * ce_loss)
            
            running_loss += total_loss.item()
            
            # Student's own predictions
            _, predicted = student_logits.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # Predictions via teacher head (CrossKD pathway)
            student_proj = projector(student_features)
            student_logits_via_teacher = teacher_head(student_proj)
            _, predicted_teacher = student_logits_via_teacher.max(1)
            correct_teacher += predicted_teacher.eq(labels).sum().item()
    
    val_loss = running_loss / len(dataloader)
    val_acc = 100. * correct / total
    val_acc_teacher = 100. * correct_teacher / total
    
    return val_loss, val_acc, val_acc_teacher


def main():
    parser = argparse.ArgumentParser(description='CrossKD Training for Food-101')
    
    # Data related arguments
    parser.add_argument('--data-root', type=str, 
                       default='/home/user/公共的/FoodCLS/data/food-101',
                       help='Root directory of food-101 dataset')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Batch size for training')
    parser.add_argument('--num-workers', type=int, default=4,
                       help='Number of data loader worker processes')
    parser.add_argument('--pin-memory', type=bool, default=True,
                       help='Use pin_memory for data loader')
    
    # Teacher model arguments
    parser.add_argument('--teacher-model-name', type=str, default='ViT-H-14',
                       help='CLIP teacher model name')
    parser.add_argument('--teacher-pretrained', type=str, default='laion2b_s32b_b79k',
                       help='CLIP teacher pretrained weights name')
    parser.add_argument('--prompts-csv', type=str,
                       default='/home/user/公共的/FoodCLS/data/food-101/food_prompts.csv',
                       help='Path to prompts CSV file')
    
    # Student model arguments
    parser.add_argument('--student-backbone', type=str, default='mobilenet_v2',
                       help='Student model backbone')
    parser.add_argument('--student-pretrained', type=bool, default=True,
                       help='Use pretrained weights for student model')
    parser.add_argument('--student-pretrained-path', type=str, 
                       default='/home/user/公共的/FoodCLS/data/food-101/best.pth',
                       help='Path to local pretrained weights')
    parser.add_argument('--num-classes', type=int, default=101,
                       help='Number of classes')
    parser.add_argument('--dropout', type=float, default=0.1,
                       help='Dropout rate')
    
    # CrossKD arguments
    parser.add_argument('--crosskd-loss-weight', type=float, default=0.7,
                       help='Weight for CrossKD loss (α). Default: 0.7')
    parser.add_argument('--ce-loss-weight', type=float, default=0.3,
                       help='Weight for CE loss (β). Default: 0.3')
    parser.add_argument('--crosskd-loss-type', type=str, default='kl',
                       choices=['kl', 'mse'],
                       help='CrossKD loss type (KL divergence or MSE)')
    parser.add_argument('--temperature', type=float, default=4.0,
                       help='Temperature for KL divergence')
    parser.add_argument('--projector-lr-multiplier', type=float, default=3.0,
                       help='Learning rate multiplier for projector layer')
    parser.add_argument('--label-smoothing', type=float, default=0.0,
                       help='Label smoothing factor (0.0 = no smoothing, 0.05 = mild, 0.1 = typical). '
                            'Note: In distillation, use smaller values (0.0-0.05) to avoid conflict with teacher knowledge')
    
    # Training arguments
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--weight-decay', type=float, default=0.00001,
                       help='Weight decay')
    parser.add_argument('--warmup-epochs', type=int, default=5,
                       help='Number of warmup epochs for learning rate (0 = no warmup)')
    parser.add_argument('--lr-scheduler', type=str, default='cosine',
                       choices=['cosine', 'step', 'plateau', 'none'],
                       help='Learning rate scheduler type')
    parser.add_argument('--early-stopping', type=int, default=0,
                       help='Early stopping patience (0 = disabled). Stop if val acc does not improve for N epochs')
    parser.add_argument('--save-dir', type=str,
                       default='/home/user/公共的/FoodCLS/data/food-101/results/mobilenet_v2_crosskd/checkpoints',
                       help='Directory to save checkpoints')
    parser.add_argument('--log-dir', type=str,
                       default='/home/user/公共的/FoodCLS/data/food-101/results/mobilenet_v2_crosskd/logs',
                       help='Directory for TensorBoard logs')
    parser.add_argument('--log-file', type=str, default=None,
                       help='Path to text log file')
    parser.add_argument('--save-freq', type=int, default=5,
                       help='Save checkpoint every N epochs')
    parser.add_argument('--print-freq', type=int, default=50,
                       help='Print log every N iterations')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume from')
    
    # Precomputed logits arguments
    parser.add_argument('--precomputed-logits-dir', type=str, 
                       default='/home/user/公共的/FoodCLS/data/teacher_logits',
                       help='Directory containing precomputed teacher logits')
    parser.add_argument('--train-logits-file', type=str, 
                       default='train_logits.pkl',
                       help='Filename for training set logits')
    parser.add_argument('--val-logits-file', type=str, 
                       default='val_logits.pkl',
                       help='Filename for validation set logits')
    
    # Other arguments
    parser.add_argument('--device', type=str, default=None,
                       help='Device to use (cuda or cpu)')
    parser.add_argument('--seed', type=int, default=2025,
                       help='Random seed')
    
    args = parser.parse_args()
    
    # Set random seed
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
    
    # Set device
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create directories
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    if args.precomputed_logits_dir:
        os.makedirs(args.precomputed_logits_dir, exist_ok=True)
    
    # Setup logger
    if args.log_file is None:
        args.log_file = os.path.join(args.log_dir, 'training.log')
    logger = Logger(args.log_file)
    
    logger.log(f'Using device: {device}')
    logger.log('='*80)
    logger.log('CrossKD Training Configuration')
    logger.log('='*80)
    logger.log(f'Teacher Model: {args.teacher_model_name} ({args.teacher_pretrained})')
    logger.log(f'Student Model: {args.student_backbone}')
    logger.log(f'CrossKD Strategy: Student features → Projector → Teacher Head')
    logger.log(f'Loss Weights: α(CrossKD)={args.crosskd_loss_weight}, β(CE)={args.ce_loss_weight}')
    logger.log(f'CrossKD Loss Type: {args.crosskd_loss_type}, Temperature: {args.temperature}')
    logger.log(f'Label Smoothing: {args.label_smoothing}')
    logger.log(f'Warmup Epochs: {args.warmup_epochs}')
    logger.log(f'Early Stopping Patience: {args.early_stopping if args.early_stopping > 0 else "Disabled"}')
    logger.log('='*80)
    
    # Load CLIP teacher model
    logger.log('Loading CLIP teacher model...')
    teacher_model, teacher_preprocess, tokenizer = load_clip_model(
        args.teacher_model_name, args.teacher_pretrained, device
    )
    for param in teacher_model.parameters():
        param.requires_grad = False
    teacher_model.eval()
    logger.log(f'✓ Teacher model loaded and frozen')
    
    # Load and encode text prompts
    logger.log('Loading and encoding text prompts...')
    prompts, class_names = load_prompts(args.prompts_csv)
    text_features = encode_text_prompts(teacher_model, tokenizer, prompts, device, batch_size=32)
    logger.log(f'✓ Text features encoded: {text_features.shape}')
    
    # Create CrossKD head (frozen, uses teacher text features)
    logger.log('Creating CrossKD head...')
    teacher_head = CrossKDHead(text_features).to(device)
    teacher_head.eval()  # Frozen
    logger.log(f'✓ CrossKD head created (frozen, uses teacher text embeddings)')
    
    # Build student model
    logger.log('Building student model...')
    student_model = build_backbone(
        backbone_name=args.student_backbone,
        num_classes=args.num_classes,
        pretrained=args.student_pretrained,
        dropout=args.dropout,
        pretrained_path=args.student_pretrained_path
    )
    student_model = student_model.to(device)
    logger.log(f'✓ Student model built: {args.student_backbone}')
    
    # Create projector
    logger.log('Creating feature projector...')
    projector = create_feature_projector(1280, 1024).to(device)
    logger.log(f'✓ Projector created: 1280 -> 1024')
    
    # Create optimizer
    logger.log('Creating optimizer...')
    optimizer = optim.AdamW([
        {'params': student_model.parameters(), 'lr': args.lr},
        {'params': projector.parameters(), 'lr': args.lr * args.projector_lr_multiplier}
    ], lr=args.lr, weight_decay=args.weight_decay)
    logger.log(f'✓ Optimizer created (AdamW)')
    
    # Create scheduler
    scheduler = get_lr_scheduler(optimizer, args.lr_scheduler, args.epochs, 
                                warmup_epochs=args.warmup_epochs)
    if scheduler:
        if args.warmup_epochs > 0:
            logger.log(f'✓ Scheduler: {args.lr_scheduler} with {args.warmup_epochs} warmup epochs')
        else:
            logger.log(f'✓ Scheduler: {args.lr_scheduler}')
    
    # Load datasets
    logger.log('Loading datasets...')
    train_dataset_base = Food101Dataset(
        root_dir=args.data_root,
        split='train',
        transform=None
    )
    val_dataset_base = Food101Dataset(
        root_dir=args.data_root,
        split='test',
        transform=None
    )
    
    train_dataset = IndexedDataset(train_dataset_base)
    val_dataset = IndexedDataset(val_dataset_base)
    logger.log(f'✓ Datasets loaded: train={len(train_dataset)}, val={len(val_dataset)}')
    
    # Load or precompute teacher logits
    train_logits_path = os.path.join(args.precomputed_logits_dir, args.train_logits_file)
    val_logits_path = os.path.join(args.precomputed_logits_dir, args.val_logits_file)
    
    if os.path.exists(train_logits_path):
        train_teacher_logits = load_precomputed_logits(train_logits_path, logger)
    else:
        logger.log('Precomputing teacher logits for training set...')
        train_teacher_logits = precompute_teacher_logits(
            teacher_model, teacher_preprocess, text_features,
            train_dataset_base, device, batch_size=32, logger=logger
        )
        # Save for future use
        with open(train_logits_path, 'wb') as f:
            pickle.dump(train_teacher_logits, f)
        logger.log(f'✓ Saved training logits to {train_logits_path}')
    
    if os.path.exists(val_logits_path):
        val_teacher_logits = load_precomputed_logits(val_logits_path, logger)
    else:
        logger.log('Precomputing teacher logits for validation set...')
        val_teacher_logits = precompute_teacher_logits(
            teacher_model, teacher_preprocess, text_features,
            val_dataset_base, device, batch_size=32, logger=logger
        )
        # Save for future use
        with open(val_logits_path, 'wb') as f:
            pickle.dump(val_teacher_logits, f)
        logger.log(f'✓ Saved validation logits to {val_logits_path}')
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        collate_fn=collate_fn_pil_with_indices
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        collate_fn=collate_fn_pil_with_indices
    )
    
    # Loss function
    criterion_ce = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    
    # TensorBoard writer
    writer = SummaryWriter(log_dir=args.log_dir)
    
    # Resume from checkpoint
    start_epoch = 0
    best_acc = 0.0
    best_epoch = 0
    patience_counter = 0  # For early stopping
    
    if args.resume:
        logger.log(f'Loading checkpoint from {args.resume}...')
        checkpoint = torch.load(args.resume, map_location=device)
        student_model.load_state_dict(checkpoint['student_model_state_dict'])
        projector.load_state_dict(checkpoint['projector_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if scheduler and 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch']
        best_acc = checkpoint.get('best_acc', 0.0)
        logger.log(f'✓ Resumed from epoch {start_epoch}, best acc: {best_acc:.2f}%')
    
    # Training loop
    logger.log('')
    logger.log('Starting CrossKD training...')
    logger.log('='*80)
    
    for epoch in range(start_epoch, args.epochs):
        # Train
        train_loss, train_acc, crosskd_loss, ce_loss = train_epoch_crosskd(
            train_teacher_logits, student_model, projector, teacher_head,
            train_loader, criterion_ce, optimizer, device, epoch,
            args.crosskd_loss_weight, args.ce_loss_weight,
            args.crosskd_loss_type, args.temperature, args.print_freq,
            teacher_preprocess
        )
        
        # Validate
        val_loss, val_acc, val_acc_teacher = validate_crosskd(
            val_teacher_logits, student_model, projector, teacher_head,
            val_loader, criterion_ce, device,
            args.crosskd_loss_weight, args.ce_loss_weight,
            args.crosskd_loss_type, args.temperature, teacher_preprocess
        )
        
        # Update learning rate
        if scheduler:
            if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_loss)
            else:
                scheduler.step()
        
        # Log to TensorBoard
        writer.add_scalar('Loss/Train', train_loss, epoch)
        writer.add_scalar('Loss/Val', val_loss, epoch)
        writer.add_scalar('Loss/Train_CrossKD', crosskd_loss, epoch)
        writer.add_scalar('Loss/Train_CE', ce_loss, epoch)
        writer.add_scalar('Accuracy/Train', train_acc, epoch)
        writer.add_scalar('Accuracy/Val', val_acc, epoch)
        writer.add_scalar('Accuracy/Val_TeacherHead', val_acc_teacher, epoch)
        if scheduler:
            writer.add_scalar('LearningRate', optimizer.param_groups[0]['lr'], epoch)
        
        # Print epoch summary
        logger.log('')
        logger.log(f'Epoch {epoch+1}/{args.epochs}:')
        logger.log(f'  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%')
        logger.log(f'    CrossKD Loss: {crosskd_loss:.4f}, CE Loss: {ce_loss:.4f}')
        logger.log(f'  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')
        logger.log(f'  Val Acc (via Teacher Head): {val_acc_teacher:.2f}%')
        if scheduler:
            logger.log(f'  LR: {optimizer.param_groups[0]["lr"]:.6f}')
        
        # Save checkpoint
        is_best = val_acc > best_acc
        if is_best:
            best_acc = val_acc
            best_epoch = epoch + 1
            patience_counter = 0
        else:
            patience_counter += 1
        
        checkpoint = {
            'epoch': epoch + 1,
            'student_model_state_dict': student_model.state_dict(),
            'projector_state_dict': projector.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_acc': best_acc,
            'best_epoch': best_epoch,
            'args': args
        }
        
        if scheduler:
            checkpoint['scheduler_state_dict'] = scheduler.state_dict()
        
        # Save latest
        torch.save(checkpoint, os.path.join(args.save_dir, 'latest.pth'))
        
        # Save best
        if is_best:
            torch.save(checkpoint, os.path.join(args.save_dir, 'best.pth'))
            logger.log(f'  * New best model saved! Acc: {best_acc:.2f}% (Epoch {best_epoch})')
        
        # Save periodic checkpoint
        if (epoch + 1) % args.save_freq == 0:
            torch.save(
                checkpoint,
                os.path.join(args.save_dir, f'checkpoint_epoch_{epoch+1}.pth')
            )
        
        # Early stopping
        if args.early_stopping > 0 and patience_counter >= args.early_stopping:
            logger.log('')
            logger.log(f'Early stopping triggered! No improvement for {args.early_stopping} epochs.')
            logger.log(f'Best accuracy: {best_acc:.2f}% at epoch {best_epoch}')
            break
        
        logger.log('-'*80)
    
    logger.log('')
    logger.log('='*80)
    logger.log(f'CrossKD training completed! Best accuracy: {best_acc:.2f}%')
    logger.log('='*80)
    writer.close()
    logger.close()


if __name__ == '__main__':
    main()
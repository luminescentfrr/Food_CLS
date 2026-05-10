"""
Training script for Food-101 classification
"""
import os
import yaml
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import time

from datasets.food101 import Food101Dataset, get_transforms
from models.backbones import build_backbone


def train_epoch(model, dataloader, criterion, optimizer, device, epoch, print_freq=50):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(enumerate(dataloader), total=len(dataloader), desc=f'Epoch {epoch}')
    for batch_idx, (images, labels) in pbar:
        images = images.to(device)
        labels = labels.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Statistics
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        # Update progress bar
        if (batch_idx + 1) % print_freq == 0:
            pbar.set_postfix({
                'loss': f'{running_loss/(batch_idx+1):.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
    
    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100. * correct / total
    
    return epoch_loss, epoch_acc


def validate(model, dataloader, criterion, device):
    """Validate the model"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc='Validating'):
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100. * correct / total
    
    return epoch_loss, epoch_acc


def get_lr_scheduler(optimizer, config):
    """Get learning rate scheduler"""
    scheduler_type = config['train']['lr_scheduler']
    
    if scheduler_type == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config['train']['epochs']
        )
    elif scheduler_type == 'step':
        scheduler = optim.lr_scheduler.StepLR(
            optimizer, step_size=30, gamma=0.1
        )
    elif scheduler_type == 'plateau':
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5
        )
    else:
        scheduler = None
    
    return scheduler


def main():
    parser = argparse.ArgumentParser(description='Train Food-101 Classification')
    parser.add_argument('--config', type=str, default='E:/InceptionNext/food101_cls/configs/food101_convnext.yaml',
                        help='Path to config file')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    args = parser.parse_args()
    
    # Load config
    print(f'Loading config from: {args.config}')
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Create directories
    os.makedirs(config['train']['save_dir'], exist_ok=True)
    os.makedirs(config['train']['log_dir'], exist_ok=True)
    
    # Build model
    print('Building model...')
    print(f'Backbone: {config["model"]["backbone"]}')
    print(f'Pretrained: {config["model"]["pretrained"]}')
    
    # Check for pretrained_path in config
    pretrained_path = config['model'].get('pretrained_path', None)
    if pretrained_path:
        print(f'[Config] pretrained_path found: {pretrained_path}')
        if os.path.exists(pretrained_path):
            print(f'[Config] Weight file exists: {pretrained_path}')
        else:
            print(f'[Config] WARNING: Weight file not found: {pretrained_path}')
    else:
        print(f'[Config] pretrained_path not found in config, will try to download from network')
    
    model = build_backbone(
        backbone_name=config['model']['backbone'],
        num_classes=config['data']['num_classes'],
        pretrained=config['model']['pretrained'],
        dropout=config['model'].get('dropout', 0.2),
        pretrained_path=pretrained_path  # Support local weight file
    )
    model = model.to(device)
    print(model)
    print(f'Model: {config["model"]["backbone"]}')
    print(f'Parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M')
    
    # Data loaders
    print('Loading datasets...')
    train_transform = get_transforms(config, split='train')
    val_transform = get_transforms(config, split='val')
    
    train_dataset = Food101Dataset(
        root_dir=config['data']['root'],
        split='train',
        transform=train_transform
    )
    val_dataset = Food101Dataset(
        root_dir=config['data']['root'],
        split='test',
        transform=val_transform
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['data']['batch_size'],
        shuffle=True,
        num_workers=config['data']['num_workers'],
        pin_memory=config['data']['pin_memory']
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['data']['batch_size'],
        shuffle=False,
        num_workers=config['data']['num_workers'],
        pin_memory=config['data']['pin_memory']
    )
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(),
        lr=config['train']['lr'],
        momentum=config['train']['momentum'],
        weight_decay=config['train']['weight_decay']
    )
    
    # Learning rate scheduler
    scheduler = get_lr_scheduler(optimizer, config)
    
    # TensorBoard writer
    writer = SummaryWriter(log_dir=config['train']['log_dir'])
    
    # Resume from checkpoint
    start_epoch = 0
    best_acc = 0.0
    
    if args.resume:
        print(f'Loading checkpoint from {args.resume}...')
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch']
        best_acc = checkpoint.get('best_acc', 0.0)
        print(f'Resumed from epoch {start_epoch}, best acc: {best_acc:.2f}%')
    
    # Training loop
    print('Starting training...')
    for epoch in range(start_epoch, config['train']['epochs']):
        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device, epoch,
            print_freq=config['train']['print_freq']
        )
        
        # Validate
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        # Update learning rate
        if scheduler:
            if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_loss)
            else:
                scheduler.step()
        
        # Log to TensorBoard
        writer.add_scalar('Loss/Train', train_loss, epoch)
        writer.add_scalar('Loss/Val', val_loss, epoch)
        writer.add_scalar('Accuracy/Train', train_acc, epoch)
        writer.add_scalar('Accuracy/Val', val_acc, epoch)
        writer.add_scalar('LearningRate', optimizer.param_groups[0]['lr'], epoch)
        
        # Print epoch summary
        print(f'Epoch {epoch+1}/{config["train"]["epochs"]}:')
        print(f'  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%')
        print(f'  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')
        print(f'  LR: {optimizer.param_groups[0]["lr"]:.6f}')
        
        # Save checkpoint
        is_best = val_acc > best_acc
        best_acc = max(val_acc, best_acc)
        
        checkpoint = {
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_acc': best_acc,
            'config': config
        }
        
        # Save latest
        torch.save(checkpoint, os.path.join(config['train']['save_dir'], 'latest.pth'))
        
        # Save best
        if is_best:
            torch.save(checkpoint, os.path.join(config['train']['save_dir'], 'best.pth'))
            print(f'  * New best model saved! Acc: {best_acc:.2f}%')
        
        # Save periodic checkpoint
        if (epoch + 1) % config['train']['save_freq'] == 0:
            torch.save(
                checkpoint,
                os.path.join(config['train']['save_dir'], f'checkpoint_epoch_{epoch+1}.pth')
            )
        
        print()
    
    print(f'Training completed! Best accuracy: {best_acc:.2f}%')
    writer.close()


if __name__ == '__main__':
    main()


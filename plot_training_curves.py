"""
Plot training and validation curves from training log
"""
import re
import matplotlib.pyplot as plt
import numpy as np

# Training log data extracted from the log
log_text = """
Epoch 1/50: Train Loss: 3.8856, Train Acc: 68.75% CrossKD Loss: 5.0248, CE Loss: 1.2275 Val Loss: 2.9523, Val Acc: 76.21% Val Acc (via Teacher Head): 72.72% LR: 0.000999
Epoch 2/50: Train Loss: 2.9989, Train Acc: 74.15% CrossKD Loss: 3.8688, CE Loss: 0.9689 Val Loss: 2.6554, Val Acc: 77.74% Val Acc (via Teacher Head): 74.84% LR: 0.000996
Epoch 3/50: Train Loss: 2.6364, Train Acc: 76.79% CrossKD Loss: 3.3900, CE Loss: 0.8779 Val Loss: 2.5541, Val Acc: 79.00% Val Acc (via Teacher Head): 75.84% LR: 0.000991
Epoch 4/50: Train Loss: 2.3650, Train Acc: 78.79% CrossKD Loss: 3.0363, CE Loss: 0.7989 Val Loss: 2.4549, Val Acc: 78.69% Val Acc (via Teacher Head): 75.32% LR: 0.000984
Epoch 5/50: Train Loss: 2.1572, Train Acc: 80.44% CrossKD Loss: 2.7652, CE Loss: 0.7384 Val Loss: 2.2809, Val Acc: 80.65% Val Acc (via Teacher Head): 77.14% LR: 0.000976
Epoch 6/50: Train Loss: 1.9820, Train Acc: 81.96% CrossKD Loss: 2.5384, CE Loss: 0.6837 Val Loss: 2.1704, Val Acc: 80.86% Val Acc (via Teacher Head): 78.00% LR: 0.000965
Epoch 7/50: Train Loss: 1.8306, Train Acc: 83.26% CrossKD Loss: 2.3448, CE Loss: 0.6309 Val Loss: 2.1889, Val Acc: 80.68% Val Acc (via Teacher Head): 77.97% LR: 0.000952
Epoch 8/50: Train Loss: 1.7020, Train Acc: 84.33% CrossKD Loss: 2.1793, CE Loss: 0.5883 Val Loss: 2.1118, Val Acc: 81.18% Val Acc (via Teacher Head): 78.13% LR: 0.000938
Epoch 9/50: Train Loss: 1.6044, Train Acc: 85.23% CrossKD Loss: 2.0567, CE Loss: 0.5489 Val Loss: 2.0617, Val Acc: 81.56% Val Acc (via Teacher Head): 78.32% LR: 0.000922
Epoch 10/50: Train Loss: 1.5034, Train Acc: 86.24% CrossKD Loss: 1.9278, CE Loss: 0.5132 Val Loss: 1.9567, Val Acc: 82.66% Val Acc (via Teacher Head): 79.64% LR: 0.000905
Epoch 11/50: Train Loss: 1.4169, Train Acc: 87.07% CrossKD Loss: 1.8188, CE Loss: 0.4791 Val Loss: 1.9514, Val Acc: 82.44% Val Acc (via Teacher Head): 79.34% LR: 0.000885
Epoch 12/50: Train Loss: 1.3357, Train Acc: 87.79% CrossKD Loss: 1.7168, CE Loss: 0.4465 Val Loss: 1.8894, Val Acc: 82.94% Val Acc (via Teacher Head): 80.08% LR: 0.000864
Epoch 13/50: Train Loss: 1.2692, Train Acc: 88.57% CrossKD Loss: 1.6351, CE Loss: 0.4153 Val Loss: 1.9130, Val Acc: 82.81% Val Acc (via Teacher Head): 79.73% LR: 0.000842
Epoch 14/50: Train Loss: 1.2208, Train Acc: 89.06% CrossKD Loss: 1.5746, CE Loss: 0.3954 Val Loss: 1.8874, Val Acc: 82.75% Val Acc (via Teacher Head): 79.66% LR: 0.000819
Epoch 15/50: Train Loss: 1.1486, Train Acc: 90.06% CrossKD Loss: 1.4859, CE Loss: 0.3614 Val Loss: 1.8399, Val Acc: 83.14% Val Acc (via Teacher Head): 79.92% LR: 0.000794
Epoch 16/50: Train Loss: 1.0967, Train Acc: 90.54% CrossKD Loss: 1.4215, CE Loss: 0.3389 Val Loss: 1.8602, Val Acc: 82.71% Val Acc (via Teacher Head): 79.71% LR: 0.000768
Epoch 17/50: Train Loss: 1.0444, Train Acc: 91.34% CrossKD Loss: 1.3576, CE Loss: 0.3136 Val Loss: 1.7865, Val Acc: 83.26% Val Acc (via Teacher Head): 80.53% LR: 0.000741
Epoch 18/50: Train Loss: 1.0028, Train Acc: 91.76% CrossKD Loss: 1.3062, CE Loss: 0.2949 Val Loss: 1.7525, Val Acc: 83.75% Val Acc (via Teacher Head): 80.71% LR: 0.000713
Epoch 19/50: Train Loss: 0.9495, Train Acc: 92.41% CrossKD Loss: 1.2412, CE Loss: 0.2689 Val Loss: 1.7486, Val Acc: 84.04% Val Acc (via Teacher Head): 81.07% LR: 0.000684
Epoch 20/50: Train Loss: 0.9200, Train Acc: 92.74% CrossKD Loss: 1.2047, CE Loss: 0.2555 Val Loss: 1.7022, Val Acc: 84.14% Val Acc (via Teacher Head): 80.96% LR: 0.000655
Epoch 21/50: Train Loss: 0.8721, Train Acc: 93.47% CrossKD Loss: 1.1468, CE Loss: 0.2310 Val Loss: 1.6958, Val Acc: 84.00% Val Acc (via Teacher Head): 80.95% LR: 0.000624
Epoch 22/50: Train Loss: 0.8419, Train Acc: 93.66% CrossKD Loss: 1.1095, CE Loss: 0.2175 Val Loss: 1.6649, Val Acc: 84.38% Val Acc (via Teacher Head): 81.47% LR: 0.000594
Epoch 23/50: Train Loss: 0.8058, Train Acc: 94.19% CrossKD Loss: 1.0649, CE Loss: 0.2013 Val Loss: 1.6727, Val Acc: 84.43% Val Acc (via Teacher Head): 81.11% LR: 0.000563
Epoch 24/50: Train Loss: 0.7694, Train Acc: 94.66% CrossKD Loss: 1.0201, CE Loss: 0.1843 Val Loss: 1.6431, Val Acc: 84.19% Val Acc (via Teacher Head): 81.59% LR: 0.000531
Epoch 25/50: Train Loss: 0.7383, Train Acc: 95.13% CrossKD Loss: 0.9823, CE Loss: 0.1689 Val Loss: 1.6464, Val Acc: 84.21% Val Acc (via Teacher Head): 81.09% LR: 0.000500
Epoch 26/50: Train Loss: 0.7125, Train Acc: 95.48% CrossKD Loss: 0.9514, CE Loss: 0.1549 Val Loss: 1.6272, Val Acc: 84.51% Val Acc (via Teacher Head): 81.45% LR: 0.000469
Epoch 27/50: Train Loss: 0.6834, Train Acc: 95.82% CrossKD Loss: 0.9149, CE Loss: 0.1431 Val Loss: 1.6161, Val Acc: 84.59% Val Acc (via Teacher Head): 81.65% LR: 0.000437
Epoch 28/50: Train Loss: 0.6561, Train Acc: 96.27% CrossKD Loss: 0.8816, CE Loss: 0.1299 Val Loss: 1.6377, Val Acc: 84.51% Val Acc (via Teacher Head): 81.43% LR: 0.000406
Epoch 29/50: Train Loss: 0.6332, Train Acc: 96.55% CrossKD Loss: 0.8540, CE Loss: 0.1181 Val Loss: 1.6033, Val Acc: 84.70% Val Acc (via Teacher Head): 81.51% LR: 0.000376
Epoch 30/50: Train Loss: 0.6067, Train Acc: 96.98% CrossKD Loss: 0.8202, CE Loss: 0.1087 Val Loss: 1.6119, Val Acc: 84.67% Val Acc (via Teacher Head): 81.52% LR: 0.000345
Epoch 31/50: Train Loss: 0.5850, Train Acc: 97.26% CrossKD Loss: 0.7932, CE Loss: 0.0990 Val Loss: 1.5961, Val Acc: 84.70% Val Acc (via Teacher Head): 81.71% LR: 0.000316
Epoch 32/50: Train Loss: 0.5630, Train Acc: 97.50% CrossKD Loss: 0.7658, CE Loss: 0.0899 Val Loss: 1.6142, Val Acc: 84.48% Val Acc (via Teacher Head): 81.36% LR: 0.000287
Epoch 33/50: Train Loss: 0.5451, Train Acc: 97.73% CrossKD Loss: 0.7428, CE Loss: 0.0839 Val Loss: 1.6021, Val Acc: 84.79% Val Acc (via Teacher Head): 81.84% LR: 0.000259
Epoch 34/50: Train Loss: 0.5264, Train Acc: 97.97% CrossKD Loss: 0.7197, CE Loss: 0.0754 Val Loss: 1.6012, Val Acc: 84.75% Val Acc (via Teacher Head): 81.69% LR: 0.000232
Epoch 35/50: Train Loss: 0.5097, Train Acc: 98.25% CrossKD Loss: 0.6985, CE Loss: 0.0693 Val Loss: 1.5935, Val Acc: 84.86% Val Acc (via Teacher Head): 81.73% LR: 0.000206
Epoch 36/50: Train Loss: 0.4937, Train Acc: 98.38% CrossKD Loss: 0.6775, CE Loss: 0.0649 Val Loss: 1.6041, Val Acc: 84.61% Val Acc (via Teacher Head): 81.61% LR: 0.000181
Epoch 37/50: Train Loss: 0.4799, Train Acc: 98.60% CrossKD Loss: 0.6603, CE Loss: 0.0590 Val Loss: 1.6013, Val Acc: 84.68% Val Acc (via Teacher Head): 81.55% LR: 0.000158
Epoch 38/50: Train Loss: 0.4670, Train Acc: 98.74% CrossKD Loss: 0.6437, CE Loss: 0.0546 Val Loss: 1.6045, Val Acc: 84.74% Val Acc (via Teacher Head): 81.74% LR: 0.000136
Epoch 39/50: Train Loss: 0.4553, Train Acc: 98.83% CrossKD Loss: 0.6278, CE Loss: 0.0527 Val Loss: 1.5944, Val Acc: 84.81% Val Acc (via Teacher Head): 81.58% LR: 0.000115
Epoch 40/50: Train Loss: 0.4453, Train Acc: 98.95% CrossKD Loss: 0.6150, CE Loss: 0.0496 Val Loss: 1.6029, Val Acc: 84.71% Val Acc (via Teacher Head): 81.35% LR: 0.000095
Epoch 41/50: Train Loss: 0.4366, Train Acc: 99.07% CrossKD Loss: 0.6035, CE Loss: 0.0473 Val Loss: 1.5969, Val Acc: 84.53% Val Acc (via Teacher Head): 81.63% LR: 0.000078
Epoch 42/50: Train Loss: 0.4275, Train Acc: 99.13% CrossKD Loss: 0.5914, CE Loss: 0.0449 Val Loss: 1.5942, Val Acc: 84.59% Val Acc (via Teacher Head): 81.68% LR: 0.000062
Epoch 43/50: Train Loss: 0.4213, Train Acc: 99.19% CrossKD Loss: 0.5835, CE Loss: 0.0428 Val Loss: 1.6089, Val Acc: 84.63% Val Acc (via Teacher Head): 81.58% LR: 0.000048
Epoch 44/50: Train Loss: 0.4158, Train Acc: 99.27% CrossKD Loss: 0.5763, CE Loss: 0.0413 Val Loss: 1.6076, Val Acc: 84.60% Val Acc (via Teacher Head): 81.47% LR: 0.000035
Epoch 45/50: Train Loss: 0.4110, Train Acc: 99.26% CrossKD Loss: 0.5696, CE Loss: 0.0410 Val Loss: 1.6041, Val Acc: 84.59% Val Acc (via Teacher Head): 81.33% LR: 0.000024
Epoch 46/50: Train Loss: 0.4066, Train Acc: 99.34% CrossKD Loss: 0.5641, CE Loss: 0.0391 Val Loss: 1.6079, Val Acc: 84.77% Val Acc (via Teacher Head): 81.34% LR: 0.000016
Epoch 47/50: Train Loss: 0.4051, Train Acc: 99.35% CrossKD Loss: 0.5620, CE Loss: 0.0389 Val Loss: 1.6033, Val Acc: 84.71% Val Acc (via Teacher Head): 81.49% LR: 0.000009
Epoch 48/50: Train Loss: 0.4022, Train Acc: 99.33% CrossKD Loss: 0.5578, CE Loss: 0.0392 Val Loss: 1.6028, Val Acc: 84.73% Val Acc (via Teacher Head): 81.62% LR: 0.000004
Epoch 49/50: Train Loss: 0.4009, Train Acc: 99.41% CrossKD Loss: 0.5566, CE Loss: 0.0377 Val Loss: 1.6130, Val Acc: 84.69% Val Acc (via Teacher Head): 81.42% LR: 0.000001
Epoch 50/50: Train Loss: 0.4011, Train Acc: 99.36% CrossKD Loss: 0.5566, CE Loss: 0.0384 Val Loss: 1.6057, Val Acc: 84.65% Val Acc (via Teacher Head): 81.56% LR: 0.000000
"""

def parse_log(log_text):
    """Parse training log and extract metrics"""
    epochs = []
    train_losses = []
    train_accs = []
    val_losses = []
    val_accs = []
    crosskd_losses = []
    ce_losses = []
    
    # Pattern to match epoch lines
    pattern = r'Epoch (\d+)/\d+.*?Train Loss: ([\d.]+).*?Train Acc: ([\d.]+)%.*?CrossKD Loss: ([\d.]+).*?CE Loss: ([\d.]+).*?Val Loss: ([\d.]+).*?Val Acc: ([\d.]+)%'
    
    for line in log_text.strip().split('\n'):
        match = re.search(pattern, line)
        if match:
            epoch = int(match.group(1))
            train_loss = float(match.group(2))
            train_acc = float(match.group(3))
            crosskd_loss = float(match.group(4))
            ce_loss = float(match.group(5))
            val_loss = float(match.group(6))
            val_acc = float(match.group(7))
            
            epochs.append(epoch)
            train_losses.append(train_loss)
            train_accs.append(train_acc)
            val_losses.append(val_loss)
            val_accs.append(val_acc)
            crosskd_losses.append(crosskd_loss)
            ce_losses.append(ce_loss)
    
    return epochs, train_losses, train_accs, val_losses, val_accs, crosskd_losses, ce_losses


def plot_curves(epochs, train_losses, train_accs, val_losses, val_accs, save_path='training_curves.png'):
    """Plot training and validation curves"""
    # Set style
    try:
        plt.style.use('seaborn-v0_8-darkgrid')
    except:
        try:
            plt.style.use('seaborn-darkgrid')
        except:
            plt.style.use('default')
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot Loss
    ax1 = axes[0]
    ax1.plot(epochs, train_losses, 'b-', label='Train Loss', linewidth=2, marker='o', markersize=4)
    ax1.plot(epochs, val_losses, 'r-', label='Val Loss', linewidth=2, marker='s', markersize=4)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim([1, max(epochs)])
    
    # Plot Accuracy
    ax2 = axes[1]
    ax2.plot(epochs, train_accs, 'b-', label='Train Acc', linewidth=2, marker='o', markersize=4)
    ax2.plot(epochs, val_accs, 'r-', label='Val Acc', linewidth=2, marker='s', markersize=4)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy (%)', fontsize=12)
    ax2.set_title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim([1, max(epochs)])
    
    # Add best validation accuracy annotation
    best_epoch = epochs[np.argmax(val_accs)]
    best_acc = max(val_accs)
    ax2.annotate(f'Best: {best_acc:.2f}% @ Epoch {best_epoch}',
                xy=(best_epoch, best_acc), xytext=(best_epoch + 5, best_acc - 2),
                arrowprops=dict(arrowstyle='->', color='red', lw=1.5),
                fontsize=10, color='red', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.7))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'Training curves saved to {save_path}')
    plt.close()


def main():
    # Parse log
    epochs, train_losses, train_accs, val_losses, val_accs, crosskd_losses, ce_losses = parse_log(log_text)
    
    print(f'Parsed {len(epochs)} epochs')
    print(f'Best validation accuracy: {max(val_accs):.2f}% at epoch {epochs[np.argmax(val_accs)]}')
    
    # Plot curves
    plot_curves(epochs, train_losses, train_accs, val_losses, val_accs)


if __name__ == '__main__':
    main()


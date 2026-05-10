"""
Visualize Food-101 dataset samples
Visualize sample images from all 101 classes or a specific class
"""
import os
from collections import defaultdict
import random
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np


def load_samples(root_dir, split='train'):
    """Load samples from split file"""
    meta_file = os.path.join(root_dir, 'meta', f'{split}.txt')
    samples = []
    
    with open(meta_file, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                class_name, image_id = line.split('/')
                image_path = os.path.join(root_dir, 'images', class_name, f'{image_id}.jpg')
                if os.path.exists(image_path):
                    samples.append((class_name, image_id))
    
    return samples


def visualize_samples(root_dir, split='train', samples_per_class=1, output_path=None, 
                      grid_cols=10, image_size=128, seed=42):
    """
    Visualize sample images from each class in Food-101 dataset
    
    Args:
        root_dir: Root directory of food-101 dataset
        split: 'train' or 'test'
        samples_per_class: Number of sample images per class to display
        output_path: Path to save visualization (if None, will display)
        grid_cols: Number of columns in the grid
        image_size: Size to resize images for display
        seed: Random seed
    """
    random.seed(seed)
    
    # Load all samples
    print(f'Loading {split} samples...')
    all_samples = load_samples(root_dir, split)
    
    # Group by class
    class_samples = defaultdict(list)
    for class_name, image_id in all_samples:
        class_samples[class_name].append(image_id)
    
    # Sort classes for consistent display
    sorted_classes = sorted(class_samples.keys())
    num_classes = len(sorted_classes)
    
    print(f'Found {num_classes} classes')
    print(f'Visualizing {samples_per_class} sample(s) per class...')
    
    # Calculate grid dimensions
    grid_rows = int(np.ceil(num_classes / grid_cols))
    
    # Create figure with appropriate size (optimized for file size)
    # Use smaller figure size to reduce memory usage
    fig_width = grid_cols * (image_size / 100) * 0.5  # Reduce by 50%
    fig_height = grid_rows * (image_size / 100) * 0.5
    fig = plt.figure(figsize=(fig_width, fig_height), dpi=100)
    gs = gridspec.GridSpec(grid_rows, grid_cols, figure=fig, 
                          hspace=0, wspace=0)
    
    # Load and display images
    for idx, class_name in enumerate(sorted_classes):
        row = idx // grid_cols
        col = idx % grid_cols
        ax = fig.add_subplot(gs[row, col])
        
        # Select random samples from this class
        image_ids = class_samples[class_name]
        n_samples = min(samples_per_class, len(image_ids))
        selected_ids = random.sample(image_ids, n_samples)
        
        # Load and combine images if multiple samples
        images = []
        for image_id in selected_ids:
            image_path = os.path.join(root_dir, 'images', class_name, f'{image_id}.jpg')
            if os.path.exists(image_path):
                try:
                    img = Image.open(image_path).convert('RGB')
                    img = img.resize((image_size, image_size), Image.Resampling.LANCZOS)
                    images.append(np.array(img))
                except Exception as e:
                    print(f'Warning: Failed to load {image_path}: {e}')
        
        if images:
            if len(images) == 1:
                # Single image
                ax.imshow(images[0])
            else:
                # Multiple images - create a grid
                if len(images) == 2:
                    combined = np.hstack(images)
                elif len(images) == 4:
                    top = np.hstack([images[0], images[1]])
                    bottom = np.hstack([images[2], images[3]])
                    combined = np.vstack([top, bottom])
                else:
                    # For other numbers, just show first image
                    combined = images[0]
                ax.imshow(combined)
        
        # No title, no gaps
        ax.axis('off')
        
        if (idx + 1) % 10 == 0:
            print(f'  Processed {idx + 1}/{num_classes} classes...')
    
    # No title
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0, wspace=0, hspace=0)
    
    # Save or display
    if output_path:
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
        # Use optimized settings for smaller file size
        # Lower DPI for smaller file size
        if output_path.lower().endswith('.jpg') or output_path.lower().endswith('.jpeg'):
            plt.savefig(output_path, dpi=100, bbox_inches='tight', pad_inches=0, 
                       facecolor='white', quality=85)
        else:
            # PNG format - use lower DPI and compression
            plt.savefig(output_path, dpi=100, bbox_inches='tight', pad_inches=0, 
                       facecolor='white')
        print(f'\nVisualization saved to: {output_path}')
    else:
        plt.show()
    
    plt.close()


def visualize_class_samples(root_dir, class_name, split='train', num_samples=16, 
                           output_path=None, grid_cols=4, image_size=224, seed=42):
    """
    Visualize multiple samples from a specific class
    
    Args:
        root_dir: Root directory of food-101 dataset
        class_name: Name of the class to visualize
        split: 'train' or 'test'
        num_samples: Number of samples to display
        output_path: Path to save visualization
        grid_cols: Number of columns in the grid
        image_size: Size to resize images for display
        seed: Random seed
    """
    random.seed(seed)
    
    # Load samples for this class
    all_samples = load_samples(root_dir, split)
    class_samples = [img_id for cls, img_id in all_samples if cls == class_name]
    
    if not class_samples:
        print(f'No samples found for class: {class_name}')
        return
    
    num_samples = min(num_samples, len(class_samples))
    selected_ids = random.sample(class_samples, num_samples)
    
    # Calculate grid dimensions
    grid_rows = int(np.ceil(num_samples / grid_cols))
    
    # Create figure (optimized for file size)
    fig, axes = plt.subplots(grid_rows, grid_cols, 
                             figsize=(grid_cols * (image_size / 100) * 0.5, 
                                     grid_rows * (image_size / 100) * 0.5),
                             dpi=100)
    if grid_rows == 1:
        axes = axes.reshape(1, -1)
    if grid_cols == 1:
        axes = axes.reshape(-1, 1)
    
    # Flatten axes for easier iteration
    axes_flat = axes.flatten()
    
    # Load and display images
    for idx, image_id in enumerate(selected_ids):
        ax = axes_flat[idx]
        image_path = os.path.join(root_dir, 'images', class_name, f'{image_id}.jpg')
        
        if os.path.exists(image_path):
            try:
                img = Image.open(image_path).convert('RGB')
                img = img.resize((image_size, image_size), Image.Resampling.LANCZOS)
                ax.imshow(img)
                # No title
            except Exception as e:
                print(f'Warning: Failed to load {image_path}: {e}')
                ax.text(0.5, 0.5, 'Failed to load', ha='center', va='center')
        else:
            ax.text(0.5, 0.5, 'Not found', ha='center', va='center')
        
        ax.axis('off')
    
    # Hide unused subplots
    for idx in range(num_samples, len(axes_flat)):
        axes_flat[idx].axis('off')
    
    # No title, no gaps
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0, wspace=0, hspace=0)
    
    # Save or display
    if output_path:
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
        # Use optimized settings for smaller file size
        if output_path.lower().endswith('.jpg') or output_path.lower().endswith('.jpeg'):
            plt.savefig(output_path, dpi=100, bbox_inches='tight', pad_inches=0, 
                       facecolor='white', quality=85)
        else:
            # PNG format - use lower DPI
            plt.savefig(output_path, dpi=100, bbox_inches='tight', pad_inches=0, 
                       facecolor='white')
        print(f'Visualization saved to: {output_path}')
    else:
        plt.show()
    
    plt.close()


def count_samples_per_class(root_dir, split='train', save_to_file=None):
    """
    Count number of samples per class in Food-101 dataset
    
    Args:
        root_dir: Root directory of food-101 dataset
        split: 'train' or 'test' or 'all' (both train and test)
        save_to_file: Path to save statistics to file (optional)
    
    Returns:
        dict: Dictionary mapping class names to sample counts
    """
    if split == 'all':
        splits = ['train', 'test']
    else:
        splits = [split]
    
    all_stats = {}
    
    for current_split in splits:
        print(f'\nCounting samples in {current_split} split...')
        all_samples = load_samples(root_dir, current_split)
        
        # Group by class
        class_counts = defaultdict(int)
        for class_name, image_id in all_samples:
            class_counts[class_name] += 1
        
        # Sort by class name
        sorted_classes = sorted(class_counts.keys())
        
        print(f'\n{current_split.upper()} Split Statistics:')
        print('=' * 60)
        print(f'{"Class Name":<30} {"Count":>10}')
        print('-' * 60)
        
        total_samples = 0
        for class_name in sorted_classes:
            count = class_counts[class_name]
            total_samples += count
            print(f'{class_name:<30} {count:>10}')
            all_stats[f'{class_name}_{current_split}'] = count
        
        print('-' * 60)
        print(f'{"Total":<30} {total_samples:>10}')
        print(f'Number of classes: {len(sorted_classes)}')
        print(f'Average samples per class: {total_samples / len(sorted_classes):.2f}')
        
        # Find min and max
        counts = list(class_counts.values())
        min_count = min(counts)
        max_count = max(counts)
        min_classes = [cls for cls, cnt in class_counts.items() if cnt == min_count]
        max_classes = [cls for cls, cnt in class_counts.items() if cnt == max_count]
        
        print(f'\nMin samples: {min_count} (classes: {", ".join(min_classes)})')
        print(f'Max samples: {max_count} (classes: {", ".join(max_classes)})')
    
    # Save to file if requested
    if save_to_file:
        with open(save_to_file, 'w', encoding='utf-8') as f:
            f.write('Food-101 Dataset Statistics\n')
            f.write('=' * 60 + '\n\n')
            for current_split in splits:
                f.write(f'{current_split.upper()} Split:\n')
                f.write('-' * 60 + '\n')
                all_samples = load_samples(root_dir, current_split)
                class_counts = defaultdict(int)
                for class_name, image_id in all_samples:
                    class_counts[class_name] += 1
                sorted_classes = sorted(class_counts.keys())
                for class_name in sorted_classes:
                    f.write(f'{class_name}: {class_counts[class_name]}\n')
                f.write('\n')
        print(f'\nStatistics saved to: {save_to_file}')
    
    return all_stats


def main():
    # ========== 配置参数 ==========
    # 数据集路径
    ROOT_DIR = 'E:/InceptionNext/food101_cls/data/food-101'  # 修改为你的数据集路径
    
    # 统计选项
    COUNT_SAMPLES = True  # 是否统计每个类别的图片数量
    STATS_SPLIT = 'all'  # 'train', 'test', 或 'all' (统计所有)
    STATS_OUTPUT = 'food101_statistics.txt'  # 统计结果保存路径，None 则不保存
    
    # 可视化选项
    SPLIT = 'train'  # 'train' 或 'test'
    SAMPLES_PER_CLASS = 1  # 每个类别显示的样本数（用于所有类别可视化）
    OUTPUT_PATH = 'food101_samples.png'  # 保存路径，None 则显示不保存
    GRID_COLS = 10  # 网格列数
    IMAGE_SIZE = 256  # 图像显示尺寸（建议128-256，512会生成很大的文件）
    SEED = 42  # 随机种子
    
    # 单个类别可视化（如果指定，则只可视化该类别）
    VISUALIZE_CLASS = None  # 例如: 'apple_pie'，None 则可视化所有类别
    NUM_SAMPLES = 10  # 单个类别视图的样本数
    
    # ========== 执行统计 ==========
    if COUNT_SAMPLES:
        count_samples_per_class(
            root_dir=ROOT_DIR,
            split=STATS_SPLIT,
            save_to_file=STATS_OUTPUT
        )
    
    # ========== 执行可视化 ==========
    if VISUALIZE_CLASS:
        # 可视化指定类别
        print(f'\nVisualizing class: {VISUALIZE_CLASS}')
        visualize_class_samples(
            root_dir=ROOT_DIR,
            class_name=VISUALIZE_CLASS,
            split=SPLIT,
            num_samples=NUM_SAMPLES,
            output_path=OUTPUT_PATH,
            grid_cols=int(np.sqrt(NUM_SAMPLES)),
            image_size=IMAGE_SIZE,
            seed=SEED
        )
    else:
        # 可视化所有类别
        print(f'\nVisualizing all classes from {SPLIT} split...')
        if OUTPUT_PATH is None:
            OUTPUT_PATH = f'food101_samples_{SPLIT}.png'
        visualize_samples(
            root_dir=ROOT_DIR,
            split=SPLIT,
            samples_per_class=SAMPLES_PER_CLASS,
            output_path=OUTPUT_PATH,
            grid_cols=GRID_COLS,
            image_size=IMAGE_SIZE,
            seed=SEED
        )


if __name__ == '__main__':
    main()







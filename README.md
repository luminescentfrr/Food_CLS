# Food-101 Distillation Project

This repository provides a knowledge distillation codebase for the Food-101 image classification task. The project focuses on improving the performance of lightweight models through a teacher-student paradigm, and supports teacher feature precomputation, distillation training, standard classification training and evaluation, zero-shot evaluation, and Grad-CAM visualization.

## Core Steps


1. Load a high-performing teacher model
2. Precompute teacher features
3. Train student models with the distillation script
4. Evaluate distilled and non-distilled models in a unified way
5. Analyze model attention regions and misclassified samples

## Features

- Knowledge distillation as the main workflow, supporting teacher-student training
- Teacher feature precomputation to reduce overhead during distillation training
- Support for multiple student and teacher backbones
  - `EfficientNet`
  - `MobileNetV2`
  - `ResNet`
  - `ViT`
  - `ConvNeXt`
  - `InceptionNeXt`
- Support for ImageNet pretrained weights and local checkpoint files
- Scripts for distillation training, standard training, validation, and test evaluation
- OpenCLIP zero-shot classification evaluation as an additional baseline
- Grad-CAM visualization support
- Configuration-driven setup for easy switching of distillation hyperparameters and experiment settings

## Directory Structure

```text
food101_cls/
├── configs/                       # Training, distillation, and evaluation configs
├── docs/                          # Documentation
├── scripts/                       # Dataset and experiment helper scripts
├── src/                           # Core training, distillation, evaluation, model, and dataset code
├── food_prompts.csv               # Zero-shot classification prompts
├── plot_training_curves.py        # Training curve plotting script
├── requirements.txt               # Python dependencies
└── README.md
```

## Environment Dependencies

Python 3.9+ is recommended. Then install the dependencies:

```bash
pip install -r requirements.txt
```

If you are using a CUDA environment, install `torch` and `torchvision` versions that match your GPU and PyTorch setup first.

## Dataset Preparation

This project uses the Food-101 dataset by default. The directory structure should look like this:

```text
food-101/
├── images/
│   ├── apple_pie/
│   ├── baklava/
│   └── ...
└── meta/
    ├── classes.txt
    ├── train.txt
    └── test.txt
```

Where:

- `classes.txt`: one class name per line, for a total of 101 classes
- `train.txt`: formatted as `class_name/image_id`
- `test.txt`: formatted as `class_name/image_id`

If your dataset does not follow this structure, please reorganize it into the same format first.

## Distillation Workflow

It is recommended to split the experiment into the following steps:

### 1. Prepare the Teacher Model

Teacher model: OpenCLIP-L

### 2. Precompute Teacher Features

The repository includes `src/precompute_teacher_features.py`, which can be used to extract teacher features, logits, or intermediate representations in advance for reuse in later distillation training.

Benefits of this approach:

- Reduces repeated forward-pass overhead during distillation training
- Improves experiment reproducibility and efficiency
- Makes offline batch experiments easier

### 3. Train the Student Model

Use `src/train_distill.py` to start distillation training. Student models are usually chosen from lightweight backbones such as:

- `mobilenet_v2`
- Other lightweight architectures suitable for deployment

### 4. Unified Evaluation

After distillation, compare the following using the evaluation scripts:

- Teacher baseline
- Student baseline
- Distilled student

Focus on:

- Top-1 Accuracy
- Top-5 Accuracy
- Macro-F1
- Per-class accuracy

### 5. Visualization and Analysis

You can combine Grad-CAM and confusion matrices to analyze whether the distilled model focuses on more reasonable regions and whether errors are concentrated in only a few classes.

## Distillation Training

```bash
python src/train_distill.py --config configs/food101_convnext.yaml
```

If the distillation script supports teacher checkpoints, feature caches, or distillation config parameters, please modify them according to the script defaults and configuration file instructions.

## Evaluation

Evaluate a trained model on the test set:

```bash
python src/eval.py
```

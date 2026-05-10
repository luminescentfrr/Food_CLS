# Grad-CAM 特征层选择分析

## CrossKD 训练中的模型结构

### MobileNet v2 结构
```
Input [B, 3, H, W]
  ↓
model.features [B, 1280, H', W']  ← **Grad-CAM 应该在这里**
  ↓
F.adaptive_avg_pool2d [B, 1280, 1, 1]  ← 空间信息丢失
  ↓
model.classifier [B, 101]  ← 分类logits
```

### CrossKD 流程
```
Student Features (1280) → Projector (1024) → Teacher Head → Logits (101)
```

## 为什么选择 `model.features` 的最后一层？

### 1. **保留空间信息**
- `model.features` 输出: `[B, 1280, H', W']` - **有空间维度**
- `F.adaptive_avg_pool2d` 后: `[B, 1280, 1, 1]` - **空间信息丢失**
- Grad-CAM 需要空间信息来生成热图

### 2. **特征语义性**
- `model.features` 的最后一层是分类器之前的最后一层特征
- 包含最丰富的语义信息
- 在 CrossKD 中，这一层被投影到教师空间，是知识蒸馏的关键层

### 3. **MobileNet v2 的 `features` 模块**
- `model.features` 是一个 `nn.Sequential`
- 包含多个 InvertedResidual blocks
- 最后一层是 `Conv2d`，输出 1280 通道
- 这一层在全局平均池化之前，保留了完整的空间分辨率

## 推荐配置

### 方法 1: 使用自动检测（推荐）
```python
# 在 cam.py 中
target_layer = 'last'  # 或 'last_conv'
# 会自动找到 model.features[-1]
```

### 方法 2: 明确指定
```python
# 在 cam.py 中
target_layer = 'features'  # 会找到 model.features 模块
# 或者
target_layer = 'features.18'  # 如果知道具体索引
```

### 方法 3: 在配置文件中指定
```yaml
# configs/food101_mobilenet.yaml
cam:
  target_layer: 'last'  # 或 'features'
```

## 验证方法

可以通过以下代码验证选择的层：
```python
import torch
from models.backbones import build_backbone

model = build_backbone('mobilenet_v2', num_classes=101, pretrained=False)
x = torch.randn(1, 3, 224, 224)

# 检查 features 模块
print(f"Features module type: {type(model.features)}")
print(f"Features module length: {len(model.features)}")
print(f"Last layer in features: {model.features[-1]}")

# 检查输出形状
features = model.features(x)
print(f"Features output shape: {features.shape}")  # [1, 1280, 7, 7] (假设输入224x224)
```

## 总结

**最佳选择**: `model.features` 的最后一层（`features[-1]`）

**原因**:
1. ✅ 保留空间信息（H', W'）
2. ✅ 包含丰富的语义特征（1280 通道）
3. ✅ 是 CrossKD 知识蒸馏的关键层
4. ✅ 在全局池化之前，适合 Grad-CAM

**使用方式**: 
- 在 `cam.py` 中使用 `target_layer='last'` 让自动检测处理
- 或直接指定 `target_layer='features'` 使用整个 features 模块






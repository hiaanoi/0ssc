# Phase 2.1 学习笔记：ShapeNet-Part 数据格式分析

## 数据集概览

ShapeNet-Part 是一个**物体部件分割**数据集，包含 5 个物体类别，每个物体有 8 个 partial views。

### 数据统计

| 类别 | Category ID | 训练实例数 | Part 数量 | Part 标签范围 | Partial View 数 |
|------|-------------|-----------|----------|--------------|----------------|
| airplane | 02691156 | 2,521 | 4 | 0-3 | 8 |
| car | 02958343 | 680 | 4 | 8-11 (→0-3) | 8 |
| chair | 03001627 | 3,164 | 4 | 12-15 (→0-3) | 8 |
| lamp | 03636649 | 1,379 | 4 | 24-27 (→0-3) | 8 |
| table | 04379243 | 3,518 | 3 | 47-49 (→0-2) | 8 |

### 文件结构

```
shapenet_data/
├── train/
│   └── {category_id}/
│       └── {instance_id}/
│           ├── gt_with_seg.npy       # (16384, 4) - xyz + seg_label
│           └── partial/
│               ├── 00_with_seg.npy   # partial view 0
│               ├── 01_with_seg.npy   # partial view 1
│               └── ...
├── val/
└── test/
```

## 数据格式详解

### GT 文件

```
gt_with_seg.npy: shape (16384, 4)
├── 列 0-2: xyz 坐标 (float64)
│   范围: [-0.5, 0.5]  (已归一化到单位球)
└── 列 3: 语义标签 (int64)
    - 原始标签值 (需要做偏移)
```

### Partial View 文件

```
{view_id}_with_seg.npy: shape (N, 4)
├── 列 0-2: xyz 坐标 (float64)
└── 列 3: 语义标签 (int64)
    - 注意: Partial view 也包含标签
```

### 点数对比

| 类型 | 典型点数 | 说明 |
|------|---------|------|
| GT | 16,384 | 固定点数 |
| Partial | 500-2000 | 不固定，取决于视角 |

## 与 SSC-PC 的对比

| 特性 | SSC-PC | ShapeNet-Part |
|------|--------|---------------|
| **点数规模** | ~100,000 | ~2,000 (partial) / 16,384 (GT) |
| **场景类型** | 室外场景 | 单个物体 |
| **空间范围** | ~40m x 40m x 10m | ~1m 直径 (单位球) |
| **是否有 RGB** | 可选 | 无 |
| **类别数** | 16 | 5 (物体) + 4 (parts) |
| **配对方式** | scene_input ↔ scene_gt | partial_view ↔ gt |
| **输入多样性** | 每个 scene 1 个 input | 每个 instance 8 个 views |

## Part 标签映射

ShapeNet-Part 的标签是原始的 ShapeNet Part 标签，需要映射到 0 开始的范围：

### 原始标签 vs 映射后标签

| 类别 | 原始标签 | 映射后 | 说明 |
|------|---------|--------|------|
| airplane | 0, 1, 2, 3 | 0, 1, 2, 3 | 无需偏移 |
| car | 8, 9, 10, 11 | 0, 1, 2, 3 | 偏移 -8 |
| chair | 12, 13, 14, 15 | 0, 1, 2, 3 | 偏移 -12 |
| lamp | 24, 25, 26, 27 | 0, 1, 2, 3 | 偏移 -24 |
| table | 47, 48, 49 | 0, 1, 2 | 偏移 -47 |

### 注意事项

1. **table 类别只有 3 个 parts**：映射后标签为 0, 1, 2，而不是 0, 1, 2, 3
2. **num_classes=4**：模型需要支持 4 类输出
3. **table 的第 4 个 part 被忽略**：因为 num_classes=4

## 数据集划分

```python
# shapenet_part_completion.py 中的配置
WINDOWS = {
    'train': [...]  # 来自数据目录
    'val': [...]    # 来自数据目录
    'test': [...]   # 来自数据目录
}
```

## 训练样本数计算

```
总训练样本数 = Σ (实例数 × partial_view数)
            = (2521 + 680 + 3164 + 1379 + 3518) × 8
            = 11,262 × 8
            = 90,096 个训练样本
```

## 坐标系

- **坐标范围**: [-0.5, 0.5] (单位球归一化)
- **坐标系**: 右手坐标系 (x: 右, y: 前, z: 上)
- **中心**: 物体中心对齐到原点

## 预处理注意事项

### 1. 标签偏移

```python
# 映射公式
label_offset = PART_MIN[category]  # 类别起始偏移
label = raw_label - label_offset   # 映射到 0 开始
```

### 2. 点数差异

- **GT**: 固定 16,384 点
- **Partial**: 可变点数 (500-2000)
- **策略**: 不做点数对齐，模型需要处理不同点数的输入

### 3. 几何特征

由于无 RGB，只能使用几何特征：
- `linearity`: 线性度
- `planarity`: 平面度
- `scattering`: 散度
- `verticality`: 垂直度

# Phase 2.4 学习笔记：ShapeNet-Part 预处理流程验证

## 验证脚本

以下脚本用于验证预处理流程（需要先安装 pycut_pursuit）：

```python
#!/usr/bin/env python3
"""
ShapeNet-Part 预处理流程验证脚本

使用方法:
    python scripts/test_shapenet_preprocessing.py

前提条件:
    pip install pycut-pursuit
"""

import numpy as np
import torch
from pathlib import Path

# 数据路径
DATA_ROOT = Path("data/shapenet_data")
TRAIN_DIR = DATA_ROOT / "train"

# 类别映射
CATEGORIES = {
    "airplane": "02691156",
    "car": "02958343",
    "chair": "03001627",
    "lamp": "03636649",
    "table": "04379243",
}


def load_sample(category: str, sample_idx: int = 0):
    """加载一个样本的 GT 和 Partial view"""
    cat_id = CATEGORIES[category]
    cat_dir = TRAIN_DIR / cat_id

    # 找到第一个实例
    instances = sorted([d for d in cat_dir.iterdir() if d.is_dir()])
    inst_dir = instances[sample_idx]

    # 加载 GT
    gt = np.load(inst_dir / "gt_with_seg.npy")
    print(f"\n{category}/{inst_dir.name} GT: {gt.shape}")

    # 加载第一个 partial view
    partial_dir = inst_dir / "partial"
    partial_files = sorted(partial_dir.glob("*.npy"))
    partial = np.load(partial_files[0])
    print(f"  Partial[0]: {partial.shape}")

    return gt, partial


def analyze_labels(gt: np.ndarray, category: str):
    """分析标签分布"""
    labels = gt[:, 3].astype(int)
    unique = np.unique(labels)
    print(f"  唯一标签: {unique}")

    # 验证标签范围
    part_min = {
        "airplane": 0, "car": 8, "chair": 12,
        "lamp": 24, "table": 47
    }[category]

    print(f"  标签偏移: -{part_min}")
    mapped_labels = labels - part_min
    mapped_unique = np.unique(mapped_labels)
    print(f"  映射后标签: {mapped_unique}")
    print(f"  映射后范围: [{mapped_labels.min()}, {mapped_labels.max()}]")


def test_dataset_instantiation():
    """测试 Dataset 能否正常实例化"""
    print("\n" + "=" * 60)
    print("测试 1: Dataset 实例化")
    print("=" * 60)

    try:
        from src.datasets import ShapeNetPartCompletion

        dataset = ShapeNetPartCompletion(
            root=str(DATA_ROOT),
            split="test",
            transform=None,
            pre_transform=None,
        )
        print(f"✓ Dataset 实例化成功")
        print(f"  - 类别数: {dataset.num_classes}")
        print(f"  - 类别名: {dataset.class_names}")
        print(f"  - stuff 类: {dataset.stuff_classes}")
        return dataset
    except Exception as e:
        print(f"✗ Dataset 实例化失败: {e}")
        return None


def test_preprocessing_single_sample(dataset):
    """测试单个样本的预处理"""
    print("\n" + "=" * 60)
    print("测试 2: 单样本预处理")
    print("=" * 60)

    try:
        # 获取第一个样本
        input_nag, gt_nag = dataset[0]
        print(f"✓ 单样本加载成功")

        # 分析 Input NAG
        print(f"\nInput NAG:")
        print(f"  - 层级数: {input_nag.num_levels}")
        for i, level in enumerate(input_nag):
            print(f"  - Level-{i}: {level.num_points} 点")
            if hasattr(level, 'pos'):
                print(f"           pos.shape: {level.pos.shape}")
            if hasattr(level, 'x') and level.x is not None:
                print(f"           x.shape: {level.x.shape}")
            if hasattr(level, 'super_index') and level.super_index is not None:
                print(f"           super_index: {level.super_index.shape}")

        # 分析 GT NAG
        print(f"\nGT NAG:")
        print(f"  - 层级数: {gt_nag.num_levels}")
        for i, level in enumerate(gt_nag):
            print(f"  - Level-{i}: {level.num_points} 点")
            if hasattr(level, 'y') and level.y is not None:
                print(f"           y.shape: {level.y.shape}")
                print(f"           y 范围: [{level.y.min()}, {level.y.max()}]")

        return True
    except Exception as e:
        print(f"✗ 单样本预处理失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_preprocessing_with_transform():
    """测试带 pre_transform 的预处理"""
    print("\n" + "=" * 60)
    print("测试 3: 带 pre_transform 的预处理")
    print("=" * 60)

    try:
        from hydra import compose, initialize_config_dir
        from omegaconf import OmegaConf
        import os

        # 使用 hydra 加载配置
        config_dir = Path("configs/datamodule").absolute()
        with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
            cfg = compose(config_name="shapenet_part_completion")

        print(f"✓ 配置加载成功")
        print(f"  - knn: {cfg.datamodule.knn}")
        print(f"  - pcp_regularization: {cfg.datamodule.pcp_regularization}")

        # 实例化 pre_transform
        from src.transforms import instantiate_transforms

        pre_transform = instantiate_transforms(cfg.datamodule.pre_transform)
        print(f"✓ pre_transform 实例化成功")

        # 实例化 Dataset
        from src.datasets import ShapeNetPartCompletion

        dataset = ShapeNetPartCompletion(
            root=str(DATA_ROOT),
            split="test",
            transform=None,
            pre_transform=pre_transform,
        )
        print(f"✓ Dataset 实例化成功")

        # 测试预处理
        input_nag, gt_nag = dataset[0]
        print(f"✓ 预处理成功")

        print(f"\nInput NAG 统计:")
        print(f"  - Level-0 点数: {input_nag[0].num_points}")
        print(f"  - Level-1 超点数: {input_nag[1].num_points}")
        if hasattr(input_nag[1], 'sub'):
            print(f"  - Level-1 sub.num_clusters: {input_nag[1].sub.num_clusters}")

        # 压缩比
        if len(input_nag) > 1:
            ratio = input_nag.num_points[0] / input_nag.num_points[1]
            print(f"  - 压缩比: {ratio:.2f}")

        return True
    except Exception as e:
        print(f"✗ 带 pre_transform 的预处理失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_full_preprocessing():
    """测试完整数据集预处理（仅测试几个样本）"""
    print("\n" + "=" * 60)
    print("测试 4: 完整数据集预处理 (前 10 个样本)")
    print("=" * 60)

    try:
        from hydra import compose, initialize_config_dir
        from src.datasets import ShapeNetPartCompletion
        from src.transforms import instantiate_transforms

        config_dir = Path("configs/datamodule").absolute()
        with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
            cfg = compose(config_name="shapenet_part_completion")

        pre_transform = instantiate_transforms(cfg.datamodule.pre_transform)

        dataset = ShapeNetPartCompletion(
            root=str(DATA_ROOT),
            split="test",
            transform=None,
            pre_transform=pre_transform,
        )

        # 测试前 10 个样本
        results = []
        for i in range(min(10, len(dataset))):
            try:
                input_nag, gt_nag = dataset[i]
                ratio = input_nag.num_points[0] / input_nag.num_points[1]
                results.append({
                    'idx': i,
                    'input_points': input_nag.num_points[0],
                    'superpoints': input_nag.num_points[1],
                    'ratio': ratio,
                })
            except Exception as e:
                print(f"  样本 {i} 失败: {e}")

        print(f"✓ 成功处理 {len(results)}/10 个样本")

        # 统计
        if results:
            import numpy as np
            ratios = [r['ratio'] for r in results]
            print(f"\n压缩比统计:")
            print(f"  - 平均: {np.mean(ratios):.2f}")
            print(f"  - 标准差: {np.std(ratios):.2f}")
            print(f"  - 范围: [{min(ratios):.2f}, {max(ratios):.2f}]")

        return True
    except Exception as e:
        print(f"✗ 完整预处理测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    print("=" * 60)
    print("ShapeNet-Part 预处理流程验证")
    print("=" * 60)

    # 测试 1: 数据加载
    print("\n--- 数据格式验证 ---")
    for cat in ["airplane", "car", "chair", "lamp", "table"]:
        gt, partial = load_sample(cat)
        analyze_labels(gt, cat)

    # 测试 2: Dataset 实例化
    dataset = test_dataset_instantiation()

    if dataset is None:
        print("\n✗ Dataset 实例化失败，跳过后续测试")
        return

    # 测试 3: 单样本预处理
    test_preprocessing_single_sample(dataset)

    # 测试 4: 带 transform 的预处理
    test_preprocessing_with_transform()

    # 测试 5: 完整预处理
    test_full_preprocessing()

    print("\n" + "=" * 60)
    print("验证完成")
    print("=" * 60)


if __name__ == "__main__":
    main()
```

## 预期结果

### 1. 数据格式验证

```
--- 数据格式验证 ---
airplane/xxx GT: (16384, 4)
  唯一标签: [0. 1. 2. 3.]
  标签偏移: -0
  映射后标签: [0. 1. 2. 3.]

car/xxx GT: (16384, 4)
  唯一标签: [ 9. 10. 11.]
  标签偏移: -8
  映射后标签: [1. 2. 3.]
```

### 2. 预处理统计

预期压缩比范围: 10-50（取决于 regularization 和 cutoff）

| 指标 | 预期值 | 说明 |
|------|--------|------|
| Level-0 点数 | 500-2000 | Partial view 点数 |
| Level-1 超点数 | 50-200 | Cut-Pursuit 分割结果 |
| 压缩比 | 10-50 | 点数/超点数 |

## 常见问题

### 1. pycut_pursuit 未安装

```bash
# 安装 pycut_pursuit
pip install pycut-pursuit
```

### 2. 分割过细（超点数太多）

**症状**: 压缩比 < 5

**解决**:
```yaml
# 调大 regularization
pcp_regularization: [0.05, 0.1]

# 或调小 cutoff
pcp_cutoff: [10, 20]
```

### 3. 分割过粗（超点数太少）

**症状**: 压缩比 > 100

**解决**:
```yaml
# 调小 regularization
pcp_regularization: [0.005, 0.01]

# 或调小 spatial_weight
pcp_spatial_weight: [1, 0.25]
```

### 4. 内存不足

**症状**: OOM 错误

**解决**:
- 减小 batch_size
- 减小 num_workers
- 使用增量预处理

## 调试建议

### 1. 观察单个样本

```python
# 在 Jupyter Notebook 中
from src.datasets import ShapeNetPartCompletion
dataset = ShapeNetPartCompletion(root='data/shapenet_data', split='test')
input_nag, gt_nag = dataset[0]

# 可视化
input_nag.show()
gt_nag.show()
```

### 2. 调整参数后重新预处理

```python
# 删除旧预处理结果
import shutil
shutil.rmtree('data/shapenet_data/shapenetpartcompletion/processed/')

# 重新实例化 Dataset
dataset = ShapeNetPartCompletion(...)
```

### 3. 监控 Cut-Pursuit 输出

在配置中设置 `verbose: True`:
```yaml
- transform: CutPursuitPartition
  params:
    verbose: True
```

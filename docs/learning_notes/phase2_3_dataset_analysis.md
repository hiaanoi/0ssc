# Phase 2.3 学习笔记：ShapeNet-Part Dataset 代码适配

## 代码分析

### 1. Dataset 类结构

```python
class ShapeNetPartCompletion(BaseDataset):
    # 继承 BaseDataset，实现必需方法
    
    # 必需属性
    - num_classes: 最大 part 数 (4)
    - class_names: 5 个类别名
    - stuff_classes: 空列表 (无 stuff 类)
    - class_colors: 5 个颜色
    
    # 数据读取
    - read_single_raw_cloud: 根据文件名类型调用对应读取方法
    
    # 配对逻辑
    - all_base_cloud_ids: 构建复合 ID (category__instance__view)
    - _build_pair_index: 构建 (input_idx, gt_idx) 配对
    
    # 路径映射
    - id_to_relative_raw_path: cloud_id → 相对路径
    - processed_to_raw_path: 处理后路径 → 原始路径
```

### 2. 核心方法分析

#### read_single_raw_cloud

```python
def read_single_raw_cloud(self, raw_cloud_path: str) -> Data:
    if raw_cloud_path.endswith("gt_with_seg.npy"):
        # GT: 读取 xyz + 标签，标签做偏移
        cat_id = parts[-3]  # 路径: .../category_id/instance_id/gt_with_seg.npy
        return read_gt_cloud(raw_cloud_path, cat_name)
    
    elif "partial" in raw_cloud_path and raw_cloud_path.endswith(".npy"):
        # Partial: 只读取 xyz
        cat_id = parts[-4]  # 路径: .../category_id/instance_id/partial/view.npy
        return read_partial_view(raw_cloud_path, cat_name)
```

#### _process_single_cloud

```python
def _process_single_cloud(self, processed_path: str) -> None:
    # 与 SSC-PC/NYUCAD-PC 一致的设计
    if osp.exists(processed_path):
        return
    
    raw_path = self.processed_to_raw_path(processed_path)
    data = self.sanitized_read_single_raw_cloud(raw_path)  # 标签校验 + 偏移
    
    if self.pre_transform is not None:
        nag = self.pre_transform(data)  # Cut-Pursuit 分割
    else:
        nag = NAG([data])
    
    nag.save(processed_path, ...)
```

#### __getitem__

```python
def __getitem__(self, idx):
    # 返回 (input_nag, gt_nag) 配对
    input_nag, gt_nag = ...  # 懒加载 HDF5
    return input_nag, gt_nag
```

### 3. ID 格式设计

#### Input ID

```
格式: {cat_name}__{instance_id}__{view_id}
示例: airplane__abc123__0
      chair__def456__3
```

**解析**:
```python
cat_name, instance_id, view_id = cloud_id.split("__")
cat_id = CATEGORIES[cat_name]  # "airplane" → "02691156"
```

#### GT ID

```
格式: gt__{instance_id}
示例: gt__abc123
```

**路径映射**:
```python
# GT: 需要从 instance_id 反查 category_id
instance_id = cloud_id[4:]  # 去掉 "gt__"
cat_id = self._resolve_category_for_instance(instance_id)
```

### 4. 配对逻辑

```python
# 每个 instance 有 8 个 partial views
# 每个 instance 对应 1 个 GT
# 训练样本数 = instance数 × 8

# 示例:
# airplane 2521 实例 × 8 views = 20168 训练样本
# car 680 实例 × 8 views = 5440 训练样本
# ...
```

### 5. 标签处理

#### read_partial_view

```python
# Partial view: 只保留 xyz，丢弃标签
data = Data()
data.pos = pos
# 标签统计仅用于参考，不存储在 Data 中
```

#### read_gt_cloud

```python
# GT: 保留 xyz + 标签，做标签偏移
label = raw_label - PART_MIN[category]  # 0-3 映射
data.y = label
```

### 6. 配置分离

通过 `shapenet_part_completion_config.py` 分离配置：

```python
# 导入配置
from src.datasets.shapenet_part_completion_config import (
    CATEGORIES,      # 5 个类别映射
    PART_NUM,        # 每个类别的 part 数
    PART_MIN,       # 标签偏移
    NUM_CLASSES,    # 最大 part 数 (4)
    CLASS_COLORS,   # 可视化颜色
)
```

## 代码正确性验证

### 1. cloud_id 唯一性

```python
# 每个 stage 中 cloud_id 必须唯一
# train: airplane__xxx1__0, ..., gt__xxx1, airplane__xxx2__0, ..., gt__xxx2
```

### 2. 路径解析

```python
# Input: shapenet_data/train/02691156/abc123/partial/00_with_seg.npy
# GT: shapenet_data/train/02691156/abc123/gt_with_seg.npy

# Partial 路径深度: 5 (stage/cat/instance/partial/file)
# GT 路径深度: 4 (stage/cat/instance/file)
```

### 3. 配对索引

```python
# _build_pair_index() 确保:
# 1. 每个 input 有对应的 GT
# 2. 同一个 instance 的所有 views 共享同一个 GT
```

## 与 SSC-PC 的差异

| 方面 | SSC-PC | ShapeNet-Part |
|------|--------|---------------|
| cloud_id | `{scene}_input` / `{scene}_gt` | `{cat}__{inst}__{view}` / `gt__{inst}` |
| 配对方式 | 1:1 (scene_input ↔ scene_gt) | N:1 (8 views ↔ 1 gt) |
| GT ID 解析 | 从文件名推断 | 需要搜索所有 stage 找 category |
| 标签处理 | 无偏移 | 需要 PART_MIN 偏移 |

## 已修复的问题

### 1. AddKeysTo 的 delete_after

```yaml
# 修复前: delete_after: False (冗余存储)
# 修复后: delete_after: True
```

## 下一步

1. **验证预处理流程**: 运行 `prepare_data()` 检查 Cut-Pursuit 是否正常工作
2. **调试超参数**: 观察分割效果，调整 `pcp_regularization` 和 `pcp_cutoff`
3. **端到端测试**: 运行训练循环，验证损失计算

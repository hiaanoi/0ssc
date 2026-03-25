# Phase 1.2 学习笔记：NAG 数据结构深度理解

## 概述

NAG (Nested Acyclic Graph) 是该项目的核心数据结构，用于表示多层嵌套的点云分区。它解决了"如何在不同粒度上表示同一个点云"的问题。

## 为什么需要 NAG？

### 传统方法的局限

```
场景点云 (100,000 点)
        │
        ↓
┌───────────────────┐
│ 单一粒度表示        │
│ - 所有点同等对待     │
│ - 图卷积计算量大     │
└───────────────────┘
```

### NAG 的解决方案

```
场景点云 (100,000 点)
        │
        ↓ Level-1: 超点分割 (Cut-Pursuit)
┌───────────────────┐
│ 超点 (1,000 个)    │
│ - 每个超点 = 一簇点 │
│ - 超点特征 = 均值   │
└───────────────────┘
        │
        ↓ Level-0: 原始点
┌───────────────────┐
│ 原始点 (100,000)  │
│ - 保留细节         │
│ - 通过 super_index │
│   关联到超点        │
└───────────────────┘
```

**核心思想**：在粗粒度上做推理，在细粒度上保留细节。

## NAG 核心概念

### 1. 层级结构

```python
class NAG:
    """Holder for a Nested Acyclic Graph"""
    def __init__(self, data_list: List[Data]):
        self._list = data_list  # 每个 Data 是一个层级的图
```

**层级关系**：
```
NAG
├── Level-0 (Data)     ← 原始点云
│   ├── pos: (N, 3)    # 点坐标
│   ├── x: (N, D)      # 点特征
│   └── super_index: (N,)  # 点 → 超点 的映射
│
└── Level-1 (Data)     ← 超点/片段
    ├── pos: (M, 3)    # M << N
    ├── x: (M, D)      # 超点特征
    ├── sub: Cluster   # 超点 → 点 的映射
    └── super_index: (M,)  # 超点 → 更上层片段 (如有)
```

### 2. Cluster 数据结构

Cluster 是 CSR (Compressed Sparse Row) 格式的簇-点映射：

```python
class Cluster(CSRData):
    """CSR 格式的 cluster-point indexing"""
    def __init__(self, pointers, points, dense=False):
        # pointers: (num_clusters + 1,)  # CSR 指针
        # points: (num_points,)           # 点索引
        self.pointers = pointers
        self.points = points
```

**示例**：
```python
# 假设有 3 个超点，4 个原始点
# 超点 0 包含点 [0, 2]
# 超点 1 包含点 [1]
# 超点 2 包含点 [3]

cluster = Cluster(
    pointers=torch.tensor([0, 2, 3, 4]),  # CSR 指针
    points=torch.tensor([0, 2, 1, 3])       # 点索引
)

# Cluster.to_super_index() 转换为 super_index 格式
super_index = cluster.to_super_index()
# super_index = [0, 1, 0, 2]  # 点 0→超点0, 点1→超点1, 点2→超点0, 点3→超点2
```

### 3. super_index vs Cluster

这是两个方向的索引：

| 属性 | 方向 | 格式 | 示例 |
|------|------|------|------|
| `super_index` | 点 → 超点 | 1D Tensor (N,) | `[0, 1, 0, 2]` 表示点 0,1,2,3 分别属于超点 0,1,0,2 |
| `Cluster.points` | 超点 → 点 | CSR 格式 | Cluster 存储了每个超点包含哪些点 |

### 4. Data 层级属性

```python
class Data:
    @property
    def is_sub(self):
        """是否有子节点 (super_index != None)"""
        return getattr(self, 'super_index', None) is not None

    @property
    def is_super(self):
        """是否是父节点容器 (sub != None)"""
        return getattr(self, 'sub', None) is not None
```

**NAG 中 Level-i 的约束**：
- Level-0: `is_sub=True` (有 super_index，指向 Level-1)
- Level-i (0 < i < N-1): `is_sub=True, is_super=True` (既有点也有超点)
- Level-N-1: `is_super=True` (只有超点)

## NAG 核心方法

### 1. 创建

```python
# 从 Data 列表创建 NAG
nag = NAG([data0, data1])
# data0: Level-0 (原始点)
# data1: Level-1 (超点)
```

### 2. 索引访问

```python
# 访问单个层级
level0 = nag[0]        # Data 对象
level1 = nag[1]        # Data 对象

# 切片访问
sub_nag = nag[0:2]    # NAG 对象，包含 Level-0 和 Level-1

# 遍历所有层级
for data in nag:
    print(data.pos.shape)
```

### 3. 跨层级计算

```python
# 计算 Level-1 的每个超点包含多少个 Level-0 点
sub_sizes = nag.get_sub_size(high=1, low=0)
# sub_sizes = [count_0, count_1, count_2, ...]

# 计算跨层级映射 (Level-0 点 → Level-2 超点)
super_index_0_to_2 = nag.get_super_index(high=2, low=0)
```

### 4. 采样

```python
# 在每个 Level-1 超点内采样 4-16 个 Level-0 点
indices = nag.get_sampling(high=1, low=0, n_min=4, n_max=16)
# 返回: Tensor of shape (num_sampled_points,)

# 获取每个采样点属于哪个超点
indices, pointers = nag.get_sampling(
    high=1, low=0, n_min=4, n_max=16, return_pointers=True
)
# pointers[i] 告诉第 i 个采样点属于哪个超点
```

### 5. 子图选择

```python
# 选择部分超点，保持层级一致性
sub_nag = nag.select(i_level=1, idx=[0, 2, 5])
# 自动更新：
# - Level-1: 只保留超点 0, 2, 5
# - Level-0: super_index 更新，指向新的超点索引
```

### 6. 保存/加载

```python
# 保存为 HDF5
nag.save('path/to/cloud.h5')

# 加载全部
nag_loaded = NAG.load('path/to/cloud.h5')

# 加载特定层级
nag_partial = NAG.load('path/to/cloud.h5', low=0, high=1)

# 加载特定 Keys (节省内存)
nag_loaded = NAG.load(
    'path/to/cloud.h5',
    keys_low=['pos', 'x'],      # Level-0 只加载这些属性
    keys=['pos', 'y']          # Level-1+ 只加载这些属性
)
```

## NAGBatch: 批量处理

### from_nag_list

```python
# 多个 NAG 合并为一个批量
nag_list = [nag1, nag2, nag3]  # 3 个 NAG

# NAGBatch.from_nag_list 等价于:
# 1. 提取所有 Level-0 Data
# 2. Batch.from_data_list([nag1[0], nag2[0], nag3[0]])
# 3. 对每个层级做同样操作
batch = NAGBatch.from_nag_list(nag_list)
# batch[0]: Level-0 Batch (合并了 3 个 NAG 的点)
# batch[1]: Level-1 Batch (合并了 3 个 NAG 的超点)
```

### to_nag_list

```python
# 拆分批量为 NAG 列表
nag_list = batch.to_nag_list()
```

## 典型使用场景

### 场景 1: 训练时的超点采样

```python
# 1. 加载完整 NAG
nag = NAG.load('path/to/cloud.h5')

# 2. GPU 上采样
sampled_idx = nag.get_sampling(high=1, low=0, n_min=4, n_max=16)
sub_nag = nag.select(i_level=0, idx=sampled_idx)

# 3. 批量处理
batch = NAGBatch.from_nag_list([sub_nag for _ in range(batch_size)])
```

### 场景 2: 推理时的层级聚合

```python
# Level-1 预测
pred_level1 = model(batch[1])  # 对超点做预测

# 聚合到 Level-0
pred_level0 = scatter(pred_level1[super_index], dim=0)
# super_index: Level-0 点 → Level-1 超点 的映射
```

## Cut-Pursuit 如何生成 NAG

```
原始点云 (N, 3 + features)
        │
        ↓ CutPursuitPartition
┌─────────────────────────────────────────────────────┐
│ 输出: (labels, super_index)                          │
│                                                     │
│ - labels: (N,)  每个点属于哪个超点                    │
│ - super_index: Level-0 Data 的属性                   │
│                                                     │
│ Level-0 Data ←─ super_index ─┐                      │
│ Level-1 Data ←─ sub (Cluster)│ 从 Cut-Pursuit      │
│                               │ 结果构建            │
└───────────────────────────────┘
```

**Cut-Pursuit 输出 → NAG 的映射**：
```python
# 1. Level-0: 原始点 + super_index
data0 = Data(pos=pos, x=features, super_index=super_index)

# 2. Level-1: 超点中心 + sub (Cluster)
pos_super = scatter_mean(pos, super_index, dim=0)
sub = Cluster.from_list([...])  # 从 super_index 构建 Cluster

data1 = Data(pos=pos_super, x=features_super, sub=sub)

# 3. 组合为 NAG
nag = NAG([data0, data1])
```

## 注意事项

1. **索引连续性**: NAG 要求每个层级的索引是连续的（0, 1, 2, ...），这是 `scatter` 等操作的前提。
2. **避免重复索引**: `NAG.select()` 不支持重复索引，因为这会导致上下层级关系不明确。
3. **内存考虑**: Level-0 点数最多，通常需要选择性加载 (`keys_low`) 来节省内存。
4. **Device 一致性**: NAG 中所有 Data 应该在同一 device 上。

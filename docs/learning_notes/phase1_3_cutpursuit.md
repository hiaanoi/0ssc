# Phase 1.3 学习笔记：Cut-Pursuit Partition 算法原理

## 概述

Cut-Pursuit 是一种基于图割的层次化点云分割算法，用于将点云划分为语义相关的超点 (superpoints)。它是 NAG 生成的核心步骤。

## 核心思想

Cut-Pursuit 解决的问题：**如何在保持语义边界的同时，将点云划分为语义一致的块？**

### 关键洞察

传统的超点方法（如 SLIC、VaPS）只考虑几何或颜色相似性，**不考虑语义**。

Cut-Pursuit 的创新点：
1. **基于图割**：将点云建模为图，边权重反映特征相似度
2. **正则化约束**：通过正则化防止过小的片段
3. **层次化**：可以多层级迭代，产生不同尺度的分割

## 算法流程

```
输入: 点特征 (N, D) + 邻接图 + 边权重
        │
        ▼
┌───────────────────────────────────────────────────────────────┐
│ 1. 初始化: 每个点作为一个片段                                     │
│    - super_index[i] = i                                        │
│    - 计算每个片段的特征 (x_c)                                    │
└───────────────────────────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────────────────────────┐
│ 2. 图割优化 (迭代直到收敛或达到最大迭代次数)                       │
│                                                               │
│   for iteration in range(max_iter):                           │
│       # a. 计算每个片段的质心                                    │
│       x_c = mean(features[super_index == i])                  │
│                                                               │
│       # b. 计算割的能量函数                                     │
│       E = sum_{(i,j) in edges} w_ij * [super_index[i] != super_index[j]] │
│           + lambda * sum_i ||features[i] - x_c[super_index[i]]||^2    │
│                                                               │
│       # c. 通过最小割/最大流找到最优分割                          │
│       # d. 更新 super_index                                     │
│                                                               │
│       # e. 检查收敛: super_index 变化 < 阈值                     │
└───────────────────────────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────────────────────────┐
│ 3. 最小片段约束                                                │
│    合并过小的片段 (< cutoff) 到最近邻的片段                       │
└───────────────────────────────────────────────────────────────┘
        │
        ▼
输出: super_index (N,)  # 每个点属于哪个片段
```

## 能量函数详解

Cut-Pursuit 最小化以下能量函数：

```
E = λ * E_data + E_cut
```

### 1. 数据项 (E_data)

```
E_data = Σ_i ||f_i - μ_{super_index(i)}||^2
```

- `f_i`: 点 i 的特征向量
- `μ_k`: 片段 k 的平均特征
- **含义**: 片段内特征应该相似（紧凑性）

### 2. 割项 (E_cut)

```
E_cut = Σ_{(i,j) in E} w_ij * [super_index(i) ≠ super_index(j)]
```

- `w_ij`: 边 (i, j) 的权重
- `[condition]`: 指示函数，相邻两点在不同片段时为 1
- **含义**: 边权重大的边被切割惩罚大（边界优先在低权重边上）

### 3. 空间约束

```
E_spatial = Σ_i ||p_i - c_{super_index(i)}||^2
```

- `p_i`: 点 i 的位置
- `c_k`: 片段 k 的中心位置
- **含义**: 控制片段的空间大小（通过 spatial_weight 调节）

## 关键参数

### 1. regularization (正则化强度)

```yaml
# ssc_pc_nag.yaml
pcp_regularization: [0.05, 0.1]  # 两级分割
```

| 值 | 效果 |
|------|------|
| **小** (0.01) | 片段小、边界精确、语义纯度高 |
| **大** (0.5) | 片段大、边界模糊、可能跨语义边界 |

**物理意义**: 控制数据保真度 (E_data) 和割惩罚 (E_cut) 的平衡。

### 2. spatial_weight (空间权重)

```yaml
# ssc_pc_nag.yaml
pcp_spatial_weight: [2, 0.5]
```

| 值 | 效果 |
|------|------|
| **大** | 强制片段更紧凑，限制空间大小（类似 Voronoi） |
| **小** | 允许片段跨越更大的空间范围（同质区域可合并为大片） |

**应用场景**:
- 室内地板/天花板需要 `spatial_weight` 大，避免过大的无意义片段
- 室外点云可以 `spatial_weight` 小，允许更大的地面片段

### 3. cutoff (最小片段大小)

```yaml
# ssc_pc_nag.yaml
pcp_cutoff: [5, 15]
```

| 值 | 效果 |
|------|------|
| **大** (20+) | 排除小物体，产生更稳定的分割 |
| **小** (5) | 保留小物体细节，但增加计算量 |

**物理意义**: 最小的片段必须包含至少 `cutoff` 个点。

### 4. k_adjacency (邻接数)

```yaml
# ssc_pc_nag.yaml
pcp_k_adjacency: 10
```

**作用**: 当某个片段变成孤立点时，连接它到最近的 k 个邻居。

### 5. iterations (最大迭代次数)

```yaml
# ssc_pc_nag.yaml
pcp_iterations: 15
```

**建议**: 10-15 通常足够收敛。

## 多层级分割

Cut-Pursuit 支持多层级迭代分割：

```python
# 源码: partition.py:145-276
for level, (reg, cut, sw) in enumerate(zip(
        regularization, cutoff, spatial_weight)):
    # Level-0: 点 → 超点1
    # Level-1: 超点1 → 超点2
    # ...
```

**典型配置**:
```yaml
pcp_regularization: [0.05, 0.1]  # 两级，粗→细
pcp_spatial_weight: [2, 0.5]     # 粗级别空间约束更严格
pcp_cutoff: [5, 15]              # 细级别允许更小的片段
```

**结果**:
```
原始点云 (100,000 点)
    │
    ↓ Level-1 (regularization=0.05, cutoff=5)
超点1 (约 2,000 个片段)
    │
    ↓ Level-2 (regularization=0.1, cutoff=15)
超点2 (约 200 个片段)
```

## Cut-Pursuit → NAG 映射

```python
# 源码: partition.py:188-276

# 1. super_index 赋给 Level-0 Data
d1.super_index = super_index  # 每个点 → 哪个超点

# 2. 构建 Level-1 Data
d2 = Data(
    pos=pos_super,             # 超点中心坐标
    x=features_super,          # 超点特征 (从片段内点聚合)
    edge_index=...,            # 超点间的边
    edge_attr=...,             # 边权重
    sub=Cluster(...),           # 超点 → 原始点 的映射
    node_size=node_size_new     # 每个超点包含多少点
)

# 3. 聚合语义标签到超点
if 'y' in d1.keys:
    d2.y = scatter_sum(d1.y.cuda(), d1.super_index.cuda(), dim=0)

# 4. NAG 组合
nag = NAG([d1, d2])
```

## SSC-PC vs ShapeNet-Part 参数对比

| 参数 | SSC-PC (室外场景) | ShapeNet-Part (物体点云) | 差异原因 |
|------|-------------------|--------------------------|----------|
| `knn` | 35 | 16 | 物体点数少，近邻范围小 |
| `knn_r` | 2.0 | 0.5 | 物体尺寸小 |
| `pcp_regularization` | [0.05, 0.1] | [0.01, 0.02] | 物体语义边界更细 |
| `pcp_spatial_weight` | [2, 0.5] | [2, 0.5] | 相同 |
| `pcp_cutoff` | [5, 15] | [3, 8] | 物体点数少，需要更小的 cutoff |
| `graph_k_max` | 20 | 16 | 物体点数少 |

## 常见问题排查

### 1. 分割过细（片段太多）

**症状**: Level-1 超点数 >> Level-0 点数的 1/10

**原因**: regularization 太小或 cutoff 太小

**解决**:
```yaml
# 调大 regularization
pcp_regularization: [0.1, 0.2]  # 从 [0.05, 0.1] 调整
```

### 2. 分割过粗（片段太少）

**症状**: Level-1 超点数 << Level-0 点数的 1/100

**原因**: regularization 太大

**解决**:
```yaml
# 调小 regularization
pcp_regularization: [0.01, 0.05]  # 从 [0.05, 0.1] 调整
```

### 3. 跨语义边界

**症状**: 同一个超点内包含不同类别的点

**原因**: spatial_weight 太小

**解决**:
```yaml
# 调大 spatial_weight
pcp_spatial_weight: [5, 1]  # 从 [2, 0.5] 调整
```

## 算法复杂度

| 参数 | 复杂度 |
|------|--------|
| 时间 | O(N * iterations * k * log(k)) |
| 空间 | O(N + E) |

- N: 点数
- E: 边数
- k: 平均度数
- iterations: 迭代次数

## 参考

- Cut-Pursuit 论文: [Fast semantic segmentation of 3D point clouds with strongly varying density](https://arxiv.org/abs/1904.02117)
- 源码调用: `pycut_pursuit.cp_d0_dist.cp_d0_dist()`

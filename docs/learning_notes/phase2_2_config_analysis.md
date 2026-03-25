# Phase 2.2 学习笔记：ShapeNet-Part 配置文件适配分析

## 配置文件分析

当前配置文件 `shapenet_part_completion.yaml` 已经基本完善。以下是详细分析：

## 配置参数验证

### 1. 数据加载参数 ✓

```yaml
num_classes: 4       # 最大 part 数 (airplane/car/chair/lamp 都是 4)
stuff_classes: []     # ShapeNet-Part 全部是 thing 类
```

**验证**: 正确。num_classes=4 与 airplane/car/chair/lamp 的 part 数匹配，table 的第 4 个 part 被忽略。

### 2. 特征定义 ✓

```yaml
partition_hf:
  - 'linearity'
  - 'planarity'
  - 'scattering'
  - 'verticality'
point_hf:
  - 'linearity'
  - 'planarity'
  - 'scattering'
  - 'verticality'
```

**验证**: 正确。由于 ShapeNet-Part 无 RGB，只能使用几何特征。这 4 个特征是标准的选择。

### 3. 几何预处理参数 ✓

```yaml
voxel: 0.0              # 禁用 (物体已归一化)
knn: 16                 # 适合小物体
knn_r: 0.5             # 单位球范围
ground_threshold: 999.0  # 禁用
```

**验证**: 正确。相比 SSC-PC (knn=35, knn_r=2)，这些参数更适合小的物体点云。

### 4. Cut-Pursuit 参数 ✓

```yaml
pcp_regularization: [0.01, 0.02]
pcp_spatial_weight: [2, 0.5]
pcp_cutoff: [3, 8]  # ✓ 已调整（从 [5, 15] 减小）
pcp_k_adjacency: 8
pcp_iterations: 10
```

**对比 SSC-PC**:

| 参数 | SSC-PC | ShapeNet-Part | 调整理由 |
|------|--------|---------------|----------|
| regularization | [0.05, 0.1] | [0.01, 0.02] | 物体几何简单，需要更细粒度的分割 |
| spatial_weight | [2, 0.5] | [2, 0.5] | 相同 |
| cutoff | [5, 15] | **[3, 8]** | **✓ 减小以适应更少的点数** |
| k_adjacency | 10 | 8 | 物体点数少 |
| iterations | 15 | 10 | 物体简单，收敛快 |

### 5. 水平图参数 ✓

```yaml
graph_k_max: 16      # 适合小物体
graph_gap: [1, 2]
graph_se_ratio: 0.3  # ✓ 已调整（从 0.5 减小）
graph_cycles: 2       # 简单几何
```

**验证**: 正确。相比 SSC-PC (graph_k_max=20, graph_gap=[1,3,5], graph_cycles=3)，更适合简单的物体几何。

### 6. 采样参数 ✓

```yaml
sample_point_min: 4
sample_point_max: 64   # 适合小物体
```

**对比 SSC-PC**:

| 参数 | SSC-PC | ShapeNet-Part |
|------|--------|---------------|
| sample_point_min | 4 | 4 |
| sample_point_max | 128 | 64 |

**验证**: 正确。ShapeNet-Part 点数少，sample_point_max=64 更合适。

### 7. 数据增强参数

```yaml
pos_jitter: 0.01      # 小幅位置抖动
anisotropic_scaling: 0.1  # 各向异性缩放
```

**分析**: 合理的增强设置。

### 8. pre_transform 流水线 ✓

```yaml
pre_transform:
  - SaveNodeIndex
  - DataTo(cuda)
  - KNN(k=16, r=0.5)
  - DataTo(cpu)
  - PointFeatures(keys=['linearity', ...])
  - DataTo(cuda)           # ← 注意：没有 GroundElevation
  - AdjacencyGraph
  - ConnectIsolated
  - DataTo(cpu)
  - AddKeysTo(keys=[...])
  - CutPursuitPartition
  - NAGRemoveKeys
  - NAGTo(cuda)
  - SegmentFeatures
  - RadiusHorizontalGraph
  - NAGTo(cpu)
```

**关键决策**:
1. **无 GroundElevation**: 物体点云没有地面，不需要地面校正
2. **AddKeysTo(delete_after=True)**: ✓ 已修正为删除原始特征避免冗余
3. **NAGRemoveKeys(keys='x')**: Cut-Pursuit 后移除 'x'，避免冗余

## 实际配置优化记录

### 2026-03-22 更新

1. **pcp_cutoff 调整**: `[5, 15]` → `[3, 8]`
   - 理由: ShapeNet-Part 点数少（partial ~1000, GT 16384），需要更小的 cutoff
   - 影响: Level-1 超点数可能增加，提供更细粒度的表示

2. **graph_se_ratio 调整**: `0.5` → `0.3`
   - 理由: 减小 se_ratio 以产生更多超点
   - 影响: 图中的超点更多，模型的表示能力可能增强

## 配置对比表

| 配置项 | SSC-PC | ShapeNet-Part | 调整 |
|--------|--------|---------------|------|
| knn | 35 | 16 | ↓ 物体点数少 |
| knn_r | 2.0 | 0.5 | ↓ 单位球范围 |
| pcp_regularization | [0.05, 0.1] | [0.01, 0.02] | ↓ 更细分割 |
| pcp_spatial_weight | [2, 0.5] | [2, 0.5] | 相同 |
| pcp_cutoff | [5, 15] | **[3, 8]** | **↓ 已优化** |
| pcp_k_adjacency | 10 | 8 | ↓ 点数少 |
| pcp_iterations | 15 | 10 | ↓ 收敛快 |
| graph_k_max | 20 | 16 | ↓ |
| graph_gap | [1, 3, 5] | [1, 2] | ↓ 简单几何 |
| graph_se_ratio | 0.3 | **0.3** | **✓ 已同步** |
| graph_cycles | 3 | 2 | ↓ |
| sample_point_max | 128 | 64 | ↓ |
| ground_threshold | 5 | 999 | 禁用 |
| voxel | 0.01 | 0.0 | 禁用 |

## 潜在问题

### 1. table 类别的第 4 个 part

table 类别只有 3 个 parts，但 num_classes=4。模型预测的 label=3 对于 table 来说是无效的。

**建议**: 
1. 在损失函数中设置 `ignore_index=3` 用于 table 类别
2. 或者在评估时过滤掉 label=3 的点

### 2. 预处理后超点数量验证

需要实际运行预处理验证超点数量是否合理：
- 预期: Level-1 超点数约为 Level-0 点数的 1/10 ~ 1/50
- 如果压缩比太大（>100），需要调大 regularization
- 如果压缩比太小（<5），需要调小 regularization

## 下一步

1. **Phase 2.3**: 验证 Dataset 代码能否正确加载数据
2. **Phase 2.4**: 运行预处理流程，观察 Cut-Pursuit 分割效果
3. 必要时进一步调整参数

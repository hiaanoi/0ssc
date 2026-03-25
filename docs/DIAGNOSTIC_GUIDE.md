# PointFeatures 诊断工具使用指南

## 问题背景

你发现数据预处理过程中 `PointFeatures` 步骤产生了 `inf` 值，导致训练时出现 `loss: NaN`。为了保留几何信息的完整性，我们不希望直接自动修复，而是需要**精确定位**到底是哪个计算步骤产生了 `inf`，然后针对性地调整参数。

## 诊断工具概览

### `PointFeaturesDiagnostic` 类

这是 `PointFeatures` 的诊断版本，在每个计算步骤后都会检查数据，帮助你精确定位问题所在。

**检查的步骤包括：**

1. **输入验证**
   - `input_pos`: 输入坐标
   - `input_rgb`: 输入颜色
   - `input_neighbor_distance`: 邻居距离

2. **密度计算** (如果使用 `density` 特征)
   - `density_dmax`: 最大邻居距离
   - `density_dmax_squared`: 距离平方（**容易产生 inf 的地方**）
   - `density_division`: 密度计算 `k / dmax²`

3. **几何特征计算** (pgeof C++ 库)
   - `pgeof_output_raw`: pgeof 的原始输出（**最可能产生 inf 的地方**）
   - 每个特征的单独检查：
     - `pgeof_linearity`: 线性度
     - `pgeof_planarity`: 平面度
     - `pgeof_scattering`: 散射度
     - `pgeof_verticality`: 垂直度
     - `pgeof_normal_x/y/z`: 法向量
     - `pgeof_length/surface/volume/curvature`: 其他几何特征

4. **特征提取和后处理**
   - `verticality_scaling`: 垂直度缩放 `×2`（可能放大 inf）
   - `normal_orientation`: 法向量方向调整

5. **最终输出验证**
   - 所有输出特征的最终检查

## 使用方法

### 方法 1: 运行诊断测试脚本（推荐）

```bash
cd /root/autodl-tmp/0ssc
python test_point_features_diagnostic.py
```

这个脚本会：
1. 加载一个 batch 的数据
2. 使用诊断版本的 `PointFeatures` 处理
3. 在每个计算步骤后检查是否有 inf/nan
4. 输出详细的诊断报告

### 方法 2: 在训练中使用诊断配置

```bash
python src/train.py experiment=nag_spt_cas_ssc_pc datamodule=ssc_pc_diagnostic
```

这会在实际训练的数据预处理中使用诊断版本，帮助定位问题。

## 诊断输出示例

### 正常情况（无问题）

```
[DIAGNOSTIC] Validating input data...
[DIAGNOSTIC] Computing density...
[DIAGNOSTIC] Computing geometric features...
[DIAGNOSTIC] Calling pgeof.compute_features with k_min=1, k_step=-1
[DIAGNOSTIC] Validating pgeof output (raw features)...
[DIAGNOSTIC] Validating final outputs...

✓ No numerical issues found in PointFeatures computation!
```

### 发现问题的情况

```
[DIAGNOSTIC] Validating input data...
[DIAGNOSTIC] Computing density...

============================================================
[TENSOR VALIDATION] Issues found in 'dmax_squared' at step 'density_dmax_squared'
Tensor shape: torch.Size([1000]), dtype: torch.float32
Statistics (finite values only):
  - Min: 0.000000
  - Max: 4.567890
  - Mean: 0.234567
  - Std: 0.456789
Issues:
  - Found 23 zero values in dmax_squared! This will cause inf in density calculation.
============================================================

============================================================
[TENSOR VALIDATION] Issues found in 'density' at step 'density_division'
Tensor shape: torch.Size([1000, 1]), dtype: torch.float32
Statistics (finite values only):
  - Min: 0.123456
  - Max: 234.567890
  - Mean: 12.345678
  - Std: 23.456789
Issues:
  - Inf detected: 23/1000 (2.30%) values are Inf (+Inf: 23, -Inf: 0)
============================================================

[DIAGNOSTIC] Computing geometric features...
[DIAGNOSTIC] Calling pgeof.compute_features with k_min=1, k_step=-1
[DIAGNOSTIC] Validating pgeof output (raw features)...

============================================================
[TENSOR VALIDATION] Issues found in 'pgeof_output_raw' at step 'pgeof_computation'
Tensor shape: torch.Size([1000, 11]), dtype: torch.float32
Statistics (finite values only):
  - Min: -1.234567
  - Max: 15.234567
  - Mean: 0.345678
  - Std: 1.234567
Issues:
  - Inf detected: 156/11000 (1.42%) values are Inf (+Inf: 156, -Inf: 0)
============================================================

DIAGNOSTIC SUMMARY: Issues found in PointFeatures
======================================================================
Step 'density_dmax_squared': Issues in dmax_squared
Step 'density_division': Issues in density
Step 'pgeof_computation': Issues in pgeof_output_raw
Step 'pgeof_linearity': Issues in pgeof_linearity
Step 'pgeof_planarity': Issues in pgeof_planarity
======================================================================
```

## 问题定位和解决方案

### 问题 1: `density` 计算产生 inf

**症状**：
- `density_dmax_squared` 中有零值
- `density_division` 中出现 inf

**原因**：
某些点的最远邻居距离为 0（可能是重复点或邻居搜索问题），导致 `k / 0²` 产生 inf

**解决方案**：

#### 方案 A: 增加 k_min（推荐）
```yaml
- transform: PointFeatures
  params:
    k_min: 5  # 从 1 增加到 5，确保有足够的邻居
```

#### 方案 B: 调整 KNN 参数
```yaml
- transform: KNN
  params:
    k: 50      # 增加邻居数量
    r_max: 3.0 # 增加搜索半径
```

#### 方案 C: 不使用 density 特征
```yaml
partition_hf:
  # - 'density'  # 注释掉
  - 'linearity'
  - 'planarity'
  # ... 其他特征
```

### 问题 2: `pgeof` 几何特征计算产生 inf

**症状**：
- `pgeof_output_raw` 中出现 inf
- 特定特征（如 `linearity`, `planarity`）有 inf

**原因**：
- 邻居数量太少（k_min 太小）
- 邻居质量差（点云局部退化）
- 特征值分解时数值不稳定

**解决方案**：

#### 方案 A: 增加 k_min（最常用）
```yaml
- transform: PointFeatures
  params:
    k_min: 10  # 从 1 增加到 10
    # k_min 太小会导致协方差矩阵退化
```

#### 方案 B: 使用最优邻域搜索
```yaml
- transform: PointFeatures
  params:
    k_min: 10
    k_step: 5          # 启用最优邻域搜索
    k_min_search: 25   # 最小搜索邻域
```

这会让 pgeof 自动为每个点选择最优的邻域大小，避免使用退化的邻域。

#### 方案 C: 增加 KNN 邻居数
```yaml
- transform: KNN
  params:
    k: 50      # 增加到 50 或更多
    r_max: 3.0
```

#### 方案 D: 移除有问题的特征
如果只有某个特征有问题，可以暂时移除：
```yaml
partition_hf:
  - 'linearity'
  - 'planarity'
  # - 'scattering'  # 如果这个有问题，暂时注释
  - 'verticality'
  - 'elevation'
```

### 问题 3: `verticality_scaling` 放大了 inf

**症状**：
- `verticality_before_scale` 正常
- `verticality_after_scale` 有 inf

**原因**：
`verticality *= 2` 这个启发式缩放放大了原本就很大的值

**解决方案**：

修改 `src/transforms/point.py` 中的缩放系数：
```python
# 第 208 行附近
if 'verticality' in keys:
    data.verticality = f[:, 3].view(-1, 1).to(device)
    data.verticality *= 1.5  # 从 2 改为 1.5，或者完全移除缩放
```

或者在 pgeof 输出后先做 clamp：
```python
if 'verticality' in keys:
    data.verticality = f[:, 3].view(-1, 1).to(device)
    data.verticality = torch.clamp(data.verticality, max=50.0)  # 限制最大值
    data.verticality *= 2
```

## 参数调优建议

### 当前配置（ssc_pc.yaml）
```yaml
voxel: 0.01
knn: 35
knn_r: 2
knn_step: -1
knn_min_search: 4
```

### 推荐的稳定配置
```yaml
voxel: 0.01
knn: 50              # 增加邻居数
knn_r: 3.0           # 增加搜索半径
knn_step: 5          # 启用最优邻域搜索
knn_min_search: 25   # 增加最小搜索邻域
```

### PointFeatures 参数
```yaml
- transform: PointFeatures
  params:
    keys: ${datamodule.partition_hf}
    k_min: 10          # 从 1 增加到 10
    k_step: 5          # 启用最优邻域
    k_min_search: 25   # 最小搜索邻域
```

## 调试工作流程

1. **运行诊断脚本**
   ```bash
   python test_point_features_diagnostic.py
   ```

2. **查看输出，定位问题步骤**
   - 找到 `[TENSOR VALIDATION] Issues found` 的输出
   - 查看 `DIAGNOSTIC SUMMARY` 了解所有有问题的步骤

3. **根据问题类型调整参数**
   - density 问题 → 增加 k_min 或移除 density
   - pgeof 问题 → 增加 k_min, k_step, knn
   - 特定特征问题 → 移除该特征或调整计算方式

4. **修改配置文件**
   ```yaml
   # configs/datamodule/ssc_pc.yaml
   knn: 50
   knn_r: 3.0
   # ... 其他参数
   ```

5. **重新运行诊断**
   ```bash
   python test_point_features_diagnostic.py
   ```

6. **验证修复**
   看到 `✓ No numerical issues found` 后，运行完整训练：
   ```bash
   python src/train.py experiment=nag_spt_cas_ssc_pc
   ```

## 常见问题

### Q: 为什么不直接自动修复 inf？

A: 自动修复（如替换为 0）会丢失重要的几何信息。例如：
- `linearity=inf` 可能表示点在一条直线上
- `planarity=inf` 可能表示点在一个平面上
- 直接替换为 0 会误导后续的分割和分类

更好的方法是调整参数，让算法从一开始就计算出有效的特征值。

### Q: k_min 应该设置为多少？

A: 一般建议：
- **最小值**: 10（保证协方差矩阵稳定）
- **推荐值**: 15-25（平衡稳定性和局部性）
- **最大值**: 不超过 knn 的 1/2

### Q: 是否应该启用最优邻域搜索（k_step > 0）？

A: 推荐启用，因为：
- 不同区域的最优邻域大小不同
- 可以避免使用退化的邻域
- 计算成本增加不多

设置：
```yaml
k_step: 5          # 每次增加 5 个邻居
k_min_search: 25   # 从 25 开始搜索
```

### Q: 诊断显示多个步骤都有问题，应该先修哪个？

A: 优先级：
1. **输入验证问题** → 检查原始数据
2. **KNN/邻居问题** → 调整 KNN 参数
3. **pgeof 问题** → 调整 k_min, k_step
4. **后处理问题** → 调整缩放系数或添加 clamp

通常修复上游问题后，下游问题会自动解决。

## 总结

使用诊断工具的优势：
- ✅ **精确定位**：知道具体哪一步产生了 inf
- ✅ **保留信息**：不丢失几何信息
- ✅ **针对性修复**：只调整有问题的参数
- ✅ **可重复**：修复后的配置可以稳定使用

记住：**诊断 → 定位 → 调参 → 验证**，不要直接修复数据！

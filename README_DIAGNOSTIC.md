# 数据预处理诊断工具使用说明

## 问题背景

训练时出现 `loss: NaN`，经排查发现是数据预处理过程中 `PointFeatures` 步骤产生了 `inf` 值。为了保留几何信息完整性，我们创建了诊断工具来**精确定位**问题，而不是直接自动修复。

## 快速开始

### 1. 运行诊断测试

```bash
cd /root/autodl-tmp/0ssc
python test_point_features_diagnostic.py
```

这个脚本会：
- 加载一个 batch 的真实数据
- 使用诊断版本的 `PointFeatures` 处理
- 在每个计算步骤后检查是否有 inf/nan
- 输出详细的诊断报告，**精确显示哪一步产生了 inf**

### 2. 查看诊断输出

脚本会在控制台输出类似这样的信息：

```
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
Step 'pgeof_computation': Issues in pgeof_output_raw
Step 'pgeof_linearity': Issues in pgeof_linearity
Step 'pgeof_planarity': Issues in pgeof_planarity
======================================================================
```

### 3. 根据诊断结果调整参数

最常见的问题和解决方案：

#### 问题：`pgeof_computation` 产生 inf

**原因**：`k_min=1` 太小，邻居数量不足，导致协方差矩阵退化

**解决方案**：修改 `configs/datamodule/ssc_pc.yaml`

```yaml
# 当前配置（有问题）
knn: 35
knn_r: 2
knn_step: -1
knn_min_search: 4

# 推荐配置（稳定）
knn: 50              # 增加邻居数
knn_r: 3.0           # 增加搜索半径
knn_step: 5          # 启用最优邻域搜索
knn_min_search: 25   # 最小搜索邻域
```

然后在 `pre_transform` 中修改 `PointFeatures`：

```yaml
- transform: PointFeatures
  params:
    keys: ${datamodule.partition_hf}
    k_min: 10          # 从 1 改为 10
    k_step: 5          # 启用最优邻域
    k_min_search: 25
```

#### 问题：`density` 计算产生 inf

**原因**：某些点的邻居距离为 0，导致除以零

**解决方案**：
1. 增加 `k_min` 到 5 或更高
2. 或者移除 `density` 特征（如果不是必需的）

```yaml
partition_hf:
  # - 'density'  # 注释掉
  - 'linearity'
  - 'planarity'
  - 'scattering'
  - 'verticality'
  - 'elevation'
```

### 4. 验证修复

修改配置后，重新运行诊断：

```bash
python test_point_features_diagnostic.py
```

如果看到：
```
✓ No numerical issues found in PointFeatures computation!
```

说明问题已解决，可以开始正式训练：

```bash
python src/train.py experiment=nag_spt_cas_ssc_pc
```

## 工具说明

### 创建的文件

1. **`src/utils/tensor_validation.py`**
   - 核心验证工具
   - `TensorValidator` 类：检测 NaN/Inf/范围异常
   - `validate_tensor()` 函数：快速验证
   - `sanitize_tensor()` 函数：修复异常值（不推荐用于几何特征）

2. **`src/transforms/validation.py`**
   - Transform 封装
   - `ValidateData`：验证 Data 对象
   - `SanitizeData`：修复 Data 对象
   - `ValidateNAG`：验证 NAG 层级结构

3. **`src/transforms/point_diagnostic.py`**
   - `PointFeaturesDiagnostic` 类
   - 继承自 `PointFeatures`，在每个计算步骤后验证数据
   - 检查的关键步骤：
     - 输入数据
     - 密度计算（`k / dmax²`）
     - **pgeof 几何特征计算**（最可能产生 inf）
     - 每个特征的单独检查
     - 后处理（如 verticality × 2）
     - 最终输出

4. **`configs/datamodule/ssc_pc_diagnostic.yaml`**
   - 使用诊断版本 PointFeatures 的配置

5. **`test_point_features_diagnostic.py`**
   - 诊断测试脚本

6. **`docs/DIAGNOSTIC_GUIDE.md`**
   - 完整的诊断指南，包含详细的问题定位和参数调优建议

## 重要提醒

### ❌ 不要直接修复数据

```python
# 不推荐：直接替换 inf 会丢失几何信息
data.x[torch.isinf(data.x)] = 0
```

### ✅ 应该调整参数

```yaml
# 推荐：调整参数让算法计算出正确的值
- transform: PointFeatures
  params:
    k_min: 10  # 增加最小邻居数
```

### 为什么？

- `linearity=inf` 可能表示点在一条直线上（重要的几何信息）
- `planarity=inf` 可能表示点在一个平面上（重要的几何信息）
- 直接替换为 0 会误导后续的分割和分类
- 调整参数可以让算法从一开始就计算出有效的特征值

## 参数调优建议

### k_min（最小邻居数）

- **太小（1-5）**：协方差矩阵可能退化，产生 inf
- **推荐（10-25）**：平衡稳定性和局部性
- **太大（>50）**：丢失局部细节

### k_step（最优邻域搜索步长）

- **-1（禁用）**：使用固定的 k_min
- **5-10（推荐）**：为每个点自动选择最优邻域大小
- 启用后可以避免使用退化的邻域

### knn（KNN 邻居数）

- **太小（<30）**：可用邻居不足
- **推荐（50-100）**：提供足够的邻居候选
- **太大（>200）**：计算成本高，收益递减

### knn_r（KNN 搜索半径）

- **太小（<1.5）**：可能找不到足够的邻居
- **推荐（2.0-3.0）**：适合大多数点云
- **太大（>5.0）**：邻居过于分散，失去局部性

## 调试工作流程

1. **运行诊断** → `python test_point_features_diagnostic.py`
2. **查看输出** → 找到 `[TENSOR VALIDATION] Issues found` 的步骤
3. **查看指南** → 阅读 `docs/DIAGNOSTIC_GUIDE.md`
4. **调整参数** → 修改 `configs/datamodule/ssc_pc.yaml`
5. **重新诊断** → 验证修复是否有效
6. **正式训练** → `python src/train.py experiment=nag_spt_cas_ssc_pc`

## 常见问题

**Q: 诊断显示多个步骤都有问题，应该先修哪个？**

A: 优先级：
1. 输入验证问题 → 检查原始数据
2. KNN/邻居问题 → 调整 KNN 参数
3. pgeof 问题 → 调整 k_min, k_step
4. 后处理问题 → 调整缩放系数

通常修复上游问题后，下游问题会自动解决。

**Q: k_min 应该设置为多少？**

A: 一般建议：
- 最小值：10（保证协方差矩阵稳定）
- 推荐值：15-25（平衡稳定性和局部性）
- 最大值：不超过 knn 的 1/2

**Q: 是否应该启用最优邻域搜索（k_step > 0）？**

A: 推荐启用，因为：
- 不同区域的最优邻域大小不同
- 可以避免使用退化的邻域
- 计算成本增加不多

## 总结

使用诊断工具的优势：
- ✅ **精确定位**：知道具体哪一步产生了 inf
- ✅ **保留信息**：不丢失几何信息
- ✅ **针对性修复**：只调整有问题的参数
- ✅ **可重复**：修复后的配置可以稳定使用

**记住：诊断 → 定位 → 调参 → 验证，不要直接修复数据！**

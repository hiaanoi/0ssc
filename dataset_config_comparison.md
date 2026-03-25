# SSC-PC vs NYUCAD-PC 配置对比分析

## 📊 基本信息对比

| 项目 | SSC-PC | NYUCAD-PC |
|------|--------|-----------|
| 类别数 | 16 | 11 |
| Batch Size | 8 | 6 |
| 体素大小 | 0.01 (1cm) | 0.001 (1mm) |
| KNN 邻居数 | 35 | 35 |
| 数据增强 | **全部注释掉** | **全部启用** |

## 🎯 关键差异

### 1. **点特征配置**

#### SSC-PC (无 RGB)
```yaml
partition_hf:
  - 'linearity'
  - 'planarity'
  - 'scattering'
  - 'verticality'
  - 'elevation'

point_hf:
  - 'linearity'
  - 'planarity'
  - 'scattering'
  - 'verticality'
  - 'elevation'
```

#### NYUCAD-PC (有 RGB)
```yaml
partition_hf:
  - 'norm_rgb'        # ← 额外的 RGB 特征
  - 'linearity'
  - 'planarity'
  - 'scattering'
  - 'verticality'
  - 'elevation'

point_hf:
  - 'norm_rgb'        # ← 额外的 RGB 特征
  - 'linearity'
  - 'planarity'
  - 'scattering'
  - 'verticality'
  - 'elevation'
```

### 2. **超点特征配置**

#### SSC-PC
```yaml
segment_base_hf: []
segment_mean_hf: []
segment_std_hf: []
```
**结果：`segment_hf = []` (空列表)**

#### NYUCAD-PC
```yaml
segment_base_hf: []
segment_mean_hf: []
segment_std_hf: []
```
**结果：`segment_hf = []` (空列表)**

**两者相同！都没有超点特征！**

### 3. **on_device_train_transform 对比**

#### SSC-PC (简化版)
```yaml
on_device_train_transform:
  - NodeSize
  - NAGCast
  - OnTheFlyHorizontalEdgeFeatures
  - OnTheFlyVerticalEdgeFeatures
  - NAGAddKeysTo (Level 0)  # point_hf
  - NAGAddKeysTo (Level 1+) # segment_hf (空!)
```

**问题：**
- ✅ 没有采样 transforms (SampleSubNodes, SampleSegments 等都注释掉了)
- ✅ 没有数据增强 (位置抖动、旋转、缩放都注释掉了)
- ⚠️ **Level 1+ 的 `NAGAddKeysTo` 会失败，因为 `segment_hf = []`**

#### NYUCAD-PC (完整版)
```yaml
on_device_train_transform:
  - NodeSize
  - SampleSubNodes           # ← 启用
  - SampleRadiusSubgraphs    # ← 启用
  - SampleSegments           # ← 启用
  - NAGRestrictSize          # ← 启用
  - NAGCast
  - NAGJitterKey (pos)       # ← 启用
  - RandomTiltAndRotate      # ← 启用
  - RandomAnisotropicScale   # ← 启用
  - RandomAxisFlip           # ← 启用
  - OnTheFlyHorizontalEdgeFeatures
  - OnTheFlyVerticalEdgeFeatures
  - SampleEdges              # ← 启用
  - NAGRestrictSize          # ← 启用
  - NAGAddKeysTo (Level 0)   # point_hf (包含 norm_rgb)
  - NAGAddKeysTo (Level 1+)  # segment_hf (空!)
  - NAGJitterKey (x)         # ← 特征抖动
  - NAGJitterKey (edge_attr) # ← 边特征抖动
  - NAGDropoutColumns (x)    # ← 特征 dropout
  - NAGDropoutRows (x)       # ← 行 dropout
  - NAGJitterKey (rgb)       # ← RGB 抖动
  - NAGColorAutoContrast     # ← RGB 增强
  - NAGColorDrop             # ← RGB dropout
  - NAGAddKeysTo (rgb)       # ← 将 RGB 添加到 x
  - NAGAddSelfLoops
  - OnTheFlyInstanceGraph
```

### 4. **NAGAddKeysTo 的 keys 配置对比**

#### SSC-PC
```yaml
# Level 0
keys: ${eval:'ListConfig(${datamodule.point_hf})'}
# 展开为: ['linearity', 'planarity', 'scattering', 'verticality', 'elevation']

# Level 1+
keys: ${eval:'ListConfig(${datamodule.segment_hf})'}
# 展开为: [] (空列表!)
```

#### NYUCAD-PC
```yaml
# Level 0
keys: ${eval:'ListConfig([k for k in ${datamodule.point_hf} if k != "rgb"])'}
# 展开为: ['norm_rgb', 'linearity', 'planarity', 'scattering', 'verticality', 'elevation']
# 排除 rgb 后: ['norm_rgb', 'linearity', 'planarity', 'scattering', 'verticality', 'elevation']

# Level 1+
keys: ${eval:'ListConfig([k for k in ${datamodule.segment_hf} if k != "rgb"])'}
# 展开为: [] (空列表!)
```

## 🔍 问题分析

### SSC-PC 的问题

1. **Level 1+ 的 `NAGAddKeysTo` 会尝试添加空列表**
   - `segment_hf = []`
   - `NAGAddKeysTo` 可能会因为没有 keys 而跳过或报错

2. **缺少特征加载**
   - 测试显示使用了旧缓存 `204acd2d8f63c66a2f7bd0d88b8a8ddc`
   - 旧缓存可能没有保存点特征
   - 新缓存 `b8832ccca53c69da39accf85741634b2` 有特征

3. **数据增强全部禁用**
   - 可能导致模型过拟合
   - 但不会导致 inf/nan 问题

### NYUCAD-PC 的配置

1. **Level 1+ 的 `NAGAddKeysTo` 也是空列表**
   - 但 NYUCAD-PC 可能正常工作，因为：
     - 有更多的数据增强
     - 有 RGB 特征
     - 有采样 transforms

2. **完整的数据增强管线**
   - 采样、旋转、缩放、dropout 等
   - 更鲁棒的训练

## 💡 建议修复

### 方案 1: 删除旧缓存（推荐）

```bash
# 删除旧缓存
rm -rf /root/autodl-tmp/0ssc/data/SSC-PC/ssc_pc/processed/train/204acd2d8f63c66a2f7bd0d88b8a8ddc
rm -rf /root/autodl-tmp/0ssc/data/SSC-PC/ssc_pc/processed/val/204acd2d8f63c66a2f7bd0d88b8a8ddc
rm -rf /root/autodl-tmp/0ssc/data/SSC-PC/ssc_pc/processed/test/204acd2d8f63c66a2f7bd0d88b8a8ddc
```

### 方案 2: 修复 `NAGAddKeysTo` 配置

如果 `segment_hf` 为空，`NAGAddKeysTo` 应该优雅地跳过，而不是报错。

检查 `NAGAddKeysTo` 的实现：

```python
# src/transforms/data.py 第 246 行
data = self._process_single_key(data, key, self.to)

# 第 209 行
raise Exception(f"Data should contain the attribute '{key}'")
```

**问题：** `NAGAddKeysTo` 不处理空 keys 列表的情况。

### 方案 3: 添加超点特征（可选）

如果想让 Level 1+ 也有特征，可以配置：

```yaml
segment_mean_hf:
  - 'linearity'
  - 'planarity'
  - 'scattering'
  - 'verticality'
  - 'elevation'
```

这样 `segment_hf` 就会是：
```
['mean_linearity', 'mean_planarity', 'mean_scattering', 'mean_verticality', 'mean_elevation']
```

## 📋 总结

### SSC-PC 当前状态
- ✅ 预处理数据干净（新缓存）
- ⚠️ 使用了旧缓存（缺少特征）
- ⚠️ `segment_hf = []` 导致 Level 1+ 没有特征
- ⚠️ 数据增强全部禁用

### NYUCAD-PC 当前状态
- ✅ 有 RGB 特征
- ✅ 完整的数据增强管线
- ⚠️ `segment_hf = []` 也是空的（但可能有其他机制处理）

### 下一步行动
1. **删除旧缓存** - 强制使用有特征的新缓存
2. **测试训练** - 看是否还有 NaN loss
3. **如果还有问题** - 检查模型是否真的需要 Level 1+ 的 `x` 特征

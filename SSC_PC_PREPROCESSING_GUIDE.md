# SSC-PC 预处理完整指南

## 📋 目录
1. [系统概述](#系统概述)
2. [文件结构](#文件结构)
3. [数据准备](#数据准备)
4. [预处理流程](#预处理流程)
5. [使用方法](#使用方法)
6. [常见问题](#常见问题)

---

## 🎯 系统概述

SSC-PC预处理系统将原始的numpy格式点云数据转换为NAG（Nested Attributed Graph）格式的h5文件，用于训练语义场景补全模型。

### 核心功能
- ✅ 读取npy格式的input和gt点云
- ✅ 应用标签映射（原始ID 1-16 → trainID 0-15）
- ✅ 构建层次化图结构（超点分割）
- ✅ 计算点特征和边特征
- ✅ 保存为h5格式供训练使用

### 预处理流程
```
npy文件 → Data对象 → pre_transform → NAG对象 → h5文件
```

---

## 📁 文件结构

### 已创建的核心文件

```
/root/autodl-tmp/0ssc/
├── src/
│   ├── datasets/
│   │   ├── ssc_pc_config.py          # SSC-PC配置（16类标签定义）
│   │   └── ssc_pc.py                 # SSC-PC Dataset类
│   └── datamodules/
│       └── ssc_pc.py                 # SSC-PC DataModule类
├── configs/
│   └── datamodule/
│       └── ssc_pc.yaml               # 预处理配置文件
├── test_ssc_pc_preprocessing.py      # 测试脚本
└── SSC_PC_PREPROCESSING_GUIDE.md     # 本文档
```

### 需要准备的数据目录

```
/root/autodl-tmp/0ssc/data/ssc_pc/
├── raw/                              # 原始npy文件
│   ├── train/
│   │   ├── scene1_input.npy         # 输入残缺点云 (N, 3) 或 (N, 6)
│   │   ├── scene1_gt.npy            # 真值完整点云 (N, 4) 或 (N, 7)
│   │   ├── scene2_input.npy
│   │   └── scene2_gt.npy
│   └── test/
│       ├── scene3_input.npy
│       └── scene3_gt.npy
├── train_database.yaml               # 训练集索引（自动生成）
├── test_database.yaml                # 测试集索引（自动生成）
└── processed/                        # 预处理后的h5文件（自动生成）
    ├── scene1_input.h5
    ├── scene1_gt.h5
    ├── scene2_input.h5
    └── scene2_gt.h5
```

---

## 📊 数据准备

### 1. npy文件格式要求

#### Input文件 (`*_input.npy`)
- **形状**: `(N, 3)` 或 `(N, 6)`
- **内容**: 
  - 前3列: xyz坐标
  - 后3列（可选）: RGB颜色
- **示例**:
```python
import numpy as np
# 创建示例input文件
input_data = np.random.rand(10000, 6)  # 10000个点，xyz+rgb
np.save('scene1_input.npy', input_data)
```

#### GT文件 (`*_gt.npy`)
- **形状**: `(N, 4)` 或 `(N, 7)`
- **内容**:
  - 前3列: xyz坐标
  - 第4列: **语义标签（1-16）**
  - 后3列（可选）: RGB颜色
- **标签范围**: 1-16（对应16个类别）
- **示例**:
```python
import numpy as np
# 创建示例gt文件
gt_data = np.random.rand(20000, 4)  # 20000个点，xyz+label
gt_data[:, 3] = np.random.randint(1, 17, 20000)  # 标签1-16
np.save('scene1_gt.npy', gt_data)
```

### 2. 类别定义

SSC-PC包含16个类别：

| ID | trainID | 类别名称 | 类型 |
|----|---------|----------|------|
| 1  | 0       | bathtub  | object |
| 2  | 1       | bed      | furniture |
| 3  | 2       | bookshelf| furniture |
| 4  | 3       | cabinet  | furniture |
| 5  | 4       | celling  | structure |
| 6  | 5       | chair    | furniture |
| 7  | 6       | desk     | furniture |
| 8  | 7       | door     | structure |
| 9  | 8       | floor    | structure |
| 10 | 9       | other    | object |
| 11 | 10      | sink     | object |
| 12 | 11      | sofa     | furniture |
| 13 | 12      | table    | furniture |
| 14 | 13      | toilet   | object |
| 15 | 14      | tv       | electronic |
| 16 | 15      | wall     | structure |

### 3. 创建YAML数据库

运行测试脚本自动创建：
```bash
python test_ssc_pc_preprocessing.py
```

或手动创建 `train_database.yaml`:
```yaml
- scene: train
  scene_name: scene1
- scene: train
  scene_name: scene2
```

---

## 🔄 预处理流程

### 流程详解

1. **读取npy文件** (`read_ssc_pc_input/gt`)
   - 加载numpy数组
   - 转换为torch.Tensor
   - 创建Data对象

2. **应用标签映射** (仅GT)
   - 原始ID (1-16) → trainID (0-15)
   - 使用ID2TRAINID映射数组

3. **预处理transform链** (仅Input)
   - KNN计算
   - 点特征提取（linearity, planarity等）
   - 超点分割（Cut-Pursuit）
   - 图构建（邻接图、水平图）

4. **保存NAG**
   - 包装为NAG对象
   - 保存为h5文件

### 关键差异

| 处理对象 | Input | GT |
|---------|-------|-----|
| 预处理 | ✅ 完整transform链 | ❌ 跳过（保持原样）|
| 标签映射 | ❌ 无标签 | ✅ ID→trainID |
| NAG层级 | 多层（超点分割）| 单层 |

---

## 🚀 使用方法

### 步骤1：检查数据

```bash
cd /root/autodl-tmp/0ssc
python test_ssc_pc_preprocessing.py
```

**预期输出**:
```
✓ raw目录: /root/autodl-tmp/0ssc/data/ssc_pc/raw
✓ train目录: /root/autodl-tmp/0ssc/data/ssc_pc/raw/train
✓ test目录: /root/autodl-tmp/0ssc/data/ssc_pc/raw/test

训练集文件数: 4
测试集文件数: 2

✓ 所有检查通过！
```

### 步骤2：运行预处理

```bash
# 使用SSC-PC配置运行训练（会自动触发预处理）
python train.py datamodule=ssc_pc

# 或者只运行预处理（不训练）
python scripts/preprocess.py datamodule=ssc_pc
```

### 步骤3：验证结果

检查生成的h5文件：
```bash
ls -lh /root/autodl-tmp/0ssc/data/ssc_pc/processed/
```

**预期输出**:
```
scene1_input.h5
scene1_gt.h5
scene2_input.h5
scene2_gt.h5
...
```

### 步骤4：训练模型

```bash
python train.py \
  datamodule=ssc_pc \
  model=your_model \
  trainer.max_epochs=100
```

---

## ❓ 常见问题

### Q1: 预处理很慢怎么办？

**A**: 预处理是一次性的，h5文件会被缓存。可以：
- 减少`pcp_iterations`（默认15）
- 调整`voxel`大小进行下采样
- 使用更强的GPU

### Q2: 标签范围错误

**A**: 确保GT文件的标签是1-16，不是0-15。系统会自动映射到0-15。

### Q3: CUDA内存不足

**A**: 在配置文件中调整：
```yaml
voxel: 0.02  # 增大体素尺寸，减少点数
knn: 20      # 减少KNN邻居数
```

### Q4: 如何跳过预处理？

**A**: 如果h5文件已存在，系统会自动跳过。删除processed目录可重新预处理。

### Q5: 如何修改类别数？

**A**: 
1. 修改`ssc_pc_config.py`中的labels定义
2. 修改`ssc_pc.yaml`中的num_classes
3. 删除processed目录重新预处理

---

## 🔧 高级配置

### 调整预处理参数

编辑 `configs/datamodule/ssc_pc.yaml`:

```yaml
# 体素大小（影响点云密度）
voxel: 0.01  # 1cm，越小越密集

# 超点分割参数
pcp_regularization: [0.05, 0.1]  # 正则化强度
pcp_cutoff: [5, 15]              # 超点大小范围

# 特征计算
partition_hf:
  - 'rgb'
  - 'linearity'
  - 'planarity'
  # 添加更多特征...
```

### 自定义transform

在配置文件中添加新的transform：

```yaml
pre_transform:
  # ... 现有transforms
  - transform: YourCustomTransform
    params:
      param1: value1
```

---

## 📝 总结

你现在拥有一个完整的SSC-PC预处理系统：

✅ **配置文件**: 16类标签定义  
✅ **Dataset类**: npy读取和NAG转换  
✅ **DataModule类**: 批次处理和训练集成  
✅ **测试脚本**: 数据验证  
✅ **完整文档**: 使用指南  

**下一步**：
1. 准备你的npy数据
2. 运行测试脚本验证
3. 执行预处理
4. 开始训练！

---

**有问题？** 检查日志输出或重新阅读本文档。

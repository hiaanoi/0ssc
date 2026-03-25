# ShapeNet-Part Completion 学习总结

## 项目概述

本项目将 SSC-PC/NYUCAD-PC 的语义补全框架适配到 ShapeNet-Part Completion 数据集。

### 任务定义

**输入**: Partial view (残缺点云)
**输出**: 完整点云的语义标签 (part segmentation)

### 数据集特点

| 特性 | ShapeNet-Part |
|------|---------------|
| 类别数 | 5 (airplane, car, chair, lamp, table) |
| Part 数 | 3-4 (最大 4) |
| GT 点数 | 16,384 |
| Partial 点数 | 500-2000 |
| 坐标范围 | [-0.5, 0.5] (单位球) |
| 训练样本数 | ~90,000 (实例数 × 8 views) |

## 文件变更总结

### 新建文件

| 文件 | 说明 |
|------|------|
| `src/datasets/shapenet_part_completion_config.py` | 配置分离 (CATEGORIES, PART_NUM, PART_MIN 等) |
| `configs/model/shapenet_part_completion.yaml` | 模型配置 |
| `docs/learning_notes/*.md` | 学习笔记 (10 个文件) |

### 修改文件

| 文件 | 变更 |
|------|------|
| `src/datasets/shapenet_part_completion.py` | 重构，导入外部配置 |
| `src/datasets/__init__.py` | 添加 ShapeNetPartCompletion 导出 |
| `configs/datamodule/shapenet_part_completion.yaml` | 修复 `delete_after` 参数 |

## 核心设计决策

### 1. 配置分离

参考 SSC-PC 的 `ssc_pc_config.py`，将 ShapeNet-Part 的配置分离为独立文件：

```python
# shapenet_part_completion_config.py
CATEGORIES = {...}      # 5 个类别映射
PART_NUM = {...}        # 每个类别的 part 数
PART_MIN = {...}        # 标签偏移
NUM_CLASSES = 4          # 最大 part 数
CLASS_COLORS = [...]     # 可视化颜色
```

### 2. Input/GT 配对

ShapeNet-Part 的配对方式与 SSC-PC 不同：

```
每个 instance 有 8 个 partial views
每个 instance 有 1 个 GT

训练样本 = instance数 × 8
```

ID 格式：
- **Input**: `{cat_name}__{instance_id}__{view_id}`
- **GT**: `gt__{instance_id}`

### 3. 标签处理

原始标签 → 映射后标签：
```python
label = raw_label - PART_MIN[category]  # 0-3 范围
```

### 4. 几何特征

由于 ShapeNet-Part 无 RGB，只能使用几何特征：
- `linearity`: 线性度
- `planarity`: 平面度
- `scattering`: 散度
- `verticality`: 垂直度

### 5. Cut-Pursuit 参数

| 参数 | SSC-PC | ShapeNet-Part | 调整 |
|------|--------|---------------|------|
| knn | 35 | 16 | ↓ 物体点数少 |
| knn_r | 2.0 | 0.5 | ↓ 单位球范围 |
| pcp_regularization | [0.05, 0.1] | [0.01, 0.02] | ↓ 更细分割 |
| pcp_cutoff | [5, 15] | [5, 15] | 相同 |
| graph_k_max | 20 | 16 | ↓ |

### 6. 模型配置

| 参数 | SSC-PC | ShapeNet-Part |
|------|--------|---------------|
| num_classes | 11 | 4 |
| dim_feat | 1024 | 512 |
| n_target | 4096 | 16384 |
| radius | 1.0 | 0.5 |

## 待解决问题

### 1. table 类别的第 4 个 part

table 只有 3 个 parts，但 `num_classes=4`。模型会预测 label=3，这对于 table 是无效的。

**建议**: 在评估时过滤掉 label=3 的点，或设置 `ignore_index=3`。

### 2. 端到端测试

尚未运行完整的训练循环。需要：
1. 安装 pycut_pursuit
2. 运行预处理
3. 运行训练
4. 验证损失下降

## 学习成果

### 理解深度

| 概念 | 学习前 | 学习后 |
|------|--------|--------|
| NAG 数据结构 | 不了解 | 理解层级结构和 Cluster |
| Cut-Pursuit | 不了解 | 理解能量函数和参数影响 |
| Input/GT 配对 | 不了解 | 理解配对机制和损失计算 |
| DataModule 架构 | 不了解 | 理解三阶段 transform |

### 关键代码位置

| 功能 | 文件 |
|------|------|
| NAG 类 | `src/data/nag.py` |
| BaseDataset | `src/datasets/base.py` |
| BaseDataModule | `src/datamodules/base.py` |
| Cut-Pursuit | `src/transforms/partition.py` |
| SSC-PC Dataset | `src/datasets/ssc_pc_nag.py` |
| 损失函数 | `src/loss/ssc_loss_offset.py` |

## 后续步骤

1. **预处理验证**: 运行 `scripts/test_shapenet_preprocessing.py`
2. **端到端训练**: 
   ```bash
   python train.py model=shapenet_part_completion datamodule=shapenet_part_completion
   ```
3. **评估**: 验证 part segmentation 准确率
4. **优化**: 根据结果调整 Cut-Pursuit 参数

## 学习笔记索引

| 文件 | 内容 |
|------|------|
| `phase1_1_config_to_dataflow.md` | 配置到数据的全链路追踪 |
| `phase1_2_nag_structure.md` | NAG 数据结构深度理解 |
| `phase1_3_cutpursuit.md` | Cut-Pursuit 算法原理 |
| `phase1_4_input_gt_pairing.md` | Input/GT 配对设计原理 |
| `phase2_1_data_format.md` | ShapeNet-Part 数据格式分析 |
| `phase2_2_config_analysis.md` | 配置文件适配分析 |
| `phase2_3_dataset_analysis.md` | Dataset 代码适配分析 |
| `phase2_4_preprocessing_validation.md` | 预处理流程验证 |
| `phase3_model_adaptation.md` | 模型适配分析 |

---

*创建日期: 2026-03-22*

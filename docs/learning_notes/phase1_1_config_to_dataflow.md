# Phase 1.1 学习笔记：配置到数据的全链路追踪

## 概述

本文档记录从 YAML 配置文件到 DataLoader 返回数据的完整流程，以 SSC-PC 为例。

## 完整数据流

```
YAML 配置文件 (ssc_pc_nag.yaml)
        │
        ▼
┌──────────────────────────────────────────────────────────────┐
│ BaseDataModule.__init__()                                     │
│                                                              │
│ 1. save_hyperparameters()  # 保存所有 __init__ 参数           │
│ 2. set_transforms()         # 解析 YAML 中的 transform 配置    │
│    └─ instantiate_datamodule_transforms()                     │
│                                                              │
│ 3. check_tta_conflicts()    # 检查 TTA 冲突                   │
│ 4. check_submission_conflicts()  # 检查提交冲突               │
└──────────────────────────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────────────────────────┐
│ DataModule.prepare_data() (单 GPU 调用)                        │
│                                                              │
│ 实例化 3 个 Dataset 对象（train/val/test）                     │
│ 注意：这里只是调用构造函数，实际预处理在 __init__ 的             │
│ InMemoryDataset._process() 中触发                             │
└──────────────────────────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────────────────────────┐
│ Dataset.__init__() → BaseDataset.__init__()                   │
│                                                              │
│ 1. 保存属性 (_stage, _save_y_to_csr, _on_device_transform 等) │
│ 2. check_cloud_ids()       # 验证 cloud_id 唯一性              │
│ 3. super().__init__()      # 调用 InMemoryDataset.__init__    │
│    └─ InMemoryDataset.download()  # 触发下载检查               │
│    └─ InMemoryDataset._process() # 触发预处理！               │
└──────────────────────────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────────────────────────┐
│ Dataset._process() → Dataset.process()                        │
│                                                              │
│ 为每个 cloud_id 调用 _process_single_cloud():                  │
│                                                              │
│   for cloud_path in processed_paths:                          │
│       _process_single_cloud(cloud_path)                       │
└──────────────────────────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────────────────────────┐
│ Dataset._process_single_cloud(cloud_path)                    │
│                                                              │
│ 1. if exists(cloud_path): return  # 跳过已处理的             │
│                                                              │
│ 2. raw_path = processed_to_raw_path(cloud_path)              │
│    # 例: ssc_pc/train/scene001_input.npy                      │
│                                                              │
│ 3. data = read_single_raw_cloud(raw_path)                    │
│    ├─ read_ssc_pc_input()  → Data(pos, rgb?)                │
│    └─ read_ssc_pc_gt()     → Data(pos, y)                   │
│                                                              │
│ 4. nag = pre_transform(data)  # ★ 核心预处理 ★                │
│    └─ SaveNodeIndex → KNN → PointFeatures → GroundElevation │
│       → AdjacencyGraph → CutPursuitPartition → ...           │
│                                                              │
│ 5. nag.save(cloud_path)      # 保存为 HDF5                   │
└──────────────────────────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────────────────────────┐
│ DataLoader.__getitem__(idx)                                   │
│                                                              │
│ 1. Dataset.__getitem__(idx)                                   │
│    ├─ _build_pair_index()   # 构建 (input_idx, gt_idx) 配对  │
│    ├─ input_nag = NAG.load(processed_paths[input_idx])       │
│    └─ gt_nag = NAG.load(processed_paths[gt_idx])             │
│                                                              │
│ 2. transform(input_nag)      # CPU 增强（通常为 None）        │
│    transform(gt_nag)                                          │
│                                                              │
│ 3. return (input_nag, gt_nag)  # 配对返回                    │
└──────────────────────────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────────────────────────┐
│ DataLoader.collate_fn                                          │
│                                                              │
│ collate_fn=lambda batch: batch  # 原样返回 list               │
│                                                              │
│ 返回: List[(input_nag, gt_nag), ...]  # batch_size 个配对    │
└──────────────────────────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────────────────────────┐
│ DataModule.on_after_batch_transfer(batch_list)                 │
│                                                              │
│ 输入: List[(input_nag, gt_nag), ...]                         │
│                                                              │
│ 1. input_nags = [pair[0] for pair in batch_list]            │
│    gt_nags = [pair[1] for pair in batch_list]                │
│                                                              │
│ 2. input_batch = NAGBatch.from_nag_list(input_nags)          │
│    gt_batch = NAGBatch.from_nag_list(gt_nags)                │
│                                                              │
│ 3. if train: input_batch = on_device_train_transform()       │
│    if val/test: input_batch = on_device_val/test_transform()│
│                                                              │
│ 4. gt_batch = NAGCast()(gt_batch)                            │
│    # GT 不做增强，只做类型转换                                 │
│                                                              │
│ 输出: (input_batch, gt_batch)                                │
└──────────────────────────────────────────────────────────────┘
```

## 关键代码位置

### 1. 配置解析 (BaseDataModule)

```python
# src/datamodules/base.py:195-201
def set_transforms(self) -> None:
    t_dict = instantiate_datamodule_transforms(self.hparams, log=log)
    for key, transform in t_dict.items():
        setattr(self, key, transform)
```

### 2. Dataset 预处理触发 (BaseDataset)

```python
# src/datasets/base.py:234-235
root = osp.join(root, self.data_subdir_name)
super().__init__(root, transform, pre_transform, pre_filter)
# InMemoryDataset.__init__ 会调用 _process() → process()
```

### 3. 单样本处理 (SSCPCNAG)

```python
# src/datasets/ssc_pc_nag.py:122-135
def _process_single_cloud(self, processed_path: str) -> None:
    if osp.exists(processed_path):
        return
    raw_path = self.processed_to_raw_path(processed_path)
    data = self.sanitized_read_single_raw_cloud(raw_path)
    if self.pre_transform is not None:
        data = self.pre_transform(data)
    nag = NAG()
    nag.add_level(data)
    nag.save(processed_path)
```

### 4. Input/GT 配对加载

```python
# src/datasets/ssc_pc_nag.py:137-147
def __getitem__(self, idx: int):
    self._build_pair_index()
    input_idx, gt_idx = self._pairs[idx]
    input_nag = NAG.load(self.processed_paths[input_idx], ...)
    gt_nag = NAG.load(self.processed_paths[gt_idx], ...)
    return input_nag, gt_nag
```

## YAML 配置参数分类

### A. 数据加载
| 参数 | 说明 |
|------|------|
| `data_dir` | 数据根目录 |
| `num_classes` | 语义类别数 |
| `stuff_classes` | Stuff 类列表 |

### B. KNN 参数
| 参数 | 说明 | SSC-PC 默认值 |
|------|------|---------------|
| `knn` | 近邻数 | 35 |
| `knn_r` | 最大搜索半径 | 2.0 |
| `knn_step` | 特征计算的 k 步长 | -1 |
| `knn_min_search` | 最小搜索近邻 | 4 |

### C. Cut-Pursuit 参数
| 参数 | 说明 | SSC-PC 默认值 |
|------|------|---------------|
| `pcp_regularization` | 正则化强度 | [0.05, 0.1] |
| `pcp_spatial_weight` | 空间权重 | [2, 0.5] |
| `pcp_cutoff` | 截断阈值 | [5, 15] |
| `pcp_k_adjacency` | 邻接图近邻 | 10 |
| `pcp_iterations` | 迭代次数 | 15 |

### D. 水平图参数
| 参数 | 说明 | SSC-PC 默认值 |
|------|------|---------------|
| `graph_k_min` | 最小近邻 | 1 |
| `graph_k_max` | 最大近邻 | 20 |
| `graph_gap` | 多尺度间隔 | [1, 3, 5] |
| `graph_se_ratio` | 超点大小比例 | 0.3 |
| `graph_cycles` | 循环数 | 3 |

### E. 特征定义
| 参数 | 说明 |
|------|------|
| `partition_hf` | 用于分割的特征 |
| `point_hf` | 点级特征 |
| `segment_mean_hf` | 超点均值特征 |
| `edge_hf` | 边特征 |

## pre_transform 流水线详解

详见 Phase 1.3 文档。

## 注意事项

1. **预处理只执行一次**: 预处理结果保存为 HDF5，后续加载直接读取
2. **Input/GT 配对**: SSC-PC 中每个 scene 有 `_input` 和 `_gt` 两个文件，配对索引在 `_build_pair_index()` 中构建
3. **transform 阶段**:
   - `pre_transform`: 离线，生成 HDF5
   - `transform`: CPU 在线，每个 batch 前执行
   - `on_device_transform`: GPU 在线，`on_after_batch_transfer` 中执行
4. **DataLoader collate_fn**: `lambda batch: batch` 保留配对结构，由 DataModule 的 `on_after_batch_transfer` 拆分为批量

# ShapeNet-Part Completion 数据集接入文档

> 基于 SPoVT 数据格式，为 `0ssc` 项目接入 ShapeNet-Part Completion 数据集。
> 参考项目：[SPoVT (NeurIPS 2022)](https://github.com/haoyuhsu/spovt)

---

## 1. 数据格式分析

### 1.1 原始数据目录结构

```
shapenet_data/
├── train/                          # 5 类别, 11,262 实例, 90,096 views
├── val/                            # 5 类别,   270 实例,     270 views
└── test/                           # 5 类别,   399 实例,     399 views

{category_id}/                      # e.g. 02691156 (airplane)
└── {instance_id}/                  # e.g. a36d00e2f7414043f2b0736dd4d8afe0
    ├── gt_with_seg.npy             # 完整点云 (16384, 4) → xyz + seg_label
    └── partial/
        ├── 00_with_seg.npy        # 部分视图 0
        ├── 01_with_seg.npy        # 部分视图 1
        └── ...                    # 共 8 个 partial views
```

### 1.2 语义标签映射（与 SPoVT 一致）

ShapeNet-Part 的原始 part label 是**全局编号**（0-49），需要按类别偏移后使用：

| 类别 | Category ID | 原始 Label 范围 | 偏移量 (PART_MIN) | 映射后 | Part 数 |
|------|------------|----------------|------------------|--------|--------|
| airplane | 02691156 | 0–3 | 0 | 0–3 | 4 |
| car | 02958343 | 8–11 | 8 | 0–3 | 4 |
| chair | 03001627 | 12–15 | 12 | 0–3 | 4 |
| lamp | 03636649 | 24–27 | 24 | 0–3 | 4 |
| table | 04379243 | 47–49 | 47 | 0–2 | **3** |

> ⚠️ table 类别实际只有 3 个 part（第 4 个 part 在部分样本中不可见），而其他类别固定 4 个。
> 因此 `num_classes=4`，table 样本中被截断的第 3 个 part（label=2）可视为 ignore。

### 1.3 数据统计

| Split | 类别数 | 实例数 | 样本数 (views) |
|-------|--------|--------|---------------|
| train | 5 | 11,262 | 90,096 |
| val | 5 | 270 | 270 |
| test | 5 | 399 | 399 |

每个 instance 有 **8 个 partial views**，每个 view × GT 构成一个训练样本。

---

## 2. 实现方案

### 2.1 整体架构

```
ShapeNetPartCompletion (Dataset)
    ├── read_single_raw_cloud()       # 读取 .npy → Data
    │   ├── partial view → read_partial_view()
    │   └── GT cloud    → read_gt_cloud()
    ├── _process_single_cloud()        # pre_transform → NAG → 保存 .h5
    ├── __getitem__()                  # 返回 (input_nag, gt_nag) 配对
    │
    ▼
ShapeNetPartCompletionDataModule (DataModule)
    ├── collate_fn = lambda batch: batch   # 保留配对
    ├── on_after_batch_transfer()          # 拆分为 NAGBatch
    │
    ▼
SSCLitModule (Model)
    └── forward() → List[(B, N, 3+num_classes)]
```

### 2.2 Cloud ID 设计

为兼容 `BaseDataset` 的 `all_base_cloud_ids` 机制，采用复合 ID 格式：

```
Input View:  "{category}__{instance_id}__{view_id}"
  例: airplane__a36d00e2f7414043__0

GT:           "gt__{instance_id}"
  例: gt__a36d00e2f7414043
```

- 同一个 instance 的所有 8 个 views 共享同一个 GT ID
- GT entries 与 view entries 存在于**同一个 stage** 的 cloud_ids 中（与 SSC-PC 的 `_input`/`_gt` 设计一致）
- `_build_pair_index()` 负责将每个 input view 与其对应 GT 配对

### 2.3 标签处理

```python
# GT label 偏移
label = raw_label - PART_MIN[category]   # 使每个类别的最小 part label 为 0

# SPoVT token 编码（供未来扩展使用）
# token 0 = padding
# token 1 = mask
# token 2+ = seg_label + 2
```

---

## 3. 新增文件清单

| 文件路径 | 说明 |
|---------|------|
| `src/datasets/shapenet_part_completion.py` | Dataset 类（核心） |
| `src/datamodules/shapenet_part_completion.py` | DataModule 类 |
| `configs/datamodule/shapenet_part_completion.yaml` | 数据预处理 transform 配置 |
| `configs/experiment/nag_shapenet_part_completion.yaml` | 训练 experiment 配置 |

---

## 4. 关键配置说明

### 4.1 `datamodule/shapenet_part_completion.yaml`

与 SSC-PC 的主要差异：

| 参数 | SSC-PC（场景） | ShapeNet-Part（物体） | 说明 |
|------|-------------|---------------------|------|
| `num_classes` | 16 | 4 | 最大 part 数 |
| `knn` | 35 | 16 | 物体点云更小 |
| `ground_threshold` | 5 | 999.0 (disabled) | 物体无地面 |
| `voxel` | 0.01 | 0.0 (disabled) | 物体已归一化 |
| `graph_k_max` | 20 | 16 | 更小的图 |
| `sample_point_max` | 128 | 64 | 更少的采样点 |
| `radius` | 1.2 | 0.5 | 更小的几何尺度 |

### 4.2 `experiment/nag_shapenet_part_completion.yaml`

```yaml
# 模型参数适配 ShapeNet-Part
net:
  num_p0: 512       # partial 视图点数 ~500-3000
  n_target: 1024     # 稠密采样目标
  radius: 0.5       # 物体归一化到单位球
  up_factors: [1, 2] # 与 SSC-PC 相同
```

---

## 5. 数据预处理流程

预处理在 `prepare_data` 阶段运行，将原始 `.npy` 转换为 `.h5` NAG 文件：

```
原始 .npy → Data → [KNN] → [PointFeatures] → [AdjacencyGraph]
         → [CutPursuitPartition] → [SegmentFeatures]
         → [RadiusHorizontalGraph] → NAG → 保存 .h5
```

生成文件位置：
```
data/shapenet_data/
├── shapenetpartcompletion/
│   ├── train/{hash}/*.h5
│   ├── val/{hash}/*.h5
│   └── test/{hash}/*.h5
└── raw/                       # 原始 .npy 文件
    └── ...
```

---

## 6. 运行方式

### 6.1 完整训练

```bash
cd /root/autodl-tmp/0ssc

python src/train.py \
    experiment=nag_shapenet_part_completion \
    datamodule.dataloader.batch_size=8 \
    trainer.max_epochs=500
```

### 6.2 仅测试

```bash
python src/eval.py \
    experiment=nag_shapenet_part_completion
```

### 6.3 wandb 日志

```yaml
logger:
  wandb:
    project: "0ssc_shapenet_part"
    name: "nag_spt_cas_shapenet_part_completion"
```

---

## 7. 与 SSC-PC 的对比

| 特性 | SSC-PC | ShapeNet-Part |
|------|--------|--------------|
| 任务 | 室内场景语义补全 | 物体部件语义补全 |
| 输入 | 残缺室内场景 | 物体部分视图 |
| GT 点数 | 不固定 | 固定 16384 |
| 类别数 | 16 | 4 (part-level) |
| 数据来源 | SSC-PC Dataset | ShapeNet-Part |
| partial views | 1 (整个场景) | 8 (多视角) |

---

## 8. 参考

- SPoVT 论文: [SPoVT: Semantic-Prototype Variational Transformer for Dense Point Cloud Semantic Completion](https://arxiv.org/abs/2210.10045)
- SPoVT 代码: [github.com/haoyuhsu/spovt](https://github.com/haoyuhsu/spovt)
- 原始数据集: ShapeNet Part Annotation (https://shapenet.org)

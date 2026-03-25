# Phase 1.4 学习笔记：Input/GT 配对设计原理

## 概述

SSC-PC/NYUCAD-PC 数据集采用 Input/GT 配对设计，这是语义补全 (Semantic Completion) 任务的核心数据范式。

## 为什么需要 Input/GT 配对？

### 语义补全任务定义

```
任务: 从 partial view (残缺点云) 预测完整场景/物体的语义标签

输入: Input 点云 (残缺)    →  输出: 预测的语义标签
       ↓                              ↑
   (已知的点)                    (要预测的点)
```

### 与传统分割任务的区别

| 任务 | 输入 | 输出 | 代表数据集 |
|------|------|------|-----------|
| **语义分割** | 完整点云 | 所有点的标签 | ScanNet |
| **语义补全** | partial 点云 | 缺失部分的标签 | SSC-PC, ShapeNet-Part |
| **实例分割** | 完整点云 | 实例 ID + 语义 | ScanNet |

### 为什么 Input 和 GT 都需要处理？

```
Input (partial):     GT (complete):
● ● ●               ● ● ● ● ● ●
● ●                 ● ● ● ●
●                   ● ● ● ●
(残缺点云)           (完整点云)
```

1. **Input** 需要经过完整的预处理流水线（包括 Cut-Pursuit 分割），因为模型需要在超点级别做推理
2. **GT** 需要预处理后的格式用于损失计算（坐标对齐、标签直方图）

## 配对机制详解

### SSC-PC 的配对设计

```python
# ssc_pc_nag.py:72-93
class SSCPCNAG(BaseDataset):
    @property
    def all_base_cloud_ids(self) -> Dict[str, List[str]]:
        cloud_ids = {}
        for stage, scenes in WINDOWS.items():
            ids = []
            for scene in scenes:
                ids.append(f"{scene}_input")   # Input cloud ID
                ids.append(f"{scene}_gt")     # GT cloud ID
            cloud_ids[stage] = ids
        return cloud_ids

    def _build_pair_index(self):
        id_to_idx = {cid: i for i, cid in enumerate(self.cloud_ids)}
        for cid in self.cloud_ids:
            if cid.endswith("_input"):
                scene = cid[:-6]
                gt_id = f"{scene}_gt"
                if gt_id in id_to_idx:
                    self._pairs.append((
                        id_to_idx[cid],      # input_idx
                        id_to_idx[gt_id],    # gt_idx
                    ))
```

**关键点**：
- 每个 scene 对应两个 cloud_id：`{scene}_input` 和 `{scene}_gt`
- `_pairs` 列表存储 `(input_idx, gt_idx)` 元组
- `__len__` 返回配对数量（不等于样本数）

### NYUCAD-PC 的 GT 特殊处理

```python
# nyucad_pc.py:228-246
def _process_single_cloud(self, cloud_path: str) -> None:
    # ...
    # GT files: wrap as single-level NAG without pre_transform
    if '_gt' in cloud_path:
        nag = NAG([data])  # 直接包装，无超点分割
    elif self.pre_transform is not None:
        nag = self.pre_transform(data)  # Input 才做超点分割
    else:
        nag = NAG([data])
```

**为什么 GT 跳过 pre_transform？**

1. **坐标对齐**：GT 保持原始点坐标，与 Input 的超点中心处于同一坐标系
2. **点数固定**：GT 点数固定（用于损失计算），不需要超点分割
3. **计算效率**：避免对 GT 做 Cut-Pursuit 分割（计算量大）

### SSC-PC vs NYUCAD-PC 对比

| 特性 | SSC-PC | NYUCAD-PC |
|------|--------|-----------|
| Input 预处理 | `pre_transform` | `pre_transform` |
| GT 预处理 | `pre_transform` | **跳过** (直接 NAG 包装) |
| GT 层级 | 多层级 (Level-0 + Level-1+) | 单层级 (只有 Level-0) |
| 配对索引 | `_build_pair_index()` | `_build_pair_index()` |

## DataModule 中的配对处理

```python
# ssc_pc_nag.py:57-79
class SSCPCNAGDataModule(BaseDataModule):
    @torch.no_grad()
    def on_after_batch_transfer(self, batch_list, dataloader_idx=0):
        # batch_list: List[(input_nag, gt_nag), ...]

        # 分离 Input 和 GT
        input_nags = [pair[0] for pair in batch_list]
        gt_nags = [pair[1] for pair in batch_list]

        # 批量合并
        input_batch = NAGBatch.from_nag_list(input_nags)
        gt_batch = NAGBatch.from_nag_list(gt_nags)

        # Input 增强
        if self.trainer.training:
            on_device_transform = self.train_dataset.on_device_transform
            if on_device_transform is not None:
                input_batch = on_device_transform(input_batch)

        # GT 只做类型转换（不做增强！）
        gt_batch = NAGCast()(gt_batch)

        return input_batch, gt_batch
```

**关键设计决策**：
1. **GT 不做数据增强**：因为 GT 是真值，增强会破坏真值
2. **GT 也需要 NAGCast**：确保数据类型一致（float）
3. **Input 和 GT 分别批量**：保持它们的层级结构独立

## 损失函数中的配对使用

```python
# ssc_loss_offset.py:80-105
class Loss(nn.Module):
    def forward(self, pcds_pred, gt, epoch):
        # pcds_pred: 模型多阶段输出 [P0, P1, P2, P3]
        # gt: GT 点云 (N, 4) xyz + label

        for i, p_i in enumerate(pcds_pred):
            # GT 下采样到与预测相同的点数
            gt_i = (
                gt if i == 0 or i == len(pcds_pred) - 1
                else fps_subsample(gt, p_i.shape[1])
            )

            # Chamfer Distance 损失（坐标对齐）
            cd_i, idx_i = self.cd_ls(
                p_i[:, :, :3].contiguous(),
                gt_i[:, :, :3].contiguous()
            )

            # 语义分割损失
            seg_i, pred_label, gt_label = self.seg_ls(p_i, gt_i, idx_i, gamma)
```

**关键点**：
1. **Chamfer Distance**：找到预测点和 GT 点的最近邻匹配
2. **FPS 下采样**：将 GT 下采样到与预测相同的分辨率
3. **idx_i**：用于将 GT 标签匹配到预测点

## ShapeNet-Part 的配对设计

```python
# shapenet_part_completion.py:194-270
class ShapeNetPartCompletion(BaseDataset):
    @property
    def all_base_cloud_ids(self) -> Dict[str, List[str]]:
        cloud_ids = {}
        for stage in ["train", "val", "test"]:
            gt_instance_set = set()
            ids = []

            for cat_name, cat_id in CATEGORIES.items():
                for instance_id in sorted(os.listdir(cat_dir)):
                    # 每个 partial view 是一个训练样本
                    for view_id, _ in enumerate(partial_files):
                        ids.append(f"{cat_name}__{instance_id}__{view_id}")
                    # 每个 instance 对应一个 GT
                    gt_instance_set.add(f"gt__{instance_id}")

            ids.extend(sorted(gt_instance_set))
            cloud_ids[stage] = ids
```

**ID 格式**：
- **Input**: `{cat_name}__{instance_id}__{view_id}` (如 `airplane__xxx123__0`)
- **GT**: `gt__{instance_id}` (如 `gt__xxx123`)

**配对逻辑**：
```python
def _build_pair_index(self):
    for cid in self.cloud_ids:
        if cid.startswith("gt__"):
            continue
        _, instance_id, _ = cid.split("__")
        gt_id = f"gt__{instance_id}"
        self._pairs.append((
            id_to_idx[cid],      # input_idx
            id_to_idx[gt_id],   # gt_idx
        ))
```

## 设计决策总结

### 1. 为什么需要 Input/GT 配对？

**回答**：语义补全任务需要从残缺输入预测完整输出，配对设计使得：
1. Input 和 GT 有明确的对应关系
2. 可以计算 Chamfer Distance 等对齐损失
3. 可以评估补全的质量

### 2. 为什么 GT 也需要预处理？

**回答**：虽然 GT 是完整点云，但：
1. 需要与 Input 在同一坐标系下对齐
2. 需要保持与模型输出相同的格式
3. 需要用于损失计算（Chamfer Distance 需要点对应关系）

### 3. 为什么 NYUCAD-PC 的 GT 跳过 pre_transform？

**回答**：这是 SSC-PC 和 NYUCAD-PC 的实现差异：
- **SSC-PC**: GT 也经过完整 pre_transform（多层级 NAG）
- **NYUCAD-PC**: GT 只保留 Level-0（无超点分割）

原因可能是：
1. SSC-PC 需要在多个层级上计算损失
2. NYUCAD-PC 只需要在 Level-0 上计算 Chamfer Distance

### 4. Input 和 GT 的点云坐标如何对齐？

**回答**：
1. 两者都在**同一坐标系**下（原始点云坐标系）
2. Input 的超点中心坐标与 GT 的点坐标可以直接比较
3. Chamfer Distance 自动处理点数量不一致的问题

## 配对机制图解

```
Dataset.__getitem__(idx)
        │
        ├── 1. _build_pair_index()  # 构建 (input_idx, gt_idx) 配对
        │
        ├── 2. NAG.load(processed_paths[input_idx]) → input_nag
        │   └── input_nag[0]: Level-0 点 (partial, 有 super_index)
        │   └── input_nag[1]: Level-1 超点
        │
        └── 3. NAG.load(processed_paths[gt_idx]) → gt_nag
            └── gt_nag[0]: Level-0 点 (complete, 完整点云)
            └── gt_nag[1]: Level-1 超点 (如有)

DataLoader.collate_fn
        │
        └── List[(input_nag, gt_nag), ...]

DataModule.on_after_batch_transfer
        │
        ├── 4. NAGBatch.from_nag_list(input_nags) → input_batch
        │   └── Batch 处理，合并 batch 维度
        │
        └── 5. NAGBatch.from_nag_list(gt_nags) → gt_batch

Model.forward(input_batch)
        │
        └── pcds_pred: [P0, P1, P2, P3] 多阶段输出

Loss(pcds_pred, gt_batch)
        │
        ├── 6. Chamfer Distance: 预测点 ↔ GT 点
        └── 7. 语义损失: 预测标签 ↔ GT 标签
```

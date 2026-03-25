# Phase 3 学习笔记：ShapeNet-Part 模型适配

## 模型架构概述

### 1. 模型类型

项目包含两种模型配置：

| 配置 | 训练模块 | 损失函数 | 适用任务 |
|------|---------|----------|----------|
| `nag_spt_cas_fusion_net.yaml` | `SSCLitModule` | `ssc_loss_offset.py` | 语义补全 (SSC) |
| `spt_cas_fusion_net.yaml` | `SemanticSceneCompletionModule` | `CrossEntropyLoss` | 语义分割 |

**ShapeNet-Part Completion 需要使用**:
- 训练模块: `SSCLitModule` (支持 Chamfer Distance 损失)
- 损失函数: `ssc_loss_offset.py` (CD + Seg Loss)

### 2. 模型输入要求

```python
# SPTCASFusionNet 期望的输入
class SPTCASFusionNet(nn.Module):
    def forward(self, nag):
        # 期望 nag 包含:
        # - nag[0].pos: Level-0 点坐标
        # - nag[0].x: Level-0 点特征 (包括几何特征)
        # - nag[1].pos: Level-1 超点坐标
        # - nag[1].x: Level-1 超点特征
        # - nag[1].edge_index: Level-1 边连接
        # - nag[1].edge_attr: Level-1 边特征
        pass
```

### 3. 关键配置参数

```yaml
# nag_spt_cas_fusion_net.yaml
net:
  class_num: ${datamodule.num_classes}  # ShapeNet-Part: 4
  dim_feat: 1024
  num_p0: 1024      # 初始点数 (需要 <= Level-0 点数)
  n_target: 4096    # 目标输出点数
  radius: 1.0       # 物体半径 (需要根据数据调整)
  up_factors: [2, 2, 2]  # 上采样因子

spt_encoder:
  use_pos: True      # 使用位置特征
  use_node_hf: True # 使用节点超点特征
  use_diameter: False
  use_diameter_parent: True
```

## ShapeNet-Part 适配分析

### 1. 输入格式匹配

| 模型期望 | ShapeNet-Part 提供 | 状态 |
|----------|-------------------|------|
| `nag[0].pos` | ✓ (xyz 坐标) | OK |
| `nag[0].x` | ✓ (几何特征: linearity, planarity, scattering, verticality) | OK |
| `nag[1].pos` | ✓ (超点中心) | OK |
| `nag[1].x` | ✓ (超点特征) | OK |
| `nag[1].edge_index` | ✓ (边连接) | OK |
| `nag[1].edge_attr` | ✓ (边特征) | OK |

**结论**: 输入格式完全兼容，无需修改。

### 2. 需要调整的参数

#### num_classes

```yaml
# 当前配置
num_classes: 11  # SSC-PC 类别数

# ShapeNet-Part 需要
num_classes: 4   # 最大 part 数
```

**问题**: `nag_spt_cas_fusion_net.yaml` 中 num_classes 是硬编码的 11。

**解决方案**: 使用变量引用 `${datamodule.num_classes}`，在 ShapeNet-Part 配置中 `num_classes: 4`。

#### radius

```yaml
# 当前配置
radius: 1.0

# ShapeNet-Part 分析:
# 坐标范围: [-0.5, 0.5] (单位球)
# 物体半径: ~0.5
```

**问题**: `radius` 参数用于模型的某些归一化操作。

**建议**: 保持 `radius: 1.0` (与单位球匹配)。

#### n_target (输出点数)

```yaml
# 当前配置
n_target: 4096

# ShapeNet-Part 分析:
# GT 点数: 16384
```

**问题**: 模型输出点数固定为 `n_target`，需要与 GT 对齐。

**建议**: 调整为 16384 或保持 4096 (使用 FPS 下采样)。

### 3. 损失函数适配

```python
# ssc_loss_offset.py 的损失计算

class Loss(nn.Module):
    def forward(self, pcds_pred, gt, epoch):
        # pcds_pred: 模型多阶段输出 [P0, P1, P2, P3]
        # gt: GT 点云

        for i, p_i in enumerate(pcds_pred):
            # GT 下采样到与预测相同的点数
            gt_i = (
                gt if i == 0 or i == len(pcds_pred) - 1
                else fps_subsample(gt, p_i.shape[1])
            )

            # Chamfer Distance
            cd_i, idx_i = self.cd_ls(p_i[:, :, :3], gt_i[:, :, :3])

            # 语义损失
            seg_i, pred_label, gt_label = self.seg_ls(p_i, gt_i, idx_i, gamma)
```

**ShapeNet-Part 适配分析**:

1. **GT 点数固定 16384**: 与大多数 partial views 不同
2. **label 范围**: 0-3 (table 是 0-2)
3. **table 的 label=3 问题**: table 类别没有第 4 个 part，但模型会预测 label=3

### 4. table 类别的处理

**问题**: table 类别只有 3 个 parts，但 `num_classes=4`。

**影响**:
1. 模型输出 4 类概率
2. table 样本的 GT 标签范围是 0-2
3. label=3 的 GT 点会被误判

**解决方案**:

方案 A: 在损失函数中设置 ignore_index
```python
# seg_loss 中
FocalLoss(gamma, alpha=weight, ignore_index=3)
```

方案 B: 在评估时过滤掉 label=3 的点

方案 C: 使用 num_classes=3 (但这会影响其他类别)

**推荐**: 方案 B (评估时过滤)，因为大多数类别有 4 个 parts。

## 创建 ShapeNet-Part 模型配置

### 新建配置文件

创建 `configs/model/shapenet_part_completion.yaml`:

```yaml
# @package model
# ShapeNet-Part Completion 模型配置
#
# Usage:
#   python train.py model=shapenet_part_completion datamodule=shapenet_part_completion

_target_: src.models.ssc_module_nag.SSCLitModule

num_classes: 4

loss:
  _target_: src.loss.ssc_loss_offset.Loss
  seg_weight: null
  sqrt: True

optimizer:
  _target_: torch.optim.AdamW
  _partial_: True
  lr: 0.001
  weight_decay: 1e-4

scheduler:
  _target_: src.optim.CosineAnnealingLRWithWarmup
  _partial_: True
  T_max: ${eval:'${trainer.max_epochs} - ${model.scheduler.num_warmup}'}
  eta_min: 1e-6
  warmup_init_lr: 1e-5
  num_warmup: 10
  warmup_strategy: 'cos'

# 使用现有的 SPT-CAS Fusion Net 结构
_point_mlp: [64, 128, 256]
_node_mlp_out: 64
_h_edge_mlp_out: 64
_v_edge_mlp_out: 64

_point_hf_dim: ${eval:'${model.net.spt_encoder.use_pos} * 3 + ${datamodule.num_hf_point} + ${model.net.spt_encoder.use_diameter_parent}'}
_node_hf_dim: ${eval:'${model.net.spt_encoder.use_node_hf} * ${datamodule.num_hf_segment}'}
_node_injection_dim: ${eval:'${model.net.spt_encoder.use_pos} * 3 + ${model.net.spt_encoder.use_diameter} + ${model.net.spt_encoder.use_diameter_parent} + (${model._node_mlp_out} if ${model._node_mlp_out} and ${model.net.spt_encoder.use_node_hf} and ${model._node_hf_dim} > 0 else ${model._node_hf_dim})'}
_h_edge_hf_dim: ${datamodule.num_hf_edge}
_v_edge_hf_dim: ${datamodule.num_hf_v_edge}

_down_dim: [128, 128, 128, 128]
_up_dim: [128, 128, 128]
_mlp_depth: 2

net:
  _target_: src.models.components.spt_cas_fusion_net.SPTCASFusionNet

  class_num: ${datamodule.num_classes}  # 4
  dim_feat: 512      # 减小以适应更小的点云
  num_p0: 1024       # 适应 partial view 点数
  n_target: 16384    # GT 点数
  radius: 0.5        # 单位球半径
  up_factors: [2, 2, 2, 2]  # 4 阶段达到 16384 点

  spt_encoder:
    _target_: src.models.components.spt.SPT

    nano: False
    point_mlp: ${eval:'[${model._point_hf_dim}] + ${model._point_mlp}'}
    point_drop: null

    # 2-level encoder
    down_dim: ${eval:'${model._down_dim}[:2]'}
    down_pool_dim: ${eval:'[${model._point_mlp}[-1]] + ${model._down_dim}[:1]'}
    down_in_mlp: ${eval:'[ [${model._node_injection_dim} + ${model._point_mlp}[-1] * (not ${model.net.spt_encoder.nano}) + ${datamodule.num_hf_segment} * (${model.net.spt_encoder.nano} and not ${model.net.spt_encoder.use_node_hf})] + [${model._down_dim}[0]] * ${model._mlp_depth}, [${model._node_injection_dim} + ${model._down_dim}[0]] + [${model._down_dim}[1]] * ${model._mlp_depth} ]'}
    down_out_mlp: null
    down_mlp_drop: null
    down_num_heads: 16
    down_num_blocks: 4
    down_ffn_ratio: 1
    down_residual_drop: null
    down_attn_drop: null
    down_drop_path: null

    # 1-level decoder
    up_dim: ${eval:'${model._up_dim}[:1]'}
    up_in_mlp: ${eval:'[ [${model._node_injection_dim} + ${model._down_dim}[-1] + ${model._down_dim}[-2]] + [${model._up_dim}[0]] * ${model._mlp_depth} ]'}
    up_out_mlp: null
    up_mlp_drop: null
    up_num_heads: 16
    up_num_blocks: 2
    up_ffn_ratio: 1
    up_residual_drop: null
    up_attn_drop: null
    up_drop_path: null

    node_mlp: ${eval:'[${model._node_hf_dim}] + [${model._node_mlp_out}] * ${model._mlp_depth} if ${model._node_mlp_out} and ${model.net.spt_encoder.use_node_hf} and ${model._node_hf_dim} > 0 else None'}
    h_edge_mlp: ${eval:'[${model._h_edge_hf_dim}] + [${model._h_edge_mlp_out}] * ${model._mlp_depth} if ${model._h_edge_mlp_out} else None'}
    v_edge_mlp: ${eval:'[${model._v_edge_hf_dim}] + [${model._v_edge_mlp_out}] * ${model._mlp_depth} if ${model._v_edge_mlp_out} else None'}
    share_hf_mlps: False
    mlp_activation:
      _target_: torch.nn.LeakyReLU
    mlp_norm:
      _target_: src.nn.GraphNorm
      _partial_: True

    use_pos: True
    use_node_hf: True
    use_diameter: False
    use_diameter_parent: True
    pool: 'max'
    unpool: 'index'
    fusion: 'cat'
    norm_mode: 'graph'

    activation:
      _target_: torch.nn.LeakyReLU
    norm:
      _target_: src.nn.GraphNorm
      _partial_: True
    pre_norm: True
    no_sa: False
    no_ffn: True
    qk_dim: 4
    qkv_bias: True
    qk_scale: null
    in_rpe_dim: ${eval:'${model._h_edge_mlp_out} if ${model._h_edge_mlp_out} else ${model._h_edge_hf_dim}'}
    k_rpe: True
    q_rpe: True
    v_rpe: True
    k_delta_rpe: False
    q_delta_rpe: False
    qk_share_rpe: False
    q_on_minus_rpe: False
    stages_share_rpe: False
    blocks_share_rpe: False
    heads_share_rpe: False
```

## 关键适配决策

### 1. 特征维度

ShapeNet-Part 使用 4 维几何特征 (linearity, planarity, scattering, verticality)，而无 RGB。

```python
# datamodule 配置中
num_hf_point: 4   # 4 个点级特征
num_hf_segment: 4 # 4 个片段级特征
```

### 2. 模型规模

由于 ShapeNet-Part 点数较少，可以适当减小模型规模：

| 参数 | SSC-PC | ShapeNet-Part | 理由 |
|------|--------|---------------|------|
| dim_feat | 1024 | 512 | 点数少 |
| num_p0 | 1024 | 1024 | 适配点数 |
| n_target | 4096 | 16384 | 与 GT 匹配 |
| radius | 1.0 | 0.5 | 单位球 |

### 3. 上采样阶段

```
n_target = 16384 = 1024 × 2 × 2 × 2 × 2
           = num_p0 × up_factors[0] × up_factors[1] × up_factors[2] × up_factors[3]

需要 up_factors: [2, 2, 2, 2] (4 阶段)
```

## 下一步

1. 创建 `configs/model/shapenet_part_completion.yaml`
2. 创建训练脚本或 experiment 配置
3. 验证模型能正常加载 ShapeNet-Part 的 NAG
4. 运行端到端训练测试

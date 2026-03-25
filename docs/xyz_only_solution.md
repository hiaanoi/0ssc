# 端到端 XYZ-Only 语义补全：问题分析与解决方案

## 一、问题根源定位

### 1.1 回顾 CAS-Fusion 解码器的三分支结构

```
CAS Decoder Forward:
partial (B, N, 3+cls) ← 输入必须有 label！
    │
    ├── SPD（坐标分支）
    │   └── 只用 xyz → 不依赖 label ✅
    │
    ├── LabelBranch（语义分支）
    │   ├── pcd[:, 3:, :]           ← 从 partial 取 one-hot label
    │   ├── DGCNN(cls, cls)          ← 基于 one-hot label 提取特征
    │   └── Attention(feat_cord, feat_label) ← 需要 label 特征
    │   ❌ 强依赖 label
    │
    └── LocalBranch（局部精修分支）
        ├── agent_label_mlp: Conv2d(cls, 64) ← 基于 one-hot label patch 提取特征
        └── label_delta: Conv1d(64, cls)    ← 输出 one-hot label 偏移
        ❌ 强依赖 label
```

### 1.2 精确到代码行的问题点

**`LabelBranch` 在 `cas_fusion_net_offset.py` 中的依赖**：

```python:609:640:src/models/components/cas_fusion_net_offset.py
class LabelBranch(nn.Module):
    def __init__(self, class_num, k_num, dim_feat, up_factor=2, i=0, probability=0.9):
        ...
        self.mlp_1 = MlpConv(in_channel=self.cls, ...)       # ← cls=4, one-hot label 维度
        self.label_feat_extract = DGCNN(k_num, self.cls)    # ← 处理 one-hot label
        ...

    def forward(self, pcd, feat_pcd, feat_cord, k_cmp):
        pcd_label = pcd[:, 3:, :]         # ← 从 partial 取 label（需要 one-hot）
        parent_feat = self.mlp_1(pcd_label)  # ← 基于 label 的特征
        label_nn = _grouping(pcd_label, ...)  # ← KNN 找相似 label 的点
        feat_label = self.label_feat_extract(label_nn)  # ← DGCNN 处理 label
```

**`LocalBranch` 在 `cas_fusion_net_offset.py` 中的依赖**：

```python:541:607:src/models/components/cas_fusion_net_offset.py
class LocalBranch(nn.Module):
    def __init__(self, class_num, i):
        ...
        self.agent_label_mlp = nn.Sequential(
            nn.Conv2d(self.cls, 32, 1),  # ← cls=4, one-hot label patch
            nn.Conv2d(32, 64, 1))
        self.label_delta = nn.Sequential(
            nn.Conv1d(64, 128, 1),
            nn.Conv1d(128, 64, 1),
            nn.Conv1d(64, self.cls, 1))  # ← 输出 cls 维度的 one-hot 偏移
        ...

    def forward(self, pcd_coarse, ...):
        agent_label_patch = _grouping(pcd_coarse[:, 3:, :].contiguous(), ...)  # ← 需要 label
        agent_label_patch_feat = torch.max(
            self.agent_label_mlp(agent_label_patch), dim=3)[0]  # ← 基于 label 的特征
        child_label = torch.tanh(
            self.label_delta(torch.relu(agent_label_patch_feat))) * self.radius  # ← 输出 label
```

### 1.3 结论

CAS-Fusion 的设计是**半监督**：SPD 分支做几何补全，LabelBranch + LocalBranch 做语义增强，两者互相促进。但要端到端 xyz-only，三个分支都需要改造。

---

## 二、三种可行的解决方案

### 方案 A：辅助分割头 + 伪标签自循环（最简单，推荐起步）

**核心思想**：不依赖外部预训练，而是在训练过程中让 encoder 自己学会语义特征。

```
输入 partial xyz
    │
    ├── Encoder (FeatureExtractor) → 全局特征 feat
    │       │
    │       └───→ Auxiliary Segmentation Head
    │               (Conv1d(dim_feat, cls)) → 预测每个点的 part 标签
    │               ↓
    │               label_pred (伪标签, B, cls, N)
    │               ↓ 反馈给 LabelBranch / LocalBranch
    │
    └── Decoder
            ├── SPD (xyz only) ✅
            ├── LabelBranch(label_pred)  ← 来自预测标签
            └── LocalBranch(label_pred)  ← 来自预测标签
```

**优点**：
- 端到端，无需外部预训练
- encoder 的分割预测误差会反向传播，encoder 被迫学习有语义意义的特征
- 实现简单，只需加一个分割头

**缺点**：
- 初期训练不稳定（encoder 的预测很差 → decoder 拿到垃圾标签）
- 需要预热策略（warm-up）

**实现要点**：
```python
class SPTCASFusionNet_XYZOnly(nn.Module):
    def __init__(self, ...):
        # 辅助分割头：预测每个点的 part 语义标签
        self.aux_seg_head = nn.Sequential(
            nn.Conv1d(dim_feat, 128, 1), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Conv1d(128, 64, 1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, self.cls, 1),  # → (B, cls, N)
        )
        
        # 初始化辅助头的权重很小（warm-up 用）
        for m in self.aux_seg_head.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, nag):
        # ... encoder ...
        feat = self.feat_extractor(pcd_bcn)  # (B, dim_feat, 1)
        
        # 辅助分割预测
        label_pred = self.aux_seg_head(
            feat.repeat(1, 1, self.n_target)
        )  # (B, cls, N)
        label_pred_softmax = torch.softmax(label_pred, dim=1)  # 软标签
        
        # 组装 partial：xyz + 预测的软标签
        partial = torch.cat([pcd_bnc, label_pred_softmax.transpose(1, 2)], dim=2)
        
        # 送入 decoder
        cas_outputs = self.decoder(fused_feat, partial)
        return cas_outputs, label_pred  # 返回辅助 loss
```

**训练策略**：
```python
def model_step(self, batch):
    cas_out, label_pred = self.forward(nag)
    
    # 主损失：CAS decoder 输出
    loss_main = self.criterion(cas_out, gt, ...)
    
    # 辅助损失：encoder 分割预测 vs GT 标签
    # 只需要 encoder 输出特征，不需要 decoder 输出
    # 使用 focal loss 或 CE loss，关注难分样本
    gt_labels = ...  # 从 GT NAG 取
    loss_aux = F.cross_entropy(label_pred, gt_labels, ignore_index=3)  # table 的 ignore
    
    # 动态加权：warm-up 阶段 aux_loss 权重小
    if self.current_epoch < 5:
        alpha = 0.1  # warm-up
    else:
        alpha = 0.3  # 逐步加大
    
    total_loss = loss_main + alpha * loss_aux
    return total_loss, cas_out, gt
```

---

### 方案 B：几何感知语义分支（彻底改造 LabelBranch）

**核心思想**：用 `FeatureExtractor` 替换 `DGCNN` + one-hot label，让网络从几何中**自己学习**语义特征。

```
原始 LabelBranch:
pcd[:, 3:, :] (one-hot label) → DGCNN → feat_label → Attention

改造后 LabelBranch:
pcd[:, :3, :] (xyz) → FeatureExtractor(3, dim_feat) → feat_geo
                                        ↓
                              全局语义特征广播到每个点
                                        ↓
                              MLP 投影到 label 维度 → feat_label
                                        ↓
                              Attention(feat_cord, feat_label) ✅
```

**优点**：
- 语义特征完全从几何学习，不依赖外部标签
- 迁移性最强，适用任何 3D 数据集

**缺点**：
- 需要重新设计 `LabelBranch` 的架构
- 训练收敛可能较慢

**实现要点**：
```python
class GeoAwareLabelBranch(nn.Module):
    """LabelBranch 的 xyz-only 版本。
    
    用 FeatureExtractor 从 xyz 中学习几何感知语义特征，
    替代原来 DGCNN + one-hot label 的组合。
    """
    def __init__(self, class_num, dim_feat, up_factor=2, i=0, radius=1.0):
        super().__init__()
        self.cls = class_num
        self.i = i
        self.radius = radius
        self.up_factor = up_factor
        
        # 几何特征提取器：替代 DGCNN(one-hot label)
        self.geo_feat_extract = FeatureExtractor(feat_channel=3, out_dim=dim_feat)
        
        # xyz → label 空间的投影（学习几何到语义的映射）
        # 输入：几何特征 + 全局语义上下文
        # 输出：每个点的 label 特征
        self.geo_to_label_proj = nn.Sequential(
            nn.Conv1d(dim_feat + dim_feat, 256, 1),  # geo_feat + global_context
            nn.BatchNorm1d(256), nn.ReLU(),
            nn.Conv1d(256, 128, 1),
            nn.BatchNorm1d(128), nn.ReLU(),
            nn.Conv1d(128, class_num, 1),  # → (B, cls, N) 作为语义特征
        )
        
        # 坐标分支（不变）
        self.mlp_1 = MlpConv(in_channel=3, layer_dims=[64, 128])
        self.mlp_2 = MlpConv(in_channel=128*2 + dim_feat, layer_dims=[256, 128])
        self.skip_transformer = SkipTransformer(128, 3, 64)
        self.mlp_ps = MlpConv(128, [64, 32])
        self.ps = nn.ConvTranspose1d(32, 128, up_factor, up_factor, bias=False)
        self.up_sampler = nn.Upsample(scale_factor=up_factor)
        self.mlp_delta_feature = MlpRes(256, 128, 128)
        self.mlp_delta = MlpConv(128, [64, 3])  # 只预测 xyz 偏移，不预测 label
    
    def forward(self, pcd_xyz, feat_global, k_prev=None):
        # pcd_xyz: (B, 3, N) — 纯 xyz 输入
        # feat_global: (B, dim_feat, 1) — 全局几何特征
        
        # ① 几何语义特征（替代 DGCNN + one-hot label）
        geo_feat = self.geo_feat_extract(pcd_xyz)  # (B, dim_feat, 1)
        global_ctx = feat_global.repeat(1, 1, pcd_xyz.size(2))  # (B, dim_feat, N)
        label_feat = self.geo_to_label_proj(
            torch.cat([geo_feat, global_ctx], dim=1)
        )  # (B, cls, N) — 每个点的几何感知语义特征
        
        # ② 坐标分支（不变）
        feat_1 = self.mlp_1(pcd_xyz)
        feat_1 = torch.cat([
            feat_1,
            torch.max(feat_1, 2, keepdim=True)[0].repeat(1, 1, feat_1.size(2)),
            feat_global.repeat(1, 1, feat_1.size(2)),
        ], 1)
        query = self.mlp_2(feat_1)
        hidden = self.skip_transformer(pcd_xyz, k_prev if k_prev else query, query)
        
        # ③ 上采样
        feat_child = self.ps(self.mlp_ps(hidden))
        hidden_up = self.up_sampler(hidden)
        k_curr = self.mlp_delta_feature(torch.cat([feat_child, hidden_up], 1))
        
        # ④ 只预测 xyz 偏移（语义分支输出几何偏移作为补充）
        delta_xyz = torch.tanh(self.mlp_delta(torch.relu(k_curr))) / (self.radius ** self.i)
        pcd_up = self.up_sampler(pcd_xyz)
        pcd_coarse = pcd_up + delta_xyz
        
        return pcd_coarse, label_feat, k_curr
```

---

### 方案 C：几何条件隐变量（参考 SPoVT 但去掉显式标签）

**核心思想**：将 SPoVT 的"语义原型 + Part Ratio"思想迁移到 0ssc 的架构中，但用**几何特征聚合**替代显式标签输入。

```
输入: partial xyz
    │
    ├── Encoder (FeatureExtractor) → 全局几何特征 feat (B, dim_feat, 1)
    │       │
    │       ├──→ Global Context Projection
    │       │       feat → (B, cls, dim_feat)  ← 每个 part 对应一个全局原型
    │       │       通过 Part Ratio 动态加权
    │       │
    │       └──→ 几何特征聚合 (B, dim_feat, N)
    │
    └── Decoder
            ├── SPD (使用几何特征) ✅
            ├── LabelBranch
            │       feat_geo → Attention → 语义增强特征
            │       替代：几何特征之间的 Cross-Attention
            │       (不同空间区域的几何特征互相聚合，隐式学习部件结构)
            │
            └── LocalBranch
                    用 Agent 的 KNN 邻域几何差异替代 label 差异
                    ✅ 天然支持 xyz-only
```

**实现要点**：在 `FeatureExtractor` 中加入**几何感知的 Part Prototyping**：

```python
class GeoAwarePartPrototyping(nn.Module):
    """从几何特征中自动学习部件原型，替代显式语义标签。
    
    输入: 全局几何特征 (B, dim_feat, N)
    输出: 每个 part 的原型向量 (B, cls, dim_feat)
    
    原理:
    - 对 partial xyz 做几何分割（简单用 K-Means 或更复杂的 Learnable Partition）
    - 每个分割区域对应一个 part prototype
    - Decoder 的 LabelBranch 用这些 prototype 提供语义先验
    """
    def __init__(self, dim_feat=512, cls=4, n_prototypes=4):
        super().__init__()
        self.cls = cls
        self.n_prototypes = n_prototypes
        
        # 可学习的 part 原型向量（替代 SPoVT 的 special_token）
        self.part_prototypes = nn.Parameter(
            torch.randn(1, cls, dim_feat) * 0.1  # (1, cls, dim_feat)
        )
        
        # 几何感知的原型路由：让几何特征决定每个点属于哪个原型
        self.router = nn.Sequential(
            nn.Conv1d(dim_feat, 128, 1), nn.ReLU(),
            nn.Conv1d(128, cls, 1),  # → (B, cls, N) 每个点对每个原型的亲和力
        )
        
        # 原型细化：根据局部几何上下文调整原型
        self.prototype_refine = nn.ModuleList([
            nn.MultiheadAttention(dim_feat, num_heads=4, batch_first=True)
            for _ in range(2)
        ])
    
    def forward(self, geo_feat):
        # geo_feat: (B, dim_feat, N)
        # 返回: refined prototypes (B, cls, dim_feat)
        
        B, D, N = geo_feat.shape
        
        # 路由权重
        routing = torch.softmax(self.router(geo_feat), dim=1)  # (B, cls, N)
        
        # 初始原型：从可学习原型 + 数据驱动的几何原型混合
        prototypes = self.part_prototypes.repeat(B, 1, 1)  # (B, cls, dim_feat)
        
        # 几何原型：按路由权重聚合几何特征
        geo_prototypes = torch.einsum("bcn, bdn -> bcd", routing, geo_feat.permute(0, 2, 1))
        routing_sum = routing.sum(dim=2, keepdim=True) + 1e-6
        geo_prototypes = geo_prototypes / routing_sum.permute(0, 2, 1)
        
        # 混合初始原型和几何原型
        prototypes = 0.5 * prototypes + 0.5 * geo_prototypes
        
        # 精细化：通过自注意力让原型之间互相学习
        for attn in self.prototype_refine:
            prototypes, _ = attn(prototypes, prototypes, prototypes)
        
        return prototypes  # (B, cls, dim_feat)


class GeoAwareDecoder(nn.Module):
    """xyz-only 版本的 CAS Decoder。
    
    改造点:
    1. PartPrototyping 从几何中学习语义原型
    2. LabelBranch 接收几何原型 + 全局几何特征
    3. LocalBranch 的 label_mlp 替换为几何感知版本
    """
    def __init__(self, class_num, dim_feat=512, num_p0=512, radius=1.0, up_factors=(2, 2)):
        super().__init__()
        self.cls = class_num
        self.num_p0 = num_p0
        
        # 几何部件原型（替代显式语义标签）
        self.part_prototyping = GeoAwarePartPrototyping(dim_feat, class_num)
        
        # 各上采样层
        self.uppers = nn.ModuleList([
            SPD(dim_feat, f, i, radius) for i, f in enumerate([1] + list(up_factors))
        ])
        
        # LabelBranch：基于几何原型
        self.label_uppers = nn.ModuleList([
            GeoAwareLabelBranch(class_num, dim_feat, f, i, radius)
            for i, f in enumerate([1] + list(up_factors))
        ])
        
        # LocalBranch：纯几何版本
        self.local_uppers = nn.ModuleList([
            GeoLocalBranch(class_num, i) for i in range(len(up_factors))
        ])
        
        self.step_feat_extract = FeatureExtractor(class_num, dim_feat)
```

---

## 三、方案对比与推荐

| 维度 | 方案 A（辅助分割头）| 方案 B（几何感知分支）| 方案 C（原型学习）|
|------|-----------------|-------------------|----------------|
| **实现难度** | ⭐ 最低 | ⭐⭐⭐ 中等 | ⭐⭐⭐⭐ 高 |
| **训练稳定性** | ⚠️ 需要 warm-up | ✅ 较稳定 | ⚠️ 收敛慢 |
| **效果上限** | 中等（依赖辅助头质量）| 高（端到端学习）| 最高（最接近 SPoVT 原意）|
| **推理速度** | 快 | 快 | 快 |
| **需要改多少** | 加 1 个 MLP | 改 LabelBranch | 改整个 decoder |
| **适合阶段** | 快速验证想法 | 正式实现 | 长期优化目标 |

### 推荐路径

**第一阶段（立即可做）**：方案 A
- 只需加一个辅助分割头，改动最小
- 可以快速验证端到端 xyz-only 的可行性
- 如果辅助头能学到合理的分割，说明几何特征本身包含足够的语义信息

**第二阶段（验证可行后）**：方案 B
- 彻底改造 `LabelBranch`，去掉 one-hot label 依赖
- 训练更稳定，效果上限更高

**第三阶段（长期目标）**：方案 C
- 引入可学习的 Part Prototyping，接近 SPoVT 的语义原型思想
- 但不需要外部标签，完全端到端

---

## 四、立即可做的最小改动清单

如果选方案 A，最小改动只需修改 `cas_fusion_net_offset.py` 中的 `Decoder.forward()` 和 `SPTCASFusionNet`：

```python
# 1. Decoder.forward() 需要接收 xyz_partial 而不是 (xyz + label)
def forward(self, feat, xyz_partial):  # xyz_partial: (B, N, 3)
    # 而不是 partial: (B, N, 3+cls)
    
# 2. SPTCASFusionNet 加辅助分割头
self.aux_seg_head = nn.Sequential(
    nn.Conv1d(dim_feat, 128, 1), nn.BatchNorm1d(128), nn.ReLU(),
    nn.Conv1d(128, 64, 1), nn.BatchNorm1d(64), nn.ReLU(),
    nn.Conv1d(64, self.cls, 1),
)

# 3. forward() 中：
label_pred = self.aux_seg_head(feat.repeat(1, 1, N))  # (B, cls, N)
xyz_partial = pcd_bnc  # 纯 xyz
cas_outputs = self.decoder(fused_feat, xyz_partial)

# 4. loss 中加入辅助损失
gt_labels = ...
loss_aux = F.cross_entropy(label_pred, gt_labels, ignore_index=3)
total_loss = loss_main + 0.2 * loss_aux
```

其余代码（`NAG`、`DataModule`、配置）**不需要任何改动**。

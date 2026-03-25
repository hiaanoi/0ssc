# SPoVT Dataset 详解（面向零基础）

> 目标：彻底搞懂 ShapeNet-Part Completion 数据集里有什么、怎么组织的、SPoVT 代码怎么处理这些数据、以及模型实际需要什么样的输入。

---

## 一、一点点前置知识

### 1.1 什么是点云？

点云就是空间中一堆点，每个点有坐标 `(x, y, z)`，有的还带颜色 `(r, g, b)` 或标签。

ShapeNet-Part 数据里每个点是一个 **4 维向量**：

```
[x坐标, y坐标, z坐标, 语义标签]
例如: [0.12, 0.34, 0.56, 3]
                    └── 标签 3 表示这是第 3 号 part（属于某个类别下的某个部件）
```

### 1.2 ShapeNet-Part 是什么？

ShapeNet 是一个 3D 物体模型库，ShapeNet-Part 是它的一个**部件分割标注子集**。

简单说：每张椅子被标注了"椅腿、椅面、靠背"各在哪里，每架飞机被标注了"机身、机翼、尾翼"在哪里。

**注意**：不同类别的部件编号是**独立**的。同一个数字 `3`，在 airplane 里可能是"机翼"，在 table 里可能是"桌腿"。

---

## 二、数据到底长什么样？

### 2.1 目录结构（和你的 `shapenet_data/` 完全一致）

```
shapenet_completion_full_with_part/   ← 根目录
│
├── train/                            ← 训练集
│   └── 02691156/                     ← airplane 的类别 ID
│       ├── 1a2b3c4d/                 ← 一个具体物体的 instance ID
│       │   ├── gt_with_seg.npy       ← 完整点云（GT = Ground Truth）
│       │   └── partial/
│       │       ├── 00_with_seg.npy   ← 部分视角 0
│       │       ├── 01_with_seg.npy   ← 部分视角 1
│       │       ├── 02_with_seg.npy
│       │       ├── 03_with_seg.npy
│       │       ├── 04_with_seg.npy
│       │       ├── 05_with_seg.npy
│       │       ├── 06_with_seg.npy
│       │       └── 07_with_seg.npy   ← 共 8 个视角
│       ├── 5d6e7f8g/                 ← 另一个物体
│       │   └── ...
│       └── ...
│
├── val/                              ← 验证集
└── test/                             ← 测试集
```

**你的数据**：`shapenet_data/` 就是这个目录，类别 ID 和命名规则完全一致。

### 2.2 GT 文件到底装了什么？

```python
gt = np.load('02691156/1a2b3c4d/gt_with_seg.npy')
print(gt.shape)  # (16384, 4)
# 第 0 列：x 坐标
# 第 1 列：y 坐标
# 第 2 列：z 坐标
# 第 3 列：part 标签（整数）
```

- **固定 16384 个点**，每个物体都一样多
- part 标签是 **ShapeNet-Part 全局编号（0-49）**
- airplane 的标签范围是 `0, 1, 2, 3`（4 个部件）
- car 的标签范围是 `8, 9, 10, 11`（4 个部件）

### 2.3 Partial 文件又装了什么？

```python
partial = np.load('02691156/1a2b3c4d/partial/00_with_seg.npy')
print(partial.shape)  # (N, 4)  ← N 不固定！
```

- **N 不固定**，每个视角点数不一样
- 通常是几百到几千个点
- 同样格式：`(x, y, z, part_label)`

### 2.4 有多少数据？

```
train: 5 类别, 11,262 实例, 90,096 个 partial views
val:   5 类别,   270 实例,     270 views
test:  5 类别,   399 实例,     399 views
```

> 训练集约 90,096 个样本（因为每个 instance 有 8 个 partial views，每个 view 算一个训练样本）。

---

## 三、标签映射——最核心的概念

### 3.1 问题：为什么需要"映射"？

同一个数字在不同类别里含义完全不同：

| 数字 | 在 airplane 中 | 在 car 中 | 在 chair 中 |
|------|--------------|----------|------------|
| 0 | 机身 | 引擎盖 | 座位 |
| 1 | 机翼 | 车门 | 靠背 |
| 2 | 尾翼 | 车轮 | 腿 |

所以 SPoVT 规定：**每个类别内部的标签必须从 0 开始编号**。

### 3.2 PART_MIN 偏移表

ShapeNet-Part 的原始标签是全局编号（0-49），SPoVT 用 `PART_MIN` 做偏移：

```
原始标签 − PART_MIN[category] = 新的标签（从 0 开始）
```

| 类别 | PART_MIN | 原始范围 | 映射后 | Part 数 |
|------|---------|---------|--------|--------|
| airplane | 0 | 0–3 | 0–3 | 4 |
| car | 8 | 8–11 | 0–3 | 4 |
| chair | 12 | 12–15 | 0–3 | 4 |
| lamp | 24 | 24–27 | 0–3 | 4 |
| table | 47 | 47–49 | 0–2 | **3** |

### 3.3 怎么算的？

```python
# car 例子：原始标签 = 8, 9, 10, 11
PART_MIN["car"] = 8
new_label = 8 - 8 = 0
new_label = 9 - 8 = 1
new_label = 10 - 8 = 2
new_label = 11 - 8 = 3
```

**关键**：同一类别的所有物体，part 标签都变成 `0, 1, 2, 3`（或 `0, 1, 2`），这样模型就能用统一的语义理解每个类别。

### 3.4 ⚠️ table 的坑

table 只有 3 个 part（raw 47, 48, 49），映射后是 `0, 1, 2`。

```python
# 但代码设置 num_classes = 4（因为其他类别都是4）
# 映射后 label=2 对应 raw label=49
# 这意味着 table 样本中 label=2 的点实际上是 raw label=49 的点
# label=3 完全不存在（被截断了）
```

---

## 四、`__init__` 到底在做什么？

逐行解析 `ShapeNet_Completion_Seg.__init__`：

```python
class ShapeNet_Completion_Seg(Dataset):

    def __init__(self, dataset_path, mode='train',
                 point_num=256, category='chair',
                 transform=None, mask_input=None, gt_num=16384):

        self.point_num = point_num      # ← 输入 partial 最多 256 个点
        self.mask_input = mask_input   # ← 随机 mask 概率（可选）

        # ① 定义有哪些类别和对应的文件夹 ID
        categories_all = {
            "airplane": "02691156",
            "car":      "02958343",
            "chair":    "03001627",
            "lamp":     "03636649",
            "table":    "04379243",
        }

        # ② 每个类别有几个 part
        self.PART_NUM = {
            "airplane": 4,
            "car":      4,
            "chair":    4,
            "lamp":     4,
            "table":    3,
        }

        # ③ 标签偏移量（关键！）
        PART_MIN = { "airplane": 0, "car": 8, "chair": 12, ... }

        # ④ 确定加载哪些类别
        if category:                   # 指定了单个类别
            self.categories = [category]
        else:                          # 没指定 = 加载全部 5 个类别
            self.categories = list(categories_all.keys())

        # ⑤ 构建所有文件的路径列表（最关键的一步）
        self.path_label_pairs = []   # 存 (物体路径, partial路径, 类别ID, 偏移量)

        for category in self.categories:
            label = list(categories_all.keys()).index(category)  # airplane=0, car=1...
            min_part = PART_MIN[category]  # 该类别的偏移量

            # 遍历该类别下所有 instance
            folder = os.path.join(dataset_path, mode, categories_all[category])
            for instance_path in sorted(os.listdir(folder)):
                partial_dir = os.path.join(instance_path, 'partial')
                partial_files = [f for f in os.listdir(partial_dir)
                                 if f.endswith('.npy')]

                # 遍历该 instance 的每个 partial view
                for partial_file in partial_files:
                    pair = (
                        instance_path,                    # ← gt_with_seg.npy 所在目录
                        os.path.join(partial_dir, partial_file),  # ← partial 文件
                        label,                          # ← 类别 ID (0-4)
                        min_part                        # ← PART_MIN 偏移
                    )
                    self.path_label_pairs.append(pair)
```

**最终效果**：`path_label_pairs` 是一个列表，每个元素描述**一个训练样本**（一个 partial view × GT）。

```
path_label_pairs[0] = (
    "/path/to/train/02691156/1a2b3c4d",           ← 物体目录
    "/path/to/.../partial/00_with_seg.npy",      ← partial 文件路径
    0,                                             ← label = airplane = 0
    0                                              ← PART_MIN = 0
)
```

---

## 五、`__getitem__`——数据加载的完整流水线

这是 SPoVT Dataset 的核心。假设 `__getitem__(0)` 被调用：

### Step 1：解析路径

```python
obj_path, partial_path, label, min_part = self.path_label_pairs[0]
# obj_path    = "/path/to/.../02691156/1a2b3c4d"
# partial_path= "/path/to/.../02691156/1a2b3c4d/partial/00_with_seg.npy"
# label       = 0          (airplane)
# min_part    = 0
```

### Step 2：加载 GT（完整点云）

```python
gt_full = np.load(obj_path + '/gt_with_seg.npy')  # (16384, 4)
# 原始标签偏移
gt_seg_full = gt_full[:, 3] - min_part              # → 0, 1, 2, 3

# 随机打乱（每次访问顺序都不同 = 数据增强）
perm = torch.randperm(16384)
gt_full = gt_full[perm]                              # 打乱顺序
gt_full = gt_full[:16384]                            # 取前 16384 个

gt_point = gt_full[:, :3]                            # xyz 坐标
gt_seg   = gt_full[:, 3] - min_part                  # 偏移后的标签
```

> 为什么打乱？因为模型要学会在 GT 的任意位置都能认出每个 part，随机打乱可以强迫模型不依赖空间位置记忆。

### Step 3：加载 Partial（残缺点云）

```python
partial = np.load(partial_path)  # (N, 4)，N 不固定
n, _ = partial.shape

# Padding：如果点数 < 256，用全零向量填充
if n < 256:
    padding = torch.zeros((256 - n, 4))
    # 填充的 label = -(2 - min_part)，这是特殊值
    # car: min_part=8 → padding_label = -(2-8) = -6
    padding[:, 3] = -(2 - min_part)
    partial = torch.cat([partial, padding])
    n = 256

# Subsample：如果点数 > 256，随机采样到 256
elif n > 256:
    idx = torch.randperm(n)[:256]  # 随机选 256 个
    partial = partial[idx]
    n = 256

partial_point = partial[:, :3]        # xyz
partial_seg   = partial[:, 3] - min_part  # 偏移后的标签
```

**图示**：
```
原始 Partial: N=977 点 ──────┐
                               ├── padding → (256-N) 个全零向量
Padding 后: 977 + ? = 256 ───┘
```

### Step 4：计算 Part Ratio（部件比例）

这是 SPoVT 的创新点之一。

```python
# GT 各 part 的点数比例
gt_unique, gt_counts = torch.unique(gt_seg_full, return_counts=True)
gt_part_ratio = torch.zeros(part_nums)      # part_nums=4
for i in range(len(gt_unique)):
    gt_part_ratio[gt_unique[i]] = gt_counts[i]  # 第 i 个 part 有多少个点
gt_part_ratio /= 16384                            # 归一化，变成 [0, 1] 的比例

# Partial 同理
partial_unique, partial_counts = torch.unique(partial_seg, return_counts=True)
partial_part_ratio = torch.zeros(part_nums)
for i in range(len(partial_unique)):
    partial_part_ratio[partial_unique[i]] = partial_counts[i]
partial_part_ratio /= n                            # 归一化
```

**为什么有用？** Partial 只有部分可见，Part Ratio 告诉模型："这个物体大概有 60% 的机身、30% 的机翼、10% 的尾翼"——帮助预测缺失的部分。

```
gt_part_ratio = [0.45, 0.30, 0.20, 0.05]   ← 机身:45%, 机翼:30%, ...
partial_part_ratio = [0.60, 0.40, 0.00, 0.00]  ← 只能看到机身和部分机翼
```

### Step 5：Token 编码

SPoVT 用 Transformer 处理序列，需要把标签变成"词"：

```python
# 规则：
#   token 0    = padding（无意义）
#   token 1    = mask（随机遮蔽，用于 dropout）
#   token 2+   = seg_label + 2（真实标签）

gt_token = gt_seg + 2       # airplane: [2, 3, 4, 5]
partial_token = partial_seg + 2
```

为什么加 2？因为 transformer 的词表从 2 开始编号（0 和 1 被 padding 和 mask 占用了）。

### Step 6：Special Token（类别语义原型）

这是 SPoVT 的另一个核心创新。

```python
# 每个类别前拼接 part_nums 个"特殊 token"
# airplane: 拼接 4 个；car: 拼接 4 个

special_token = torch.zeros((part_nums, 3))
# 坐标全零（不代表任何空间位置，代表"语义"）

special_token_label = torch.arange(part_nums).float()
# [0, 1, 2, 3]  ← 这就是类别内部的 part 编号
```

**图示**（以 airplane 为例）：
```
[特殊向量0(全零坐标) + label=0]   ← "语义上，这是 airplane 的第 0 号部件（机身）"
[特殊向量1(全零坐标) + label=1]   ← "语义上，这是 airplane 的第 1 号部件（机翼）"
[特殊向量2(全零坐标) + label=2]   ← "语义上，这是 airplane 的第 2 号部件（尾翼）"
[特殊向量3(全零坐标) + label=3]   ← "语义上，这是 airplane 的第 3 号部件（xxx）"
[partial点0坐标 + label=?]       ← 真实的部分点云数据
[partial点1坐标 + label=?]       ...
...
[partial点255坐标 + label=?]
```

**为什么这样设计？** Transformer 的注意力机制可以让特殊 token 和所有点云 token 交互，从而学习到"第 0 号 part 应该在空间中的什么位置"。

### Step 7：最终拼接与返回

```python
return (
    # ① partial 点坐标（拼接了 4 个特殊向量在最前面）
    torch.cat([special_token, partial_point]),      # (4+256, 3)

    # ② partial 的 part 标签
    torch.cat([special_token_label, partial_seg]), # (4+256,)

    # ③ partial 的 token（用于 Transformer）
    torch.cat([special_token_label + 2, partial_token]), # (4+256,)

    # ④ GT 点坐标（拼接了 4 个特殊向量）
    torch.cat([special_token, gt_point]),          # (4+16384, 3)

    # ⑤ GT 的 part 标签
    torch.cat([special_token_label, gt_seg]),     # (4+16384,)

    # ⑥ GT 的 token
    torch.cat([special_token_label + 2, gt_token]), # (4+16384,)

    # ⑦ 类别 ID（0=airplane, 1=car, ...）
    label,                                        # (1,)

    # ⑧ 有效点数（去掉 padding 后有多少真点）
    n + part_nums,                               # (1,)  → 977 + 4 = 981

    # ⑨ GT 各 part 的比例 [0.45, 0.30, 0.20, 0.05]
    gt_part_ratio,                               # (4,)

    # ⑩ Partial 各 part 的比例 [0.60, 0.40, 0.00, 0.00]
    partial_part_ratio,                          # (4,)
)
```

**共返回 10 个张量！**

---

## 六、模型到底要什么？

从 `TVAEPart2Complete` 的 `forward()` 签名可以看出：

```python
def forward(self,
    input_points,    # (B, 4+256, 3)  ← 坐标
    token_type,      # (B, 4+256)     ← 标签 token
    label,           # ← 类别 ID
    src_mask,        # (B, 1, 4+256) ← 掩码
    input_ratio,     # (B, 4)        ← partial part 比例
    gt_ratio,        # (B, 4)        ← GT part 比例
    ...
):
```

### 形状汇总

| 张量 | 形状 | 说明 |
|------|------|------|
| `input_points` | `(B, 260, 3)` | 4 个特殊向量 + 256 个 partial 点 |
| `token_type` | `(B, 260)` | 每个 token 的类型（0=pad, 1=mask, 2+=label+2）|
| `src_mask` | `(B, 1, 260)` | 哪些位置有效 |
| `input_ratio` | `(B, 4)` | partial 各 part 的比例 |
| `gt_ratio` | `(B, 4)` | GT 各 part 的比例 |

---

## 七、两个训练阶段的数据差异

| | Pretrain（自编码器阶段） | Train（补全阶段） |
|---|---|---|
| 输入 | **GT 完整点云** | **Partial 残缺点云** |
| 目标 | 重构 GT 本身（self-recon=True） | 补全缺失的 parts（self-recon=False）|
| 有效点数 | `4 + 16384` | `4 + n`（n ≤ 256）|
| Ratio 来源 | GT part ratio | Partial part ratio |

---

## 八、和你接入 0ssc 的 Dataset 对比

| SPoVT 原始做法 | 你接入的 ShapeNetPartCompletion | 需要注意 |
|---|---|---|
| `gt = np.load()` → offset 标签 | `read_gt_cloud()` → `raw - PART_MIN` | ✅ 完全一致 |
| GT 固定 16384 点 | 直接读完整 GT | ✅ |
| Partial padding 到 256 | NAG pre_transform 自适应处理 | ⚠️ NAG 不做固定点数 padding |
| Token encoding (0=pad, 1=mask, 2+=label+2) | 未实现（0ssc 模型是 PointNet++ 架构，不需要此编码）| — |
| Special token 拼接 | 未实现（模型架构决定）| — |
| Part ratio 计算 | `read_partial_view()` 返回 `part_ratio` | ✅ |
| `get_miou` | 在 loss/metrics 中计算 | ⚠️ 需要适配 |

---

## 九、一张图总结整个流程

```
gt_with_seg.npy (16384,4)
        │
        ├── 随机 shuffle → 取前 16384 点
        │       ├── part_label - PART_MIN → gt_seg
        │       ├── gt_seg + 2 → gt_token
        │       └── 统计 part_ratio
        │
partial/00.npy (N,4)
        │
        ├── N < 256: padding 全零 → 256 点
        ├── N > 256: 随机采样 → 256 点
        │       ├── part_label - PART_MIN → partial_seg
        │       ├── partial_seg + 2 → partial_token
        │       └── 统计 part_ratio
        │
        ├── 前置 4 个 special_token（类别语义原型）
        │
        ▼
拼接到一起 → Transformer → 预测缺失 parts → 输出 (点坐标, part标签)
```

---

## 十、快速问答

**Q：为什么 partial 的点数不固定？**
A：不同视角看到的内容不同，靠近相机的一面点数多，背面点数少甚至没有。

**Q：为什么 GT 也要 shuffle？**
A：强迫模型不依赖空间位置记忆，而是学会从局部几何特征识别 part。

**Q：Special token 的坐标为什么是全零？**
A：因为它的作用是"语义"，不是几何。它的 label=0,1,2,3 才是关键——告诉 Transformer "这个向量代表第几个 part"。

**Q：table 的 label=3 是什么？**
A：不存在。table 实际只有 3 个 part，label 只会有 0, 1, 2。设置 `num_classes=4` 后，label=3 的点会被视为错误（实际上不会出现在 table 样本中）。

# SSC-PC 数据集标签说明

## 📊 标签格式

### **实际数据格式**
SSC-PC数据集的npy文件中，标签列（第4列）**已经是trainID格式（0-15）**，而不是原始ID（1-16）。

```python
# GT文件格式: (N, 4)
# 列0-2: xyz坐标
# 列3: 语义标签（trainID: 0-15）

data = np.load("scene_gt.npy")
# data.shape = (4096, 4)
# data[:, 3] = [0, 8, 9, 10, 13, 15, ...]  # 直接是trainID
```

## 🏷️ 标签映射关系

### **trainID → 类别名称**

| trainID | 类别名称 | 类型 | 说明 |
|---------|---------|------|------|
| 0 | bathtub | thing | 浴缸 |
| 1 | bed | thing | 床 |
| 2 | bookshelf | thing | 书架 |
| 3 | cabinet | thing | 柜子 |
| 4 | celling | stuff | 天花板 |
| 5 | chair | thing | 椅子 |
| 6 | desk | thing | 桌子 |
| 7 | door | thing | 门 |
| 8 | floor | stuff | 地板 |
| 9 | other | thing | 其他 |
| 10 | sink | thing | 水槽 |
| 11 | sofa | thing | 沙发 |
| 12 | table | thing | 桌子 |
| 13 | toilet | thing | 马桶 |
| 14 | tv | thing | 电视 |
| 15 | wall | stuff | 墙 |

### **Thing vs Stuff 类别**

- **Thing类别**（可实例化）: 0, 1, 2, 3, 5, 6, 7, 9, 10, 11, 12, 13, 14
- **Stuff类别**（背景类）: 4 (celling), 8 (floor), 15 (wall)

## 🔧 代码实现

### **读取GT数据**

```python
from src.datasets.ssc_pc import read_ssc_pc_gt

# 读取GT点云
data = read_ssc_pc_gt(
    path="scene_gt.npy",
    xyz=True,
    semantic=True,
    remap=False  # ✓ 不需要重映射，数据已经是trainID
)

# data.pos: (N, 3) - xyz坐标
# data.y: (N,) - 语义标签（trainID: 0-15）
```

### **标签验证**

```python
import numpy as np

# 加载GT文件
gt_data = np.load("scene_gt.npy")
labels = gt_data[:, 3].astype(int)

# 检查标签范围
print(f"标签范围: [{labels.min()}, {labels.max()}]")  # [0, 15]
print(f"唯一标签: {np.unique(labels)}")

# 验证标签有效性
assert labels.min() >= 0, "标签不能为负"
assert labels.max() <= 15, "标签超出范围（0-15）"
```

## ⚠️ 重要注意事项

### **1. 配置文件中的ID定义**

`ssc_pc_config.py` 中定义的 `id` 字段（1-16）是为了兼容某些可能的原始格式，但**实际数据中不使用**。

```python
# 配置文件定义（理论上的映射）
Label('bathtub', id=1, trainId=0, ...)  # id=1 在实际数据中不存在

# 实际数据
npy文件中的标签 = 0  # 直接是trainId
```

### **2. 不需要ID到trainID的映射**

```python
# ✗ 不需要这样做
trainId = ID2TRAINID[original_id]  # 数据已经是trainID

# ✓ 直接使用
trainId = data[:, 3]  # 已经是trainID（0-15）
```

### **3. 训练时的标签处理**

```python
# 模型输入
input_nag = ...  # Input点云的NAG
gt_nag = ...     # GT点云的NAG

# GT标签已经是trainID（0-15），可以直接用于loss计算
loss = criterion(pred, gt_nag.y)  # gt_nag.y ∈ [0, 15]
```

## 📈 数据统计

### **样本文件检查结果**

检查了10个训练集GT文件，发现的标签值：

```
发现的唯一标签: [0, 8, 9, 10, 13, 15]

对应类别:
- 0: bathtub (浴缸)
- 8: floor (地板)
- 9: other (其他)
- 10: sink (水槽)
- 13: table (桌子)
- 15: wall (墙)
```

**说明：** 不同场景包含不同的类别，这是正常的。完整数据集应该包含所有16个类别。

## ✅ 总结

1. **SSC-PC数据集的标签已经是trainID格式（0-15）**
2. **读取数据时使用 `remap=False`（当前实现正确）**
3. **训练时标签范围是 0-15，符合PyTorch要求**
4. **配置文件中的ID（1-16）定义仅用于文档说明，实际不使用**

## 🔗 相关文件

- 配置文件: `src/datasets/ssc_pc_config.py`
- 数据集类: `src/datasets/ssc_pc.py`
- 读取函数: `read_ssc_pc_gt()` in `ssc_pc.py`
- 验证脚本: `verify_label_mapping.py`

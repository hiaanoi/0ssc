# pre_transform 执行流程详解

## 🎯 核心问题

**数据是如何输入到 `pre_transform` 的？**

---

## 📊 完整执行流程图

```
用户启动训练
    ↓
PyTorch Lightning Trainer
    ↓
DataModule.prepare_data()  ← 第一次触发
    ↓
DataModule.setup()  ← 第二次触发
    ↓
Dataset.__init__()
    ↓
InMemoryDataset.__init__() (PyG基类)
    ↓
Dataset.process()  ← 核心预处理入口
    ↓
Dataset._process_single_cloud()  ← 逐个处理每个点云
    ↓
[1] 读取原始数据: read_single_raw_cloud()
    ↓
[2] 应用 pre_transform
    ↓
[3] 保存为 h5 文件
    ↓
训练时加载 h5 文件
```

---

## 🔍 关键文件和位置

### **1. DataModule 初始化 pre_transform**

**文件:** `src/datamodules/base.py`

**位置:** 第 75-120 行

```python
class BaseDataModule(LightningDataModule):
    def __init__(
            self,
            pre_transform: Transform = None,  # ← 从配置文件传入
            ...
    ):
        # 第 111 行：初始化为 None
        self.pre_transform = None
        
        # 第 120 行：实例化 transforms
        self.set_transforms()  # ← 解析配置，创建 transform 对象
```

**关键方法:** 第 195-201 行
```python
def set_transforms(self) -> None:
    """从 self.hparams 中解析 '*transform*' 配置并实例化"""
    t_dict = instantiate_datamodule_transforms(self.hparams, log=log)
    for key, transform in t_dict.items():
        setattr(self, key, transform)  # ← self.pre_transform 在这里被赋值
```

---

### **2. DataModule 传递 pre_transform 给 Dataset**

**文件:** `src/datamodules/base.py`

**位置 1:** 第 150-170 行 - `prepare_data()`
```python
def prepare_data(self) -> None:
    """下载和预处理数据（只在主进程执行一次）"""
    # 第 157-160 行：创建训练集
    self.dataset_class(
        self.hparams.data_dir, 
        stage=self.train_stage,
        pre_transform=self.pre_transform,  # ← 传递给 Dataset
        **self.kwargs
    )
    
    # 第 162-165 行：创建验证集
    self.dataset_class(
        ..., 
        pre_transform=self.pre_transform,  # ← 传递给 Dataset
        ...
    )
    
    # 第 167-170 行：创建测试集
    self.dataset_class(
        ..., 
        pre_transform=self.pre_transform,  # ← 传递给 Dataset
        ...
    )
```

**位置 2:** 第 172-193 行 - `setup()`
```python
def setup(self, stage=None) -> None:
    """加载数据，设置数据集变量（每个进程都执行）"""
    # 第 180-183 行：训练集
    self.train_dataset = self.dataset_class(
        self.hparams.data_dir, 
        stage=self.train_stage,
        pre_transform=self.pre_transform,  # ← 传递给 Dataset
        **self.kwargs
    )
    
    # 验证集和测试集同理...
```

---

### **3. Dataset 接收 pre_transform**

**文件:** `src/datasets/base.py`

**位置:** 第 37-235 行 - `BaseDataset.__init__()`

```python
class BaseDataset(InMemoryDataset):
    def __init__(
            self,
            root: str,
            stage: str,
            transform: Transform = None,
            pre_transform: Transform = None,  # ← 从 DataModule 接收
            ...
    ):
        # ... 各种初始化 ...
        
        # 第 235 行：调用 PyG 的 InMemoryDataset.__init__()
        super().__init__(root, transform, pre_transform, pre_filter)
        # ↑ 这会触发 self.process() 如果数据未预处理
```

---

### **4. Dataset.process() - 预处理入口**

**文件:** `src/datasets/base.py`

**位置:** 第 669-696 行

```python
def process(self) -> None:
    """预处理所有点云数据"""
    # 第 675-692 行：创建目录结构
    hash_dir = self.pre_transform_hash  # ← 根据 pre_transform 生成唯一hash
    train_dir = osp.join(self.processed_dir, 'train', hash_dir)
    # ... 创建 train/val/test 目录 ...
    
    # 第 694-696 行：逐个处理点云
    for p in tq(self.processed_paths):
        self._process_single_cloud(p)  # ← 处理单个点云
```

**说明:**
- `self.processed_paths` 是所有需要处理的点云文件路径列表
- 每个路径对应一个原始点云文件
- `process()` 会遍历所有路径，逐个处理

---

### **5. _process_single_cloud() - 单个点云处理**

**文件:** `src/datasets/base.py`

**位置:** 第 698-750 行

```python
def _process_single_cloud(self, cloud_path: str) -> None:
    """处理单个点云文件"""
    
    # 第 702-704 行：如果已处理，跳过
    if osp.exists(cloud_path):
        return
    
    # 第 707 行：创建目录
    os.makedirs(osp.dirname(cloud_path), exist_ok=True)
    
    # 第 709-712 行：【步骤1】读取原始数据
    raw_path = self.processed_to_raw_path(cloud_path)
    data = self.sanitized_read_single_raw_cloud(raw_path)
    # ↑ 调用子类实现的 read_single_raw_cloud()
    # ↑ 返回 Data 对象（包含 pos, y, rgb 等）
    
    # 第 714-720 行：如果需要 tiling，先应用
    if self.xy_tiling is not None:
        tile = self.get_tile_from_path(cloud_path)[0]
        data = SampleXYTiling(...)(data)
    elif self.pc_tiling is not None:
        tile = self.get_tile_from_path(cloud_path)[0]
        data = SampleRecursiveMainXYAxisTiling(...)(data)
    
    # 第 722-726 行：【步骤2】应用 pre_transform ← 核心！
    if self.pre_transform is not None:
        nag = self.pre_transform(data)  # ← Data → NAG
    else:
        nag = NAG([data])  # 如果没有 pre_transform，直接包装成 NAG
    
    # 第 728-738 行：移除不需要保存的属性（节省空间）
    if self.point_save_keys is not None:
        keys = set(nag[0].keys) - set(self.point_save_keys)
        nag = NAGRemoveKeys(level=0, keys=keys)(nag)
    # ...
    
    # 第 740-749 行：【步骤3】保存为 h5 文件
    nag.save(
        cloud_path,
        y_to_csr=self.save_y_to_csr,
        pos_dtype=self.save_pos_dtype,
        fp_dtype=self.save_fp_dtype
    )
    del nag
```

---

### **6. read_single_raw_cloud() - 读取原始数据**

**文件:** `src/datasets/ssc_pc.py` (子类实现)

**位置:** 第 205-215 行

```python
def read_single_raw_cloud(self, raw_cloud_path: str) -> 'Data':
    """读取单个原始点云文件"""
    if '_input' in raw_cloud_path:
        # 读取 input 点云（不含标签）
        return read_ssc_pc_input(raw_cloud_path)
    elif '_gt' in raw_cloud_path:
        # 读取 GT 点云（含标签）
        return read_ssc_pc_gt(raw_cloud_path, rgb=True, semantic=True, remap=False)
    else:
        raise ValueError(...)
```

**返回的 Data 对象包含:**
- `data.pos`: (N, 3) - xyz 坐标
- `data.y`: (N,) - 语义标签（仅 GT）
- `data.rgb`: (N, 3) - 颜色（可选）

---

## 🔄 pre_transform 的具体执行

### **pre_transform 是什么？**

**文件:** `configs/datamodule/ssc_pc.yaml`

**位置:** 第 35-142 行

```yaml
pre_transform:
  _target_: src.transforms.Compose
  transforms:
    # 1. 构建 KNN 图
    - _target_: src.transforms.KNN
      k: 10
      r_max: 0.2
    
    # 2. 计算点特征
    - _target_: src.transforms.PointFeatures
      keys: [planarity, linearity, ...]
    
    # 3. 超点分割（cut-pursuit）
    - _target_: src.transforms.CutPursuitPartition
      k_adjacency: 10
      ...
    
    # 4. 构建超点图
    - _target_: src.transforms.NAGAddKeysTo
      level: 1
      ...
    
    # ... 更多 transforms ...
```

### **执行过程**

```python
# 在 _process_single_cloud() 中：

# 1. 读取原始数据
data = read_ssc_pc_gt("scene_gt.npy")
# data.pos: (4096, 3)
# data.y: (4096,)

# 2. 应用 pre_transform（Compose 链式调用）
nag = self.pre_transform(data)

# 实际执行：
# data → KNN → PointFeatures → CutPursuitPartition → ... → NAG

# 3. 最终得到 NAG 结构
# nag[0]: 点级别数据（pos, y, features, ...）
# nag[1]: 超点级别数据（聚合后的特征）
# nag[2]: 更高层级（如果有）
```

---

## 📁 数据流转示意

```
原始 npy 文件
    ↓
read_single_raw_cloud()
    ↓
Data 对象 (pos, y, rgb)
    ↓
pre_transform (Compose)
    ├─ KNN: 构建邻居图
    ├─ PointFeatures: 计算几何特征
    ├─ CutPursuitPartition: 超点分割
    ├─ NAGAddKeysTo: 构建层级结构
    └─ ... 更多 transforms
    ↓
NAG 对象 (多层级结构)
    ↓
nag.save()
    ↓
h5 文件 (processed/)
    ↓
训练时加载
```

---

## 🎓 关键概念总结

### **1. pre_transform 只执行一次**

- 在 `Dataset.process()` 中执行
- 结果保存为 h5 文件
- 后续训练直接加载 h5，不再执行 pre_transform

### **2. pre_transform 的输入**

- **输入:** `Data` 对象（从 `read_single_raw_cloud()` 返回）
- **输出:** `NAG` 对象（多层级图结构）

### **3. pre_transform 的作用**

- 构建 KNN 图
- 计算几何特征
- 超点分割（cut-pursuit）
- 构建层级结构
- 其他预处理操作

### **4. 与其他 transform 的区别**

| Transform 类型 | 执行时机 | 执行次数 | 保存结果 |
|---------------|---------|---------|---------|
| **pre_transform** | 预处理阶段 | 一次 | 保存到 h5 |
| **transform** | 数据加载时 | 每次加载 | 不保存 |
| **on_device_transform** | GPU上 | 每个batch | 不保存 |

---

## 📝 SSC-PC 数据集的 pre_transform 流程

### **对于 Input 点云**

```python
# 1. 读取
data = read_ssc_pc_input("scene_input.npy")
# data.pos: (N, 3) - 部分点云

# 2. pre_transform
nag = pre_transform(data)
# - 构建 KNN 图
# - 计算点特征
# - 超点分割
# - 构建层级结构

# 3. 保存
nag.save("processed/train/<hash>/scene_input.h5")
```

### **对于 GT 点云**

```python
# 1. 读取
data = read_ssc_pc_gt("scene_gt.npy")
# data.pos: (N, 3) - 完整点云
# data.y: (N,) - 语义标签 (0-15)

# 2. pre_transform (可能跳过某些步骤)
nag = pre_transform(data)
# - 保留标签
# - 可能不做超点分割（取决于配置）

# 3. 保存
nag.save("processed/train/<hash>/scene_gt.h5")
```

---

## 🔧 调试和验证

### **检查 pre_transform 是否执行**

```python
# 查看 processed 目录
ls data/SSC-PC/processed/train/<hash>/

# 如果有 h5 文件，说明 pre_transform 已执行
# 如果没有，说明还未预处理
```

### **查看 pre_transform 配置**

```python
# 读取配置文件
cat configs/datamodule/ssc_pc.yaml

# 查看 pre_transform 部分
# 每个 transform 都有 _target_ 指向具体的类
```

### **手动测试 pre_transform**

```python
from src.datasets.ssc_pc import ssc_pc
from src.transforms import instantiate_datamodule_transforms

# 创建数据集（会触发预处理）
dataset = ssc_pc(
    root="data/SSC-PC",
    stage="train",
    pre_transform=your_pre_transform
)

# 查看第一个样本
nag = dataset[0]
print(nag)
```

---

## ✅ 最清晰的理解思路

### **思路 1: 按时间顺序**

```
配置文件定义 → DataModule 实例化 → Dataset 实例化 
→ process() 触发 → 逐个读取原始文件 → 应用 pre_transform 
→ 保存 h5 → 训练时加载
```

### **思路 2: 按数据流**

```
npy 文件 → Data 对象 → pre_transform → NAG 对象 → h5 文件
```

### **思路 3: 按文件定位**

1. **配置:** `configs/datamodule/ssc_pc.yaml` (定义 pre_transform)
2. **实例化:** `src/datamodules/base.py:195-201` (set_transforms)
3. **传递:** `src/datamodules/base.py:157-170` (prepare_data/setup)
4. **接收:** `src/datasets/base.py:235` (BaseDataset.__init__)
5. **触发:** `src/datasets/base.py:669-696` (process)
6. **执行:** `src/datasets/base.py:722-726` (_process_single_cloud)
7. **输入:** `src/datasets/ssc_pc.py:205-215` (read_single_raw_cloud)

---

## 🎯 核心答案

**数据是如何输入到 pre_transform 的？**

1. **原始数据** 通过 `read_single_raw_cloud()` 读取为 `Data` 对象
2. **Data 对象** 作为输入传递给 `pre_transform(data)`
3. **pre_transform** 是一个 `Compose` 对象，包含多个 transform
4. **执行位置** 在 `src/datasets/base.py:722-726`
5. **执行时机** 在数据集初始化时，如果 h5 文件不存在
6. **执行次数** 每个点云只执行一次，结果保存为 h5

**最清晰的理解方式：**

> pre_transform 是一个**离线预处理管道**，在数据集第一次加载时执行。
> 它接收原始的 `Data` 对象（点云+标签），通过一系列变换，
> 输出结构化的 `NAG` 对象（多层级图），并保存为 h5 文件。
> 后续训练直接加载 h5，不再执行 pre_transform。

---

**最后更新:** 2026-03-15

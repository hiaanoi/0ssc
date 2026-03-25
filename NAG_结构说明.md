# NAG (Nested Acyclic Graph) 结构详解

## 📚 核心文件位置

- **NAG 类定义**: `src/data/nag.py` (第17-520行)
- **Data 类定义**: `src/data/data.py`
- **保存方法**: `NAG.save()` (第256-284行)
- **加载方法**: `NAG.load()` (第287-387行)

---

## 🏗️ NAG 基本结构

### NAG 是什么？
NAG (Nested Acyclic Graph) 是一个**多层级点云分区的容器**，包含同一点云的嵌套分区列表。

```python
class NAG:
    def __init__(self, data_list: List[Data]):
        self._list = data_list  # 存储多个层级的 Data 对象
```

### 层级关系
```
NAG
├── Level 0 (最细粒度 - 原始点)
│   └── Data object
├── Level 1 (超点)
│   └── Data object
├── Level 2 (超超点)
│   └── Data object
└── ...
```

---

## 💾 NAG.save() - 保存机制

### 保存接口
```python
def save(
    self,
    path: str,
    y_to_csr: bool = True,          # 是否将 y 转为 CSR 格式
    pos_dtype: torch.dtype = torch.float,  # pos 的数据类型
    fp_dtype: torch.dtype = torch.float    # 浮点数的数据类型
):
```

### HDF5 文件结构
```
file.h5
├── partition_0/          # Level 0 数据
│   ├── pos               # 点坐标 (N, 3)
│   ├── x                 # 点特征 (N, F)
│   ├── y                 # 标签 (N,) 或 (N, C)
│   ├── rgb               # 颜色 (N, 3)
│   ├── super_index       # 指向上一层的索引 (N,)
│   ├── edge_index        # 水平图边 (2, E)
│   ├── _cluster_/sub/    # 子点信息 (Cluster 对象)
│   └── _not_indexable_   # 不可索引的属性列表
│
├── partition_1/          # Level 1 数据
│   ├── pos               # 超点坐标 (M, 3)
│   ├── x                 # 超点特征 (M, F)
│   ├── y                 # 超点标签 (M,) 或 (M, C)
│   ├── super_index       # 指向 Level 2 的索引 (M,)
│   ├── edge_index        # 超点间的边 (2, E)
│   ├── _cluster_/sub/    # 指向 Level 0 的子点信息
│   └── ...
│
├── partition_2/          # Level 2 数据
│   └── ...
└── ...
```

### 保存流程
```python
with h5py.File(path, 'w') as f:
    for i_level, data in enumerate(self):
        g = f.create_group(f'partition_{i_level}')
        data.save(g, y_to_csr=y_to_csr, pos_dtype=pos_dtype, fp_dtype=fp_dtype)
```

---

## 📖 NAG.load() - 加载机制

### 加载接口
```python
@classmethod
def load(
    cls,
    path: str,
    low: int = 0,              # 最低层级
    high: int = -1,            # 最高层级 (-1 表示全部)
    idx: Union[int, List, np.ndarray, torch.Tensor] = None,  # 索引选择
    keys_idx: List[str] = None,     # 应用索引的键
    keys_low: List[str] = None,     # low 层级要读取的键
    keys: List[str] = None,         # 所有层级要读取的键
    update_super: bool = True,      # 是否更新 super_index
    update_sub: bool = True,        # 是否更新 sub
    verbose: bool = False
) -> 'NAG':
```

### 加载示例
```python
# 加载完整 NAG
nag = NAG.load('data.h5')

# 只加载 Level 1 及以上（节省内存）
nag = NAG.load('data.h5', low=1)

# 只加载特定层级范围
nag = NAG.load('data.h5', low=0, high=2)

# 加载并索引 Level 0 的部分点
nag = NAG.load('data.h5', idx=[0, 1, 2, 100, 200])

# 只加载特定属性
nag = NAG.load('data.h5', keys=['pos', 'y', 'super_index'])
```

---

## 🔑 每层保存的关键字段

### Level 0 (点级别)
| 字段 | 类型 | 形状 | 说明 |
|------|------|------|------|
| `pos` | Tensor | (N, 3) | 点的 xyz 坐标 |
| `x` | Tensor | (N, F) | 点特征（可选） |
| `y` | Tensor | (N,) 或 (N, C) | 语义标签或标签直方图 |
| `rgb` | Tensor | (N, 3) | RGB 颜色（0-255，保存为 byte） |
| `super_index` | Tensor | (N,) | 每个点属于哪个 Level 1 超点 |
| `edge_index` | Tensor | (2, E) | 点之间的边（KNN 图） |
| `sub` | Cluster | - | 子点信息（如果 Level 0 本身是聚类结果） |

### Level 1+ (超点级别)
| 字段 | 类型 | 形状 | 说明 |
|------|------|------|------|
| `pos` | Tensor | (M, 3) | 超点的中心坐标 |
| `x` | Tensor | (M, F) | 超点特征 |
| `y` | Tensor | (M,) 或 (M, C) | 超点标签或标签直方图 |
| `mean_rgb` | Tensor | (M, 3) | 超点平均颜色 |
| `super_index` | Tensor | (M,) | 每个超点属于哪个更高层级的超点 |
| `edge_index` | Tensor | (2, E) | 超点之间的边 |
| `sub` | Cluster | - | 指向下一层级的子点信息 |

### 特殊字段说明

#### `super_index`
- **存在于**: 除最高层外的所有层级
- **作用**: 建立当前层级到上一层级的映射
- **示例**: `super_index[i] = j` 表示第 i 个点/超点属于第 j 个超点

#### `sub` (Cluster 对象)
- **存在于**: 除最低层外的所有层级
- **作用**: 存储子点的聚类信息
- **包含**:
  - `indices`: 子点的索引
  - `counts`: 每个超点包含多少子点
  - `pointers`: CSR 格式的指针

#### `edge_index`
- **存在于**: 所有层级（如果有水平图）
- **格式**: (2, E) - 边的起点和终点索引
- **作用**: 定义同层级节点之间的连接关系

---

## 🔄 层级间的关系

### 向上关系 (Bottom-Up)
```python
# Level 0 -> Level 1
level_0_point_i 的 super_index = j
# 表示 Level 0 的第 i 个点属于 Level 1 的第 j 个超点

# 跨多层
super_index_0_to_2 = nag.get_super_index(high=2, low=0)
```

### 向下关系 (Top-Down)
```python
# Level 1 -> Level 0
level_1.sub  # Cluster 对象，包含每个超点的子点信息

# 获取 Level 1 第 j 个超点包含的 Level 0 点
sub_points = level_1.sub[j]  # 返回子点索引列表
```

---

## 📊 Data.save() 保存的字段类型

### 1. 普通 Tensor
```python
save_tensor(val, f, k, fp_dtype=fp_dtype)
```
- 大部分字段：`x`, `edge_attr`, `norm` 等

### 2. 位置坐标 (pos)
```python
save_tensor(val, f, 'pos', fp_dtype=pos_dtype)  # 使用 pos_dtype
```
- 特殊处理：使用独立的 `pos_dtype`，避免精度损失

### 3. 颜色 (rgb, mean_rgb)
```python
save_tensor((val * 255).byte(), f, k, fp_dtype=fp_dtype)
```
- 转换为 0-255 范围的 byte 类型，节省空间

### 4. 标签 (y) - 可选 CSR 格式
```python
if val.dim() > 1 and y_to_csr:
    sg = f.create_group(f"{f.name}/_csr_/{k}")
    save_dense_to_csr(val, sg, fp_dtype=fp_dtype)
```
- 2D 标签直方图可以转为 CSR 稀疏格式

### 5. Cluster 对象 (sub)
```python
sg = f.create_group(f"{f.name}/_cluster_/{k}")
val.save(sg, fp_dtype=fp_dtype)
```
- 保存在 `_cluster_/` 子组中

### 6. InstanceData 对象 (obj, obj_pred)
```python
sg = f.create_group(f"{f.name}/_instance_data_/{k}")
val.save(sg, fp_dtype=fp_dtype)
```
- 保存在 `_instance_data_/` 子组中

### 7. CSRData 对象
```python
sg = f.create_group(f"{f.name}/_csr_/{k}")
val.save(sg, fp_dtype=fp_dtype)
```
- 保存在 `_csr_/` 子组中

---

## 🎯 SSC-PC 数据集的 NAG 结构

### Input NAG (输入残缺点云)
```
partition_0/
├── pos          # 残缺点云坐标 (N_input, 3)
├── x            # 点特征（经过 pre_transform 计算）
├── super_index  # 指向 Level 1 超点
├── edge_index   # KNN 图
└── sub          # 如果有子点

partition_1/
├── pos          # 超点坐标
├── x            # 超点特征
├── super_index  # 指向 Level 2
├── edge_index   # 超点图
└── sub          # 指向 Level 0 的子点

partition_2+/
└── ...
```

### GT NAG (真值完整点云)
```
partition_0/
├── pos          # 完整点云坐标 (N_gt, 3)
├── y            # 语义标签 (N_gt,) - 0-15
└── (无 pre_transform，只包装为单层 NAG)
```

---

## 🔍 查看 NAG 内容的方法

### 1. 基本信息
```python
nag = NAG.load('data.h5')
print(nag)  # NAG(num_levels=3, num_points=[10000, 1000, 100], device=cpu)
print(nag.num_levels)      # 层级数量
print(nag.num_points)      # 每层点数 [N0, N1, N2, ...]
print(nag.level_ratios)    # 层级压缩比
```

### 2. 访问特定层级
```python
level_0 = nag[0]           # 第 0 层 Data 对象
level_1 = nag[1]           # 第 1 层 Data 对象
print(level_0.keys)        # 查看该层有哪些属性
print(level_0.pos.shape)   # (N, 3)
print(level_0.y.shape)     # (N,) 或 (N, C)
```

### 3. 查看层级关系
```python
# 查看 Level 0 点属于哪些 Level 1 超点
print(nag[0].super_index)  # (N,) - 值范围 [0, M-1]

# 查看 Level 1 超点包含哪些 Level 0 点
print(nag[1].sub)          # Cluster 对象
print(nag[1].sub.counts)   # 每个超点包含的子点数量
```

### 4. 使用 h5py 直接查看文件
```python
import h5py
with h5py.File('data.h5', 'r') as f:
    print(list(f.keys()))                    # ['partition_0', 'partition_1', ...]
    print(list(f['partition_0'].keys()))     # ['pos', 'x', 'y', 'super_index', ...]
    print(f['partition_0/pos'].shape)        # (N, 3)
    print(f['partition_0/y'].shape)          # (N,)
```

---

## 💡 关键要点总结

1. **NAG 是多层级容器**: 包含 `List[Data]`，每个 Data 代表一个层级
2. **层级通过 super_index 和 sub 连接**: 
   - `super_index`: 向上指针（当前层 → 上一层）
   - `sub`: 向下指针（当前层 → 下一层）
3. **保存为 HDF5 格式**: 每层保存为 `partition_i` 组
4. **支持部分加载**: 可以只加载特定层级或特定属性
5. **SSC-PC 的 GT 是单层 NAG**: 只有 Level 0，包含 `pos` 和 `y`
6. **SSC-PC 的 Input 是多层 NAG**: 经过完整 pre_transform 处理

---

## 📝 相关代码位置

- **NAG 定义**: `src/data/nag.py:17-520`
- **Data 定义**: `src/data/data.py`
- **Cluster 定义**: `src/data/cluster.py`
- **保存工具**: `src/utils/io.py` (save_tensor, save_dense_to_csr)
- **SSC-PC 预处理**: `src/datasets/ssc_pc.py:217-235` (_process_single_cloud)

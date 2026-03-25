# SSC-PC 数据集预处理详细步骤指南

## 🎯 目标

将原始的 npy 文件预处理成 NAG 结构的 h5 文件，用于后续训练。

---

## 📋 预处理流程总览

```
原始数据 (npy)
    ↓
步骤1: 环境准备
    ↓
步骤2: 数据准备与验证
    ↓
步骤3: 配置文件检查
    ↓
步骤4: 依赖检查（cut-pursuit）
    ↓
步骤5: 执行预处理
    ↓
步骤6: 验证 h5 文件
    ↓
完成！可以开始训练
```

---

## 📝 详细步骤

### **步骤 1: 环境准备** ✅

#### 1.1 激活 conda 环境

```bash
conda activate exp
```

**验证：**
```bash
which python
# 应该输出: /root/miniconda3/envs/exp/bin/python
```

#### 1.2 检查关键依赖

```bash
# 检查 PyTorch
python -c "import torch; print(f'PyTorch: {torch.__version__}')"

# 检查 PyTorch Geometric
python -c "import torch_geometric; print(f'PyG: {torch_geometric.__version__}')"

# 检查 FRNN (CUDA扩展)
python -c "import frnn; print('FRNN: OK')"

# 检查 prefix_sum (CUDA扩展)
python -c "from prefix_sum import prefix_sum_cuda; print('prefix_sum: OK')"
```

**预期输出：**
- PyTorch: 1.x.x+cu11x
- PyG: 2.x.x
- FRNN: OK
- prefix_sum: OK

#### 1.3 检查项目路径

```bash
cd /root/autodl-tmp/0ssc
pwd
# 应该输出: /root/autodl-tmp/0ssc
```

---

### **步骤 2: 数据准备与验证**

#### 2.1 检查原始数据目录结构

```bash
# 查看数据根目录
ls -la data/SSC-PC/

# 应该看到:
# - Bathroom/
# - Bedroom/
# - Livingroom/
# - Office/
# - train_database.yaml
# - test_database.yaml
```

#### 2.2 验证数据文件

```bash
# 检查 Bathroom 目录
ls data/SSC-PC/Bathroom/ | head -10

# 应该看到类似:
# 01_Bathroom_00_1_input.npy
# 01_Bathroom_00_1_gt.npy
# 01_Bathroom_00_2_input.npy
# 01_Bathroom_00_2_gt.npy
# ...
```

#### 2.3 检查 YAML 数据库文件

```bash
# 查看训练集 YAML
head -20 data/SSC-PC/train_database.yaml

# 应该看到类似:
# - filepath: processed/train/<hash>/01_Bathroom_00_1_input.h5
#   id: 0
#   raw_filepath: Bathroom/01_Bathroom_00_1_input.npy
#   scene: Bathroom
#   scene_name: 01_Bathroom_00_1
#   ...
```

#### 2.4 统计数据量

```bash
# 统计训练集场景数
python -c "
import yaml
with open('data/SSC-PC/train_database.yaml', 'r') as f:
    data = yaml.safe_load(f)
print(f'训练集场景数: {len(data)}')
print(f'训练集样本数 (input+gt): {len(data) * 2}')
"

# 统计测试集场景数
python -c "
import yaml
with open('data/SSC-PC/test_database.yaml', 'r') as f:
    data = yaml.safe_load(f)
print(f'测试集场景数: {len(data)}')
print(f'测试集样本数 (input+gt): {len(data) * 2}')
"
```

**预期输出示例：**
```
训练集场景数: 100
训练集样本数 (input+gt): 200
测试集场景数: 20
测试集样本数 (input+gt): 40
```

---

### **步骤 3: 配置文件检查**

#### 3.1 检查 DataModule 配置

```bash
# 查看 SSC-PC DataModule 配置
cat configs/datamodule/ssc_pc.yaml
```

**关键配置项：**

```yaml
# 数据路径
data_dir: data/SSC-PC

# 类别数量
num_classes: 16

# pre_transform 配置（核心！）
pre_transform:
  _target_: src.transforms.Compose
  transforms:
    # 1. KNN 图构建
    - _target_: src.transforms.KNN
      k: 10
      r_max: 0.2
    
    # 2. 点特征计算
    - _target_: src.transforms.PointFeatures
      keys: [planarity, linearity, scattering, ...]
    
    # 3. 超点分割 (需要 cut-pursuit)
    - _target_: src.transforms.CutPursuitPartition
      k_adjacency: 10
      regularization: 0.03
      ...
    
    # 4. 构建层级结构
    - _target_: src.transforms.NAGAddKeysTo
      level: 1
      ...
```

#### 3.2 理解 pre_transform 链

**每个 transform 的作用：**

1. **KNN**: 为每个点找到 k 个最近邻，构建邻接图
2. **PointFeatures**: 计算几何特征（平面性、线性、散射度等）
3. **CutPursuitPartition**: 超点分割，将相似的点聚类成超点
4. **NAGAddKeysTo**: 构建多层级图结构（点→超点→更高层级）
5. **其他 transforms**: 特征聚合、图构建等

---

### **步骤 4: 依赖检查（关键！）**

#### 4.1 检查 cut-pursuit 依赖

**问题：** `CutPursuitPartition` 需要以下依赖：
- `pycut_pursuit`
- `parallel_cut_pursuit`
- `grid_graph`

**检查是否已安装：**

```bash
python -c "import pycut_pursuit; print('pycut_pursuit: OK')"
python -c "import grid_graph; print('grid_graph: OK')"
```

**如果报错 `ModuleNotFoundError`：**

这些是本地依赖，需要编译。位置应该在：
```
src/dependencies/parallel_cut_pursuit/
src/dependencies/grid_graph/
```

#### 4.2 解决方案选项

**选项 A: 编译 cut-pursuit 依赖**

```bash
# 检查依赖目录是否存在
ls src/dependencies/

# 如果存在 parallel_cut_pursuit 和 grid_graph
# 需要按照其 README 编译安装
```

**选项 B: 临时跳过超点分割（用于测试）**

修改配置文件，注释掉 `CutPursuitPartition` 相关的 transforms：

```yaml
pre_transform:
  _target_: src.transforms.Compose
  transforms:
    - _target_: src.transforms.KNN
      k: 10
    - _target_: src.transforms.PointFeatures
      keys: [planarity, linearity, scattering]
    # 暂时注释掉超点分割
    # - _target_: src.transforms.CutPursuitPartition
    #   ...
```

**注意：** 选项 B 只能用于测试数据读取，完整训练需要超点分割。

---

### **步骤 5: 执行预处理**

#### 5.1 小批量测试（推荐先做）

**目的：** 验证预处理流程是否正常，避免处理全部数据后才发现问题。

**创建测试脚本：**

```python
# test_preprocessing_mini.py
import sys
sys.path.insert(0, '/root/autodl-tmp/0ssc')

from src.datasets.ssc_pc import ssc_pc
from src.transforms import instantiate_transforms
import yaml

# 读取配置
with open('configs/datamodule/ssc_pc.yaml', 'r') as f:
    config = yaml.safe_load(f)

# 实例化 pre_transform
pre_transform_config = config.get('pre_transform')
if pre_transform_config:
    from hydra.utils import instantiate
    pre_transform = instantiate(pre_transform_config)
else:
    pre_transform = None

print("=" * 60)
print("开始小批量预处理测试")
print("=" * 60)

# 创建数据集（只处理前 2 个场景）
# 通过修改 YAML 或使用 mini 模式
dataset = ssc_pc(
    root='data/SSC-PC',
    stage='train',
    pre_transform=pre_transform,
    # 其他参数...
)

print(f"\n数据集大小: {len(dataset)}")
print(f"第一个样本: {dataset[0]}")
print("\n✓ 小批量预处理测试成功！")
```

**运行测试：**

```bash
python test_preprocessing_mini.py
```

**预期输出：**
```
==============================================================
开始小批量预处理测试
==============================================================
Processing...
100%|████████████████████| 4/4 [00:10<00:00,  2.5s/it]

数据集大小: 2
第一个样本: (NAG(...), NAG(...))

✓ 小批量预处理测试成功！
```

#### 5.2 完整预处理

**方式 1: 使用 PyTorch Lightning (推荐)**

```bash
# 使用训练脚本，它会自动触发预处理
python src/train.py \
    datamodule=ssc_pc \
    model=your_model \
    trainer.max_epochs=1 \
    trainer.limit_train_batches=1
```

**方式 2: 直接实例化数据集**

```python
# preprocess_all.py
import sys
sys.path.insert(0, '/root/autodl-tmp/0ssc')

from src.datasets.ssc_pc import ssc_pc
from hydra import compose, initialize
from hydra.utils import instantiate

# 初始化 Hydra
with initialize(version_base=None, config_path="configs"):
    cfg = compose(config_name="config", overrides=["datamodule=ssc_pc"])
    
    # 实例化 pre_transform
    pre_transform = instantiate(cfg.datamodule.pre_transform)
    
    # 处理训练集
    print("处理训练集...")
    train_dataset = ssc_pc(
        root=cfg.datamodule.data_dir,
        stage='train',
        pre_transform=pre_transform,
    )
    
    # 处理验证集
    print("处理验证集...")
    val_dataset = ssc_pc(
        root=cfg.datamodule.data_dir,
        stage='val',
        pre_transform=pre_transform,
    )
    
    # 处理测试集
    print("处理测试集...")
    test_dataset = ssc_pc(
        root=cfg.datamodule.data_dir,
        stage='test',
        pre_transform=pre_transform,
    )
    
    print("\n✓ 所有数据预处理完成！")
```

**运行：**

```bash
python preprocess_all.py
```

#### 5.3 预处理过程监控

**预期看到的输出：**

```
Processing train dataset...
100%|████████████████████| 200/200 [05:30<00:00,  1.65s/it]

Processing val dataset...
100%|████████████████████| 40/40 [01:00<00:00,  1.50s/it]

Processing test dataset...
100%|████████████████████| 40/40 [01:00<00:00,  1.50s/it]

✓ 所有数据预处理完成！
```

**处理时间估算：**
- 每个点云约 1-3 秒（取决于点数和 transforms）
- 200 个训练样本 ≈ 5-10 分钟
- 总计 ≈ 10-20 分钟

---

### **步骤 6: 验证 h5 文件**

#### 6.1 检查 processed 目录结构

```bash
# 查看 processed 目录
ls -la data/SSC-PC/processed/

# 应该看到:
# train/
# val/
# test/

# 查看训练集 hash 目录
ls data/SSC-PC/processed/train/

# 应该看到一个 hash 目录，例如:
# 1a2b3c4d5e6f7g8h/

# 查看 h5 文件
ls data/SSC-PC/processed/train/<hash>/ | head -10

# 应该看到:
# 01_Bathroom_00_1_input.h5
# 01_Bathroom_00_1_gt.h5
# 01_Bathroom_00_2_input.h5
# 01_Bathroom_00_2_gt.h5
# ...
```

#### 6.2 验证 h5 文件内容

```python
# verify_h5.py
import sys
sys.path.insert(0, '/root/autodl-tmp/0ssc')

from src.data import NAG
import os.path as osp

# 找到 hash 目录
processed_dir = 'data/SSC-PC/processed/train'
hash_dirs = [d for d in os.listdir(processed_dir) if osp.isdir(osp.join(processed_dir, d))]
hash_dir = hash_dirs[0]

# 加载第一个 h5 文件
h5_files = sorted([f for f in os.listdir(osp.join(processed_dir, hash_dir)) if f.endswith('.h5')])
first_h5 = osp.join(processed_dir, hash_dir, h5_files[0])

print(f"验证文件: {first_h5}")
print("=" * 60)

# 加载 NAG
nag = NAG.load(first_h5)

print(f"\nNAG 层级数: {len(nag)}")
print(f"\n各层级信息:")
for i, level in enumerate(nag):
    print(f"\n层级 {i}:")
    print(f"  节点数: {level.num_nodes}")
    print(f"  属性: {level.keys}")
    if hasattr(level, 'pos'):
        print(f"  pos shape: {level.pos.shape}")
    if hasattr(level, 'y'):
        print(f"  y shape: {level.y.shape}")
        print(f"  y 范围: [{level.y.min()}, {level.y.max()}]")

print("\n✓ h5 文件验证成功！")
```

**运行验证：**

```bash
python verify_h5.py
```

**预期输出：**

```
验证文件: data/SSC-PC/processed/train/abc123.../01_Bathroom_00_1_input.h5
============================================================

NAG 层级数: 2

各层级信息:

层级 0:
  节点数: 2048
  属性: ['pos', 'x', 'sub', ...]
  pos shape: torch.Size([2048, 3])

层级 1:
  节点数: 256
  属性: ['pos', 'x', 'sub', ...]
  pos shape: torch.Size([256, 3])

✓ h5 文件验证成功！
```

#### 6.3 检查文件大小

```bash
# 查看 h5 文件大小
du -sh data/SSC-PC/processed/train/<hash>/

# 应该看到合理的大小，例如:
# 500M    data/SSC-PC/processed/train/<hash>/
```

---

## 🔧 常见问题与解决方案

### **问题 1: ModuleNotFoundError: No module named 'pycut_pursuit'**

**原因：** cut-pursuit 依赖未安装

**解决方案：**
1. 检查 `src/dependencies/` 目录
2. 按照依赖的 README 编译安装
3. 或临时跳过超点分割（仅测试用）

---

### **问题 2: CUDA out of memory**

**原因：** GPU 内存不足

**解决方案：**
1. 减小 batch_size
2. 减小点云采样数量
3. 使用 CPU 预处理（较慢）

---

### **问题 3: 预处理速度很慢**

**原因：** 某些 transforms 计算量大

**优化方案：**
1. 使用多进程（如果支持）
2. 减少 KNN 的 k 值
3. 简化 pre_transform 链（测试时）

---

### **问题 4: h5 文件损坏或无法加载**

**原因：** 预处理中断或磁盘空间不足

**解决方案：**
1. 删除 processed 目录重新预处理
2. 检查磁盘空间
3. 检查文件权限

```bash
# 删除 processed 目录
rm -rf data/SSC-PC/processed/

# 重新预处理
python preprocess_all.py
```

---

## 📊 预处理完成后的目录结构

```
data/SSC-PC/
├── Bathroom/
│   ├── 01_Bathroom_00_1_input.npy  ← 原始数据
│   ├── 01_Bathroom_00_1_gt.npy
│   └── ...
├── Bedroom/
├── Livingroom/
├── Office/
├── train_database.yaml
├── test_database.yaml
└── processed/
    ├── train/
    │   └── <hash>/  ← 根据 pre_transform 生成的唯一 hash
    │       ├── 01_Bathroom_00_1_input.h5  ← 预处理后的数据
    │       ├── 01_Bathroom_00_1_gt.h5
    │       └── ...
    ├── val/
    │   └── <hash>/
    │       └── ...
    └── test/
        └── <hash>/
            └── ...
```

---

## ✅ 预处理完成检查清单

- [ ] conda 环境已激活 (exp)
- [ ] 所有依赖已安装（PyTorch, PyG, FRNN, prefix_sum）
- [ ] cut-pursuit 依赖已解决（或已跳过）
- [ ] 原始 npy 数据完整
- [ ] YAML 数据库文件正确
- [ ] 配置文件检查完毕
- [ ] 小批量测试成功
- [ ] 完整预处理完成
- [ ] h5 文件验证通过
- [ ] processed 目录结构正确

---

## 🚀 下一步：开始训练

预处理完成后，可以开始训练：

```bash
# 使用默认配置训练
python src/train.py datamodule=ssc_pc model=your_model

# 或使用自定义配置
python src/train.py \
    datamodule=ssc_pc \
    model=your_model \
    trainer.max_epochs=100 \
    datamodule.dataloader.batch_size=4
```

---

## 📚 相关文档

- `pre_transform执行流程.md` - pre_transform 技术细节
- `SSC_PC_标签说明.md` - 标签格式说明
- `标签修改清单.md` - 标签配置修改记录
- `SSC_PC_PREPROCESSING_GUIDE.md` - 预处理指南

---

**最后更新:** 2026-03-15
**状态:** 待执行

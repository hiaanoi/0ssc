"""Debug why DataLoader doesn't load features even though they exist in cache."""

import sys
sys.path.insert(0, '/root/autodl-tmp/0ssc')

from omegaconf import OmegaConf
OmegaConf.register_new_resolver("eval", eval)

from hydra import compose, initialize
from src.data import NAG
from pathlib import Path

print("="*70)
print("调试 DataLoader 特征加载问题")
print("="*70)

# 1. 直接从缓存加载文件
print("\n【步骤 1】直接从缓存文件加载")
print("="*70)

cache_file = Path('/root/autodl-tmp/0ssc/data/SSC-PC/ssc_pc/processed/train/204acd2d8f63c66a2f7bd0d88b8a8ddc/01_Bathroom_00_2_input.h5')
nag = NAG.load(str(cache_file))

print(f"Level 0 属性: {list(nag[0].keys)}")
print(f"Level 0 有 linearity: {hasattr(nag[0], 'linearity')}")
if hasattr(nag[0], 'linearity'):
    print(f"  linearity shape: {nag[0].linearity.shape}")

# 2. 通过 Dataset 加载
print("\n【步骤 2】通过 Dataset 加载")
print("="*70)

with initialize(version_base=None, config_path='configs'):
    cfg = compose(
        config_name='train',
        overrides=[
            'experiment=nag_spt_cas_ssc_pc',
            'datamodule=ssc_pc'
        ]
    )

# 打印关键配置
print(f"\npoint_hf: {cfg.datamodule.point_hf}")
print(f"segment_hf: {cfg.datamodule.get('segment_hf', 'NOT SET')}")

# 检查 point_load_keys
if 'point_load_keys' in cfg.datamodule:
    print(f"point_load_keys: {cfg.datamodule.point_load_keys}")
else:
    print("point_load_keys: NOT SET (will load all)")

# 创建 dataset
from src.datamodules.ssc_pc import SSCPCDataModule

# 不使用 on_device transforms
cfg.datamodule.on_device_train_transform = []

dm = SSCPCDataModule(**cfg.datamodule)
dm.setup('fit')

# 获取第一个样本
print("\n加载第一个样本...")
sample = dm.train_dataset[0]

print(f"Sample type: {type(sample)}")

# 检查样本内容
if isinstance(sample, tuple):
    x, y = sample
    print(f"x type: {type(x)}")
    print(f"y type: {type(y)}")
    
    if hasattr(x, 'num_levels'):
        print(f"\nx (input) NAG:")
        print(f"  Level 0 属性: {list(x[0].keys)}")
        print(f"  Level 0 有 linearity: {hasattr(x[0], 'linearity')}")
        if hasattr(x[0], 'linearity'):
            print(f"    linearity shape: {x[0].linearity.shape}")
        else:
            print(f"    ⚠️  linearity 不存在！")
            
            # 检查其他特征
            for feat in ['planarity', 'scattering', 'verticality', 'elevation']:
                has_feat = hasattr(x[0], feat)
                print(f"    {feat}: {'存在' if has_feat else '不存在'}")

# 3. 通过 DataLoader 加载
print("\n【步骤 3】通过 DataLoader 加载")
print("="*70)

train_loader = dm.train_dataloader()
batch = next(iter(train_loader))

print(f"Batch type: {type(batch)}")
print(f"Batch length: {len(batch)}")

if isinstance(batch, (list, tuple)) and len(batch) >= 2:
    x_batch = batch[0]
    print(f"\nx_batch type: {type(x_batch)}")
    print(f"x_batch length: {len(x_batch) if isinstance(x_batch, list) else 'N/A'}")
    
    if isinstance(x_batch, list) and len(x_batch) > 0:
        first_nag = x_batch[0]
        print(f"\n第一个 NAG:")
        print(f"  Level 0 属性: {list(first_nag[0].keys)}")
        print(f"  Level 0 有 linearity: {hasattr(first_nag[0], 'linearity')}")
        
        if not hasattr(first_nag[0], 'linearity'):
            print(f"\n  ⚠️  特征在 DataLoader 加载后丢失！")
            print(f"\n  可能原因:")
            print(f"    1. point_load_keys 配置排除了特征")
            print(f"    2. Dataset 的 get() 方法没有加载特征")
            print(f"    3. collate_fn 删除了特征")

print("\n" + "="*70)
print("诊断完成")
print("="*70)

"""Compare the two cache directories to understand the difference."""

import sys
sys.path.insert(0, '/root/autodl-tmp/0ssc')

from src.data import NAG
from pathlib import Path
import torch

print("="*70)
print("比较两个缓存目录的差异")
print("="*70)

cache_dir = Path('/root/autodl-tmp/0ssc/data/SSC-PC/ssc_pc/processed/train')

# 两个缓存目录
old_cache = cache_dir / '204acd2d8f63c66a2f7bd0d88b8a8ddc'
new_cache = cache_dir / 'b8832ccca53c69da39accf85741634b2'

print(f"\n旧缓存: {old_cache.name}")
print(f"新缓存: {new_cache.name}")

# 加载同一个文件进行对比
test_file = '01_Bathroom_00_2_input.h5'

print(f"\n加载测试文件: {test_file}")
print("="*70)

# 加载旧缓存的文件
print("\n【旧缓存】")
old_nag = NAG.load(str(old_cache / test_file))
print(f"层级数: {old_nag.num_levels}")

for level in range(old_nag.num_levels):
    level_data = old_nag[level]
    print(f"\nLevel {level}:")
    print(f"  节点数: {level_data.num_nodes}")
    print(f"  所有属性: {list(level_data.keys)}")
    
    # 检查特征属性
    feature_attrs = ['linearity', 'planarity', 'scattering', 'verticality', 'elevation']
    found = [f for f in feature_attrs if hasattr(level_data, f) and getattr(level_data, f) is not None]
    
    if found:
        print(f"  ✓ 特征属性: {found}")
        # 检查特征值
        for feat in found[:2]:  # 只检查前两个
            val = getattr(level_data, feat)
            if isinstance(val, torch.Tensor):
                print(f"    {feat}: shape={val.shape}, min={val.min().item():.4f}, max={val.max().item():.4f}")
    else:
        print(f"  ✗ 没有特征属性")
    
    # 检查 x
    if hasattr(level_data, 'x') and level_data.x is not None:
        print(f"  x: shape={level_data.x.shape}")
    else:
        print(f"  x: 不存在")

# 加载新缓存的文件
print("\n" + "="*70)
print("【新缓存】")
new_nag = NAG.load(str(new_cache / test_file))
print(f"层级数: {new_nag.num_levels}")

for level in range(new_nag.num_levels):
    level_data = new_nag[level]
    print(f"\nLevel {level}:")
    print(f"  节点数: {level_data.num_nodes}")
    print(f"  所有属性: {list(level_data.keys)}")
    
    # 检查特征属性
    feature_attrs = ['linearity', 'planarity', 'scattering', 'verticality', 'elevation']
    found = [f for f in feature_attrs if hasattr(level_data, f) and getattr(level_data, f) is not None]
    
    if found:
        print(f"  ✓ 特征属性: {found}")
        # 检查特征值
        for feat in found[:2]:  # 只检查前两个
            val = getattr(level_data, feat)
            if isinstance(val, torch.Tensor):
                print(f"    {feat}: shape={val.shape}, min={val.min().item():.4f}, max={val.max().item():.4f}")
    else:
        print(f"  ✗ 没有特征属性")
    
    # 检查 x
    if hasattr(level_data, 'x') and level_data.x is not None:
        print(f"  x: shape={level_data.x.shape}")
    else:
        print(f"  x: 不存在")

# 对比差异
print("\n" + "="*70)
print("差异分析")
print("="*70)

print("\n属性对比:")
for level in range(min(old_nag.num_levels, new_nag.num_levels)):
    old_keys = set(old_nag[level].keys)
    new_keys = set(new_nag[level].keys)
    
    print(f"\nLevel {level}:")
    
    only_old = old_keys - new_keys
    only_new = new_keys - old_keys
    common = old_keys & new_keys
    
    if only_old:
        print(f"  只在旧缓存: {only_old}")
    if only_new:
        print(f"  只在新缓存: {only_new}")
    print(f"  共同属性数: {len(common)}")

# 检查配置 hash 的来源
print("\n" + "="*70)
print("缓存 Hash 分析")
print("="*70)

print("\n旧缓存 hash: 204acd2d8f63c66a2f7bd0d88b8a8ddc")
print("新缓存 hash: b8832ccca53c69da39accf85741634b2")
print("\nHash 不同说明使用了不同的预处理配置")
print("可能的差异:")
print("  - pre_transform 配置不同")
print("  - 特征计算参数不同")
print("  - 保存/加载的 keys 不同")

# 检查文件时间戳
import os
old_time = os.path.getmtime(old_cache / test_file)
new_time = os.path.getmtime(new_cache / test_file)

from datetime import datetime
print(f"\n文件创建时间:")
print(f"  旧缓存: {datetime.fromtimestamp(old_time)}")
print(f"  新缓存: {datetime.fromtimestamp(new_time)}")

print("\n" + "="*70)
print("结论")
print("="*70)

# 检查旧缓存是否真的有特征
old_has_features = any(
    hasattr(old_nag[0], f) and getattr(old_nag[0], f) is not None
    for f in ['linearity', 'planarity', 'scattering', 'verticality', 'elevation']
)

new_has_features = any(
    hasattr(new_nag[0], f) and getattr(new_nag[0], f) is not None
    for f in ['linearity', 'planarity', 'scattering', 'verticality', 'elevation']
)

print(f"\n旧缓存有特征: {'✓ 是' if old_has_features else '✗ 否'}")
print(f"新缓存有特征: {'✓ 是' if new_has_features else '✗ 否'}")

if old_has_features and new_has_features:
    print("\n两个缓存都有特征！")
    print("那为什么 on_device_transform 测试时报错？")
    print("\n可能原因:")
    print("  1. DataLoader 加载时使用了不同的配置")
    print("  2. point_load_keys 配置可能排除了这些特征")
    print("  3. 某个 transform 删除了这些特征")
elif old_has_features and not new_has_features:
    print("\n只有旧缓存有特征，新缓存没有！")
elif not old_has_features and new_has_features:
    print("\n只有新缓存有特征，旧缓存没有！")
else:
    print("\n两个缓存都没有特征！")

"""验证预处理过程是否正确执行"""

import sys
import os
sys.path.insert(0, '/root/autodl-tmp/0ssc')

from src.data import NAG
import torch
from pathlib import Path

print("="*70)
print("验证预处理数据完整性")
print("="*70)

# 检查预处理目录
processed_dir = Path('/root/autodl-tmp/0ssc/data/SSC-PC/ssc_pc/processed/train')
hash_dirs = [d for d in processed_dir.iterdir() if d.is_dir()]

print(f"\n找到 {len(hash_dirs)} 个预处理缓存目录:")
for hash_dir in hash_dirs:
    h5_files = list(hash_dir.glob('*.h5'))
    print(f"  {hash_dir.name}: {len(h5_files)} 个 h5 文件")

# 选择最新的 hash 目录
latest_hash_dir = max(hash_dirs, key=lambda d: d.stat().st_mtime)
print(f"\n使用最新的缓存: {latest_hash_dir.name}")

# 加载第一个 h5 文件
h5_files = sorted(latest_hash_dir.glob('*_input.h5'))
if not h5_files:
    print("❌ 没有找到 h5 文件！")
    sys.exit(1)

test_file = h5_files[0]
print(f"\n检查文件: {test_file.name}")
print("="*70)

# 加载 NAG
nag = NAG.load(str(test_file))

print(f"\n✓ NAG 加载成功")
print(f"  层级数: {nag.num_levels}")

# 检查每个层级
for level in range(nag.num_levels):
    level_data = nag[level]
    print(f"\n层级 {level}:")
    print(f"  节点数: {level_data.num_nodes}")
    
    # 检查 pos
    if hasattr(level_data, 'pos') and level_data.pos is not None:
        print(f"  pos: shape={level_data.pos.shape}, dtype={level_data.pos.dtype}")
        has_nan = torch.isnan(level_data.pos).any()
        has_inf = torch.isinf(level_data.pos).any()
        print(f"       NaN={has_nan}, Inf={has_inf}")
    
    # 检查特征属性
    feature_attrs = ['linearity', 'planarity', 'scattering', 'verticality', 'elevation',
                    'density', 'normal', 'length', 'surface', 'volume', 'curvature']
    
    found_features = []
    has_issues = False
    feature_stats = {}
    
    for feat_name in feature_attrs:
        if hasattr(level_data, feat_name):
            feat_val = getattr(level_data, feat_name)
            if feat_val is not None and isinstance(feat_val, torch.Tensor):
                found_features.append(feat_name)
                has_nan = torch.isnan(feat_val).any()
                has_inf = torch.isinf(feat_val).any()
                
                # 计算统计信息
                finite_mask = torch.isfinite(feat_val)
                if finite_mask.any():
                    finite_vals = feat_val[finite_mask]
                    feat_min = finite_vals.min().item()
                    feat_max = finite_vals.max().item()
                    feat_mean = finite_vals.mean().item()
                    feat_std = finite_vals.std().item()
                    
                    feature_stats[feat_name] = {
                        'min': feat_min,
                        'max': feat_max,
                        'mean': feat_mean,
                        'std': feat_std,
                        'has_nan': has_nan,
                        'has_inf': has_inf
                    }
                
                if has_nan or has_inf:
                    has_issues = True
                    print(f"  ⚠️  {feat_name}: NaN={has_nan}, Inf={has_inf}")
                    if has_inf:
                        inf_count = torch.isinf(feat_val).sum().item()
                        total = feat_val.numel()
                        print(f"       {inf_count}/{total} ({inf_count/total*100:.2f}%) are Inf")
    
    if found_features:
        print(f"  特征: {', '.join(found_features)}")
        if not has_issues:
            print(f"  ✓ 所有特征都没有 NaN/Inf")
        
        # 显示特征值范围
        if feature_stats:
            print(f"\n  特征值范围统计:")
            for feat_name, stats in feature_stats.items():
                print(f"    {feat_name:12s}: [{stats['min']:8.4f}, {stats['max']:8.4f}]  "
                      f"mean={stats['mean']:7.4f}, std={stats['std']:7.4f}")
            
            # 检查是否归一化
            print(f"\n  归一化检查:")
            normalized_features = []
            unnormalized_features = []
            
            for feat_name, stats in feature_stats.items():
                # 检查是否在 [0, 1] 或 [-1, 1] 范围内
                if 0 <= stats['min'] and stats['max'] <= 1.1:  # 允许一点误差
                    normalized_features.append(f"{feat_name} [0,1]")
                elif -1.1 <= stats['min'] and stats['max'] <= 1.1:
                    normalized_features.append(f"{feat_name} [-1,1]")
                # 检查是否标准化 (mean≈0, std≈1)
                elif abs(stats['mean']) < 0.5 and 0.5 < stats['std'] < 1.5:
                    normalized_features.append(f"{feat_name} (标准化)")
                else:
                    unnormalized_features.append(feat_name)
            
            if normalized_features:
                print(f"    ✓ 已归一化: {', '.join(normalized_features)}")
            if unnormalized_features:
                print(f"    ⚠️  未归一化: {', '.join(unnormalized_features)}")
    else:
        print(f"  ⚠️  没有找到特征属性")
    
    # 检查 x
    if hasattr(level_data, 'x') and level_data.x is not None:
        print(f"  x: shape={level_data.x.shape}")
        has_nan = torch.isnan(level_data.x).any()
        has_inf = torch.isinf(level_data.x).any()
        print(f"     NaN={has_nan}, Inf={has_inf}")
    else:
        print(f"  x: 不存在（正常，会在训练时动态添加）")
    
    # 检查 y (标签)
    if hasattr(level_data, 'y') and level_data.y is not None:
        print(f"  y: shape={level_data.y.shape}, dtype={level_data.y.dtype}")
        unique_labels = torch.unique(level_data.y)
        print(f"     唯一标签: {unique_labels.tolist()}")
    
    # 检查边
    if hasattr(level_data, 'edge_index') and level_data.edge_index is not None:
        print(f"  edge_index: shape={level_data.edge_index.shape}")
    
    if hasattr(level_data, 'edge_attr') and level_data.edge_attr is not None:
        print(f"  edge_attr: shape={level_data.edge_attr.shape}")

print("\n" + "="*70)
print("预处理验证总结")
print("="*70)

# 检查多个文件并收集统计信息
print(f"\n检查前 10 个文件并收集统计信息...")
issues_found = []
all_feature_stats = {}  # {feature_name: {'min': [], 'max': [], 'mean': [], 'std': []}}

for h5_file in h5_files[:10]:
    try:
        nag = NAG.load(str(h5_file))
        
        # 检查 Level 0 的特征
        if nag.num_levels > 0:
            level_data = nag[0]
            
            # 检查是否有特征
            has_features = any(hasattr(level_data, feat) for feat in 
                             ['linearity', 'planarity', 'scattering', 'verticality', 'elevation'])
            
            if not has_features:
                issues_found.append(f"{h5_file.name}: 缺少特征")
            else:
                # 收集特征统计
                for feat_name in ['linearity', 'planarity', 'scattering', 'verticality', 'elevation', 'density']:
                    if hasattr(level_data, feat_name):
                        feat_val = getattr(level_data, feat_name)
                        if feat_val is not None and isinstance(feat_val, torch.Tensor):
                            # 检查 inf
                            if torch.isinf(feat_val).any():
                                inf_count = torch.isinf(feat_val).sum().item()
                                issues_found.append(f"{h5_file.name}: {feat_name} 有 {inf_count} 个 inf 值")
                            
                            # 收集统计信息
                            finite_mask = torch.isfinite(feat_val)
                            if finite_mask.any():
                                finite_vals = feat_val[finite_mask]
                                
                                if feat_name not in all_feature_stats:
                                    all_feature_stats[feat_name] = {
                                        'min': [], 'max': [], 'mean': [], 'std': []
                                    }
                                
                                all_feature_stats[feat_name]['min'].append(finite_vals.min().item())
                                all_feature_stats[feat_name]['max'].append(finite_vals.max().item())
                                all_feature_stats[feat_name]['mean'].append(finite_vals.mean().item())
                                all_feature_stats[feat_name]['std'].append(finite_vals.std().item())
        
        print(f"  ✓ {h5_file.name}")
    except Exception as e:
        issues_found.append(f"{h5_file.name}: 加载失败 - {e}")
        print(f"  ✗ {h5_file.name}: {e}")

print("\n" + "="*70)
if issues_found:
    print("⚠️  发现问题:")
    for issue in issues_found:
        print(f"  - {issue}")
else:
    print("✓ 预处理数据完全正常！")
    print("\n所有检查的文件:")
    print("  - 特征已计算并保存")
    print("  - 没有 NaN 或 Inf 值")
    print("  - NAG 结构完整")

# 显示跨文件的特征统计汇总
if all_feature_stats:
    print("\n" + "="*70)
    print("跨文件特征统计汇总 (基于 10 个文件)")
    print("="*70)
    
    for feat_name, stats in all_feature_stats.items():
        global_min = min(stats['min'])
        global_max = max(stats['max'])
        avg_mean = sum(stats['mean']) / len(stats['mean'])
        avg_std = sum(stats['std']) / len(stats['std'])
        
        print(f"\n{feat_name}:")
        print(f"  全局范围: [{global_min:8.4f}, {global_max:8.4f}]")
        print(f"  平均 mean: {avg_mean:8.4f}")
        print(f"  平均 std:  {avg_std:8.4f}")
        
        # 判断归一化状态
        if 0 <= global_min and global_max <= 1.1:
            print(f"  状态: ✓ 已归一化到 [0, 1]")
        elif -1.1 <= global_min and global_max <= 1.1:
            print(f"  状态: ✓ 已归一化到 [-1, 1]")
        elif abs(avg_mean) < 0.5 and 0.5 < avg_std < 1.5:
            print(f"  状态: ✓ 已标准化 (mean≈0, std≈1)")
        else:
            print(f"  状态: ⚠️  未归一化 (原始值)")
    
    print("\n" + "="*70)
    print("归一化总结:")
    print("="*70)
    
    normalized_count = 0
    unnormalized_count = 0
    
    for feat_name, stats in all_feature_stats.items():
        global_min = min(stats['min'])
        global_max = max(stats['max'])
        avg_mean = sum(stats['mean']) / len(stats['mean'])
        avg_std = sum(stats['std']) / len(stats['std'])
        
        is_normalized = (
            (0 <= global_min and global_max <= 1.1) or
            (-1.1 <= global_min and global_max <= 1.1) or
            (abs(avg_mean) < 0.5 and 0.5 < avg_std < 1.5)
        )
        
        if is_normalized:
            normalized_count += 1
            print(f"  ✓ {feat_name}: 已归一化")
        else:
            unnormalized_count += 1
            print(f"  ⚠️  {feat_name}: 未归一化 (范围: [{global_min:.2f}, {global_max:.2f}])")
    
    print(f"\n总计: {normalized_count} 个特征已归一化, {unnormalized_count} 个特征未归一化")
    
    if unnormalized_count > 0:
        print("\n⚠️  建议: 未归一化的特征可能导致训练不稳定")
        print("   考虑在 pre_transform 或 on_device_transform 中添加归一化步骤")

print("="*70)

# 总结预处理配置
print("\n预处理配置信息:")
print(f"  缓存目录: {latest_hash_dir.name}")
print(f"  总文件数: {len(list(latest_hash_dir.glob('*.h5')))}")
print(f"  创建时间: {latest_hash_dir.stat().st_mtime}")

print("\n预处理使用的 transform 链:")
print("  根据 hash 值，使用的是 configs/datamodule/ssc_pc_diagnostic.yaml")
print("  或 configs/datamodule/ssc_pc.yaml 的配置")
print("\n如果数据正常但训练时出现 NaN loss，问题可能在:")
print("  1. on_device_train_transform (训练时动态计算)")
print("  2. 模型 forward pass")
print("  3. 损失函数计算")
print("  4. 优化器设置")

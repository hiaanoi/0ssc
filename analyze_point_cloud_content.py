"""
分析点云的实际内容，看看是否有足够的地面点
"""
import torch
import numpy as np
import h5py
import os

cache_dir = "/root/autodl-tmp/0ssc/data/SSC-PC/ssc_pc/processed/train/204acd2d8f63c66a2f7bd0d88b8a8ddc"
problem_file = "01_Livingroom_29_3_input.h5"
problem_path = os.path.join(cache_dir, problem_file)

print(f"{'='*70}")
print(f"分析点云内容: {problem_file}")
print(f"{'='*70}")

with h5py.File(problem_path, 'r') as f:
    g = f['partition_0']
    pos = torch.from_numpy(g['pos'][:])
    
    # 检查是否有 verticality
    if 'verticality' in g:
        verticality = torch.from_numpy(g['verticality'][:])
        has_verticality = True
    else:
        has_verticality = False
        print("\n⚠️ 注意：这个文件没有 verticality 属性")

print(f"\n点云基本信息:")
print(f"  点数: {pos.shape[0]}")
print(f"  X 范围: [{pos[:, 0].min().item():.6f}, {pos[:, 0].max().item():.6f}]")
print(f"  Y 范围: [{pos[:, 1].min().item():.6f}, {pos[:, 1].max().item():.6f}]")
print(f"  Z 范围: [{pos[:, 2].min().item():.6f}, {pos[:, 2].max().item():.6f}]")

# Z 值分布分析
z = pos[:, 2]
z_min = z.min().item()
z_max = z.max().item()
z_range = z_max - z_min

print(f"\nZ 值分布:")
print(f"  最小值: {z_min:.6f}")
print(f"  最大值: {z_max:.6f}")
print(f"  范围: {z_range:.6f}")

# 按 Z 值分层统计
bins = 10
hist, edges = np.histogram(z.numpy(), bins=bins)
print(f"\nZ 值直方图 (分 {bins} 层):")
for i in range(bins):
    pct = 100 * hist[i] / len(z)
    bar = '█' * int(pct / 2)
    print(f"  [{edges[i]:7.4f}, {edges[i+1]:7.4f}]: {hist[i]:4d} ({pct:5.1f}%) {bar}")

# 分析最低的点
bottom_threshold = z_min + 0.1  # 最低点 + 10cm
bottom_mask = z < bottom_threshold
bottom_count = bottom_mask.sum().item()

print(f"\n最底层点分析 (Z < {bottom_threshold:.4f}):")
print(f"  数量: {bottom_count} / {len(z)} ({100*bottom_count/len(z):.1f}%)")

if bottom_count > 0:
    bottom_pos = pos[bottom_mask]
    print(f"  XY 分布:")
    print(f"    X: [{bottom_pos[:, 0].min().item():.6f}, {bottom_pos[:, 0].max().item():.6f}]")
    print(f"    Y: [{bottom_pos[:, 1].min().item():.6f}, {bottom_pos[:, 1].max().item():.6f}]")
    
    # 检查这些点是否分布在整个 XY 平面上
    x_coverage = (bottom_pos[:, 0].max() - bottom_pos[:, 0].min()) / (pos[:, 0].max() - pos[:, 0].min())
    y_coverage = (bottom_pos[:, 1].max() - bottom_pos[:, 1].min()) / (pos[:, 1].max() - pos[:, 1].min())
    print(f"  XY 覆盖率: X={100*x_coverage:.1f}%, Y={100*y_coverage:.1f}%")
    
    if x_coverage < 0.5 or y_coverage < 0.5:
        print(f"  ⚠️ 最底层的点只覆盖了很小的 XY 区域，可能不是真正的地面")

# 如果有 verticality，分析低 verticality 的点
if has_verticality:
    print(f"\nVerticality 分析:")
    print(f"  范围: [{verticality.min().item():.6f}, {verticality.max().item():.6f}]")
    
    # 低 verticality 的点（水平面）
    low_vert_threshold = 0.1
    low_vert_mask = verticality.squeeze() < low_vert_threshold
    low_vert_count = low_vert_mask.sum().item()
    
    print(f"\n低 verticality 点 (< {low_vert_threshold}):")
    print(f"  数量: {low_vert_count} / {len(verticality)} ({100*low_vert_count/len(verticality):.1f}%)")
    
    if low_vert_count > 0:
        low_vert_pos = pos[low_vert_mask]
        low_vert_z = z[low_vert_mask]
        print(f"  Z 范围: [{low_vert_z.min().item():.6f}, {low_vert_z.max().item():.6f}]")
        
        # 检查低 verticality 点的 Z 分布
        z_std = low_vert_z.std().item()
        print(f"  Z 标准差: {z_std:.6f}")
        
        if z_std > 0.2:
            print(f"  ⚠️ 低 verticality 点的 Z 值差异很大，可能包含多个水平面（地板、天花板、桌面等）")

print(f"\n{'='*70}")
print(f"诊断结论:")
print(f"{'='*70}")

if bottom_count < 100:
    print(f"✗ 最底层点太少 ({bottom_count} 个)，可能没有完整的地面")
elif has_verticality and low_vert_count < 100:
    print(f"✗ 低 verticality 点太少 ({low_vert_count} 个)，可能没有足够的水平面")
else:
    print(f"? 点云中似乎有一些候选地面点，但 RANSAC 仍然拟合失败")
    print(f"  可能的原因:")
    print(f"    1. 地面点分散，不在同一平面上")
    print(f"    2. 有多个水平面（地板 + 天花板 + 家具）干扰")
    print(f"    3. 需要使用 verticality 过滤来排除非地面的水平面")
    print(f"    4. 或者使用 KNN/MLP 模型代替单一平面模型")

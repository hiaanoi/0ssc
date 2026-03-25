"""
扫描所有预处理文件，找出包含异常 elevation 值的文件
"""
import h5py
import numpy as np
import os
from glob import glob
from tqdm import tqdm

cache_dir = "/root/autodl-tmp/0ssc/data/SSC-PC/ssc_pc/processed/train/204acd2d8f63c66a2f7bd0d88b8a8ddc"

if not os.path.exists(cache_dir):
    print(f"缓存目录不存在: {cache_dir}")
    exit(1)

h5_files = sorted(glob(os.path.join(cache_dir, "*.h5")))
print(f"找到 {len(h5_files)} 个 H5 文件\n")

FLOAT16_MAX = 65504.0
problematic_files = []

print("扫描文件中...")
for h5_file in tqdm(h5_files):
    try:
        with h5py.File(h5_file, 'r') as f:
            if 'partition_0' not in f or 'elevation' not in f['partition_0']:
                continue
            
            elevation = f['partition_0']['elevation'][:]
            
            # 检查是否有接近 float16 最大值的数据
            max_val = elevation.max()
            min_val = elevation.min()
            
            # 检查是否有 65504 或接近的值
            count_max = np.sum(elevation >= 65500.0)
            count_min = np.sum(elevation <= -65500.0)
            
            if count_max > 0 or count_min > 0:
                problematic_files.append({
                    'file': os.path.basename(h5_file),
                    'min': min_val,
                    'max': max_val,
                    'count_overflow_pos': count_max,
                    'count_overflow_neg': count_min,
                    'total_points': len(elevation)
                })
    except Exception as e:
        print(f"读取文件出错 {os.path.basename(h5_file)}: {e}")

print(f"\n{'='*70}")
print(f"扫描结果:")
print(f"{'='*70}")
print(f"总文件数: {len(h5_files)}")
print(f"有问题的文件数: {len(problematic_files)}")

if problematic_files:
    print(f"\n包含异常 elevation 值的文件:")
    print(f"{'='*70}")
    
    for info in problematic_files:
        print(f"\n文件: {info['file']}")
        print(f"  Elevation 范围: [{info['min']:.2f}, {info['max']:.2f}]")
        print(f"  >= 65500 的点数: {info['count_overflow_pos']} / {info['total_points']}")
        print(f"  <= -65500 的点数: {info['count_overflow_neg']} / {info['total_points']}")
    
    # 详细检查第一个有问题的文件
    print(f"\n{'='*70}")
    print(f"详细检查第一个有问题的文件:")
    print(f"{'='*70}")
    
    first_problem = problematic_files[0]
    problem_file = os.path.join(cache_dir, first_problem['file'])
    
    with h5py.File(problem_file, 'r') as f:
        pos = f['partition_0']['pos'][:]
        elevation = f['partition_0']['elevation'][:]
        
        print(f"\n文件: {first_problem['file']}")
        print(f"\npos 范围:")
        print(f"  X: [{pos[:, 0].min():.6f}, {pos[:, 0].max():.6f}]")
        print(f"  Y: [{pos[:, 1].min():.6f}, {pos[:, 1].max():.6f}]")
        print(f"  Z: [{pos[:, 2].min():.6f}, {pos[:, 2].max():.6f}]")
        
        print(f"\nelevation 统计:")
        print(f"  范围: [{elevation.min():.6f}, {elevation.max():.6f}]")
        print(f"  均值: {elevation.mean():.6f}")
        print(f"  标准差: {elevation.std():.6f}")
        print(f"  中位数: {np.median(elevation):.6f}")
        
        # 找出异常值的位置
        overflow_mask = (elevation >= 65500.0).squeeze()
        if overflow_mask.any():
            overflow_pos = pos[overflow_mask]
            overflow_elev = elevation[overflow_mask]
            
            print(f"\n异常值分析 (>= 65500):")
            print(f"  数量: {overflow_mask.sum()}")
            print(f"  这些点的 Z 坐标: [{overflow_pos[:, 2].min():.6f}, {overflow_pos[:, 2].max():.6f}]")
            print(f"  前 10 个异常 elevation 值: {overflow_elev[:10].squeeze()}")
            
            # 反推原始 elevation（假设 scale=20）
            scale = 20
            original_elev = overflow_elev * scale
            print(f"\n  反推原始 elevation (×{scale}):")
            print(f"    范围: [{original_elev.min():.2f}, {original_elev.max():.2f}]")
            print(f"    这些值在预处理时被计算出来，然后除以 {scale}")
            print(f"    但因为太大，保存为 float16 时被截断为 65504")

else:
    print("\n✓ 所有文件的 elevation 值都在正常范围内")
    print("\n这很奇怪，因为训练时报告了 240 个 Inf 值...")
    print("可能的原因:")
    print("  1. 问题出现在 on-device transform 阶段")
    print("  2. 数据加载时的某种转换导致的")
    print("  3. 或者是新缓存的问题，而不是旧缓存")

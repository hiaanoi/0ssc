"""
追踪 elevation 计算的完整数据流
找出 65504 是在哪个环节产生的
"""
import torch
import numpy as np
from sklearn.linear_model import RANSACRegressor
import h5py
import os

# 模拟 GroundElevation 的计算过程

def filter_by_z_distance_of_global_min(pos, threshold):
    """过滤：保留距离最低点 threshold 范围内的点"""
    return pos[:, 2] - pos[:, 2].min() < threshold

def single_plane_model(pos, random_state=0, residual_threshold=1e-3):
    """使用 RANSAC 拟合地面平面"""
    xy = pos[:, :2].cpu().numpy()
    z = pos[:, 2].cpu().numpy()
    
    print(f"\n[RANSAC 拟合]")
    print(f"  输入点数: {len(z)}")
    print(f"  Z 范围: [{z.min():.6f}, {z.max():.6f}]")
    
    # Search the ground plane using RANSAC
    ransac = RANSACRegressor(
        random_state=random_state, residual_threshold=residual_threshold).fit(
        xy, z)
    
    print(f"  RANSAC 拟合完成")
    print(f"  平面系数: {ransac.estimator_.coef_}")
    print(f"  平面截距: {ransac.estimator_.intercept_}")
    
    def predict_elevation(pos_query):
        device = pos_query.device
        xy = pos_query[:, :2]
        z = pos_query[:, 2]
        
        # 预测地面高度
        z_ground = torch.from_numpy(ransac.predict(xy.cpu().numpy())).to(device)
        
        print(f"\n[预测 Elevation]")
        print(f"  查询点数: {len(z)}")
        print(f"  实际 Z 范围: [{z.min().item():.6f}, {z.max().item():.6f}]")
        print(f"  预测地面 Z 范围: [{z_ground.min().item():.6f}, {z_ground.max().item():.6f}]")
        
        # 计算 elevation = 实际高度 - 地面高度
        elevation = z - z_ground
        
        print(f"  原始 Elevation 范围: [{elevation.min().item():.6f}, {elevation.max().item():.6f}]")
        
        return elevation
    
    return predict_elevation

# 从旧缓存中读取一个样本数据
cache_dir = "/root/autodl-tmp/0ssc/data/SSC-PC/ssc_pc/processed/train/204acd2d8f63c66a2f7bd0d88b8a8ddc"
h5_files = [f for f in os.listdir(cache_dir) if f.endswith('.h5')]

if not h5_files:
    print("未找到 H5 文件")
    exit(1)

# 读取第一个文件
sample_file = os.path.join(cache_dir, h5_files[0])
print(f"读取样本文件: {sample_file}")

with h5py.File(sample_file, 'r') as f:
    # 读取 Level 0 的数据
    if 'partition_0' not in f:
        print("未找到 partition_0")
        exit(1)
    
    g = f['partition_0']
    
    # 读取位置和已保存的 elevation
    pos = torch.from_numpy(g['pos'][:])
    saved_elevation = torch.from_numpy(g['elevation'][:]) if 'elevation' in g else None
    
    print(f"\n{'='*70}")
    print(f"读取的数据:")
    print(f"{'='*70}")
    print(f"点数: {pos.shape[0]}")
    print(f"pos 范围:")
    print(f"  X: [{pos[:, 0].min().item():.6f}, {pos[:, 0].max().item():.6f}]")
    print(f"  Y: [{pos[:, 1].min().item():.6f}, {pos[:, 1].max().item():.6f}]")
    print(f"  Z: [{pos[:, 2].min().item():.6f}, {pos[:, 2].max().item():.6f}]")
    
    if saved_elevation is not None:
        print(f"\n已保存的 elevation (从 H5 读取):")
        print(f"  范围: [{saved_elevation.min().item():.6f}, {saved_elevation.max().item():.6f}]")
        print(f"  数据类型: {g['elevation'].dtype}")
        
        # 检查是否有 65504 的值
        count_65504 = (saved_elevation.numpy() == 65504.0).sum()
        count_near_65504 = (saved_elevation.numpy() >= 65500.0).sum()
        print(f"  等于 65504 的点数: {count_65504}")
        print(f"  >= 65500 的点数: {count_near_65504}")
        
        if count_near_65504 > 0:
            print(f"\n  ⚠️ 发现接近 float16 最大值的 elevation！")
            print(f"  这些值在保存为 float16 时被截断了")

# 现在模拟 GroundElevation 的计算过程
print(f"\n{'='*70}")
print(f"模拟 GroundElevation 计算过程:")
print(f"{'='*70}")

# 配置参数
z_threshold = 5  # ground_threshold
scale = 20       # ground_scale

print(f"\n配置参数:")
print(f"  z_threshold: {z_threshold}")
print(f"  scale: {scale}")

# Step 1: 过滤地面点
print(f"\n[Step 1: 过滤地面候选点]")
mask = filter_by_z_distance_of_global_min(pos, z_threshold)
pos_trimmed = pos[mask]
print(f"  过滤前点数: {pos.shape[0]}")
print(f"  过滤后点数: {pos_trimmed.shape[0]}")
print(f"  保留比例: {100 * pos_trimmed.shape[0] / pos.shape[0]:.2f}%")

# Step 2: RANSAC 拟合地面平面
print(f"\n[Step 2: RANSAC 拟合地面平面]")
model = single_plane_model(pos_trimmed, random_state=0, residual_threshold=1e-3)

# Step 3: 计算所有点的 elevation
print(f"\n[Step 3: 计算所有点的 elevation]")
elevation = model(pos).view(-1, 1)

# Step 4: 归一化（除以 scale）
print(f"\n[Step 4: 归一化 (除以 scale={scale})]")
elevation_normalized = elevation / scale

print(f"  归一化前 elevation 范围: [{elevation.min().item():.6f}, {elevation.max().item():.6f}]")
print(f"  归一化后 elevation 范围: [{elevation_normalized.min().item():.6f}, {elevation_normalized.max().item():.6f}]")

# Step 5: 模拟保存为 float16
print(f"\n[Step 5: 模拟保存为 float16]")
elevation_float16 = elevation_normalized.half()  # 转换为 float16
elevation_back_to_float32 = elevation_float16.float()  # 再转回 float32

print(f"  转换为 float16 后的范围: [{elevation_float16.min().item():.6f}, {elevation_float16.max().item():.6f}]")
print(f"  转回 float32 后的范围: [{elevation_back_to_float32.min().item():.6f}, {elevation_back_to_float32.max().item():.6f}]")

# 检查是否有值被截断为 65504
count_65504 = (elevation_back_to_float32.numpy() == 65504.0).sum()
count_inf = torch.isinf(elevation_back_to_float32).sum().item()

print(f"\n  等于 65504 的点数: {count_65504}")
print(f"  等于 Inf 的点数: {count_inf}")

if count_65504 > 0:
    print(f"\n  ⚠️ 发现 {count_65504} 个值被截断为 65504！")
    print(f"  这是因为原始值超过了 float16 的最大值 (65504)")
    
    # 找出哪些点被截断了
    truncated_mask = (elevation_back_to_float32.numpy() == 65504.0).squeeze()
    original_values = elevation_normalized[truncated_mask]
    
    print(f"\n  被截断的点的原始值 (归一化后):")
    print(f"    范围: [{original_values.min().item():.6f}, {original_values.max().item():.6f}]")
    print(f"    前 10 个值: {original_values[:10].numpy()}")
    
    # 反推原始 elevation（未归一化）
    original_elevation = original_values * scale
    print(f"\n  被截断的点的原始 elevation (未归一化):")
    print(f"    范围: [{original_elevation.min().item():.6f}, {original_elevation.max().item():.6f}]")

# 总结
print(f"\n{'='*70}")
print(f"总结:")
print(f"{'='*70}")
print(f"1. 原始 elevation 计算正常，范围: [{elevation.min().item():.2f}, {elevation.max().item():.2f}]")
print(f"2. 归一化后 (÷{scale}): [{elevation_normalized.min().item():.2f}, {elevation_normalized.max().item():.2f}]")
print(f"3. 转换为 float16 时，超过 65504 的值被截断")
print(f"4. 这导致训练时加载的数据中有 {count_65504} 个 65504 值")
print(f"\n解决方案:")
print(f"  方案 1: 增大 ground_scale (当前 {scale}) 到更大的值，使归一化后的值 < 65504")
print(f"  方案 2: 修改 save_fp_dtype 从 torch.half 改为 torch.float")

# 计算推荐的 ground_scale
max_abs_elevation = max(abs(elevation.min().item()), abs(elevation.max().item()))
required_scale = max_abs_elevation / 65000  # 留一些安全边界
recommended_scale = int(np.ceil(required_scale / 10) * 10)  # 向上取整到 10 的倍数

print(f"\n推荐的 ground_scale: {recommended_scale} (当前: {scale})")

"""
测试修复后的 RANSAC 参数是否能正确拟合地面
"""
import torch
import numpy as np
from sklearn.linear_model import RANSACRegressor
import h5py
import os

def filter_by_z_distance_of_global_min(pos, threshold):
    return pos[:, 2] - pos[:, 2].min() < threshold

def single_plane_model_with_threshold(pos, random_state=0, residual_threshold=0.05):
    """使用修复后的 residual_threshold"""
    xy = pos[:, :2].cpu().numpy()
    z = pos[:, 2].cpu().numpy()
    
    print(f"\n[RANSAC 拟合 - residual_threshold={residual_threshold}]")
    print(f"  输入点数: {len(z)}")
    
    ransac = RANSACRegressor(
        random_state=random_state, residual_threshold=residual_threshold).fit(xy, z)
    
    a, b = ransac.estimator_.coef_
    c = ransac.estimator_.intercept_
    
    print(f"  拟合平面: z = {a:.6f}*x + {b:.6f}*y + {c:.6f}")
    print(f"  内点数: {ransac.inlier_mask_.sum()} / {len(z)} ({100*ransac.inlier_mask_.sum()/len(z):.1f}%)")
    
    # 检查平面倾斜度
    normal = np.array([a, b, -1])
    normal = normal / np.linalg.norm(normal)
    angle = np.arccos(abs(normal[2])) * 180 / np.pi
    print(f"  平面倾斜角: {angle:.2f}°")
    
    def predict_elevation(pos_query):
        device = pos_query.device
        xy = pos_query[:, :2]
        z = pos_query[:, 2]
        z_ground = torch.from_numpy(ransac.predict(xy.cpu().numpy())).to(device)
        elevation = z - z_ground
        
        print(f"\n[Elevation 计算]")
        print(f"  预测地面 Z 范围: [{z_ground.min().item():.6f}, {z_ground.max().item():.6f}]")
        print(f"  Elevation 范围: [{elevation.min().item():.6f}, {elevation.max().item():.6f}]")
        
        return elevation
    
    return predict_elevation

# 读取问题文件
cache_dir = "/root/autodl-tmp/0ssc/data/SSC-PC/ssc_pc/processed/train/204acd2d8f63c66a2f7bd0d88b8a8ddc"
problem_file = "01_Livingroom_29_3_input.h5"
problem_path = os.path.join(cache_dir, problem_file)

print(f"{'='*70}")
print(f"测试文件: {problem_file}")
print(f"{'='*70}")

with h5py.File(problem_path, 'r') as f:
    pos = torch.from_numpy(f['partition_0']['pos'][:])

print(f"\n点云信息:")
print(f"  点数: {pos.shape[0]}")
print(f"  Z 范围: [{pos[:, 2].min().item():.6f}, {pos[:, 2].max().item():.6f}]")

# 过滤地面候选点
z_threshold = 5
mask = filter_by_z_distance_of_global_min(pos, z_threshold)
pos_trimmed = pos[mask]
print(f"\n过滤后: {pos_trimmed.shape[0]} 点")

# 对比两种参数
print(f"\n{'='*70}")
print(f"对比: 旧参数 vs 新参数")
print(f"{'='*70}")

# 旧参数 (默认)
print(f"\n【旧参数: residual_threshold=0.001】")
model_old = single_plane_model_with_threshold(pos_trimmed, residual_threshold=0.001)
elevation_old = model_old(pos)

# 新参数 (修复后)
print(f"\n【新参数: residual_threshold=0.05】")
model_new = single_plane_model_with_threshold(pos_trimmed, residual_threshold=0.05)
elevation_new = model_new(pos)

# 归一化并转换为 float16
scale = 20

print(f"\n{'='*70}")
print(f"归一化并转换为 float16:")
print(f"{'='*70}")

# 旧参数结果
elevation_old_norm = elevation_old / scale
elevation_old_fp16 = elevation_old_norm.half()
inf_count_old = torch.isinf(elevation_old_fp16).sum().item()

print(f"\n旧参数:")
print(f"  归一化后范围: [{elevation_old_norm.min().item():.2f}, {elevation_old_norm.max().item():.2f}]")
print(f"  Float16 Inf 数量: {inf_count_old}")

# 新参数结果
elevation_new_norm = elevation_new / scale
elevation_new_fp16 = elevation_new_norm.half()
inf_count_new = torch.isinf(elevation_new_fp16).sum().item()

print(f"\n新参数:")
print(f"  归一化后范围: [{elevation_new_norm.min().item():.2f}, {elevation_new_norm.max().item():.2f}]")
print(f"  Float16 Inf 数量: {inf_count_new}")

print(f"\n{'='*70}")
if inf_count_new == 0:
    print(f"✓ 修复成功！新参数没有产生 Inf 值")
else:
    print(f"✗ 仍有问题：新参数产生了 {inf_count_new} 个 Inf 值")
    print(f"  可能需要进一步调整 residual_threshold 或使用其他方法")

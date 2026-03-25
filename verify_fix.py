"""
验证新的 GroundElevation 配置是否能解决 inf 问题
模拟完整的预处理流程
"""
import torch
import numpy as np
from sklearn.linear_model import RANSACRegressor
import h5py
import os
import sys

# 添加项目路径
sys.path.insert(0, '/root/autodl-tmp/0ssc')

from src.transforms.point import GroundElevation, PointFeatures
from src.data import Data

def filter_by_z_distance_of_global_min(pos, threshold):
    return pos[:, 2] - pos[:, 2].min() < threshold

def filter_by_verticality(verticality, threshold):
    return verticality.squeeze() < threshold

def single_plane_model(pos, random_state=0, residual_threshold=0.05):
    """使用新参数的 RANSAC"""
    xy = pos[:, :2].cpu().numpy()
    z = pos[:, 2].cpu().numpy()
    
    ransac = RANSACRegressor(
        random_state=random_state, residual_threshold=residual_threshold).fit(xy, z)
    
    def predict_elevation(pos_query):
        device = pos_query.device
        xy = pos_query[:, :2]
        z = pos_query[:, 2]
        z_ground = torch.from_numpy(ransac.predict(xy.cpu().numpy())).to(device)
        elevation = z - z_ground
        return elevation
    
    return predict_elevation

# 读取一个有问题的文件
cache_dir = "/root/autodl-tmp/0ssc/data/SSC-PC/ssc_pc/processed/train/204acd2d8f63c66a2f7bd0d88b8a8ddc"
problem_file = "01_Livingroom_29_3_input.h5"
problem_path = os.path.join(cache_dir, problem_file)

print(f"{'='*70}")
print(f"验证新配置是否能解决 inf 问题")
print(f"{'='*70}")
print(f"\n测试文件: {problem_file}")

with h5py.File(problem_path, 'r') as f:
    pos = torch.from_numpy(f['partition_0']['pos'][:])
    verticality = torch.from_numpy(f['partition_0']['verticality'][:])

print(f"\n点云信息:")
print(f"  点数: {pos.shape[0]}")
print(f"  Z 范围: [{pos[:, 2].min().item():.6f}, {pos[:, 2].max().item():.6f}]")

# 新配置参数
z_threshold = 5
verticality_threshold = 0.4
scale = 20
residual_threshold = 0.05

print(f"\n新配置参数:")
print(f"  z_threshold: {z_threshold}")
print(f"  verticality_threshold: {verticality_threshold}")
print(f"  scale: {scale}")
print(f"  residual_threshold: {residual_threshold}")

# 模拟 GroundElevation 的处理流程
print(f"\n{'='*70}")
print(f"模拟 GroundElevation 处理:")
print(f"{'='*70}")

# Step 1: 过滤地面候选点
mask = torch.ones(pos.shape[0], dtype=torch.bool)

# z_threshold 过滤
if z_threshold is not None:
    mask = mask & filter_by_z_distance_of_global_min(pos, z_threshold)
    print(f"\n[Step 1] z_threshold 过滤:")
    print(f"  过滤后: {mask.sum().item()} / {pos.shape[0]} 点")

# verticality_threshold 过滤
if verticality_threshold is not None:
    mask = mask & filter_by_verticality(verticality, verticality_threshold)
    print(f"\n[Step 2] verticality_threshold 过滤:")
    print(f"  过滤后: {mask.sum().item()} / {pos.shape[0]} 点")

pos_trimmed = pos[mask]

if pos_trimmed.shape[0] < 10:
    print(f"\n❌ 错误：过滤后的点太少 ({pos_trimmed.shape[0]} 个)")
    print(f"   无法进行 RANSAC 拟合")
    print(f"   建议：调整 z_threshold 或 verticality_threshold")
    sys.exit(1)

print(f"\n过滤后点的 Z 范围: [{pos_trimmed[:, 2].min().item():.6f}, {pos_trimmed[:, 2].max().item():.6f}]")

# Step 3: RANSAC 拟合
print(f"\n[Step 3] RANSAC 拟合:")
model = single_plane_model(pos_trimmed, random_state=0, residual_threshold=residual_threshold)

# Step 4: 计算 elevation
print(f"\n[Step 4] 计算 elevation:")
elevation = model(pos).view(-1, 1)
print(f"  原始 elevation 范围: [{elevation.min().item():.6f}, {elevation.max().item():.6f}]")

# Step 5: 归一化
print(f"\n[Step 5] 归一化 (÷{scale}):")
elevation_normalized = elevation / scale
print(f"  归一化后范围: [{elevation_normalized.min().item():.6f}, {elevation_normalized.max().item():.6f}]")

# Step 6: 转换为 float16
print(f"\n[Step 6] 转换为 float16:")
elevation_fp16 = elevation_normalized.half()
inf_count = torch.isinf(elevation_fp16).sum().item()
nan_count = torch.isnan(elevation_fp16).sum().item()

print(f"  Float16 范围: [{elevation_fp16.min().item():.6f}, {elevation_fp16.max().item():.6f}]")
print(f"  Inf 数量: {inf_count}")
print(f"  NaN 数量: {nan_count}")

# 验证结果
print(f"\n{'='*70}")
print(f"验证结果:")
print(f"{'='*70}")

if inf_count == 0 and nan_count == 0:
    print(f"✅ 成功！新配置完全消除了 inf 和 NaN 值")
    print(f"\n可以安全地删除旧缓存并重新预处理：")
    print(f"  rm -rf /root/autodl-tmp/0ssc/data/SSC-PC/ssc_pc/processed/train/204acd2d8f63c66a2f7bd0d88b8a8ddc")
    print(f"  rm -rf /root/autodl-tmp/0ssc/data/SSC-PC/ssc_pc/processed/train/b8832ccca53c69da39accf85741634b2")
    print(f"  rm -rf /root/autodl-tmp/0ssc/data/SSC-PC/ssc_pc/processed/test/204acd2d8f63c66a2f7bd0d88b8a8ddc")
    print(f"  rm -rf /root/autodl-tmp/0ssc/data/SSC-PC/ssc_pc/processed/test/b8832ccca53c69da39accf85741634b2")
    print(f"\n然后运行训练：")
    print(f"  python src/train.py experiment=nag_spt_cas_ssc_pc")
    sys.exit(0)
elif inf_count > 0:
    print(f"❌ 失败：仍有 {inf_count} 个 inf 值")
    print(f"\n需要进一步调整参数：")
    print(f"  - 增大 ground_scale (当前 {scale})")
    print(f"  - 或调整 verticality_threshold (当前 {verticality_threshold})")
    print(f"  - 或调整 residual_threshold (当前 {residual_threshold})")
    sys.exit(1)
else:
    print(f"❌ 失败：有 {nan_count} 个 NaN 值")
    sys.exit(1)

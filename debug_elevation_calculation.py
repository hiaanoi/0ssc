"""
深入分析为什么某些 input 文件会产生极大的 elevation 值
重现 GroundElevation 的计算过程
"""
import torch
import numpy as np
from sklearn.linear_model import RANSACRegressor
import h5py
import os

def filter_by_z_distance_of_global_min(pos, threshold):
    """过滤：保留距离最低点 threshold 范围内的点"""
    return pos[:, 2] - pos[:, 2].min() < threshold

def single_plane_model_debug(pos, random_state=0, residual_threshold=1e-3):
    """RANSAC 拟合地面平面 - 带调试信息"""
    xy = pos[:, :2].cpu().numpy()
    z = pos[:, 2].cpu().numpy()
    
    print(f"\n[RANSAC 拟合地面平面]")
    print(f"  输入点数: {len(z)}")
    print(f"  XY 范围: X[{xy[:, 0].min():.6f}, {xy[:, 0].max():.6f}], Y[{xy[:, 1].min():.6f}, {xy[:, 1].max():.6f}]")
    print(f"  Z 范围: [{z.min():.6f}, {z.max():.6f}]")
    
    # RANSAC 拟合
    ransac = RANSACRegressor(
        random_state=random_state, residual_threshold=residual_threshold).fit(xy, z)
    
    # 拟合的平面方程: z = a*x + b*y + c
    a, b = ransac.estimator_.coef_
    c = ransac.estimator_.intercept_
    
    print(f"  拟合平面方程: z = {a:.6f}*x + {b:.6f}*y + {c:.6f}")
    print(f"  内点数量: {ransac.inlier_mask_.sum()} / {len(z)}")
    
    # 检查平面的倾斜程度
    normal = np.array([a, b, -1])
    normal = normal / np.linalg.norm(normal)
    angle_with_vertical = np.arccos(abs(normal[2])) * 180 / np.pi
    print(f"  平面与水平面的夹角: {angle_with_vertical:.2f}°")
    
    if angle_with_vertical > 30:
        print(f"  ⚠️ 警告：平面倾斜角度过大！可能拟合错误")
    
    def predict_elevation(pos_query):
        device = pos_query.device
        xy = pos_query[:, :2]
        z = pos_query[:, 2]
        
        # 预测地面高度
        z_ground = torch.from_numpy(ransac.predict(xy.cpu().numpy())).to(device)
        
        # 计算 elevation
        elevation = z - z_ground
        
        print(f"\n[计算 Elevation]")
        print(f"  查询点数: {len(z)}")
        print(f"  实际 Z 范围: [{z.min().item():.6f}, {z.max().item():.6f}]")
        print(f"  预测地面 Z 范围: [{z_ground.min().item():.6f}, {z_ground.max().item():.6f}]")
        print(f"  原始 Elevation 范围: [{elevation.min().item():.6f}, {elevation.max().item():.6f}]")
        
        # 检查是否有异常大的值
        if elevation.max().item() > 1000 or elevation.min().item() < -1000:
            print(f"  ⚠️ 警告：检测到异常大的 elevation 值！")
            
            # 找出异常点
            abnormal_mask = (elevation.abs() > 100).squeeze()
            if abnormal_mask.any():
                abnormal_pos = pos_query[abnormal_mask]
                abnormal_z = z[abnormal_mask]
                abnormal_z_ground = z_ground[abnormal_mask]
                abnormal_elev = elevation[abnormal_mask]
                
                print(f"\n  异常点分析 (|elevation| > 100):")
                print(f"    数量: {abnormal_mask.sum().item()}")
                print(f"    XY 范围: X[{abnormal_pos[:, 0].min().item():.6f}, {abnormal_pos[:, 0].max().item():.6f}]")
                print(f"               Y[{abnormal_pos[:, 1].min().item():.6f}, {abnormal_pos[:, 1].max().item():.6f}]")
                print(f"    实际 Z: [{abnormal_z.min().item():.6f}, {abnormal_z.max().item():.6f}]")
                print(f"    预测地面 Z: [{abnormal_z_ground.min().item():.6f}, {abnormal_z_ground.max().item():.6f}]")
                print(f"    Elevation: [{abnormal_elev.min().item():.6f}, {abnormal_elev.max().item():.6f}]")
                
                # 分析：为什么预测的地面 Z 会这么大/小？
                print(f"\n  问题分析:")
                print(f"    如果预测的地面 Z 远超实际点云范围，说明 RANSAC 拟合的平面")
                print(f"    在这些 XY 位置外推时产生了极端值。")
                print(f"    这通常发生在：")
                print(f"      1. 平面倾斜角度大（斜坡）")
                print(f"      2. 查询点的 XY 坐标远离训练点的 XY 范围")
                print(f"      3. RANSAC 拟合的点太少或质量差")
        
        return elevation
    
    return predict_elevation

# 读取一个有问题的文件
cache_dir = "/root/autodl-tmp/0ssc/data/SSC-PC/ssc_pc/processed/train/204acd2d8f63c66a2f7bd0d88b8a8ddc"
problem_file = "01_Livingroom_29_3_input.h5"
problem_path = os.path.join(cache_dir, problem_file)

print(f"{'='*70}")
print(f"分析文件: {problem_file}")
print(f"{'='*70}")

with h5py.File(problem_path, 'r') as f:
    g = f['partition_0']
    pos = torch.from_numpy(g['pos'][:])
    
    print(f"\n原始点云信息:")
    print(f"  点数: {pos.shape[0]}")
    print(f"  X 范围: [{pos[:, 0].min().item():.6f}, {pos[:, 0].max().item():.6f}]")
    print(f"  Y 范围: [{pos[:, 1].min().item():.6f}, {pos[:, 1].max().item():.6f}]")
    print(f"  Z 范围: [{pos[:, 2].min().item():.6f}, {pos[:, 2].max().item():.6f}]")

# 模拟 GroundElevation 的计算过程
z_threshold = 5  # 配置中的 ground_threshold
scale = 20       # 配置中的 ground_scale

print(f"\n{'='*70}")
print(f"模拟 GroundElevation 计算:")
print(f"{'='*70}")
print(f"配置: z_threshold={z_threshold}, scale={scale}")

# Step 1: 过滤地面候选点
print(f"\n[Step 1: 过滤地面候选点]")
mask = filter_by_z_distance_of_global_min(pos, z_threshold)
pos_trimmed = pos[mask]

print(f"  过滤前: {pos.shape[0]} 点")
print(f"  过滤后: {pos_trimmed.shape[0]} 点 ({100*pos_trimmed.shape[0]/pos.shape[0]:.1f}%)")
print(f"  过滤后 Z 范围: [{pos_trimmed[:, 2].min().item():.6f}, {pos_trimmed[:, 2].max().item():.6f}]")

if pos_trimmed.shape[0] < 10:
    print(f"  ⚠️ 警告：过滤后的点太少，RANSAC 可能无法正确拟合！")

# Step 2: RANSAC 拟合
print(f"\n[Step 2: RANSAC 拟合]")
model = single_plane_model_debug(pos_trimmed, random_state=0, residual_threshold=1e-3)

# Step 3: 计算所有点的 elevation
print(f"\n[Step 3: 对所有点计算 elevation]")
elevation = model(pos).view(-1, 1)

# Step 4: 归一化
print(f"\n[Step 4: 归一化 (÷{scale})]")
elevation_normalized = elevation / scale
print(f"  归一化后范围: [{elevation_normalized.min().item():.6f}, {elevation_normalized.max().item():.6f}]")

# Step 5: 转换为 float16
print(f"\n[Step 5: 转换为 float16]")
elevation_fp16 = elevation_normalized.half()
print(f"  Float16 范围: [{elevation_fp16.min().item():.6f}, {elevation_fp16.max().item():.6f}]")

# 检查 inf
inf_count = torch.isinf(elevation_fp16).sum().item()
print(f"  Inf 数量: {inf_count}")

if inf_count > 0:
    print(f"\n  ⚠️ 发现 {inf_count} 个 Inf 值！")
    print(f"  这些值在归一化前超过了 float16 的最大值 (65504)")
    
    inf_mask = torch.isinf(elevation_fp16).squeeze()
    original_values = elevation_normalized[inf_mask]
    print(f"  导致 Inf 的归一化值范围: [{original_values.min().item():.2f}, {original_values.max().item():.2f}]")
    print(f"  对应的原始 elevation: [{(original_values * scale).min().item():.2f}, {(original_values * scale).max().item():.2f}]")

print(f"\n{'='*70}")
print(f"结论:")
print(f"{'='*70}")
print(f"问题的根源在于 RANSAC 拟合的平面在某些 XY 位置外推时")
print(f"产生了极端的地面高度预测值，导致 elevation 计算结果异常大。")
print(f"\n可能的原因:")
print(f"  1. 点云中没有足够的地面点（被过滤掉了）")
print(f"  2. RANSAC 拟合到了错误的平面（如墙面、天花板）")
print(f"  3. 平面倾斜角度过大，外推时产生极值")
print(f"  4. 查询点的 XY 坐标超出了训练点的范围")

"""
测试添加 verticality 过滤后的 RANSAC 拟合效果
"""
import torch
import numpy as np
from sklearn.linear_model import RANSACRegressor
import h5py
import os

def filter_by_z_distance_of_global_min(pos, threshold):
    return pos[:, 2] - pos[:, 2].min() < threshold

def filter_by_verticality(verticality, threshold):
    return verticality.squeeze() < threshold

def single_plane_model_with_threshold(pos, random_state=0, residual_threshold=0.05):
    xy = pos[:, :2].cpu().numpy()
    z = pos[:, 2].cpu().numpy()
    
    print(f"\n[RANSAC 拟合]")
    print(f"  输入点数: {len(z)}")
    print(f"  Z 范围: [{z.min():.6f}, {z.max():.6f}]")
    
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
    
    if angle > 30:
        print(f"  ⚠️ 警告：平面倾斜角度过大")
    elif angle < 10:
        print(f"  ✓ 平面接近水平")
    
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
    verticality = torch.from_numpy(f['partition_0']['verticality'][:])

print(f"\n点云信息:")
print(f"  点数: {pos.shape[0]}")
print(f"  Z 范围: [{pos[:, 2].min().item():.6f}, {pos[:, 2].max().item():.6f}]")
print(f"  Verticality 范围: [{verticality.min().item():.6f}, {verticality.max().item():.6f}]")

# 配置参数
z_threshold = 5
verticality_threshold = 0.4
scale = 20
residual_threshold = 0.05

print(f"\n{'='*70}")
print(f"测试三种过滤策略:")
print(f"{'='*70}")

# 策略 1: 只用 z_threshold (旧方法)
print(f"\n【策略 1: 只用 z_threshold={z_threshold}】")
mask1 = filter_by_z_distance_of_global_min(pos, z_threshold)
pos_trimmed1 = pos[mask1]
print(f"过滤后: {pos_trimmed1.shape[0]} 点 ({100*pos_trimmed1.shape[0]/pos.shape[0]:.1f}%)")

if pos_trimmed1.shape[0] >= 10:
    model1 = single_plane_model_with_threshold(pos_trimmed1, residual_threshold=residual_threshold)
    elevation1 = model1(pos)
    elevation1_norm = elevation1 / scale
    elevation1_fp16 = elevation1_norm.half()
    inf_count1 = torch.isinf(elevation1_fp16).sum().item()
    print(f"\n结果:")
    print(f"  归一化后范围: [{elevation1_norm.min().item():.2f}, {elevation1_norm.max().item():.2f}]")
    print(f"  Float16 Inf 数量: {inf_count1}")
else:
    print(f"  ✗ 过滤后点数太少，无法拟合")

# 策略 2: z_threshold + verticality_threshold (新方法)
print(f"\n【策略 2: z_threshold={z_threshold} + verticality_threshold={verticality_threshold}】")
mask2 = filter_by_z_distance_of_global_min(pos, z_threshold) & filter_by_verticality(verticality, verticality_threshold)
pos_trimmed2 = pos[mask2]
print(f"过滤后: {pos_trimmed2.shape[0]} 点 ({100*pos_trimmed2.shape[0]/pos.shape[0]:.1f}%)")

if pos_trimmed2.shape[0] >= 10:
    # 显示过滤后的 Z 分布
    z_trimmed = pos_trimmed2[:, 2]
    print(f"  过滤后 Z 范围: [{z_trimmed.min().item():.6f}, {z_trimmed.max().item():.6f}]")
    print(f"  过滤后 Z 标准差: {z_trimmed.std().item():.6f}")
    
    model2 = single_plane_model_with_threshold(pos_trimmed2, residual_threshold=residual_threshold)
    elevation2 = model2(pos)
    elevation2_norm = elevation2 / scale
    elevation2_fp16 = elevation2_norm.half()
    inf_count2 = torch.isinf(elevation2_fp16).sum().item()
    print(f"\n结果:")
    print(f"  归一化后范围: [{elevation2_norm.min().item():.2f}, {elevation2_norm.max().item():.2f}]")
    print(f"  Float16 Inf 数量: {inf_count2}")
else:
    print(f"  ✗ 过滤后点数太少，无法拟合")
    print(f"  这个点云可能确实没有足够的地面点")
    print(f"  建议：对于这种情况，可以考虑:")
    print(f"    1. 使用更宽松的 verticality_threshold")
    print(f"    2. 或者使用 KNN/MLP 模型代替 RANSAC")
    print(f"    3. 或者在缺少地面时设置 elevation=0")

print(f"\n{'='*70}")
print(f"总结:")
print(f"{'='*70}")
if pos_trimmed2.shape[0] >= 10:
    print(f"✓ 添加 verticality 过滤后，RANSAC 可以拟合")
    if inf_count2 == 0:
        print(f"✓ 没有产生 Inf 值")
    else:
        print(f"✗ 仍有 {inf_count2} 个 Inf 值")
else:
    print(f"✗ 这个点云没有足够的地面点")
    print(f"  但这可能是个别情况，大多数点云应该有地面")

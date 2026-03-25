"""
验证新配置对所有 36 个有问题的文件是否都能消除 inf 值
"""
import torch
import numpy as np
from sklearn.linear_model import RANSACRegressor
import h5py
import os
import sys
from glob import glob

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

def test_file(filepath, z_threshold=5, verticality_threshold=0.4, scale=20, residual_threshold=0.05):
    """测试单个文件"""
    filename = os.path.basename(filepath)
    
    try:
        with h5py.File(filepath, 'r') as f:
            if 'partition_0' not in f:
                return None, "No partition_0"
            
            g = f['partition_0']
            
            if 'pos' not in g or 'verticality' not in g:
                return None, "Missing pos or verticality"
            
            pos = torch.from_numpy(g['pos'][:])
            verticality = torch.from_numpy(g['verticality'][:])
        
        # 过滤地面候选点
        mask = torch.ones(pos.shape[0], dtype=torch.bool)
        
        if z_threshold is not None:
            mask = mask & filter_by_z_distance_of_global_min(pos, z_threshold)
        
        if verticality_threshold is not None:
            mask = mask & filter_by_verticality(verticality, verticality_threshold)
        
        pos_trimmed = pos[mask]
        
        if pos_trimmed.shape[0] < 10:
            return False, f"Too few points after filtering: {pos_trimmed.shape[0]}"
        
        # RANSAC 拟合
        model = single_plane_model(pos_trimmed, random_state=0, residual_threshold=residual_threshold)
        
        # 计算 elevation
        elevation = model(pos).view(-1, 1)
        
        # 归一化
        elevation_normalized = elevation / scale
        
        # 转换为 float16
        elevation_fp16 = elevation_normalized.half()
        
        inf_count = torch.isinf(elevation_fp16).sum().item()
        nan_count = torch.isnan(elevation_fp16).sum().item()
        
        if inf_count > 0 or nan_count > 0:
            return False, f"inf={inf_count}, nan={nan_count}"
        
        return True, "OK"
        
    except Exception as e:
        return None, f"Error: {str(e)}"

# 从之前的扫描结果，我们知道这 36 个文件有问题
problematic_files = [
    "01_Livingroom_29_3_input.h5",
    "01_Office_02_1_input.h5",
    "01_Office_06_3_input.h5",
    "01_Office_19_4_input.h5",
    "02_Livingroom_01_3_input.h5",
    "02_Livingroom_02_2_input.h5",
    "02_Livingroom_03_3_input.h5",
    "02_Livingroom_07_2_input.h5",
    "02_Livingroom_09_4_input.h5",
    "02_Livingroom_10_2_input.h5",
    "02_Livingroom_16_1_input.h5",
    "02_Livingroom_26_4_input.h5",
    "02_Livingroom_39_1_input.h5",
    "02_Livingroom_39_3_input.h5",
    "02_Livingroom_49_1_input.h5",
    "02_Livingroom_49_4_input.h5",
    "03_Office_00_5_input.h5",
    "03_Office_02_3_input.h5",
    "03_Office_09_3_input.h5",
    "03_Office_10_1_input.h5",
    "03_Office_14_5_input.h5",
    "03_Office_14_6_input.h5",
    "03_Office_18_3_input.h5",
    "03_Office_26_4_input.h5",
    "03_Office_27_3_input.h5",
    "03_Office_27_4_input.h5",
    "04_Office_14_4_input.h5",
    "05_Bedroom_17_3_input.h5",
    "05_Bedroom_22_5_input.h5",
    "05_Bedroom_27_4_input.h5",
    "05_Bedroom_34_5_input.h5",
    "05_Bedroom_47_5_input.h5",
    "05_Bedroom_49_1_input.h5",
    "05_Bedroom_49_2_input.h5",
    "06_Bedroom_07_2_input.h5",
    "08_Bedroom_31_3_input.h5",
]

cache_dir = "/root/autodl-tmp/0ssc/data/SSC-PC/ssc_pc/processed/train/204acd2d8f63c66a2f7bd0d88b8a8ddc"

print(f"{'='*70}")
print(f"验证新配置对所有有问题的文件")
print(f"{'='*70}")
print(f"\n配置参数:")
print(f"  z_threshold: 5")
print(f"  verticality_threshold: 0.4")
print(f"  scale: 20")
print(f"  residual_threshold: 0.05")
print(f"\n测试 {len(problematic_files)} 个文件...")
print(f"{'='*70}\n")

success_count = 0
fail_count = 0
skip_count = 0
failed_files = []

for i, filename in enumerate(problematic_files, 1):
    filepath = os.path.join(cache_dir, filename)
    
    if not os.path.exists(filepath):
        print(f"[{i:2d}/{len(problematic_files)}] ⚠️  {filename}: File not found")
        skip_count += 1
        continue
    
    result, message = test_file(filepath)
    
    if result is True:
        print(f"[{i:2d}/{len(problematic_files)}] ✅ {filename}: {message}")
        success_count += 1
    elif result is False:
        print(f"[{i:2d}/{len(problematic_files)}] ❌ {filename}: {message}")
        fail_count += 1
        failed_files.append((filename, message))
    else:
        print(f"[{i:2d}/{len(problematic_files)}] ⚠️  {filename}: {message}")
        skip_count += 1

print(f"\n{'='*70}")
print(f"验证结果汇总:")
print(f"{'='*70}")
print(f"  成功: {success_count} / {len(problematic_files)}")
print(f"  失败: {fail_count} / {len(problematic_files)}")
print(f"  跳过: {skip_count} / {len(problematic_files)}")

if fail_count > 0:
    print(f"\n失败的文件:")
    for filename, message in failed_files:
        print(f"  - {filename}: {message}")
    print(f"\n❌ 新配置未能完全解决问题")
    print(f"   需要进一步调整参数")
    sys.exit(1)
elif success_count == len(problematic_files):
    print(f"\n✅ 完美！新配置成功解决了所有 {len(problematic_files)} 个文件的 inf 问题")
    print(f"\n可以安全地删除旧缓存并重新预处理：")
    print(f"\n删除命令:")
    print(f"  rm -rf /root/autodl-tmp/0ssc/data/SSC-PC/ssc_pc/processed/train/204acd2d8f63c66a2f7bd0d88b8a8ddc")
    print(f"  rm -rf /root/autodl-tmp/0ssc/data/SSC-PC/ssc_pc/processed/train/b8832ccca53c69da39accf85741634b2")
    print(f"  rm -rf /root/autodl-tmp/0ssc/data/SSC-PC/ssc_pc/processed/test/204acd2d8f63c66a2f7bd0d88b8a8ddc")
    print(f"  rm -rf /root/autodl-tmp/0ssc/data/SSC-PC/ssc_pc/processed/test/b8832ccca53c69da39accf85741634b2")
    print(f"\n或一次性删除:")
    print(f"  rm -rf /root/autodl-tmp/0ssc/data/SSC-PC/ssc_pc/processed")
    print(f"\n然后运行训练（会自动重新预处理）:")
    print(f"  python src/train.py experiment=nag_spt_cas_ssc_pc")
    sys.exit(0)
else:
    print(f"\n⚠️  部分文件被跳过")
    sys.exit(0)

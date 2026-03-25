#!/usr/bin/env python
"""
简化版测试：直接测试数据读取功能，不依赖完整的src模块
"""

import os
import numpy as np
import torch
import yaml

def test_data_files():
    """测试数据文件是否存在且格式正确"""
    print("=" * 60)
    print("SSC-PC 数据文件测试")
    print("=" * 60)
    
    data_root = "/root/autodl-tmp/0ssc/data/SSC-PC"
    
    # 1. 检查YAML文件
    print("\n1. 检查YAML数据库文件")
    train_yaml = os.path.join(data_root, "train_database.yaml")
    test_yaml = os.path.join(data_root, "test_database.yaml")
    
    with open(train_yaml, 'r') as f:
        train_data = yaml.safe_load(f)
    with open(test_yaml, 'r') as f:
        test_data = yaml.safe_load(f)
    
    print(f"✓ 训练集场景数: {len(train_data)}")
    print(f"✓ 测试集场景数: {len(test_data)}")
    print(f"  示例场景: {train_data[0]}")
    
    # 2. 测试读取第一个场景的数据
    print("\n2. 测试读取第一个场景")
    first_scene = train_data[0]
    scene_name = first_scene['scene_name']
    scene_type = first_scene['scene']
    
    print(f"  场景名: {scene_name}")
    print(f"  场景类型: {scene_type}")
    
    # 构建文件路径
    input_file = os.path.join(data_root, scene_type, f"{scene_name}_input.npy")
    gt_file = os.path.join(data_root, scene_type, f"{scene_name}_gt.npy")
    
    print(f"  Input文件: {input_file}")
    print(f"  GT文件: {gt_file}")
    
    # 3. 读取并检查数据
    print("\n3. 读取数据")
    
    # 读取input
    input_data = np.load(input_file)
    print(f"✓ Input数据形状: {input_data.shape}")
    print(f"  数据类型: {input_data.dtype}")
    print(f"  坐标范围: x[{input_data[:, 0].min():.2f}, {input_data[:, 0].max():.2f}], "
          f"y[{input_data[:, 1].min():.2f}, {input_data[:, 1].max():.2f}], "
          f"z[{input_data[:, 2].min():.2f}, {input_data[:, 2].max():.2f}]")
    
    # 读取gt
    gt_data = np.load(gt_file)
    print(f"\n✓ GT数据形状: {gt_data.shape}")
    print(f"  数据类型: {gt_data.dtype}")
    print(f"  坐标范围: x[{gt_data[:, 0].min():.2f}, {gt_data[:, 0].max():.2f}], "
          f"y[{gt_data[:, 1].min():.2f}, {gt_data[:, 1].max():.2f}], "
          f"z[{gt_data[:, 2].min():.2f}, {gt_data[:, 2].max():.2f}]")
    
    # 检查标签
    labels = gt_data[:, 3].astype(int)
    unique_labels = np.unique(labels)
    print(f"  标签列: 第4列")
    print(f"  唯一标签: {unique_labels.tolist()}")
    print(f"  标签范围: [{labels.min()}, {labels.max()}]")
    
    # 统计每个类别的点数
    print(f"\n  各类别点数统计:")
    for label in unique_labels:
        count = (labels == label).sum()
        print(f"    标签 {label}: {count} 个点")
    
    # 4. 测试转换为torch tensor
    print("\n4. 测试转换为PyTorch Tensor")
    input_pos = torch.from_numpy(input_data[:, :3]).float()
    gt_pos = torch.from_numpy(gt_data[:, :3]).float()
    gt_labels = torch.from_numpy(labels).long()
    
    print(f"✓ Input tensor: {input_pos.shape}, dtype={input_pos.dtype}")
    print(f"✓ GT pos tensor: {gt_pos.shape}, dtype={gt_pos.dtype}")
    print(f"✓ GT labels tensor: {gt_labels.shape}, dtype={gt_labels.dtype}")
    
    # 5. 统计数据集规模
    print("\n5. 数据集规模统计")
    total_scenes = len(train_data) + len(test_data)
    print(f"  总场景数: {total_scenes}")
    print(f"  训练集: {len(train_data)} 场景")
    print(f"  测试集: {len(test_data)} 场景")
    
    # 统计场景类型分布
    scene_types = {}
    for item in train_data + test_data:
        scene_type = item['scene']
        scene_types[scene_type] = scene_types.get(scene_type, 0) + 1
    
    print(f"\n  场景类型分布:")
    for stype, count in sorted(scene_types.items()):
        print(f"    {stype}: {count} 个场景")
    
    print("\n" + "=" * 60)
    print("✓ 所有测试通过！数据文件格式正确")
    print("=" * 60)
    print("\n下一步：")
    print("  1. 编译FRNN依赖（如需要）")
    print("  2. 运行完整预处理生成h5文件")
    print("  3. 开始训练")
    
    return True

if __name__ == "__main__":
    try:
        success = test_data_files()
        exit(0 if success else 1)
    except Exception as e:
        print(f"\n✗ 错误: {e}")
        import traceback
        traceback.print_exc()
        exit(1)

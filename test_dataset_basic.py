#!/usr/bin/env python
"""
基础数据集测试：只测试数据读取，不触发预处理
"""

import os
import sys
import numpy as np
import torch

# 添加项目路径
sys.path.insert(0, '/root/autodl-tmp/0ssc')

# 直接导入读取函数，避免触发完整的src模块导入
from src.datasets.ssc_pc import read_ssc_pc_input, read_ssc_pc_gt

def test_basic_reading():
    """测试基本的npy文件读取功能"""
    print("=" * 60)
    print("SSC-PC 基础数据读取测试")
    print("=" * 60)
    
    data_root = "/root/autodl-tmp/0ssc/data/SSC-PC"
    
    # 测试第一个场景
    scene_type = "Bathroom"
    scene_name = "01_Bathroom_00_2"
    
    input_file = os.path.join(data_root, scene_type, f"{scene_name}_input.npy")
    gt_file = os.path.join(data_root, scene_type, f"{scene_name}_gt.npy")
    
    print(f"\n1. 测试读取Input文件")
    print(f"   文件: {input_file}")
    
    # 读取input
    input_data = read_ssc_pc_input(input_file, xyz=True, rgb=False)
    print(f"✓ Input Data对象创建成功")
    print(f"  - pos shape: {input_data.pos.shape}")
    print(f"  - pos dtype: {input_data.pos.dtype}")
    print(f"  - 点数: {input_data.pos.shape[0]}")
    
    # 读取gt
    print(f"\n2. 测试读取GT文件")
    print(f"   文件: {gt_file}")
    
    gt_data = read_ssc_pc_gt(gt_file, xyz=True, rgb=False, semantic=True, remap=False)
    print(f"✓ GT Data对象创建成功")
    print(f"  - pos shape: {gt_data.pos.shape}")
    print(f"  - pos dtype: {gt_data.pos.dtype}")
    print(f"  - y shape: {gt_data.y.shape}")
    print(f"  - y dtype: {gt_data.y.dtype}")
    print(f"  - 点数: {gt_data.pos.shape[0]}")
    print(f"  - 唯一标签: {torch.unique(gt_data.y).tolist()}")
    
    # 验证数据
    print(f"\n3. 验证数据")
    assert input_data.pos.shape[0] > 0, "Input点云为空"
    assert gt_data.pos.shape[0] > 0, "GT点云为空"
    assert input_data.pos.shape[0] == gt_data.pos.shape[0], "Input和GT点数不一致"
    assert gt_data.y.min() >= 0 and gt_data.y.max() <= 15, f"标签范围错误: [{gt_data.y.min()}, {gt_data.y.max()}]"
    print(f"✓ 数据验证通过")
    
    # 测试多个场景
    print(f"\n4. 测试多个场景读取")
    test_scenes = [
        ("Bathroom", "01_Bathroom_00_3"),
        ("Bedroom", "02_Bedroom_00_1"),
        ("Livingroom", "03_Livingroom_00_1"),
    ]
    
    for scene_type, scene_name in test_scenes:
        input_file = os.path.join(data_root, scene_type, f"{scene_name}_input.npy")
        gt_file = os.path.join(data_root, scene_type, f"{scene_name}_gt.npy")
        
        if os.path.exists(input_file) and os.path.exists(gt_file):
            input_data = read_ssc_pc_input(input_file)
            gt_data = read_ssc_pc_gt(gt_file, semantic=True, remap=False)
            print(f"  ✓ {scene_type}/{scene_name}: {input_data.pos.shape[0]} 点")
        else:
            print(f"  ⚠ {scene_type}/{scene_name}: 文件不存在")
    
    print("\n" + "=" * 60)
    print("✓ 所有基础测试通过！")
    print("=" * 60)
    print("\n总结：")
    print("  ✓ read_ssc_pc_input() 函数正常工作")
    print("  ✓ read_ssc_pc_gt() 函数正常工作")
    print("  ✓ 数据格式正确（trainID 0-15）")
    print("  ✓ Input和GT配对正确")
    print("\n下一步：")
    print("  1. 安装cut-pursuit依赖（用于超点分割）")
    print("  2. 运行完整预处理生成h5文件")
    print("  3. 或者使用简化的预处理流程（跳过超点分割）")
    
    return True

if __name__ == "__main__":
    try:
        success = test_basic_reading()
        exit(0 if success else 1)
    except Exception as e:
        print(f"\n✗ 错误: {e}")
        import traceback
        traceback.print_exc()
        exit(1)

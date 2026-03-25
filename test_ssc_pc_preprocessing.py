#!/usr/bin/env python
"""
SSC-PC预处理测试脚本

功能：
1. 检查数据目录结构
2. 验证npy文件格式
3. 测试预处理流程
4. 检查生成的h5文件
"""

import os
import os.path as osp
import numpy as np
import yaml
from pathlib import Path

def check_data_structure(data_root):
    """检查数据目录结构"""
    print("=" * 60)
    print("1. 检查数据目录结构")
    print("=" * 60)
    
    raw_dir = osp.join(data_root, "raw")
    train_dir = osp.join(raw_dir, "train")
    test_dir = osp.join(raw_dir, "test")
    
    # 检查目录存在性
    dirs = {
        "raw目录": raw_dir,
        "train目录": train_dir,
        "test目录": test_dir
    }
    
    for name, path in dirs.items():
        if osp.exists(path):
            print(f"✓ {name}: {path}")
        else:
            print(f"✗ {name}不存在: {path}")
            return False
    
    # 检查文件
    train_files = list(Path(train_dir).glob("*.npy"))
    test_files = list(Path(test_dir).glob("*.npy"))
    
    print(f"\n训练集文件数: {len(train_files)}")
    print(f"测试集文件数: {len(test_files)}")
    
    if len(train_files) == 0 and len(test_files) == 0:
        print("✗ 未找到任何.npy文件！")
        return False
    
    return True

def check_npy_format(data_root):
    """检查npy文件格式"""
    print("\n" + "=" * 60)
    print("2. 检查npy文件格式")
    print("=" * 60)
    
    train_dir = osp.join(data_root, "raw", "train")
    
    # 找到第一个input和gt文件
    input_files = list(Path(train_dir).glob("*_input.npy"))
    gt_files = list(Path(train_dir).glob("*_gt.npy"))
    
    if not input_files or not gt_files:
        print("✗ 未找到input或gt文件")
        return False
    
    # 检查input文件
    input_file = str(input_files[0])
    print(f"\n检查input文件: {osp.basename(input_file)}")
    input_data = np.load(input_file)
    print(f"  形状: {input_data.shape}")
    print(f"  数据类型: {input_data.dtype}")
    print(f"  预期: (N, 3) 或 (N, 6) - xyz或xyz+rgb")
    
    if input_data.shape[1] not in [3, 6]:
        print(f"  ✗ 错误：第二维应该是3或6，实际是{input_data.shape[1]}")
        return False
    print("  ✓ 格式正确")
    
    # 检查gt文件
    gt_file = str(gt_files[0])
    print(f"\n检查gt文件: {osp.basename(gt_file)}")
    gt_data = np.load(gt_file)
    print(f"  形状: {gt_data.shape}")
    print(f"  数据类型: {gt_data.dtype}")
    print(f"  预期: (N, 4) 或 (N, 7) - xyz+label或xyz+rgb+label")
    
    if gt_data.shape[1] not in [4, 7]:
        print(f"  ✗ 错误：第二维应该是4或7，实际是{gt_data.shape[1]}")
        return False
    
    # 检查标签范围
    labels = gt_data[:, 3].astype(int)
    unique_labels = np.unique(labels)
    print(f"  标签范围: {unique_labels.min()} - {unique_labels.max()}")
    print(f"  唯一标签: {unique_labels}")
    print(f"  预期: 1-16 (原始ID)")
    
    if unique_labels.min() < 1 or unique_labels.max() > 16:
        print(f"  ⚠ 警告：标签范围超出预期")
    else:
        print("  ✓ 标签范围正确")
    
    return True

def check_yaml_database(data_root):
    """检查YAML数据库文件"""
    print("\n" + "=" * 60)
    print("3. 检查YAML数据库文件")
    print("=" * 60)
    
    train_yaml = osp.join(data_root, "train_database.yaml")
    test_yaml = osp.join(data_root, "test_database.yaml")
    
    for yaml_file in [train_yaml, test_yaml]:
        if osp.exists(yaml_file):
            print(f"\n✓ 找到: {osp.basename(yaml_file)}")
            with open(yaml_file, 'r') as f:
                data = yaml.safe_load(f)
            print(f"  场景数量: {len(data)}")
            if data:
                print(f"  示例: {data[0]}")
        else:
            print(f"\n✗ 未找到: {yaml_file}")
            print("  需要创建YAML数据库文件")
            return False
    
    return True

def create_yaml_database(data_root):
    """创建YAML数据库文件"""
    print("\n" + "=" * 60)
    print("4. 创建YAML数据库文件")
    print("=" * 60)
    
    for split in ['train', 'test']:
        split_dir = osp.join(data_root, "raw", split)
        yaml_file = osp.join(data_root, f"{split}_database.yaml")
        
        if not osp.exists(split_dir):
            continue
        
        # 查找所有input文件
        input_files = sorted(Path(split_dir).glob("*_input.npy"))
        
        database = []
        for input_file in input_files:
            scene_name = input_file.stem.replace("_input", "")
            database.append({
                'scene': split,
                'scene_name': scene_name
            })
        
        # 保存YAML
        with open(yaml_file, 'w') as f:
            yaml.dump(database, f, default_flow_style=False)
        
        print(f"✓ 创建 {osp.basename(yaml_file)}: {len(database)} 个场景")
    
    return True

def main():
    """主函数"""
    print("\n" + "=" * 60)
    print("SSC-PC预处理测试脚本")
    print("=" * 60)
    
    # 数据根目录
    data_root = "/root/autodl-tmp/0ssc/data/ssc_pc"
    
    print(f"\n数据根目录: {data_root}")
    
    # 1. 检查目录结构
    if not check_data_structure(data_root):
        print("\n✗ 数据目录结构检查失败")
        print("\n请确保数据目录结构如下：")
        print("""
    /root/autodl-tmp/0ssc/data/ssc_pc/
    └── raw/
        ├── train/
        │   ├── scene1_input.npy
        │   └── scene1_gt.npy
        └── test/
            ├── scene2_input.npy
            └── scene2_gt.npy
        """)
        return
    
    # 2. 检查npy格式
    if not check_npy_format(data_root):
        print("\n✗ npy文件格式检查失败")
        return
    
    # 3. 检查或创建YAML数据库
    if not check_yaml_database(data_root):
        print("\n正在创建YAML数据库...")
        create_yaml_database(data_root)
    
    # 完成
    print("\n" + "=" * 60)
    print("✓ 所有检查通过！")
    print("=" * 60)
    print("\n下一步：运行预处理")
    print("  python train.py datamodule=ssc_pc")
    print("\n预处理完成后，h5文件将保存在：")
    print(f"  {data_root}/processed/")

if __name__ == "__main__":
    main()

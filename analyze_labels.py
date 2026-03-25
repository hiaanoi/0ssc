#!/usr/bin/env python3
"""统计NYUCAD-PC数据集中gt.npy文件的标签值范围"""

import numpy as np
from pathlib import Path
import sys

def analyze_gt_labels(file_path: str):
    """读取并分析单个gt.npy文件的标签统计信息"""
    
    file_path = Path(file_path)
    if not file_path.exists():
        print(f"错误: 文件不存在 {file_path}")
        return
    
    # 加载数据
    data = np.load(file_path)
    print(f"\n文件: {file_path}")
    print(f"数据形状: {data.shape}")
    print(f"数据类型: {data.dtype}")
    
    # 假设gt数据格式为 (N, 4) -> [x, y, z, label]
    # 或 (N, 7) -> [x, y, z, r, g, b, label]
    if data.shape[1] == 4:
        labels = data[:, 3]
        print("数据格式: xyz + label (4列)")
    elif data.shape[1] == 7:
        labels = data[:, 6]
        print("数据格式: xyz + rgb + label (7列)")
    elif data.shape[1] == 6:
        # 可能是 [x, y, z, label, instance, something]
        labels = data[:, 3]
        print(f"数据格式: {data.shape[1]}列，使用第4列作为label")
    else:
        print(f"未知的列数: {data.shape[1]}")
        labels = data[:, -1]  # 使用最后一列作为标签
    
    # 标签统计
    unique_labels = np.unique(labels)
    min_label = int(labels.min())
    max_label = int(labels.max())
    
    print(f"\n=== 标签统计 ===")
    print(f"标签范围: [{min_label}, {max_label}]")
    print(f"唯一标签数: {len(unique_labels)}")
    print(f"唯一标签值: {sorted(unique_labels.astype(int))}")
    
    # 每个标签的计数
    print(f"\n=== 标签分布 ===")
    for label in sorted(unique_labels.astype(int)):
        count = (labels == label).sum()
        percentage = count / len(labels) * 100
        print(f"  标签 {label:3d}: {count:8d} 点 ({percentage:5.2f}%)")
    
    return labels


def analyze_directory(data_dir: str, max_files: int = 10):
    """分析目录下所有gt.npy文件的标签分布"""
    
    data_dir = Path(data_dir)
    
    # 找到所有gt.npy文件
    gt_files = list(data_dir.rglob("*_gt.npy"))
    
    if not gt_files:
        print(f"在 {data_dir} 下未找到 *_gt.npy 文件")
        return
    
    print(f"找到 {len(gt_files)} 个gt文件，分析前 {min(max_files, len(gt_files))} 个...")
    
    all_labels = []
    
    for i, gt_file in enumerate(gt_files[:max_files]):
        labels = analyze_gt_labels(str(gt_file))
        if labels is not None:
            all_labels.extend(labels.tolist())
    
    if all_labels:
        all_labels = np.array(all_labels)
        print(f"\n\n=== 前{min(max_files, len(gt_files))}个文件的综合统计 ===")
        print(f"总标签范围: [{int(all_labels.min())}, {int(all_labels.max())}]")
        print(f"总唯一标签数: {len(np.unique(all_labels))}")
        print(f"总点数: {len(all_labels)}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="统计NYUCAD-PC gt.npy文件的标签范围")
    parser.add_argument(
        "path", 
        type=str, 
        nargs="?",
        default="/root/autodl-tmp/0ssc/data/nyucad_pc/raw/raw/train/1000_bedroom_0057_3_gt.npy",
        help="gt.npy文件路径或目录路径"
    )
    parser.add_argument(
        "--all", "-a",
        action="store_true",
        help="分析目录下所有文件"
    )
    parser.add_argument(
        "--max", "-m",
        type=int,
        default=10,
        help="最多分析的文件数 (默认: 10)"
    )
    
    args = parser.parse_args()
    
    path = Path(args.path)
    
    if path.is_file():
        # 分析单个文件
        analyze_gt_labels(str(path))
    elif path.is_dir() or args.all:
        # 分析目录
        if path.is_file():
            data_dir = path.parent
        else:
            data_dir = str(path)
        analyze_directory(data_dir, max_files=args.max)
    else:
        print(f"路径不存在: {path}")
        print(f"\n用法示例:")
        print(f"  python analyze_labels.py /path/to/gt.npy          # 分析单个文件")
        print(f"  python analyze_labels.py /path/to/dir --all     # 分析目录下所有文件")
        print(f"  python analyze_labels.py /path/to/dir --max 20  # 分析目录下20个文件")

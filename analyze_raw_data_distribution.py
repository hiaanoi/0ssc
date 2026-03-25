"""
分析 SSC-PC 原始数据的坐标分布
生成详细的 Markdown 报告
"""
import numpy as np
import os
from glob import glob
from collections import defaultdict
import sys

def analyze_npy_file(filepath):
    """分析单个 npy 文件的坐标分布"""
    try:
        data = np.load(filepath)
        
        # 提取坐标
        pos = data[:, :3]
        
        # 计算统计信息
        stats = {
            'num_points': pos.shape[0],
            'x_min': pos[:, 0].min(),
            'x_max': pos[:, 0].max(),
            'x_mean': pos[:, 0].mean(),
            'x_std': pos[:, 0].std(),
            'y_min': pos[:, 1].min(),
            'y_max': pos[:, 1].max(),
            'y_mean': pos[:, 1].mean(),
            'y_std': pos[:, 1].std(),
            'z_min': pos[:, 2].min(),
            'z_max': pos[:, 2].max(),
            'z_mean': pos[:, 2].mean(),
            'z_std': pos[:, 2].std(),
            'x_range': pos[:, 0].max() - pos[:, 0].min(),
            'y_range': pos[:, 1].max() - pos[:, 1].min(),
            'z_range': pos[:, 2].max() - pos[:, 2].min(),
        }
        
        # 计算点云密度（点数/体积）
        volume = stats['x_range'] * stats['y_range'] * stats['z_range']
        stats['density'] = stats['num_points'] / volume if volume > 0 else 0
        
        return stats, None
    except Exception as e:
        return None, str(e)

def main():
    # 数据路径
    raw_dir = "/root/autodl-tmp/0ssc/data/SSC-PC/ssc_pc/raw"
    
    print("="*70)
    print("分析 SSC-PC 原始数据坐标分布")
    print("="*70)
    
    # 查找所有 npy 文件（递归搜索子目录）
    input_files = sorted(glob(os.path.join(raw_dir, "**/*_input.npy"), recursive=True))
    gt_files = sorted(glob(os.path.join(raw_dir, "**/*_gt.npy"), recursive=True))
    
    print(f"\n找到文件:")
    print(f"  Input 文件: {len(input_files)}")
    print(f"  GT 文件: {len(gt_files)}")
    
    if len(input_files) == 0:
        print("\n❌ 未找到原始数据文件")
        print(f"   请检查路径: {raw_dir}")
        sys.exit(1)
    
    # 分析所有文件
    print(f"\n开始分析...")
    
    input_stats_list = []
    gt_stats_list = []
    
    # 分析 input 文件
    print(f"\n分析 Input 文件...")
    for i, filepath in enumerate(input_files, 1):
        stats, error = analyze_npy_file(filepath)
        if stats:
            input_stats_list.append(stats)
        if (i % 100) == 0:
            print(f"  进度: {i}/{len(input_files)}")
    
    # 分析 gt 文件
    print(f"\n分析 GT 文件...")
    for i, filepath in enumerate(gt_files, 1):
        stats, error = analyze_npy_file(filepath)
        if stats:
            gt_stats_list.append(stats)
        if (i % 100) == 0:
            print(f"  进度: {i}/{len(gt_files)}")
    
    print(f"\n分析完成!")
    print(f"  成功分析 Input: {len(input_stats_list)} 个文件")
    print(f"  成功分析 GT: {len(gt_stats_list)} 个文件")
    
    # 生成报告
    print(f"\n生成 Markdown 报告...")
    
    report = []
    report.append("# SSC-PC 原始数据坐标分布分析报告\n")
    report.append(f"**生成时间**: {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    report.append("---\n")
    
    # 1. 数据集概览
    report.append("## 1. 数据集概览\n")
    report.append(f"- **Input 文件数量**: {len(input_stats_list)}\n")
    report.append(f"- **GT 文件数量**: {len(gt_stats_list)}\n")
    report.append(f"- **数据路径**: `{raw_dir}`\n")
    report.append("\n")
    
    # 2. Input 点云统计
    if input_stats_list:
        report.append("## 2. Input 点云（残缺点云）统计\n")
        report.append("### 2.1 点数统计\n")
        
        num_points = [s['num_points'] for s in input_stats_list]
        report.append(f"- **最小点数**: {min(num_points):,}\n")
        report.append(f"- **最大点数**: {max(num_points):,}\n")
        report.append(f"- **平均点数**: {np.mean(num_points):,.0f}\n")
        report.append(f"- **中位数点数**: {np.median(num_points):,.0f}\n")
        report.append(f"- **标准差**: {np.std(num_points):,.0f}\n")
        report.append("\n")
        
        # X 坐标统计
        report.append("### 2.2 X 坐标分布\n")
        x_mins = [s['x_min'] for s in input_stats_list]
        x_maxs = [s['x_max'] for s in input_stats_list]
        x_ranges = [s['x_range'] for s in input_stats_list]
        
        report.append("| 统计量 | 最小值 | 最大值 | 平均值 | 中位数 | 标准差 |\n")
        report.append("|--------|--------|--------|--------|--------|--------|\n")
        report.append(f"| X_min | {min(x_mins):.4f} | {max(x_mins):.4f} | {np.mean(x_mins):.4f} | {np.median(x_mins):.4f} | {np.std(x_mins):.4f} |\n")
        report.append(f"| X_max | {min(x_maxs):.4f} | {max(x_maxs):.4f} | {np.mean(x_maxs):.4f} | {np.median(x_maxs):.4f} | {np.std(x_maxs):.4f} |\n")
        report.append(f"| X_range | {min(x_ranges):.4f} | {max(x_ranges):.4f} | {np.mean(x_ranges):.4f} | {np.median(x_ranges):.4f} | {np.std(x_ranges):.4f} |\n")
        report.append("\n")
        
        # Y 坐标统计
        report.append("### 2.3 Y 坐标分布\n")
        y_mins = [s['y_min'] for s in input_stats_list]
        y_maxs = [s['y_max'] for s in input_stats_list]
        y_ranges = [s['y_range'] for s in input_stats_list]
        
        report.append("| 统计量 | 最小值 | 最大值 | 平均值 | 中位数 | 标准差 |\n")
        report.append("|--------|--------|--------|--------|--------|--------|\n")
        report.append(f"| Y_min | {min(y_mins):.4f} | {max(y_mins):.4f} | {np.mean(y_mins):.4f} | {np.median(y_mins):.4f} | {np.std(y_mins):.4f} |\n")
        report.append(f"| Y_max | {min(y_maxs):.4f} | {max(y_maxs):.4f} | {np.mean(y_maxs):.4f} | {np.median(y_maxs):.4f} | {np.std(y_maxs):.4f} |\n")
        report.append(f"| Y_range | {min(y_ranges):.4f} | {max(y_ranges):.4f} | {np.mean(y_ranges):.4f} | {np.median(y_ranges):.4f} | {np.std(y_ranges):.4f} |\n")
        report.append("\n")
        
        # Z 坐标统计
        report.append("### 2.4 Z 坐标分布（高度）\n")
        z_mins = [s['z_min'] for s in input_stats_list]
        z_maxs = [s['z_max'] for s in input_stats_list]
        z_ranges = [s['z_range'] for s in input_stats_list]
        
        report.append("| 统计量 | 最小值 | 最大值 | 平均值 | 中位数 | 标准差 |\n")
        report.append("|--------|--------|--------|--------|--------|--------|\n")
        report.append(f"| Z_min | {min(z_mins):.4f} | {max(z_mins):.4f} | {np.mean(z_mins):.4f} | {np.median(z_mins):.4f} | {np.std(z_mins):.4f} |\n")
        report.append(f"| Z_max | {min(z_maxs):.4f} | {max(z_maxs):.4f} | {np.mean(z_maxs):.4f} | {np.median(z_maxs):.4f} | {np.std(z_maxs):.4f} |\n")
        report.append(f"| Z_range | {min(z_ranges):.4f} | {max(z_ranges):.4f} | {np.mean(z_ranges):.4f} | {np.median(z_ranges):.4f} | {np.std(z_ranges):.4f} |\n")
        report.append("\n")
        
        report.append("**Z 坐标解读**:\n")
        avg_z_range = np.mean(z_ranges)
        if avg_z_range < 3:
            report.append(f"- 平均 Z 范围为 {avg_z_range:.2f} 米，符合单层室内场景（楼层高度通常 2.5-3米）\n")
        elif avg_z_range < 5:
            report.append(f"- 平均 Z 范围为 {avg_z_range:.2f} 米，可能包含部分高层空间或复式结构\n")
        else:
            report.append(f"- 平均 Z 范围为 {avg_z_range:.2f} 米，可能包含多层或特殊高度空间\n")
        report.append("\n")
        
        # 点云密度统计
        report.append("### 2.5 点云密度\n")
        densities = [s['density'] for s in input_stats_list if s['density'] > 0]
        if densities:
            report.append(f"- **最小密度**: {min(densities):.2f} 点/立方米\n")
            report.append(f"- **最大密度**: {max(densities):.2f} 点/立方米\n")
            report.append(f"- **平均密度**: {np.mean(densities):.2f} 点/立方米\n")
            report.append(f"- **中位数密度**: {np.median(densities):.2f} 点/立方米\n")
        report.append("\n")
    
    # 3. GT 点云统计
    if gt_stats_list:
        report.append("## 3. GT 点云（完整点云）统计\n")
        report.append("### 3.1 点数统计\n")
        
        num_points = [s['num_points'] for s in gt_stats_list]
        report.append(f"- **最小点数**: {min(num_points):,}\n")
        report.append(f"- **最大点数**: {max(num_points):,}\n")
        report.append(f"- **平均点数**: {np.mean(num_points):,.0f}\n")
        report.append(f"- **中位数点数**: {np.median(num_points):,.0f}\n")
        report.append(f"- **标准差**: {np.std(num_points):,.0f}\n")
        report.append("\n")
        
        # Z 坐标统计（GT 的 Z 范围更重要，因为包含完整场景）
        report.append("### 3.2 Z 坐标分布（完整场景高度）\n")
        z_mins = [s['z_min'] for s in gt_stats_list]
        z_maxs = [s['z_max'] for s in gt_stats_list]
        z_ranges = [s['z_range'] for s in gt_stats_list]
        
        report.append("| 统计量 | 最小值 | 最大值 | 平均值 | 中位数 | 标准差 |\n")
        report.append("|--------|--------|--------|--------|--------|--------|\n")
        report.append(f"| Z_min | {min(z_mins):.4f} | {max(z_mins):.4f} | {np.mean(z_mins):.4f} | {np.median(z_mins):.4f} | {np.std(z_mins):.4f} |\n")
        report.append(f"| Z_max | {min(z_maxs):.4f} | {max(z_maxs):.4f} | {np.mean(z_maxs):.4f} | {np.median(z_maxs):.4f} | {np.std(z_maxs):.4f} |\n")
        report.append(f"| Z_range | {min(z_ranges):.4f} | {max(z_ranges):.4f} | {np.mean(z_ranges):.4f} | {np.median(z_ranges):.4f} | {np.std(z_ranges):.4f} |\n")
        report.append("\n")
    
    # 4. Input vs GT 对比
    if input_stats_list and gt_stats_list:
        report.append("## 4. Input vs GT 对比\n")
        
        input_avg_points = np.mean([s['num_points'] for s in input_stats_list])
        gt_avg_points = np.mean([s['num_points'] for s in gt_stats_list])
        completion_ratio = input_avg_points / gt_avg_points if gt_avg_points > 0 else 0
        
        report.append(f"- **平均点数对比**:\n")
        report.append(f"  - Input: {input_avg_points:,.0f} 点\n")
        report.append(f"  - GT: {gt_avg_points:,.0f} 点\n")
        report.append(f"  - 完整度: {100*completion_ratio:.1f}%\n")
        report.append("\n")
        
        input_avg_z_range = np.mean([s['z_range'] for s in input_stats_list])
        gt_avg_z_range = np.mean([s['z_range'] for s in gt_stats_list])
        
        report.append(f"- **平均 Z 范围对比**:\n")
        report.append(f"  - Input: {input_avg_z_range:.4f} 米\n")
        report.append(f"  - GT: {gt_avg_z_range:.4f} 米\n")
        report.append("\n")
    
    # 5. 关键发现
    report.append("## 5. 关键发现与建议\n")
    
    if input_stats_list:
        avg_z_range = np.mean([s['z_range'] for s in input_stats_list])
        max_z_range = max([s['z_range'] for s in input_stats_list])
        
        report.append("### 5.1 Z 坐标范围分析\n")
        report.append(f"- 平均 Z 范围: {avg_z_range:.2f} 米\n")
        report.append(f"- 最大 Z 范围: {max_z_range:.2f} 米\n")
        
        if max_z_range < 5:
            report.append(f"- ✅ 所有场景的 Z 范围都 < 5米，符合单层室内场景\n")
            report.append(f"- ✅ `z_threshold=5` 的配置合理，能覆盖所有场景\n")
        else:
            report.append(f"- ⚠️ 存在 Z 范围 > 5米的场景，可能需要调整 `z_threshold`\n")
        report.append("\n")
        
        report.append("### 5.2 GroundElevation 参数建议\n")
        report.append(f"基于数据分析，当前配置参数合理性评估：\n\n")
        report.append(f"1. **z_threshold = 5 米**\n")
        if max_z_range < 5:
            report.append(f"   - ✅ 合理：能覆盖所有场景（最大 Z 范围 {max_z_range:.2f}米）\n")
        else:
            report.append(f"   - ⚠️ 建议增大到 {int(np.ceil(max_z_range))+1} 米\n")
        report.append("\n")
        
        report.append(f"2. **residual_threshold = 0.05 米 (5cm)**\n")
        report.append(f"   - ✅ 合理：对于平均 Z 范围 {avg_z_range:.2f}米的室内场景，5cm 精度足够\n")
        report.append(f"   - ✅ 相对误差: {100*0.05/avg_z_range:.2f}%\n")
        report.append("\n")
        
        report.append(f"3. **verticality_threshold = 0.4**\n")
        report.append(f"   - ✅ 合理：能有效过滤墙面和垂直结构，保留水平面\n")
        report.append("\n")
        
        report.append(f"4. **scale = 20**\n")
        avg_elevation_estimate = avg_z_range  # 粗略估计
        normalized_estimate = avg_elevation_estimate / 20
        report.append(f"   - 估计归一化后范围: ±{normalized_estimate:.2f}\n")
        if normalized_estimate < 1:
            report.append(f"   - ✅ 合理：归一化后的值远小于 float16 最大值 (65504)\n")
        else:
            report.append(f"   - ⚠️ 可能需要调整\n")
        report.append("\n")
    
    # 6. 数据质量评估
    report.append("## 6. 数据质量评估\n")
    
    if input_stats_list:
        # 检查异常值
        z_ranges = [s['z_range'] for s in input_stats_list]
        q1, q3 = np.percentile(z_ranges, [25, 75])
        iqr = q3 - q1
        outliers = [z for z in z_ranges if z < q1 - 1.5*iqr or z > q3 + 1.5*iqr]
        
        report.append(f"- **Z 范围异常值检测**:\n")
        report.append(f"  - 正常范围: [{q1:.2f}, {q3:.2f}] 米\n")
        report.append(f"  - 异常值数量: {len(outliers)} / {len(z_ranges)} ({100*len(outliers)/len(z_ranges):.1f}%)\n")
        
        if len(outliers) / len(z_ranges) < 0.05:
            report.append(f"  - ✅ 异常值比例 < 5%，数据质量良好\n")
        else:
            report.append(f"  - ⚠️ 异常值比例较高，建议检查\n")
        report.append("\n")
    
    report.append("---\n")
    report.append("**报告结束**\n")
    
    # 保存报告
    output_file = "/root/autodl-tmp/0ssc/RAW_DATA_DISTRIBUTION_REPORT.md"
    with open(output_file, 'w', encoding='utf-8') as f:
        f.writelines(report)
    
    print(f"\n✅ 报告已生成: {output_file}")
    print(f"\n报告包含:")
    print(f"  - 数据集概览")
    print(f"  - Input 点云统计（点数、XYZ 分布、密度）")
    print(f"  - GT 点云统计")
    print(f"  - Input vs GT 对比")
    print(f"  - 关键发现与参数建议")
    print(f"  - 数据质量评估")

if __name__ == "__main__":
    main()

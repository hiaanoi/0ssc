"""
检查SSC-PC和NYUCAD-PC预处理数据中的H5文件partition0层特征范围

用于定位数值异常问题的辅助工具
"""
import os
import sys
import h5py as h5
import numpy as np
from typing import Dict, List, Tuple
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
log = logging.getLogger(__name__)


class H5FeatureChecker:
    """H5文件特征检查器"""
    
    def __init__(self, data_root: str):
        self.data_root = data_root
        self.results = {}
    
    def check_h5_file(self, h5_path: str) -> Dict:
        """
        检查单个H5文件的特征范围
        
        Returns:
            Dict: 包含各特征的统计信息
        """
        log.info(f"检查文件: {h5_path}")
        
        if not os.path.exists(h5_path):
            log.warning(f"文件不存在: {h5_path}")
            return {}
        
        try:
            with h5.File(h5_path, 'r') as f:
                results = {}
                
                # 检查partition0层
                if 'partition0' in f:
                    partition0_group = f['partition0']
                    log.info(f"  找到partition0层，包含 {len(list(partition0_group.keys()))} 个数据集")
                    
                    # 遍历所有数据集名称
                    for dataset_name in partition0_group.keys():
                        dataset_group = partition0_group[dataset_name]
                        
                        if 'pos' in dataset_group:
                            pos = dataset_group['pos'][:]
                            self._check_pos_stats(pos, f"  partition0/{dataset_name}/pos", results)
                        
                        if 'x' in dataset_group:
                            x = dataset_group['x'][:]
                            self._check_x_stats(x, f"  partition0/{dataset_name}/x", results)
                        
                        if 'batch' in dataset_group:
                            batch = dataset_group['batch'][:]
                            self._check_batch_stats(batch, f"  partition0/{dataset_name}/batch", results)
                
                # 检查其他层的特征（如果有）
                for layer_name in f.keys():
                    if layer_name != 'partition0':
                        self._check_layer(f, layer_name, results)
                
        except Exception as e:
            log.error(f"检查文件 {h5_path} 时出错: {e}")
            import traceback
            traceback.print_exc()
        
        return results
    
    def _check_layer(self, f: h5.File, layer_name: str, results: Dict):
        """检查指定层的特征"""
        try:
            layer_group = f[layer_name]
            
            # 检查每个数据集
            for dataset_name in layer_group.keys():
                dataset_group = layer_group[dataset_name]
                
                if 'pos' in dataset_group:
                    pos = dataset_group['pos'][:]
                    self._check_pos_stats(pos, f"  {layer_name}/{dataset_name}/pos", results)
                
                if 'x' in dataset_group:
                    x = dataset_group['x'][:]
                    self._check_x_stats(x, f"  {layer_name}/{dataset_name}/x", results)
                
                # 检查其他属性
                for attr_name in dataset_group.keys():
                    if attr_name not in ['pos', 'x', 'batch']:
                        try:
                            data = dataset_group[attr_name][:]
                            self._check_general_stats(data, f"  {layer_name}/{dataset_name}/{attr_name}", results)
                        except Exception as e:
                            log.warning(f"  跳过 {layer_name}/{dataset_name}/{attr_name}: {e}")
        
        except Exception as e:
            log.warning(f"检查层 {layer_name} 时出错: {e}")
    
    def _check_pos_stats(self, pos: np.ndarray, name: str, results: Dict):
        """检查位置数据的统计信息"""
        stats = {
            'shape': pos.shape,
            'dtype': str(pos.dtype),
            'min': float(pos.min()),
            'max': float(pos.max()),
            'mean': float(pos.mean()),
            'std': float(pos.std()),
            'has_nan': bool(np.isnan(pos).any()),
            'has_inf': bool(np.isinf(pos).any()),
            'nan_count': int(np.isnan(pos).sum()),
            'inf_count': int(np.isinf(pos).sum()),
            'pos_inf_count': int(np.isinf(pos[:, 0]).sum()),
            'pos_neg_inf_count': int(np.isinf(pos[:, 1]).sum()),
            'pos_zero_inf_count': int(np.isinf(pos[:, 2]).sum()),
        }
        
        # 检查是否有异常极值
        if abs(stats['max']) > 1e6:
            stats['has_extreme'] = True
            stats['extreme_value'] = stats['max']
        else:
            stats['has_extreme'] = False
        
        results[name] = stats
        
        # 记录异常
        if stats['has_nan']:
            log.error(f"  ⚠️  {name}: 检测到 {stats['nan_count']} 个NaN值")
        if stats['has_inf']:
            log.error(f"  ⚠️  {name}: 检测到 {stats['inf_count']} 个Inf值 (X:{stats['pos_inf_count']}, Y:{stats['pos_neg_inf_count']}, Z:{stats['pos_zero_inf_count']})")
        if stats['has_extreme']:
            log.warning(f"  ⚠️  {name}: 检测到异常极值 {stats['extreme_value']:.6f}")
    
    def _check_x_stats(self, x: np.ndarray, name: str, results: Dict):
        """检查特征数据的统计信息"""
        stats = {
            'shape': x.shape,
            'dtype': str(x.dtype),
            'min': float(x.min()),
            'max': float(x.max()),
            'mean': float(x.mean()),
            'std': float(x.std()),
            'has_nan': bool(np.isnan(x).any()),
            'has_inf': bool(np.isinf(x).any()),
            'nan_count': int(np.isnan(x).sum()),
            'inf_count': int(np.isinf(x).sum()),
        }
        
        # 对每个特征维度进行详细检查
        if len(x.shape) == 2:
            for dim in range(x.shape[1]):
                dim_data = x[:, dim]
                dim_stats = {
                    'min': float(dim_data.min()),
                    'max': float(dim_data.max()),
                    'mean': float(dim_data.mean()),
                    'std': float(dim_data.std()),
                    'has_nan': bool(np.isnan(dim_data).any()),
                    'has_inf': bool(np.isinf(dim_data).any()),
                    'nan_count': int(np.isnan(dim_data).sum()),
                    'inf_count': int(np.isinf(dim_data).sum()),
                }
                
                stats[f'dim_{dim}'] = dim_stats
                
                if dim_stats['has_inf']:
                    log.error(f"  ⚠️  {name} 维度{dim}: 检测到 {dim_stats['inf_count']} 个Inf值")
                if dim_stats['has_nan']:
                    log.error(f"  ⚠️  {name} 维度{dim}: 检测到 {dim_stats['nan_count']} 个NaN值")
                if abs(dim_stats['max']) > 1e6:
                    log.warning(f"  ⚠️  {name} 维度{dim}: 检测到异常极值 {dim_stats['max']:.6f}")
        
        # 检查是否有异常极值
        if abs(stats['max']) > 1e6:
            stats['has_extreme'] = True
            stats['extreme_value'] = stats['max']
        else:
            stats['has_extreme'] = False
        
        results[name] = stats
    
    def _check_batch_stats(self, batch: np.ndarray, name: str, results: Dict):
        """检查batch索引的统计信息"""
        stats = {
            'shape': batch.shape,
            'dtype': str(batch.dtype),
            'min': int(batch.min()),
            'max': int(batch.max()),
            'has_invalid': bool((batch < 0).any()),
            'invalid_count': int((batch < 0).sum()),
        }
        
        if stats['has_invalid']:
            log.warning(f"  ⚠️  {name}: 检测到 {stats['invalid_count']} 个无效batch索引")
        
        results[name] = stats
    
    def _check_general_stats(self, data: np.ndarray, name: str, results: Dict):
        """检查一般数据的统计信息"""
        stats = {
            'shape': data.shape,
            'dtype': str(data.dtype),
            'min': float(data.min()),
            'max': float(data.max()),
            'mean': float(data.mean()),
            'std': float(data.std()),
            'has_nan': bool(np.isnan(data).any()),
            'has_inf': bool(np.isinf(data).any()),
            'nan_count': int(np.isnan(data).sum()),
            'inf_count': int(np.isinf(data).sum()),
        }
        
        if stats['has_nan']:
            log.error(f"  ⚠️  {name}: 检测到 {stats['nan_count']} 个NaN值")
        if stats['has_inf']:
            log.error(f"  ⚠️  {name}: 检测到 {stats['inf_count']} 个Inf值")
        if abs(stats['max']) > 1e6:
            log.warning(f"  ⚠️  {name}: 检测到异常极值 {stats['max']:.6f}")
        
        results[name] = stats
    
    def print_summary(self, results: Dict):
        """打印检查结果摘要"""
        log.info("=" * 80)
        log.info("H5文件检查结果摘要")
        log.info("=" * 80)
        
        total_inf_count = 0
        total_nan_count = 0
        datasets_with_issues = []
        
        for name, stats in results.items():
            if stats.get('has_inf', False):
                inf_count = stats.get('inf_count', 0)
                total_inf_count += inf_count
                datasets_with_issues.append(name)
            
            if stats.get('has_nan', False):
                nan_count = stats.get('nan_count', 0)
                total_nan_count += nan_count
                if name not in datasets_with_issues:
                    datasets_with_issues.append(name)
        
        log.info(f"检查的总特征数: {len(results)}")
        log.info(f"检测到Inf的数据集数: {len([r for r in results.values() if r.get('has_inf', False)])}")
        log.info(f"检测到NaN的数据集数: {len([r for r in results.values() if r.get('has_nan', False)])}")
        log.info(f"总Inf值数量: {total_inf_count}")
        log.info(f"总NaN值数量: {total_nan_count}")
        
        # 列出有问题数据集
        if datasets_with_issues:
            log.info("\n发现问题的数据集:")
            for name in datasets_with_issues:
                log.info(f"  - {name}")
                stats = results[name]
                if stats.get('has_inf', False):
                    log.info(f"    Inf数量: {stats.get('inf_count', 0)}")
                if stats.get('has_nan', False):
                    log.info(f"    NaN数量: {stats.get('nan_count', 0)}")
                if stats.get('shape'):
                    log.info(f"    形状: {stats['shape']}")
        
        log.info("=" * 80)


def find_h5_files(base_path: str) -> List[str]:
    """查找指定路径下的所有H5文件"""
    h5_files = []
    
    # 查找ssc-pc/preprocess目录
    ssc_pc_path = os.path.join(base_path, 'ssc-pc', 'preprocess')
    if os.path.exists(ssc_pc_path):
        for root, dirs, files in os.walk(ssc_pc_path):
            for file in files:
                if file.endswith('.h5'):
                    h5_files.append(os.path.join(root, file))
    
    # 查找nyucad_pc/preprocess目录
    nyucad_pc_path = os.path.join(base_path, 'nyucad_pc', 'preprocess')
    if os.path.exists(nyucad_pc_path):
        for root, dirs, files in os.walk(nyucad_pc_path):
            for file in files:
                if file.endswith('.h5'):
                    h5_files.append(os.path.join(root, file))
    
    log.info(f"找到 {len(h5_files)} 个H5文件")
    return h5_files


def main():
    """主函数"""
    # 假设数据根目录
    data_root = '/root/autodl-tmp/0ssc'
    
    log.info("=" * 80)
    log.info("H5文件特征检查工具")
    log.info("=" * 80)
    log.info(f"数据根目录: {data_root}")
    
    # 查找所有H5文件
    h5_files = find_h5_files(data_root)
    
    if not h5_files:
        log.error("未找到任何H5文件")
        return 1
    
    # 初始化检查器
    checker = H5FeatureChecker(data_root)
    
    # 检查每个H5文件
    all_results = {}
    for h5_file in h5_files:
        log.info(f"\n处理文件: {h5_file}")
        results = checker.check_h5_file(h5_file)
        
        # 合并结果，添加文件名前缀避免冲突
        file_prefix = os.path.basename(h5_file).replace('.h5', '')
        for key, value in results.items():
            all_results[f"{file_prefix}_{key}"] = value
    
    # 打印摘要
    checker.print_summary(all_results)
    
    # 保存详细结果到文件
    output_file = os.path.join(data_root, 'h5_check_results.txt')
    try:
        with open(output_file, 'w') as f:
            f.write("H5文件特征检查结果\n")
            f.write("=" * 80 + "\n")
            f.write(f"检查时间: {__import__('datetime').datetime.now()}\n")
            f.write(f"数据根目录: {data_root}\n")
            f.write(f"检查的文件数: {len(h5_files)}\n")
            f.write("=" * 80 + "\n\n")
            
            # 对每个文件进行详细输出
            for h5_file in h5_files:
                file_prefix = os.path.basename(h5_file).replace('.h5', '')
                f.write(f"\n文件: {h5_file}\n")
                f.write("-" * 80 + "\n")
                
                # 提取该文件的结果
                file_results = {k: v for k, v in all_results.items() if k.startswith(file_prefix)}
                
                # 按照数据集分组
                datasets = {}
                for key, stats in file_results.items():
                    # 提取数据集名称和属性
                    parts = key.split('_')
                    if len(parts) >= 3:
                        dataset_name = parts[1]
                        attr_name = '_'.join(parts[2:])
                        
                        if dataset_name not in datasets:
                            datasets[dataset_name] = {}
                        datasets[dataset_name][attr_name] = stats
                
                # 输出该文件中每个数据集的特征
                for dataset_name in sorted(datasets.keys()):
                    f.write(f"数据集: {dataset_name}\n")
                    f.write("-" * 40 + "\n")
                    
                    for attr_name, stats in sorted(datasets[dataset_name].keys()):
                        f.write(f"  属性: {attr_name}\n")
                        f.write(f"    形状: {stats.get('shape', 'N/A')}\n")
                        f.write(f"    数据类型: {stats.get('dtype', 'N/A')}\n")
                        f.write(f"    最小值: {stats.get('min', 'N/A'):.6f}\n")
                        f.write(f"    最大值: {stats.get('max', 'N/A'):.6f}\n")
                        f.write(f"    均值: {stats.get('mean', 'N/A'):.6f}\n")
                        f.write(f"    标准差: {stats.get('std', 'N/A'):.6f}\n")
                        
                        # 异常检测
                        if stats.get('has_nan', False):
                            f.write(f"    ⚠️  NaN数量: {stats.get('nan_count', 0)}\n")
                        if stats.get('has_inf', False):
                            f.write(f"    ⚠️  Inf数量: {stats.get('inf_count', 0)}\n")
                            # 详细分解
                            if 'pos_inf_count' in stats:
                                f.write(f"       - X轴Inf: {stats['pos_inf_count']}\n")
                                f.write(f"       - Y轴Inf: {stats['pos_neg_inf_count']}\n")
                                f.write(f"       - Z轴Inf: {stats['pos_zero_inf_count']}\n")
                        if stats.get('has_extreme', False):
                            f.write(f"    ⚠️  异常极值: {stats.get('extreme_value', 'N/A'):.6f}\n")
                        
                        # 维度详细信息（如果有）
                        for key, value in stats.items():
                            if key.startswith('dim_') and isinstance(value, dict):
                                f.write(f"    {key}: min={value['min']:.6f}, max={value['max']:.6f}, mean={value['mean']:.6f}, std={value['std']:.6f}\n")
                                if value.get('has_inf', False):
                                    f.write(f"       ⚠️ Inf数量: {value['inf_count']}\n")
                                if value.get('has_nan', False):
                                    f.write(f"       ⚠️ NaN数量: {value['nan_count']}\n")
                    
                    f.write("\n")
        
        log.info(f"详细结果已保存到: {output_file}")
    
    except Exception as e:
        log.error(f"保存结果到文件时出错: {e}")
        return 1
    
    log.info("检查完成")
    return 0


if __name__ == '__main__':
    sys.exit(main())

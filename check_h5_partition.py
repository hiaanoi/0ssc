"""
检查H5文件partition0层特征的详细脚本（支持NYUCAD-PC结构）

特点：
1. 专门针对NYUCAD-PC的H5文件结构
2. 检查所有特征数据集的数值范围
3. 特别关注可能导致Inf的特征计算
4. 详细的维度级别分析和报告
"""
import os
import sys
import h5py as h5
import numpy as np
from typing import Dict, List, Tuple
import logging
from datetime import datetime

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('h5_partition_check.log'),
        logging.StreamHandler()
    ]
)
log = logging.getLogger(__name__)


class DetailedH5Checker:
    """详细的H5文件检查器，针对NYUCAD-PC结构"""
    
    def __init__(self, data_root: str):
        self.data_root = data_root
        self.all_results = {}
        self.summary_stats = {
            'total_files_checked': 0,
            'files_with_inf': 0,
            'total_inf_count': 0,
            'files_with_nan': 0,
            'total_nan_count': 0,
            'datasets_with_issues': set()
        }
    
    def check_h5_file(self, h5_path: str) -> Dict:
        """
        检查单个H5文件，特别关注partition0层
        
        Returns:
            Dict: 该文件的详细检查结果
        """
        log.info(f"检查文件: {h5_path}")
        file_result = {
            'filename': os.path.basename(h5_path),
            'filepath': h5_path,
            'file_size': os.path.getsize(h5_path),
            'partitions': {},
            'has_any_issue': False
        }
        
        if not os.path.exists(h5_path):
            log.warning(f"文件不存在: {h5_path}")
            return file_result
        
        try:
            with h5.File(h5_path, 'r') as f:
                # 检查partition0层
                if 'partition0' in f:
                    file_result['partitions']['partition0'] = self._check_partition0(f)
                else:
                    log.warning(f"  文件中未找到partition0层")
                
                # 检查其他层（如果有）
                for layer_name in f.keys():
                    if layer_name.startswith('partition'):
                        file_result['partitions'][layer_name] = self._check_partition_layer(f, layer_name)
                
        except Exception as e:
            log.error(f"检查文件 {h5_path} 时出错: {e}")
            import traceback
            traceback.print_exc()
            file_result['error'] = str(e)
        
        self._update_summary(file_result)
        return file_result
    
    def _check_partition0(self, f: h5.File) -> Dict:
        """
        详细检查partition0层（最关键的一层）
        """
        partition0_result = {
            'datasets': {},
            'global_stats': {
                'has_any_inf': False,
                'has_any_nan': False,
                'inf_count': 0,
                'nan_count': 0
            }
        }
        
        partition0_group = f['partition0']
        
        # 检查每个数据集
        dataset_names = list(partition0_group.keys())
        log.info(f"  partition0层包含 {len(dataset_names)} 个数据集: {dataset_names}")
        
        for dataset_name in dataset_names:
            log.info(f"    检查数据集: {dataset_name}")
            dataset_group = partition0_group[dataset_name]
            dataset_result = self._check_dataset_dataset(f, dataset_name, dataset_group)
            partition0_result['datasets'][dataset_name] = dataset_result
            
            # 更新全局统计
            partition0_result['global_stats']['has_any_inf'] = partition0_result['global_stats']['has_any_inf'] or dataset_result.get('has_any_inf', False)
            partition0_result['global_stats']['has_any_nan'] = partition0_result['global_stats']['has_any_nan'] or dataset_result.get('has_any_nan', False)
            partition0_result['global_stats']['inf_count'] += dataset_result.get('total_inf_count', 0)
            partition0_result['global_stats']['nan_count'] += dataset_result.get('total_nan_count', 0)
        
        return partition0_result
    
    def _check_dataset_dataset(self, f: h5.File, dataset_name: str, dataset_group: h5.Group) -> Dict:
        """
        检查数据集的所有属性
        """
        dataset_result = {
            'dataset_name': dataset_name,
            'attributes': {},
            'has_any_inf': False,
            'has_any_nan': False,
            'total_inf_count': 0,
            'total_nan_count': 0,
            'issue_summary': []
        }
        
        # 检查所有属性
        for attr_name in dataset_group.keys():
            try:
                attr_data = dataset_group[attr_name]
                
                if isinstance(attr_data, h5.Dataset):
                    # 如果是数据集，递归检查每个数据集
                    log.info(f"      检查数据集属性: {attr_name}")
                    sub_datasets = list(attr_data.keys())
                    for sub_dataset_name in sub_datasets:
                        sub_dataset_group = attr_data[sub_dataset_name]
                        sub_result = self._check_dataset_dataset(f, sub_dataset_name, sub_dataset_group)
                        # 合并子数据集结果
                        for k, v in sub_result.items():
                            if k == 'attributes':
                                dataset_result['attributes'].update(v)
                            else:
                                dataset_result[f"{attr_name}_{sub_dataset_name}_{k}"] = v
                        dataset_result['has_any_inf'] = dataset_result['has_any_inf'] or sub_result.get('has_any_inf', False)
                        dataset_result['has_any_nan'] = dataset_result['has_any_nan'] or sub_result.get('has_any_nan', False)
                        dataset_result['total_inf_count'] += sub_result.get('total_inf_count', 0)
                        dataset_result['total_nan_count'] += sub_result.get('total_nan_count', 0)
                else:
                    # 检查数组属性
                    attr_result = self._check_array_attribute(f, dataset_name, attr_name, attr_data)
                    dataset_result['attributes'][attr_name] = attr_result
                    
                    if attr_result.get('has_any_inf', False):
                        dataset_result['has_any_inf'] = True
                        dataset_result['issue_summary'].append(f"{attr_name}: {attr_result['inf_count']} 个Inf")
                        dataset_result['total_inf_count'] += attr_result['inf_count']
                    
                    if attr_result.get('has_any_nan', False):
                        dataset_result['has_any_nan'] = True
                        dataset_result['issue_summary'].append(f"{attr_name}: {attr_result['nan_count']} 个NaN")
                        dataset_result['total_nan_count'] += attr_result['nan_count']
            
            except Exception as e:
                log.warning(f"      跳过属性 {attr_name}: {e}")
        
        return dataset_result
    
    def _check_array_attribute(self, f: h5.File, dataset_name: str, attr_name: str, attr_data) -> Dict:
        """
        检查数组类型的属性（数值数据）
        """
        result = {
            'attr_name': attr_name,
            'shape': None,
            'dtype': None,
            'min': None,
            'max': None,
            'mean': None,
            'std': None,
            'has_nan': False,
            'has_inf': False,
            'nan_count': 0,
            'inf_count': 0,
            'dimension_stats': {},
            'issue_details': []
        }
        
        try:
            # 读取数据
            data = attr_data[:]
            result['shape'] = data.shape
            result['dtype'] = str(data.dtype)
            
            # 基本统计
            result['min'] = float(data.min())
            result['max'] = float(data.max())
            result['mean'] = float(data.mean())
            result['std'] = float(data.std())
            
            # 检查NaN和Inf
            result['has_nan'] = np.isnan(data).any()
            result['has_inf'] = np.isinf(data).any()
            result['nan_count'] = int(np.isnan(data).sum())
            result['inf_count'] = int(np.isinf(data).sum())
            
            # 特殊属性检查
            if attr_name == 'pos':
                # pos是(N, 3)的坐标数据
                pos_x = data[:, 0]
                pos_y = data[:, 1]
                pos_z = data[:, 2]
                
                result['x_stats'] = self._analyze_axis(pos_x, 'X坐标')
                result['y_stats'] = self._analyze_axis(pos_y, 'Y坐标')
                result['z_stats'] = self._analyze_axis(pos_z, 'Z坐标')
                
                # 检查坐标异常
                if np.isinf(pos_x).any():
                    result['issue_details'].append(f"X坐标包含 {int(np.isinf(pos_x).sum())} 个Inf")
                if np.isinf(pos_y).any():
                    result['issue_details'].append(f"Y坐标包含 {int(np.isinf(pos_y).sum())} 个Inf")
                if np.isinf(pos_z).any():
                    result['issue_details'].append(f"Z坐标包含 {int(np.isinf(pos_z).sum())} 个Inf")
                
            elif attr_name == 'x':
                # x是(N, D)的特征数据
                log.info(f"        形状: {data.shape}, 特征维度: {data.shape[1]}")
                
                # 对每个特征维度进行详细分析
                for dim in range(data.shape[1]):
                    dim_data = data[:, dim]
                    dim_stats = self._analyze_dimension(dim_data, f'特征维度{dim}')
                    result['dimension_stats'][f'dim_{dim}'] = dim_stats
                    
                    if dim_stats['has_inf']:
                        result['issue_details'].append(f"维度{dim}包含 {dim_stats['inf_count']} 个Inf")
                        if dim_stats['mean'] == 0 and dim_stats['std'] == 0:
                            result['issue_details'].append(f"维度{dim}全为0（无方差）")
                
            elif 'neighbor' in attr_name.lower():
                # 邻居相关属性
                if data.ndim == 2 and data.shape[1] >= 35:
                    neighbor_data = data[:, :35]
                    result['neighbor_stats'] = self._analyze_neighbor_attributes(neighbor_data)
                    
                    if result['neighbor_stats']['has_inf']:
                        result['issue_details'].append("邻居属性包含Inf")
                
            elif 'linearity' in attr_name.lower() or 'planarity' in attr_name.lower() or 'scattering' in attr_name.lower() or 'verticality' in attr_name.lower():
                # 几何特征
                result['geometry_stats'] = self._analyze_geometric_features(data, attr_name)
                
            elif attr_name == 'node_size':
                # 节点大小属性
                if data.dtype == np.uint8:
                    node_sizes = data.astype(np.int32)
                    result['node_size_stats'] = {
                        'min': int(node_sizes.min()),
                        'max': int(node_sizes.max()),
                        'mean': float(node_sizes.mean()),
                        'zeros_count': int((node_sizes == 0).sum())
                    }
                    
                    if result['node_size_stats']['zeros_count'] > 0:
                        result['issue_details'].append(f"存在 {result['node_size_stats']['zeros_count']} 个空节点")
            
            elif 'edge_index' in attr_name.lower():
                # 边索引检查
                if data.dtype in [np.int16, np.int32]:
                    edge_indices = data
                    result['edge_index_stats'] = {
                        'min': int(edge_indices.min()),
                        'max': int(edge_indices.max()),
                        'mean': float(edge_indices.mean()),
                        'negative_count': int((edge_indices < 0).sum())
                    }
                    
                    if result['edge_index_stats']['negative_count'] > 0:
                        result['issue_details'].append(f"存在 {result['edge_index_stats']['negative_count']} 个负边索引")
        
        except Exception as e:
            log.warning(f"检查属性 {attr_name} 时出错: {e}")
            result['error'] = str(e)
        
        return result
    
    def _analyze_axis(self, axis_data: np.ndarray, axis_name: str) -> Dict:
        """分析坐标轴的统计信息"""
        stats = {
            'axis_name': axis_name,
            'min': float(axis_data.min()),
            'max': float(axis_data.max()),
            'mean': float(axis_data.mean()),
            'std': float(axis_data.std()),
            'has_nan': bool(np.isnan(axis_data).any()),
            'has_inf': bool(np.isinf(axis_data).any()),
            'nan_count': int(np.isnan(axis_data).sum()),
            'inf_count': int(np.isinf(axis_data).sum()),
            'zero_count': int((axis_data == 0).sum()),
            'range': float(axis_data.max() - axis_data.min()),
            'unique_count': len(np.unique(axis_data))
        }
        return stats
    
    def _analyze_dimension(self, dim_data: np.ndarray, dim_name: str) -> Dict:
        """分析特征维度的统计信息"""
        stats = {
            'dim_name': dim_name,
            'min': float(dim_data.min()),
            'max': float(dim_data.max()),
            'mean': float(dim_data.mean()),
            'std': float(dim_data.std()),
            'has_nan': bool(np.isnan(dim_data).any()),
            'has_inf': bool(np.isinf(dim_data).any()),
            'nan_count': int(np.isnan(dim_data).sum()),
            'inf_count': int(np.isinf(dim_data).sum()),
            'zero_count': int((dim_data == 0).sum()),
            'negative_count': int((dim_data < 0).sum()),
            'positive_count': int((dim_data > 0).sum()),
            'is_constant': bool(np.std(dim_data) == 0)
        }
        return stats
    
    def _analyze_neighbor_attributes(self, neighbor_data: np.ndarray) -> Dict:
        """分析邻居属性（前35个是索引，后面可能是数值）"""
        stats = {
            'has_any_inf': False,
            'total_inf_count': 0,
            'dimension_analysis': {}
        }
        
        # 前35列是索引
        index_data = neighbor_data[:, :35]
        stats['index_stats'] = self._analyze_array_attribute(None, "neighbor_index", index_data)
        
        if stats['index_stats'].get('has_inf', False):
            stats['has_any_inf'] = True
            stats['total_inf_count'] += stats['index_stats']['inf_count']
        
        # 如果有数值列，也检查数值列
        if neighbor_data.shape[1] > 35:
            numeric_data = neighbor_data[:, 35:]
            for col_idx in range(numeric_data.shape[1]):
                col_name = f'neighbor_col_{col_idx}'
                col_stats = self._analyze_array_attribute(None, col_name, numeric_data[:, col_idx])
                stats['dimension_analysis'][col_name] = col_stats
                
                if col_stats.get('has_inf', False):
                    stats['has_any_inf'] = True
                    stats['total_inf_count'] += col_stats['inf_count']
        
        return stats
    
    def _analyze_geometric_features(self, data: np.ndarray, feature_name: str) -> Dict:
        """分析几何特征的统计信息"""
        stats = {
            'feature_name': feature_name,
            'min': float(data.min()),
            'max': float(data.max()),
            'mean': float(data.mean()),
            'std': float(data.std()),
            'has_nan': bool(np.isnan(data).any()),
            'has_inf': bool(np.isinf(data).any()),
            'nan_count': int(np.isnan(data).sum()),
            'inf_count': int(np.isinf(data).sum()),
            'dimension_analysis': {}
        }
        
        # 如果是(4096, 1)形状，逐维分析
        if data.ndim == 2 and data.shape[1] == 1:
            dim_stats = self._analyze_dimension(data[:, 0], f'{feature_name}_dim0')
            stats['dimension_analysis']['dim0'] = dim_stats
            
            if dim_stats.get('has_inf', False):
                stats['has_any_inf'] = True
                stats['total_inf_count'] += dim_stats['inf_count']
        elif data.ndim == 2:
            # 多维几何特征
            for dim in range(data.shape[1]):
                dim_data = data[:, dim]
                dim_stats = self._analyze_dimension(dim_data, f'{feature_name}_dim{dim}')
                stats['dimension_analysis'][f'dim{dim}'] = dim_stats
                
                if dim_stats.get('has_inf', False):
                    stats['has_any_inf'] = True
                    stats['total_inf_count'] += dim_stats['inf_count']
        
        return stats
    
    def _check_partition_layer(self, f: h5.File, layer_name: str) -> Dict:
        """
        检查其他partition层
        """
        layer_result = {
            'layer_name': layer_name,
            'datasets': {},
            'global_stats': {
                'has_any_inf': False,
                'has_any_nan': False,
                'inf_count': 0,
                'nan_count': 0
            }
        }
        
        layer_group = f[layer_name]
        
        # 检查每个数据集
        for dataset_name in layer_group.keys():
            dataset_group = layer_group[dataset_name]
            dataset_result = self._check_dataset_dataset(f, dataset_name, dataset_group)
            layer_result['datasets'][dataset_name] = dataset_result
            
            # 更新全局统计
            layer_result['global_stats']['has_any_inf'] = layer_result['global_stats']['has_any_inf'] or dataset_result.get('has_any_inf', False)
            layer_result['global_stats']['has_any_nan'] = layer_result['global_stats']['has_any_nan'] or dataset_result.get('has_any_nan', False)
            layer_result['global_stats']['inf_count'] += dataset_result.get('total_inf_count', 0)
            layer_result['global_stats']['nan_count'] += dataset_result.get('total_nan_count', 0)
        
        return layer_result
    
    def _update_summary(self, file_result: Dict):
        """更新摘要统计"""
        self.summary_stats['total_files_checked'] += 1
        
        # 检查partition0层
        if 'partitions' in file_result:
            partition0 = file_result['partitions'].get('partition0', {})
            if partition0.get('global_stats', {}).get('has_any_inf', False) or partition0.get('global_stats', {}).get('has_any_nan', False):
                if 'train' in partition0.get('datasets', {}):
                    self.summary_stats['datasets_with_issues'].add(f"{file_result['filename']}/partition0/train")
                if partition0.get('global_stats', {}).get('has_any_inf', False):
                    self.summary_stats['files_with_inf'] += 1
                if partition0.get('global_stats', {}).get('has_any_nan', False):
                    self.summary_stats['files_with_nan'] += 1
                
                self.summary_stats['total_inf_count'] += partition0.get('global_stats', {}).get('inf_count', 0)
                self.summary_stats['total_nan_count'] += partition0.get('global_stats', {}).get('nan_count', 0)
        
        self.all_results[file_result['filepath']] = file_result
    
    def generate_detailed_report(self) -> str:
        """生成详细的HTML报告"""
        report_lines = []
        report_lines.append("""
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>H5 Partition0检查报告</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; background: #f5f5f5; }
        .header { background: #2c3e50; color: white; padding: 20px; margin-bottom: 20px; }
        .summary { background: #fff3cd; padding: 15px; margin-bottom: 20px; }
        .file-card { background: white; border: 1px solid #ddd; padding: 15px; margin: 10px 0; border-radius: 5px; }
        .issue { color: #dc3545; font-weight: bold; }
        .warning { color: #f57c00; font-weight: bold; }
        .success { color: #28a745; font-weight: bold; }
        table { border-collapse: collapse; width: 100%; margin-bottom: 20px; }
        th, td { border: 1px solid #ddd; padding: 8px; text-align: left; }
        th { background: #f8f9fa; }
        .stats-box { background: #f9f9f9; padding: 10px; border-radius: 3px; margin-top: 10px; }
    </style>
</head>
<body>
""")
        
        # 摘要
        report_lines.append("<div class='header'>")
        report_lines.append(f"<h1>H5 Partition0层特征检查报告</h1>")
        report_lines.append(f"<p>生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>")
        report_lines.append("</div>")
        
        # 总体摘要
        report_lines.append("<div class='summary'>")
        report_lines.append("<h2>总体摘要</h2>")
        report_lines.append(f"<p>检查文件数: <strong>{self.summary_stats['total_files_checked']}</strong></p>")
        report_lines.append(f"<p>包含Inf的文件数: <strong class='warning'>{self.summary_stats['files_with_inf']}</strong></p>")
        report_lines.append(f"<p>包含NaN的文件数: <strong class='warning'>{self.summary_stats['files_with_nan']}</strong></p>")
        report_lines.append(f"<p>总Inf值数: <strong class='issue'>{self.summary_stats['total_inf_count']}</strong></p>")
        report_lines.append(f"<p>总NaN值数: <strong class='issue'>{self.summary_stats['total_nan_count']}</strong></p>")
        report_lines.append("</div>")
        
        # 详细结果
        report_lines.append("<div class='details'>")
        report_lines.append("<h2>详细检查结果</h2>")
        
        for filepath, file_result in self.all_results.items():
            filename = file_result.get('filename', 'Unknown')
            
            report_lines.append(f"<div class='file-card'>")
            report_lines.append(f"<h3>{filename}</h3>")
            report_lines.append(f"<p>文件路径: {filepath}</p>")
            report_lines.append(f"<p>文件大小: {file_result.get('file_size', 0)} bytes</p>")
            
            if 'error' in file_result:
                report_lines.append(f"<p class='issue'>❌ 检查失败: {file_result['error']}</p>")
            else:
                if 'partitions' in file_result:
                    partition0 = file_result['partitions'].get('partition0', {})
                    
                    # 检查是否有问题
                    has_issues = (partition0.get('global_stats', {}).get('has_any_inf', False) or 
                              partition0.get('global_stats', {}).get('has_any_nan', False))
                    
                    if has_issues:
                        report_lines.append(f"<p class='warning'>⚠️ 检测到数值异常</p>")
                        
                        # 显示全局统计
                        report_lines.append(f"<div class='stats-box'>")
                        report_lines.append(f"<h4>Partition0全局统计</h4>")
                        report_lines.append(f"<table>")
                        report_lines.append("<tr><th>指标</th><th>值</th></tr>")
                        report_lines.append(f"<tr><td>Inf数量</td><td class='issue'>{partition0.get('global_stats', {}).get('inf_count', 0)}</td></tr>")
                        report_lines.append(f"<tr><td>NaN数量</td><td class='issue'>{partition0.get('global_stats', {}).get('nan_count', 0)}</td></tr>")
                        report_lines.append("</table>")
                        report_lines.append("</div>")
                        
                        # 显示有问题的数据集
                        train_data = partition0.get('datasets', {}).get('train', {})
                        if train_data:
                            report_lines.append(f"<h5>Train数据集</h5>")
                            
                            for attr_name, attr_result in train_data.get('attributes', {}).items():
                                if attr_result.get('has_any_inf', False) or attr_result.get('has_any_nan', False):
                                    report_lines.append(f"<h6>{attr_name}</h6>")
                                    report_lines.append(f"<table>")
                                    report_lines.append("<tr><th>维度/属性</th><th>形状</th><th>最小值</th><th>最大值</th><th>均值</th><th>标准差</th><th>Inf</th><th>NaN</th></tr>")
                                    
                                    # 主要统计
                                    report_lines.append(f"<tr><td>整体</td><td>{attr_result.get('shape', 'N/A')}</td>")
                                    report_lines.append(f"<td>{attr_result.get('min', 'N/A')}</td>")
                                    report_lines.append(f"<td>{attr_result.get('max', 'N/A')}</td>")
                                    report_lines.append(f"<td>{attr_result.get('mean', 'N/A')}</td>")
                                    report_lines.append(f"<td>{attr_result.get('std', 'N/A')}</td>")
                                    report_lines.append(f"<td class='issue'>{attr_result.get('inf_count', 0)}</td>")
                                    report_lines.append(f"<td class='issue'>{attr_result.get('nan_count', 0)}</td>")
                                    report_lines.append("</tr>")
                                    
                                    # 坐标分析
                                    if 'x_stats' in attr_result:
                                        for axis, axis_stats in attr_result['x_stats'].items():
                                            report_lines.append(f"<tr><td>{axis_stats.get('axis_name', 'N/A')}</td>")
                                            report_lines.append(f"<td>{axis_stats.get('min', 'N/A')}</td>")
                                            report_lines.append(f"<td>{axis_stats.get('max', 'N/A')}</td>")
                                            report_lines.append(f"<td>{axis_stats.get('mean', 'N/A')}</td>")
                                            report_lines.append(f"<td>{axis_stats.get('std', 'N/A')}</td>")
                                            report_lines.append(f"<td class='issue'>{axis_stats.get('inf_count', 0)}</td>")
                                            report_lines.append(f"<td class='issue'>{axis_stats.get('nan_count', 0)}</td>")
                                    
                                    # 维度分析
                                    for dim_name, dim_stats in attr_result.get('dimension_stats', {}).items():
                                        report_lines.append(f"<tr><td>{dim_name}</td>")
                                        report_lines.append(f"<td>{dim_stats.get('min', 'N/A')}</td>")
                                        report_lines.append(f"<td>{dim_stats.get('max', 'N/A')}</td>")
                                        report_lines.append(f"<td>{dim_stats.get('mean', 'N/A')}</td>")
                                        report_lines.append(f"<td>{dim_stats.get('std', 'N/A')}</td>")
                                        report_lines.append(f"<td class='issue'>{dim_stats.get('inf_count', 0)}</td>")
                                        report_lines.append(f"<td class='issue'>{dim_stats.get('nan_count', 0)}</td>")
                                    
                                    report_lines.append("</table>")
                        else:
                            report_lines.append("<p class='success'>✓ 无数值异常</p>")
                    else:
                        report_lines.append("<p class='success'>✓ 无数值异常</p>")
                else:
                    report_lines.append("<p class='success'>✓ 无数值异常</p>")
                
                # 显示问题详情
                if train_data:
                    issues = train_data.get('attributes', {}).get('pos', {}).get('issue_details', [])
                    if issues:
                        report_lines.append(f"<h5>问题详情</h5>")
                        report_lines.append("<ul>")
                        for issue in issues[:10]:  # 最多显示10个问题
                            report_lines.append(f"<li class='issue'>{issue}</li>")
                        if len(issues) > 10:
                            report_lines.append(f"<li>... 还有 {len(issues) - 10} 个其他问题</li>")
                        report_lines.append("</ul>")
            else:
                report_lines.append("<p class='success'>✓ 无partition0层</p>")
            
            report_lines.append("</div>")
        
        report_lines.append("</div>")
        
        # 页脚
        report_lines.append("<div class='footer'>")
        report_lines.append("<p><small>报告生成: H5 Partition0检查工具</small></p>")
        report_lines.append("</div>")
        report_lines.append("</body>")
        report_lines.append("</html>")
        
        return '\n'.join(report_lines)
    
    def generate_text_report(self) -> str:
        """生成文本格式的报告"""
        report_lines = []
        report_lines.append("=" * 80)
        report_lines.append("H5 Partition0层特征检查报告")
        report_lines.append("=" * 80)
        report_lines.append(f"\n生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report_lines.append(f"\n数据根目录: {self.data_root}")
        report_lines.append("\n")
        
        # 总体摘要
        report_lines.append("总体摘要")
        report_lines.append("-" * 80)
        report_lines.append(f"检查文件数: {self.summary_stats['total_files_checked']}")
        report_lines.append(f"包含Inf的文件数: {self.summary_stats['files_with_inf']}")
        report_lines.append(f"包含NaN的文件数: {self.summary_stats['files_with_nan']}")
        report_lines.append(f"总Inf值数: {self.summary_stats['total_inf_count']}")
        report_lines.append(f"总NaN值数: {self.summary_stats['total_nan_count']}")
        report_lines.append(f"问题数据集数: {len(self.summary_stats['datasets_with_issues'])}")
        report_lines.append("-" * 80)
        report_lines.append("\n")
        
        # 详细结果
        report_lines.append("详细检查结果")
        report_lines.append("-" * 80)
        
        for filepath, file_result in self.all_results.items():
            filename = file_result.get('filename', 'Unknown')
            report_lines.append(f"\n文件: {filename}")
            report_lines.append(f"路径: {filepath}")
            report_lines.append("-" * 80)
            
            if 'error' in file_result:
                report_lines.append(f"❌ 检查失败: {file_result['error']}")
                continue
            
            if 'partitions' in file_result:
                partition0 = file_result['partitions'].get('partition0', {})
                train_data = partition0.get('datasets', {}).get('train', {})
                
                if train_data:
                    # 检查是否有问题
                    has_issues = (train_data.get('global_stats', {}).get('has_any_inf', False) or 
                                  train_data.get('global_stats', {}).get('has_any_nan', False))
                    
                    if has_issues:
                        report_lines.append(f"  ⚠️ 检测到数值异常")
                        
                        # Partition0全局统计
                        report_lines.append("\n  Partition0全局统计:")
                        report_lines.append(f"    Inf数量: {partition0.get('global_stats', {}).get('inf_count', 0)}")
                        report_lines.append(f"    NaN数量: {partition0.get('global_stats', {}).get('nan_count', 0)}")
                        
                        # 问题属性
                        report_lines.append("\n  有问题的属性:")
                        for attr_name, attr_result in train_data.get('attributes', {}).items():
                            if attr_result.get('has_any_inf', False) or attr_result.get('has_any_nan', False):
                                report_lines.append(f"    - {attr_name}")
                                report_lines.append(f"      Inf数量: {attr_result.get('inf_count', 0)}")
                                report_lines.append(f"      NaN数量: {attr_result.get('nan_count', 0)}")
                                
                                # 显示问题详情
                                issue_details = attr_result.get('issue_details', [])
                                if issue_details:
                                    report_lines.append(f"      问题详情:")
                                    for i, detail in enumerate(issue_details[:5]):  # 最多显示5个
                                        report_lines.append(f"        {i+1}. {detail}")
                                    if len(issue_details) > 5:
                                        report_lines.append(f"        ... 还有 {len(issue_details) - 5} 个其他问题")
                    else:
                        report_lines.append("  ✓ 无数值异常")
                else:
                    report_lines.append("  ✓ 无partition0层")
            else:
                report_lines.append("  无partition0层")
            
            report_lines.append("\n" + "-" * 80)
        
        report_lines.append("\n")
        report_lines.append("问题数据集汇总:")
        report_lines.append("-" * 80)
        for dataset in sorted(self.summary_stats['datasets_with_issues']):
            report_lines.append(f"  - {dataset}")
        report_lines.append("-" * 80)
        
        report_lines.append("\n" + "=" * 80)
        
        return '\n'.join(report_lines)


def find_h5_files(base_path: str, dataset_types: List[str] = None) -> List[str]:
    """查找指定路径下的H5文件"""
    h5_files = []
    
    if dataset_types is None:
        dataset_types = ['ssc-pc', 'nyucad_pc']
    
    for dataset_type in dataset_types:
        preprocess_path = os.path.join(base_path, dataset_type, 'preprocess')
        
        if os.path.exists(preprocess_path):
            log.info(f"搜索 {dataset_type}/preprocess 目录...")
            for root, dirs, files in os.walk(preprocess_path):
                for file in files:
                    if file.endswith('.h5'):
                        h5_files.append(os.path.join(root, file))
                        log.info(f"  找到: {os.path.basename(file)}")
        else:
            log.warning(f"目录不存在: {preprocess_path}")
    
    log.info(f"总共找到 {len(h5_files)} 个H5文件")
    return h5_files


def main():
    """主函数"""
    # 数据根目录
    data_root = '/root/autodl-tmp/0ssc'
    
    log.info("=" * 80)
    log.info("H5 Partition0层特征检查工具（详细版本）")
    log.info("=" * 80)
    log.info(f"数据根目录: {data_root}")
    log.info(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # 查找H5文件
    h5_files = find_h5_files(data_root)
    
    if not h5_files:
        log.error("未找到任何H5文件")
        log.info("请确保数据位于正确的路径下")
        return 1
    
    # 初始化检查器
    checker = DetailedH5Checker(data_root)
    
    # 检查每个文件
    for h5_file in h5_files:
        try:
            log.info(f"\n{'=' * 80}")
            log.info(f"处理文件: {h5_file}")
            log.info(f"{'=' * 80}")
            checker.check_h5_file(h5_file)
        except Exception as e:
            log.error(f"处理文件 {h5_file} 时出错: {e}")
            import traceback
            traceback.print_exc()
    
    # 生成报告
    log.info(f"\n{'=' * 80}")
    log.info("生成报告...")
    
    html_report = checker.generate_detailed_report()
    text_report = checker.generate_text_report()
    
    # 保存HTML报告
    html_report_file = os.path.join(data_root, 'h5_partition_check_report.html')
    try:
        with open(html_report_file, 'w') as f:
            f.write(html_report)
        log.info(f"HTML报告已保存到: {html_report_file}")
    except Exception as e:
        log.error(f"保存HTML报告时出错: {e}")
    
    # 保存文本报告
    text_report_file = os.path.join(data_root, 'h5_partition_check_report.txt')
    try:
        with open(text_report_file, 'w') as f:
            f.write(text_report)
        log.info(f"文本报告已保存到: {text_report_file}")
    except Exception as e:
        log.error(f"保存文本报告时出错: {e}")
    
    log.info("=" * 80)
    log.info("检查完成")
    log.info(f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log.info("=" * 80)
    
    # 返回退出代码：如果有Inf则返回1，否则返回0
    exit_code = 1 if checker.summary_stats['total_inf_count'] > 0 or checker.summary_stats['total_nan_count'] > 0 else 0
    return exit_code


if __name__ == '__main__':
    sys.exit(main())

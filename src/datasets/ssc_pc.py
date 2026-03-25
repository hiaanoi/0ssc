import os
import os.path as osp
import sys
import glob
import torch
import shutil
import logging
import numpy as np
from zipfile import ZipFile
from typing import List, Dict
from torch_geometric.data.extract import extract_zip

from src.datasets import BaseDataset
from src.data import Data, NAG, InstanceData
from src.datasets.ssc_pc_config import *
from src.utils.neighbors import knn_2
from src.utils.color import to_float_rgb


DIR = os.path.dirname(os.path.realpath(__file__))
log = logging.getLogger(__name__)


# 解决DataLoader文件描述符问题
import torch.multiprocessing
torch.multiprocessing.set_sharing_strategy('file_system')


__all__ = ['ssc_pc']


########################################################################
#                                 Utils                                #
########################################################################

def read_ssc_pc_input(
        filepath: str,
        xyz: bool = True,
        rgb: bool = True
) -> Data:
    """读取SSC-PC输入残缺点云（.npy格式，无语义标签）"""
    data_input = Data()
    npy_data = np.load(filepath)  # 形状：(N,3) 或 (N,6)

    if xyz:
        pos = torch.from_numpy(npy_data[:, :3]).float()
        data_input.pos = pos

    if rgb and npy_data.shape[1] >= 6:
        data_input.rgb = torch.from_numpy(npy_data[:, 3:6]).float()

    return data_input


def read_ssc_pc_gt(
        filepath: str,
        xyz: bool = True,
        rgb: bool = False,
        semantic: bool = True,
        remap: bool = False
) -> Data:
    """读取SSC-PC真值完整点云（.npy格式，含语义标签）
    
    注意：SSC-PC数据集的标签已经是trainID（0-15），不需要映射
    """
    data_gt = Data()
    npy_data = np.load(filepath)  # 形状：(N,4) 或 (N,7)

    if xyz:
        pos = torch.from_numpy(npy_data[:, :3]).float()
        data_gt.pos = pos

    if rgb and npy_data.shape[1] >= 7:
        data_gt.rgb = torch.from_numpy(npy_data[:, 3:6]).float()

    if semantic:
        # SSC-PC标签已经是trainID（0-15），直接使用
        y = torch.from_numpy(npy_data[:, 3].astype(np.int64))
        data_gt.y = y

    return data_gt


########################################################################
#                            SSC-PC Dataset                            #
########################################################################

class ssc_pc(BaseDataset):
    """SSC-PC数据集（语义补全任务专用，完整NAG预处理版本）

    __getitem__ 返回 (input_nag, gt_nag) 配对元组，
    DataModule 的 on_after_batch_transfer 负责拆分并分别 batch。
    """

    _form_url = SSCPC_URL
    _trainval_zip_name = None
    _test_zip_name = None
    _unzip_name = "SSC-PC"

    
    @property
    def class_names(self) -> List[str]:
        """返回类别名称列表（16类）"""
        return CLASS_NAMES
    
    @property
    def num_classes(self) -> int:
        """返回类别数量（16类）"""
        return SSCPC_NUM_CLASSES  # 16

    @property
    def stuff_classes(self) -> List[int]:
        return STUFF_CLASSES

    @property
    def class_colors(self) -> List[List[int]]:
        return CLASS_COLORS

    @property
    def all_base_cloud_ids(self) -> Dict[str, List[str]]:
        cloud_ids = {}
        for stage in ['train', 'val', 'test']:
            scene_list = WINDOWS.get(stage, [])
            stage_ids = []
            for scene in scene_list:
                stage_ids.append(f"{scene}_input")
                stage_ids.append(f"{scene}_gt")
            cloud_ids[stage] = stage_ids
        return cloud_ids

    def _build_pair_index(self):
        """构建 scene 配对索引: List[(input_idx, gt_idx)]"""
        if hasattr(self, '_pairs'):
            return
        id_to_idx = {cid: i for i, cid in enumerate(self.cloud_ids)}
        self._pairs = []
        for cid in self.cloud_ids:
            if cid.endswith('_input'):
                scene = cid.replace('_input', '')
                gt_id = f'{scene}_gt'
                if gt_id in id_to_idx:
                    self._pairs.append((id_to_idx[cid], id_to_idx[gt_id]))

    def __len__(self):
        self._build_pair_index()
        return len(self._pairs)

    def __getitem__(self, idx):
        """返回 (input_nag, gt_nag) 配对"""
        self._build_pair_index()
        input_idx, gt_idx = self._pairs[idx]

        input_nag = NAG.load(
            self.processed_paths[input_idx],
            keys_low=self.point_load_keys,
            keys=self.segment_load_keys)
        gt_nag = NAG.load(
            self.processed_paths[gt_idx],
            keys_low=self.point_load_keys,
            keys=self.segment_load_keys)

        if self.transform is not None:
            input_nag = self.transform(input_nag)
            gt_nag = self.transform(gt_nag)

        return input_nag, gt_nag

    def get_class_weight(self, smooth='sqrt'):
        """Compute class weights from GT NAGs only."""
        assert smooth in [None, 'sqrt', 'log']
        self._build_pair_index()
        # Use first GT to determine num_levels
        _, gt_idx = self._pairs[0]
        nag = NAG.load(self.processed_paths[gt_idx], keys_low=['y'])
        low = nag.num_levels - 1
        if nag[low].y is None:
            return None
        del nag

        counts = torch.zeros(self.num_classes)
        for _, gt_idx in self._pairs:
            y = NAG.load(
                self.processed_paths[gt_idx], low=low, keys_low=['y'])[0].y
            if y.dim() == 2:
                counts += y.sum(dim=0)[:self.num_classes]
            else:
                # 1D per-point labels: bin count
                for c in range(self.num_classes):
                    counts[c] += (y == c).sum()

        if smooth == 'sqrt':
            counts = counts.sqrt()
        if smooth == 'log':
            counts = counts.log()
        weights = 1 / (counts + 1)
        weights /= weights.sum()
        return weights

    def download_dataset(self) -> None:
        """下载并解压SSC-PC数据集"""
        log.info("SSC-PC数据集需要手动下载和预处理")
        log.info(f"请确保数据集位于: {self.raw_dir}")
        log.info(f"预期文件结构:\n{self.raw_file_structure}")

    def read_single_raw_cloud(self, raw_cloud_path: str) -> 'Data':
        """根据文件名自动区分Input/GT，调用对应读取方法"""
        if '_input' in raw_cloud_path:
            return read_ssc_pc_input(raw_cloud_path)
        elif '_gt' in raw_cloud_path:
            # SSC-PC数据已经是trainID（0-15），不需要remap
            return read_ssc_pc_gt(raw_cloud_path, rgb=True, semantic=True, remap=False)
        else:
            raise ValueError(
                f"Cannot recognize file type. Expected '_input.npy' or '_gt.npy', "
                f"but got: {raw_cloud_path}")

    def _process_single_cloud(self, cloud_path: str) -> None:
        """Override: GT files skip pre_transform to preserve exact point count."""
        if osp.exists(cloud_path):
            return

        os.makedirs(osp.dirname(cloud_path), exist_ok=True)
        raw_path = self.processed_to_raw_path(cloud_path)
        data = self.sanitized_read_single_raw_cloud(raw_path)

        # GT files: wrap as single-level NAG without pre_transform
        if '_gt' in cloud_path:
            nag = NAG([data])
        elif self.pre_transform is not None:
            nag = self.pre_transform(data)
        else:
            nag = NAG([data])

        nag.save(cloud_path, y_to_csr=self.save_y_to_csr,
                 pos_dtype=self.save_pos_dtype, fp_dtype=self.save_fp_dtype)

    @property
    def raw_file_structure(self) -> str:
        """SSC-PC原始文件结构"""
        return f"""
    {self.root}/
    └── SSC-PC/
            ├── Bathroom/
            |    ├── {{scene_name}}_input.npy  # 输入残缺点云 (N, 3)
            |    └── {{scene_name}}_gt.npy     # 真值完整点云 (N, 4), 标签0-15
            ├── Bedroom/
            ├── Livingroom/
            ├── Office/
            ├── train_database.yaml
            ├── test_database.yaml
            └── processed/
                ...
        """

    def processed_to_raw_path(self, processed_path: str) -> str:
        """重写：使用 id_to_relative_raw_path 构建正确的原始数据路径"""
        # 从 processed_path 提取 cloud_id
        stage, hash_dir, cloud_id = \
            osp.splitext(processed_path)[0].split(os.sep)[-3:]
        
        # 使用 id_to_relative_raw_path 获取相对路径
        relative_path = self.id_to_relative_raw_path(cloud_id)
        
        # 拼接完整路径
        return osp.join(self.raw_dir, relative_path)

    def id_to_relative_raw_path(self, id: str) -> str:
        """ID到相对原始路径的映射
        
        SSC-PC数据结构：
        - 数据按场景类型分类（Bathroom, Bedroom, Livingroom, Office）
        - 文件命名：{scene_name}_input.npy 和 {scene_name}_gt.npy
        - 从scene_name中提取场景类型
        """
        base_id = self.id_to_base_id(id)

        # 提取场景名和文件类型
        if base_id.endswith('_input'):
            scene_name = base_id.replace('_input', '')
            filename = f'{scene_name}_input.npy'
        elif base_id.endswith('_gt'):
            scene_name = base_id.replace('_gt', '')
            filename = f'{scene_name}_gt.npy'
        else:
            raise ValueError(f"Unrecognized cloud ID: {base_id}")

        # 从scene_name推断场景类型
        # SSC-PC命名格式：{id}_{SceneType}_{sub_scene}_{view}
        # 例如：01_Bathroom_00_1 -> scene_type = Bathroom
        parts = scene_name.split('_')
        if len(parts) >= 2:
            scene_type = parts[1]  # Bathroom, Bedroom, Livingroom, Office
        else:
            raise ValueError(f"Cannot parse scene type from scene_name: {scene_name}")
        
        return osp.join(scene_type, filename)
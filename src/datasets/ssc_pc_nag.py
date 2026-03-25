import os
import os.path as osp
import numpy as np
import torch
from typing import List, Dict, Tuple
from torch_geometric.data import Data

from src.datasets.base import BaseDataset
from src.datasets.ssc_pc_config import CLASS_NAMES, CLASS_COLORS, WINDOWS
from src.data import NAG


def read_ssc_pc_input(filepath: str) -> Data:
    """读取ssc_pc输入点云（缺失部分，不带语义标签）"""
    data = Data()
    npy = np.load(filepath)  # 形状：(N,3) 或 (N,6)

    # 数值校验：检查输入数据中是否存在 NaN、Inf 或异常极值
    if np.isnan(npy).any():
        raise ValueError(f"NaN detected in input data: {filepath}")
    if np.isinf(npy).any():
        raise ValueError(f"Inf detected in input data: {filepath}")
    if np.abs(npy).max() > 1e6:  # 检查异常极值
        raise ValueError(f"Extreme values detected in input data: {filepath}, max={np.abs(npy).max()}")

    data.pos = torch.from_numpy(npy[:,:3]).float()

    if npy.shape[1] >= 6:   # 如果带有 RGB
        data.rgb = torch.from_numpy(npy[:, 3:6]).float()

    return data

def read_ssc_pc_gt(filepath: str) -> Data:
    """读取 SSC-PC GT 点云（完整场景 + 语义标签）"""
    data = Data()
    npy = np.load(filepath)      # (N,4) 或 (N,7)

    # 数值校验：检查GT数据中是否存在 NaN、Inf 或异常极值
    if np.isnan(npy[:,:3]).any():  # 只检查坐标，不检查标签
        raise ValueError(f"NaN detected in GT data: {filepath}")
    if np.isinf(npy[:,:3]).any():
        raise ValueError(f"Inf detected in GT data: {filepath}")
    if np.abs(npy[:,:3]).max() > 1e6:  # 检查异常极值
        raise ValueError(f"Extreme values detected in GT data: {filepath}, max={np.abs(npy[:,:3]).max()}")

    data.pos = torch.from_numpy(npy[:,:3]).float()
    if npy.shape[1] >= 7:       # GT 若也有 RGB
        data.rgb = torch.from_numpy(npy[:, 3:6]).float()
     # 语义标签保持原始 0-15，不做映射
    labels = torch.from_numpy(npy[:, -1].astype(np.int64))
    # 检查标签范围是否有效
    if labels.min() < 0 or labels.max() > 15:
        raise ValueError(f"Invalid label range in GT data: {filepath}, min={labels.min()}, max={labels.max()}")
    data.y = labels
    return data


class SSCPCNAG(BaseDataset):
    """SSC-PC 数据集（NAG版本，生成/加载 h5）"""

    _form_url = ""        # 不自动下载
    _trainval_zip_name = None
    _test_zip_name = None
    _unzip_name = "ssc_pc"

    def __init__(self, root: str, split: str = "train", **kwargs):
        super().__init__(root=root, split=split, **kwargs)
        self._pairs = None     # lazy 构建 input/gt 配对


    @property
    def all_base_cloud_ids(self) -> Dict[str, List[str]]:
        cloud_ids = {}
        for stage, scenes in WINDOWS.items():    # WINDOWS 在 config 里定义
            ids = []
            for scene in scenes:
                ids.append(f"{scene}_input")
                ids.append(f"{scene}_gt")
            cloud_ids[stage] = ids
        return cloud_ids

    def _build_pair_index(self):
        if self._pairs is not None:
            return
        id_to_idx = {cid: i for i, cid in enumerate(self.cloud_ids)}
        _pairs = []
        for cid in self.cloud_ids:
            if cid.endswith("_input"):
                scene = cid[:-6]
                gt_id = f"{scene}_gt"
                if gt_id in id_to_idx:
                    _pairs.append((id_to_idx[cid], id_to_idx[gt_id]))
        self._pairs = _pairs

    def __len__(self) -> int:
        self._build_pair_index()
        return len(self._pairs)

    def id_to_relative_raw_path(self, cloud_id: str) -> str:
        scene_name, suffix = cloud_id.rsplit("_", 1)
        filename = f"{scene_name}_{suffix}.npy"

        split_dir = "test" if scene_name in WINDOWS["test"] else "train"
        return osp.join(split_dir, filename)

    def processed_to_raw_path(self, processed_path: str) -> str:
        parts = osp.splitext(processed_path)[0].split(os.sep)
        cloud_id = parts[-1]
        scene_name, suffix = cloud_id.rsplit("_", 1)
        filename = f"{scene_name}_{suffix}.npy"
        split_dir = "test" if scene_name in WINDOWS["test"] else "train"
        return osp.join(self.raw_dir, split_dir, filename)

    def read_single_raw_cloud(self, raw_cloud_path: str) -> Data:
        if raw_cloud_path.endswith("_input.npy"):
            return read_ssc_pc_input(raw_cloud_path)
        elif raw_cloud_path.endswith("_gt.npy"):
            return read_ssc_pc_gt(raw_cloud_path)
        else:
            raise ValueError(f"Unrecognized file type: {raw_cloud_path}")

    def _process_single_cloud(self, processed_path: str) -> None:
        if osp.exists(processed_path):
            return

        os.makedirs(osp.dirname(processed_path), exist_ok=True)
        raw_path = self.processed_to_raw_path(processed_path)
        data = self.sanitized_read_single_raw_cloud(raw_path)

        if self.pre_transform is not None:
            data = self.pre_transform(data)

        nag = NAG()
        nag.add_level(data)
        nag.save(processed_path)

    def __getitem__(self, idx: int):
        self._build_pair_index()
        input_idx, gt_idx = self._pairs[idx]

        input_nag = NAG.load(self.processed_paths[input_idx],
                             keys_low=self.point_load_keys,
                             keys=self.segment_load_keys)
        gt_nag = NAG.load(self.processed_paths[gt_idx],
                             keys_low=self.point_load_keys,
                             keys=self.segment_load_keys)
        return input_nag, gt_nag
        
    @property
    def class_names(self) -> List[str]:
        return CLASS_NAMES

    @property
    def class_colors(self):
        return CLASS_COLORS
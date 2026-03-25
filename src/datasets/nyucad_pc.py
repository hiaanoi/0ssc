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
# 同目录下导入config（完全遵循KITTI调用逻辑）
from src.datasets.nyucad_pc_config import *
from src.utils.neighbors import knn_2
from src.utils.color import to_float_rgb


DIR = os.path.dirname(os.path.realpath(__file__))
log = logging.getLogger(__name__)


# 解决DataLoader文件描述符问题（与KITTI一致）
import torch.multiprocessing
torch.multiprocessing.set_sharing_strategy('file_system')


__all__ = ['nyucad_pc']


########################################################################
#                                 Utils                                #
########################################################################
# 【保留原有双方法】分别读取Input（残缺点云，无标签）和GT（完整点云，带标签），适配语义补全

def read_nyucad_pc_input(
        filepath: str,
        xyz: bool = True,
        rgb: bool = True
) -> Data:
    """读取nyucad_pc输入残缺点云（.npy格式，无语义标签，仅坐标+RGB）"""
    data_input = Data()
    npy_data = np.load(filepath)  # 形状：(N,3) 或 (N,6)

    if xyz:
        pos = torch.from_numpy(npy_data[:, :3]).float()
        data_input.pos = pos

    if rgb and npy_data.shape[1] >= 6:
        data_input.rgb = torch.from_numpy(npy_data[:, 3:6]).float()

    return data_input


def read_nyucad_pc_gt(
        filepath: str,
        xyz: bool = True,
        rgb: bool = False,
        semantic: bool = True,
        remap: bool = False
) -> Data:
    """读取nyucad_pc真值完整点云（.npy格式，含语义标签，支持标签映射）"""
    data_gt = Data()
    npy_data = np.load(filepath)  # 形状：(N,4) 或 (N,7)

    if xyz:
        pos = torch.from_numpy(npy_data[:, :3]).float()
        data_gt.pos = pos

    if rgb and npy_data.shape[1] >= 7:
        data_gt.rgb = torch.from_numpy(npy_data[:, 3:6]).float()

    if semantic:
        y = torch.from_numpy(npy_data[:, 3].astype(np.int64))
        data_gt.y = torch.from_numpy(ID2TRAINID)[y] if remap else y

    return data_gt


########################################################################
#                               nyucad_pc Dataset                         #
########################################################################

class nyucad_pc(BaseDataset):
    """NYUCAD数据集（语义补全任务专用，Input=残缺点云，GT=完整点云）

    __getitem__ 返回 (input_nag, gt_nag) 配对元组，
    DataModule 的 on_after_batch_transfer 负责拆分并分别 batch。
    """

    _form_url = NYUCAD_URL
    _trainval_zip_name = NYUCAD_TRAINVAL_ZIP_NAME
    _test_zip_name = NYUCAD_TEST_ZIP_NAME
    _unzip_name = NYUCAD_UNZIP_NAME

    @property
    def class_names(self) -> List[str]:
        return CLASS_NAMES

    @property
    def num_classes(self) -> int:
        return NYUCAD_NUM_CLASSES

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
                stage_ids.append(f"{scene}_inputcolored")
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
            if cid.endswith('_inputcolored'):
                scene = cid.replace('_inputcolored', '')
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
        """下载并解压NYUCAD数据集（与KITTI逻辑一致）"""
        zip_name = self._test_zip_name if self.stage == 'test' else self._trainval_zip_name
        zip_path = osp.join(self.root, zip_name)

        if not osp.exists(zip_path):
            msg = "nyucad_pc训练/验证集" if self.stage != 'test' else "nyucad_pc测试集"
            log.error(
                f"\nnyucad_pc不支持自动下载，请手动从{self._form_url}下载{zip_name}到{self.root}/\n"
                f"下载后重新运行，将自动解压至：\n{self.raw_file_structure}\n"
            )
            sys.exit(1)

        # 解压并整理目录结构
        extract_zip(zip_path, self.raw_dir)
        stage = 'test' if self.stage == 'test' else 'train'
        src_dir = osp.join(self.raw_dir, self._unzip_name, stage)
        
        if osp.exists(src_dir):
            for seq in os.listdir(src_dir):
                shutil.move(osp.join(src_dir, seq), osp.join(self.raw_dir, self._unzip_name))
            shutil.rmtree(src_dir)

    def read_single_raw_cloud(self, raw_cloud_path: str) -> 'Data':
      """根据文件名自动区分Input/GT，调用对应读取方法"""
      if 'inputcolored' in raw_cloud_path:
          return read_nyucad_pc_input(raw_cloud_path)
      elif 'gt' in raw_cloud_path:
          return read_nyucad_pc_gt(raw_cloud_path, rgb=True, semantic=True, remap=True)
      else:
          raise ValueError(
              f"Cannot recognize file type. Expected '_inputcolored.npy' or '_gt.npy', "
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
        """nyucad_pc原始文件结构（适配语义补全的Input/GT双文件）"""
        return f"""
    {self.root}/
    └── nyucad_pc/
            └── raw/        
            |    └── train/            # 场景目录（与scene_name一致）
            |    |    ├── {{scene_name}}_inputcolored.npy  # 输入残缺点云
            |    |    └── {{scene_name}}_gt.npy     # 真值完整点云
            |    └── test/            # 场景目录（与scene_name一致）
            |    |    ├── {{scene_name}}_inputcolored.npy  # 输入残缺点云
            |        └── {{scene_name}}_gt.npy
            └── processed/
                ...
        """

    def id_to_relative_raw_path(self, id: str) -> str:
        base_id = self.id_to_base_id(id)

      # 提取场景名（去除_inputcolored或_gt后缀）
        if base_id.endswith('_inputcolored'):
            scene_name = base_id.replace('_inputcolored', '')
            filename = f'{scene_name}_inputcolored.npy'
        elif base_id.endswith('_gt'):
            scene_name = base_id.replace('_gt', '')
            filename = f'{scene_name}_gt.npy'
        else:
            raise ValueError(f"Unrecognized cloud ID: {base_id}")

      # ✅ 关键修改：根据场景名判断属于train还是test目录
      # val场景也在train目录下（因为val是train的子集）
        if scene_name in WINDOWS['test']:
            return osp.join('test', filename)
        else:
          # train和val的场景都在train目录
            return osp.join('train', filename)

    def processed_to_raw_path(self, processed_path: str) -> str:
      """从处理后路径反向获取原始文件路径"""
      # 从 processed 路径提取信息
      # 例如：processed/train/{hash}/1000_bedroom_0057_3_inputcolored.h5
      parts = osp.splitext(processed_path)[0].split(os.sep)
      cloud_id = parts[-1]  # 例如：'scene1_inputcolored'

      base_cloud_id = self.id_to_base_id(cloud_id)

      # 提取场景名和文件类型
      if base_cloud_id.endswith('_inputcolored'):
          scene_name = base_cloud_id.replace('_inputcolored', '')
          filename = f'{scene_name}_inputcolored.npy'
      elif base_cloud_id.endswith('_gt'):
          scene_name = base_cloud_id.replace('_gt', '')
          filename = f'{scene_name}_gt.npy'
      else:
          raise ValueError(f"Unrecognized cloud ID: {cloud_id}")

      # ✅ 使用与id_to_relative_raw_path相同的逻辑
      if scene_name in WINDOWS['test']:
          subdir = 'test'
      else:
          subdir = 'train'  # train和val都在这里

      return osp.join(self.raw_dir, subdir, filename)

    def make_submission(
            self,
            idx: int,
            pred: torch.Tensor,
            pos: torch.Tensor,
            submission_dir: str = None
    ) -> None:
        """生成语义补全提交文件（基于GT完整点云坐标对齐）"""
        if self.xy_tiling or self.pc_tiling:
            raise NotImplementedError("NYUCAD暂不支持分块提交")

        if pred.dim() != 1:
            raise ValueError(f"提交预测需为1D张量，当前形状：{pred.shape}")

        # 初始化提交目录
        submission_dir = submission_dir or self.submission_dir
        os.makedirs(submission_dir, exist_ok=True)

        # 获取Input路径，并替换为GT路径（用于坐标对齐）
        raw_input_path = osp.join(self.raw_dir, self.id_to_relative_raw_path(self.cloud_ids[idx]))
        raw_gt_path = raw_input_path.replace("inputcolored", "gt")
        data_raw = read_NYUCAD_gt(raw_gt_path, semantic=False, remap=False)

        # KNN坐标对齐
        neighbors = knn_2(pos, data_raw.pos, 1, r_max=1)[0]
        pred_raw = pred[neighbors]

        # 标签映射回原始ID
        pred_remapped = TRAINID2ID[np.asarray(pred_raw)].astype(np.uint8)

        # 保存提交文件
        scene_name = self.id_to_base_id(self.cloud_ids[idx])
        np.save(osp.join(submission_dir, f'{scene_name}.npy'), pred_remapped)

    def finalize_submission(self, submission_dir: str) -> None:
        """打包提交文件（与KITTI逻辑一致）"""
        with ZipFile(f'{submission_dir}.zip', 'w') as zipObj:
            for p in glob.glob(osp.join(submission_dir, '*.npy')):
                zipObj.write(p)
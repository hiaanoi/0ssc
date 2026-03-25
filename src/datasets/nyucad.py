from typing import List

import yaml
import numpy as np
from torch.utils.data import Dataset

# from src.datasets.nyucad_pc_config import labels as NYUCAD_LABELS


def load_yaml(filepath):
    with open(filepath, encoding="utf-8") as sv_fl:
        file = yaml.load(sv_fl, Loader=yaml.CSafeLoader)
    return file


# Build label mapping: original ID (1-11) → trainId (0-10)
# Index 0 maps to -1 (ignore), indices 1-11 map to corresponding trainId
# _max_id = max(l.id for l in NYUCAD_LABELS)
# _ID2TRAINID = np.full(_max_id + 1, -1, dtype=np.int64)
# for l in NYUCAD_LABELS:
#     _ID2TRAINID[l.id] = l.trainId


__all__ = ['NYUCAD']
# class NYUCAD(Dataset):
#     def __init__(self, data_path, train: bool, transform=None):
#         mode = "train" if train else "test"

#         data_attr = load_yaml(f"{data_path}/{mode}_database.yaml")
#         self.data_path: List[str] = [
#             f'{data_path}/{mode}/{attr["scene_name"]}' for attr in data_attr
#         ]

#         self.transform = transform

#     def __len__(self):
#         return len(self.data_path)

#     def __getitem__(self, index):
#         in_xyz = np.load(f"{self.data_path[index]}_input.npy")
#         gt_xyzl = np.load(f"{self.data_path[index]}_gt.npy")

#         # Remap labels from original ID (1-11) to trainId (0-10)
#         raw_labels = gt_xyzl[:, 3].astype(np.int64)
#         gt_xyzl[:, 3] = _ID2TRAINID[raw_labels]

#         return in_xyz, gt_xyzl

class NYUCAD(Dataset):
    def __init__(self, data_path, train: bool, transform=None):
        mode = "train" if train else "test"

        data_attr = load_yaml(f"{data_path}/{mode}_database.yaml")
        self.data_path: List[str] = [
            f'{data_path}/{mode}/{attr["scene_name"]}' for attr in data_attr
        ]

        self.transform = transform

    def __len__(self):
        return len(self.data_path)

    def __getitem__(self, index):
        in_xyz = np.load(f"{self.data_path[index]}_input.npy")
        gt_xyzl = np.load(f"{self.data_path[index]}_gt.npy")

        return in_xyz, gt_xyzl
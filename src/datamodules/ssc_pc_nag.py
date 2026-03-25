import logging
from typing import Any

import torch
from torch.utils.data import DataLoader

from src.datamodules.base import BaseDataModule
from src.datasets import ssc_pc_nag
from src.data import NAGBatch
from src.transforms import NAGCast

log = logging.getLogger(__name__)


class SSCPCNAGDataModule(BaseDataModule):
    """DataModule for SSC-PC NAG dataset."""

    _DATASET_CLASS = ssc_pc_nag.SSCPCNAG
    _MINIDATASET_CLASS = None

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            dataset=self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers if self.num_workers > 0 else False,
            collate_fn=lambda batch: batch,
            drop_last=True,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            dataset=self.val_dataset,
            batch_size=self.eval_batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers if self.num_workers > 0 else False,
            collate_fn=lambda batch: batch,
            drop_last=False,
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            dataset=self.test_dataset,
            batch_size=self.eval_batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers if self.num_workers > 0 else False,
            collate_fn=lambda batch: batch,
            drop_last=False,
        )

    @torch.no_grad()
    def on_after_batch_transfer(self, batch_list: Any, dataloader_idx: int = 0):
        """Convert list[(input_nag, gt_nag)] into NAGBatch tuples."""

        input_nags = [pair[0] for pair in batch_list]
        gt_nags = [pair[1] for pair in batch_list]

        input_batch = NAGBatch.from_nag_list(input_nags)
        gt_batch = NAGBatch.from_nag_list(gt_nags)

        if self.trainer.training:
            on_device_transform = self.train_dataset.on_device_transform
        elif self.trainer.validating or self.trainer.sanity_checking:
            on_device_transform = self.val_dataset.on_device_transform
        else:
            on_device_transform = self.test_dataset.on_device_transform

        if on_device_transform is not None:
            input_batch = on_device_transform(input_batch)

        gt_batch = NAGCast()(gt_batch)

        return input_batch, gt_batch

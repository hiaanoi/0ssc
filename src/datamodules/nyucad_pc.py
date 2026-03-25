import logging
import torch
from src.datamodules.base import BaseDataModule
from src.datasets import nyucad_pc
from src.data import NAGBatch
from src.transforms import NAGCast

log = logging.getLogger(__name__)


class NYUCADPCDataModule(BaseDataModule):
    """DataModule for NYUCAD-PC semantic scene completion.

    nyucad_pc dataset __getitem__ returns (input_nag, gt_nag) pairs.
    on_after_batch_transfer splits them and batches separately:
      - input_batch: full on_device_transform (sampling, augmentation, features)
      - gt_batch: NAGCast only (preserves hierarchical labels for multi-stage loss)
    """
    _DATASET_CLASS = nyucad_pc
    _MINIDATASET_CLASS = None

    @torch.no_grad()
    def on_after_batch_transfer(self, batch_list, dataloader_idx):
        """Handle (input_nag, gt_nag) pairs from DataLoader.

        DataLoader with identity collate returns:
            List[Tuple[NAG, NAG]] of length batch_size
        """
        input_nags = [pair[0] for pair in batch_list]
        gt_nags = [pair[1] for pair in batch_list]

        input_batch = NAGBatch.from_nag_list(input_nags)
        gt_batch = NAGBatch.from_nag_list(gt_nags)
        del batch_list, input_nags, gt_nags

        # Use the dataset's on_device_transform (includes is_val handling)
        if self.trainer.training:
            on_device_transform = self.train_dataset.on_device_transform
        elif self.trainer.validating or self.trainer.sanity_checking:
            on_device_transform = self.val_dataset.on_device_transform
        else:
            on_device_transform = self.test_dataset.on_device_transform

        if on_device_transform is not None:
            input_batch = on_device_transform(input_batch)

        # GT only needs dtype cast — labels preserved for hierarchical loss
        gt_batch = NAGCast()(gt_batch)

        return input_batch, gt_batch

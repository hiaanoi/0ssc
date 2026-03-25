"""CasFusionNet LightningModule.

Accepts raw tensor batches (in_xyz, gt_xyzl) from SSCDataModule/NYUCAD dataset.
Training strategy mirrors SemanticSceneCompletionModule:
  - CD loss (multi-stage) + FocalLoss (semantic) + ConfusionMatrix metrics
"""
import logging
from typing import List, Dict

import torch
import numpy as np
from pytorch_lightning import LightningModule
from torchmetrics import MaxMetric, MeanMetric
from pytorch_lightning.loggers.wandb import WandbLogger

from src.metrics import ConfusionMatrix
from src.utils import init_weights, wandb_confusion_matrix, garbage_collection_cuda
from src.loss.ssc_loss import chamfer_sqrt, chamfer, fps_subsample
from src.loss.focal_loss import FocalLoss
from src.optim.lr_scheduler import ON_PLATEAU_SCHEDULERS

log = logging.getLogger(__name__)

__all__ = ['CasFusionModule']


class CasFusionModule(LightningModule):

    _IGNORED_HYPERPARAMETERS = ['net', 'criterion']

    def __init__(
            self,
            net: torch.nn.Module,
            criterion: 'torch.nn._Loss' = None,
            optimizer: torch.optim.Optimizer = None,
            scheduler: torch.optim.lr_scheduler.LRScheduler = None,
            num_classes: int = 11,
            class_names: List[str] = None,
            cd_loss_weight: float = 1e3,
            seg_loss_weight: float = 1e2,
            cd_sqrt: bool = True,
            gc_every_n_steps: int = 0,
            **kwargs):
        super().__init__()
        self.save_hyperparameters(
            logger=False, ignore=self._IGNORED_HYPERPARAMETERS)

        self.num_classes = num_classes
        self.class_names = class_names or [f'class-{i}' for i in range(num_classes)]

        self.criterion = criterion
        self.cd_loss_fn = chamfer_sqrt if cd_sqrt else chamfer

        self._seg_weight = None
        self.net = net

        init_fn = lambda m: init_weights(m, linear=None, rpe=None)
        self.net.apply(init_fn)

        # Metrics
        self.train_cm = ConfusionMatrix(num_classes)
        self.val_cm = ConfusionMatrix(num_classes)
        self.test_cm = ConfusionMatrix(num_classes)

        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.test_loss = MeanMetric()
        self.train_cd = MeanMetric()
        self.val_cd = MeanMetric()
        self.test_cd = MeanMetric()
        self.train_seg_loss = MeanMetric()
        self.val_seg_loss = MeanMetric()
        self.test_seg_loss = MeanMetric()

        self.val_miou_best = MaxMetric()
        self.val_oa_best = MaxMetric()
        self.val_macc_best = MaxMetric()

        self.gc_every_n_steps = int(gc_every_n_steps)

    # ------------------------------------------------------------------ #
    #                          Lifecycle hooks                             #
    # ------------------------------------------------------------------ #

    def gc_collect(self) -> None:
        period = self.gc_every_n_steps
        if period is None or period < 1:
            return
        num_steps = self.trainer.fit_loop.epoch_loop._batches_that_stepped + 1
        if num_steps % period == 0:
            garbage_collection_cuda()

    def on_train_batch_start(self, *args):
        self.gc_collect()

    def on_validation_batch_start(self, *args):
        self.gc_collect()

    def on_test_batch_start(self, *args):
        self.gc_collect()

    def on_train_start(self) -> None:
        self.val_cm.reset()
        self.val_miou_best.reset()
        self.val_oa_best.reset()
        self.val_macc_best.reset()

    # ------------------------------------------------------------------ #
    #                          Forward                                     #
    # ------------------------------------------------------------------ #

    def _update_cm(self, cm, pred, target):
        """Update confusion matrix, filtering out ignore_index entries."""
        if pred is None or target is None:
            return
        valid = (target >= 0) & (target < self.num_classes) & \
                (pred >= 0) & (pred < self.num_classes)
        if valid.any():
            cm(pred[valid], target[valid])

    def forward(self, point_cloud):
        """point_cloud: (B, N, 3) → list of (B, M_i, 3+cls) tensors."""
        return self.net(point_cloud)

    # ------------------------------------------------------------------ #
    #                          Loss computation                            #
    # ------------------------------------------------------------------ #

    def _compute_losses(self, cas_outputs, gt_xyz, gt_labels):
        """CD loss + FocalLoss on all stages (skip seed)."""
        cd_ls = []
        seg_ls = []
        pred_labels = None
        target_labels = None

        B_pred = cas_outputs[0].shape[0]
        B_gt = gt_xyz.shape[0]
        if B_pred != B_gt:
            B = min(B_pred, B_gt)
            gt_xyz = gt_xyz[:B]
            gt_labels = gt_labels[:B]
            cas_outputs = [c[:B] for c in cas_outputs]

        gamma = max(min(5 * (self.current_epoch / 200), 20), 0)

        for i, pcd in enumerate(cas_outputs):
            if i == 0:
                continue  # skip seed

            pred_xyz = pcd[:, :, :3].contiguous()
            gt_i = gt_xyz if (i == 0 or i == len(cas_outputs) - 1) \
                else fps_subsample(gt_xyz.detach(), pcd.shape[1])

            cd_val, idx = self.cd_loss_fn(pred_xyz, gt_i.contiguous())
            cd_ls.append(cd_val)

            if pcd.shape[2] > 3:
                pred_logits = pcd[:, :, 3:]
                target = gt_labels.gather(1, idx.long()).clone()
                B, N, C = pred_logits.shape
                seg_val = FocalLoss(gamma, alpha=self._seg_weight,
                                    ignore_index=self.num_classes)(
                    pred_logits.reshape(B * N, C),
                    target.reshape(B * N))
                seg_ls.append(seg_val)

                if i == len(cas_outputs) - 1:
                    pred_labels = pred_logits.detach().argmax(dim=-1).reshape(-1)
                    target_labels = target.detach().reshape(-1)

        cd_total = sum(cd_ls) if cd_ls else torch.tensor(0.0, device=gt_xyz.device)
        seg_total = sum(seg_ls) if seg_ls else torch.tensor(0.0, device=gt_xyz.device)

        return cd_total, seg_total, pred_labels, target_labels

    # ------------------------------------------------------------------ #
    #                          Model step                                  #
    # ------------------------------------------------------------------ #

    def model_step(self, batch):
        """batch: (in_xyz_np, gt_xyzl_np) from NYUCAD dataset via SSCDataModule."""
        in_xyz_np, gt_xyzl_np = batch

        # Convert numpy to tensor if needed, move to device
        if not isinstance(in_xyz_np, torch.Tensor):
            in_xyz = torch.from_numpy(np.array(in_xyz_np)).float().to(self.device)
        else:
            in_xyz = in_xyz_np.float().to(self.device)

        if not isinstance(gt_xyzl_np, torch.Tensor):
            gt_xyzl = torch.from_numpy(np.array(gt_xyzl_np)).float().to(self.device)
        else:
            gt_xyzl = gt_xyzl_np.float().to(self.device)

        # in_xyz: (B, N, 3), gt_xyzl: (B, M, 4) where last col is label
        gt_xyz = gt_xyzl[:, :, :3].contiguous()
        gt_labels = gt_xyzl[:, :, 3].long()

        # Forward: CasFusionNet expects (B, N, 3)
        cas_outputs = self.forward(in_xyz)

        cd_loss, seg_loss, pred_labels, target_labels = \
            self._compute_losses(cas_outputs, gt_xyz, gt_labels)

        total_loss = (self.hparams.cd_loss_weight * cd_loss
                      + self.hparams.seg_loss_weight * seg_loss)

        return total_loss, seg_loss, cd_loss, pred_labels, target_labels

    # ------------------------------------------------------------------ #
    #                          Training                                    #
    # ------------------------------------------------------------------ #

    def training_step(self, batch, batch_idx):
        total_loss, seg_loss, cd_loss, pred, target = self.model_step(batch)

        self.train_loss(total_loss.detach())
        self.train_seg_loss(seg_loss.detach())
        self.train_cd(cd_loss.detach())
        if pred is not None:
            self._update_cm(self.train_cm, pred, target)

        self.log("train/loss", self.train_loss,
                 on_step=False, on_epoch=True, prog_bar=True)
        self.log("train/seg_loss", self.train_seg_loss,
                 on_step=False, on_epoch=True, prog_bar=True)
        self.log("train/cd_loss", self.train_cd,
                 on_step=False, on_epoch=True, prog_bar=True)
        return total_loss

    def on_train_epoch_end(self):
        epoch_cm = self.train_cm
        if self.trainer.num_devices > 1:
            epoch_cm = ConfusionMatrix(self.num_classes).from_confusion_matrix(
                torch.sum(self.all_gather(self.train_cm.confmat), dim=0))

        self.log("train/miou", epoch_cm.miou(), prog_bar=True, rank_zero_only=True)
        self.log("train/oa", epoch_cm.oa(), prog_bar=True, rank_zero_only=True)
        self.log("train/macc", epoch_cm.macc(), prog_bar=True, rank_zero_only=True)
        for iou, seen, name in zip(*epoch_cm.iou(), self.class_names):
            if seen:
                self.log(f"train/iou_{name}", iou, rank_zero_only=True)
        self.train_cm.reset()

    # ------------------------------------------------------------------ #
    #                          Validation                                  #
    # ------------------------------------------------------------------ #

    def validation_step(self, batch, batch_idx):
        total_loss, seg_loss, cd_loss, pred, target = self.model_step(batch)

        self.val_loss(total_loss.detach())
        self.val_seg_loss(seg_loss.detach())
        self.val_cd(cd_loss.detach())
        if pred is not None:
            self._update_cm(self.val_cm, pred, target)

        self.log("val/loss", self.val_loss,
                 on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/seg_loss", self.val_seg_loss,
                 on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/cd_loss", self.val_cd,
                 on_step=False, on_epoch=True, prog_bar=True)

    def on_validation_epoch_end(self):
        epoch_cm = self.val_cm
        if self.trainer.num_devices > 1:
            epoch_cm = ConfusionMatrix(self.num_classes).from_confusion_matrix(
                torch.sum(self.all_gather(self.val_cm.confmat), dim=0))

        miou, oa, macc = epoch_cm.miou(), epoch_cm.oa(), epoch_cm.macc()
        self.val_miou_best(miou)
        self.val_oa_best(oa)
        self.val_macc_best(macc)

        self.log("val/miou", miou, prog_bar=True, rank_zero_only=True)
        self.log("val/oa", oa, prog_bar=True, rank_zero_only=True)
        self.log("val/macc", macc, prog_bar=True, rank_zero_only=True)
        self.log("val/miou_best", self.val_miou_best.compute(),
                 prog_bar=True, rank_zero_only=True)
        self.log("val/oa_best", self.val_oa_best.compute(),
                 prog_bar=True, rank_zero_only=True)
        self.log("val/macc_best", self.val_macc_best.compute(),
                 prog_bar=True, rank_zero_only=True)
        for iou, seen, name in zip(*epoch_cm.iou(), self.class_names):
            if seen:
                self.log(f"val/iou_{name}", iou, rank_zero_only=True)
        self.val_cm.reset()

    # ------------------------------------------------------------------ #
    #                          Test                                        #
    # ------------------------------------------------------------------ #

    def test_step(self, batch, batch_idx):
        total_loss, seg_loss, cd_loss, pred, target = self.model_step(batch)

        self.test_loss(total_loss.detach())
        self.test_cd(cd_loss.detach())
        self.test_seg_loss(seg_loss.detach())
        if pred is not None:
            self._update_cm(self.test_cm, pred, target)

        self.log("test/loss", self.test_loss,
                 on_step=False, on_epoch=True, prog_bar=True)
        self.log("test/cd_loss", self.test_cd,
                 on_step=False, on_epoch=True, prog_bar=True)
        self.log("test/seg_loss", self.test_seg_loss,
                 on_step=False, on_epoch=True, prog_bar=True)

    def on_test_epoch_end(self):
        epoch_cm = self.test_cm
        if self.trainer.num_devices > 1:
            epoch_cm = ConfusionMatrix(self.num_classes).from_confusion_matrix(
                torch.sum(self.all_gather(self.test_cm.confmat), dim=0))

        self.log("test/miou", epoch_cm.miou(), prog_bar=True, rank_zero_only=True)
        self.log("test/oa", epoch_cm.oa(), prog_bar=True, rank_zero_only=True)
        self.log("test/macc", epoch_cm.macc(), prog_bar=True, rank_zero_only=True)
        for iou, seen, name in zip(*epoch_cm.iou(), self.class_names):
            if seen:
                self.log(f"test/iou_{name}", iou, rank_zero_only=True)

        if isinstance(self.logger, WandbLogger):
            self.logger.experiment.log({
                "test/cm": wandb_confusion_matrix(
                    epoch_cm.confmat, class_names=self.class_names)})
        self.test_cm.reset()

    # ------------------------------------------------------------------ #
    #                          Optimizer                                   #
    # ------------------------------------------------------------------ #

    def configure_optimizers(self) -> Dict:
        optimizer = self.hparams.optimizer(params=self.parameters())

        if self.hparams.scheduler is None:
            return {"optimizer": optimizer}

        scheduler = self.hparams.scheduler(optimizer=optimizer)
        reduce_on_plateau = isinstance(scheduler, ON_PLATEAU_SCHEDULERS)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val/loss",
                "interval": "epoch",
                "frequency": 1,
                "reduce_on_plateau": reduce_on_plateau}}

    def lr_scheduler_step(self, scheduler, optimizer_idx=None, metric=None):
        if metric is None:
            scheduler.step()
        else:
            scheduler.step(metric)

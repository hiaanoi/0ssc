"""Semantic Scene Completion LightningModule.

Combines SPT encoder + CAS-Fusion decoder. The batch is (input_nag, gt_nag).

Losses:
  1. CD loss: CAS decoder predicted xyz vs GT xyz (multi-stage)
  2. Semantic loss: CAS decoder predicted labels vs GT labels
     (GT labels obtained via NN index from CD computation)
"""
import logging
from typing import List, Dict

import torch
from pytorch_lightning import LightningModule
from torchmetrics import MaxMetric, MeanMetric, MinMetric
from pytorch_lightning.loggers.wandb import WandbLogger

from src.metrics import ConfusionMatrix
from src.utils import init_weights, wandb_confusion_matrix, garbage_collection_cuda
from src.loss.ssc_loss_offset import chamfer_sqrt, chamfer, fps_subsample
from src.loss.focal_loss import FocalLoss
from src.optim.lr_scheduler import ON_PLATEAU_SCHEDULERS
from src.data import NAG

log = logging.getLogger(__name__)

__all__ = ['SemanticSceneCompletionModule']


class SemanticSceneCompletionModule(LightningModule):

    _IGNORED_HYPERPARAMETERS = ['net', 'criterion']

    def __init__(
            self,
            net: torch.nn.Module,
            criterion: 'torch.nn._Loss',
            optimizer: torch.optim.Optimizer,
            scheduler: torch.optim.lr_scheduler.LRScheduler,
            num_classes: int,
            class_names: List[str] = None,
            sampling_loss: bool = False,
            loss_type: str = 'ce_kl',
            weighted_loss: bool = True,
            init_linear: str = None,
            init_rpe: str = None,
            transformer_lr_scale: float = 0.1,
            multi_stage_loss_lambdas: List[float] = None,
            cd_loss_weight: float = 1e3,
            seg_loss_weight: float = 1e2,
            cd_sqrt: bool = True,
            gc_every_n_steps: int = 0,
            track_val_every_n_epoch: int = 10,
            track_val_idx: int = None,
            track_test_idx: int = None,
            **kwargs):
        super().__init__()
        self.save_hyperparameters(
            logger=False, ignore=self._IGNORED_HYPERPARAMETERS)

        self.num_classes = num_classes
        self.class_names = class_names or [
            f'class-{i}' for i in range(num_classes)]

        # Semantic criterion (single CE for CAS output labels)
        self.criterion = criterion
        self.criterion.ignore_index = num_classes

        # CD loss
        self.cd_loss_fn = chamfer_sqrt if cd_sqrt else chamfer

        # Seg class weight for FocalLoss (set in on_fit_start)
        self._seg_weight = None

        # Network (SPTCASFusionNet)
        self.net = net

        # Weight init
        init_fn = lambda m: init_weights(m, linear=init_linear, rpe=init_rpe)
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
        self.val_cd_best = MinMetric()

        self.test_has_target = True
        self.gc_every_n_steps = int(gc_every_n_steps)

    # ------------------------------------------------------------------ #
    #                          Lifecycle hooks                             #
    # ------------------------------------------------------------------ #
    def on_load_checkpoint(self, checkpoint):
        """Hook to filter out unexpected keys when loading checkpoint."""
        state_dict = checkpoint["state_dict"]
        
        # 过滤掉所有包含 "criterion.weight" 的键
        # 如果你知道还有其他不需要的键，也可以加在这里
        keys_to_remove = [k for k in state_dict.keys() if "criterion.weight" in k]
        
        for key in keys_to_remove:
            print(f"[INFO] Removing unexpected key from checkpoint: {key}")
            del state_dict[key]

    def on_fit_start(self) -> None:
        train_ds = self.trainer.datamodule.train_dataset
        assert train_ds.num_classes == self.num_classes
        self.class_names = train_ds.class_names

        if self.hparams.weighted_loss:
            base = getattr(train_ds, 'base', train_ds)
            weight = base.get_class_weight()
            if weight is not None:
                self._seg_weight = weight.to(self.device)
                if hasattr(self.criterion, 'weight'):
                    self.criterion.weight = weight.to(self.device)

    def on_train_start(self) -> None:
        self.val_cm.reset()
        self.val_miou_best.reset()
        self.val_oa_best.reset()
        self.val_macc_best.reset()
        self.val_cd_best.reset()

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

    # ------------------------------------------------------------------ #
    #                          Forward                                     #
    # ------------------------------------------------------------------ #

    def forward(self, nag: NAG):
        """Returns (spt_feat, cas_outputs)."""
        return self.net(nag)

    # ------------------------------------------------------------------ #
    #                          GT dense build                              #
    # ------------------------------------------------------------------ #

    def _build_gt_dense(self, gt_nag, B=None):
        """Build (B, N_max, 3) xyz and (B, N_max) labels from gt_nag level-0."""
        gt_pos = gt_nag[0].pos
        gt_y = gt_nag[0].y  # (N_total,) or (N_total, C) histogram
        if gt_y is not None and gt_y.dim() == 2:
            gt_y = gt_y[:, :self.num_classes].argmax(dim=1)
        gt_batch_vec = getattr(gt_nag[0], 'batch', None)
        if gt_batch_vec is None:
            gt_batch_vec = torch.zeros(
                gt_pos.size(0), dtype=torch.long, device=gt_pos.device)

        B_gt = int(gt_batch_vec.max().item()) + 1
        if B is None:
            B = B_gt
        B = min(B, B_gt)
        gt_pos_list = [gt_pos[gt_batch_vec == b] for b in range(B)]
        gt_y_list = [gt_y[gt_batch_vec == b] for b in range(B)] \
            if gt_y is not None else None
        max_n = max(g.size(0) for g in gt_pos_list)

        gt_xyz = torch.zeros(B, max_n, 3, device=gt_pos.device)
        gt_labels = torch.full(
            (B, max_n), self.num_classes, dtype=torch.long,
            device=gt_pos.device)  # fill with ignore_index
        for b in range(B):
            n = gt_pos_list[b].size(0)
            gt_xyz[b, :n] = gt_pos_list[b]
            if gt_y_list is not None:
                gt_labels[b, :n] = gt_y_list[b]

        return gt_xyz, gt_labels

    # ------------------------------------------------------------------ #
    #                          Loss computation                            #
    # ------------------------------------------------------------------ #

    def _compute_losses(self, cas_outputs, gt_xyz, gt_labels):
        """Compute CD loss and semantic loss from CAS outputs.

        Matches reference: CD and semantic loss on ALL stages (except seed),
        with FocalLoss and dynamic gamma scheduling.
        """
        cd_ls = []
        seg_ls = []
        pred_labels = None
        target_labels = None

        # Ensure batch dims match between predictions and GT
        B_pred = cas_outputs[0].shape[0]
        B_gt = gt_xyz.shape[0]
        if B_pred != B_gt:
            B = min(B_pred, B_gt)
            gt_xyz = gt_xyz[:B]
            gt_labels = gt_labels[:B]
            cas_outputs = [c[:B] for c in cas_outputs]

        # Dynamic focal gamma: ramp from 0 to 5 over 200 epochs (matches reference)
        gamma = max(min(5 * (self.current_epoch / 200), 20), 0)

        for i, pcd in enumerate(cas_outputs):
            if i == 0:
                continue  # skip seed points

            pred_xyz = pcd[:, :, :3].contiguous()
            # Use full GT for first and last stage, FPS-subsampled for middle
            gt_i = gt_xyz if (i == 0 or i == len(cas_outputs) - 1) \
                else fps_subsample(gt_xyz.detach(), pcd.shape[1])

            cd_val, idx = self.cd_loss_fn(pred_xyz, gt_i.contiguous())
            cd_ls.append(cd_val)

            # Semantic loss on ALL stages (matching reference)
            if pcd.shape[2] > 3:
                pred_logits = pcd[:, :, 3:]  # (B, N, cls)
                target = gt_labels.gather(1, idx.long()).clone()  # (B, N)
                B, N, C = pred_logits.shape

                seg_val = FocalLoss(gamma, alpha=self._seg_weight,
                                    ignore_index=self.num_classes)(
                    pred_logits.reshape(B * N, C),
                    target.reshape(B * N))
                seg_ls.append(seg_val)

                # Keep last stage predictions for metrics
                if i == len(cas_outputs) - 1:
                    pred_labels = pred_logits.detach().argmax(dim=-1).reshape(-1)
                    target_labels = target.detach().reshape(-1)

        cd_total = sum(cd_ls) if cd_ls else torch.tensor(0.0, device=gt_xyz.device)
        cd_last = cd_ls[len(cd_ls)-1] if cd_ls else torch.tensor(0.0, device=gt_xyz.device)
        
        seg_total = sum(seg_ls) if seg_ls else torch.tensor(0.0, device=gt_xyz.device)
        seg_last = seg_ls[len(seg_ls)-1] if seg_ls else torch.tensor(0.0, device=gt_xyz.device)

        return cd_total, seg_total, pred_labels, target_labels, cd_last, seg_last

    # ------------------------------------------------------------------ #
    #                          Model step                                  #
    # ------------------------------------------------------------------ #

    def model_step(self, batch):
        input_nag, gt_nag = batch
        cas_outputs = self.forward(input_nag)

        B_model = cas_outputs[0].shape[0]
        gt_xyz, gt_labels = self._build_gt_dense(gt_nag, B=B_model)
        has_target = gt_nag[0].y is not None

        cd_loss, seg_loss, pred_labels, target_labels, cd_last, seg_last = \
            self._compute_losses(cas_outputs, gt_xyz, gt_labels)

        total_loss = (self.hparams.cd_loss_weight * cd_loss
                      + self.hparams.seg_loss_weight * seg_loss)

        return total_loss, seg_loss, cd_loss, pred_labels, target_labels, has_target, cd_last, seg_last

    # ------------------------------------------------------------------ #
    #                          Training                                  #
    # ------------------------------------------------------------------ #

    def training_step(self, batch, batch_idx):
        total_loss, seg_loss, cd_loss, pred, target, has_target, cd_last, seg_last = \
            self.model_step(batch)

        self.train_loss(total_loss.detach())
        self.train_seg_loss(seg_last.detach())
        self.train_cd(cd_last.detach())
        if has_target and pred is not None:
            self.train_cm(pred, target)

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
        total_loss, seg_loss, cd_loss, pred, target, has_target, cd_last, seg_last = \
            self.model_step(batch)

        self.val_loss(total_loss.detach())
        self.val_seg_loss(seg_last.detach())
        self.val_cd(cd_last.detach())
        if has_target and pred is not None:
            self.val_cm(pred, target)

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
        current_val_cd = self.val_cd.compute()
        self.val_cd_best(current_val_cd)


        self.log("val/miou", miou, prog_bar=True, rank_zero_only=True)
        self.log("val/oa", oa, prog_bar=True, rank_zero_only=True)
        self.log("val/macc", macc, prog_bar=True, rank_zero_only=True)
        self.log("val/miou_best", self.val_miou_best.compute(),
                 prog_bar=True, rank_zero_only=True)
        self.log("val/oa_best", self.val_oa_best.compute(),
                 prog_bar=True, rank_zero_only=True)
        self.log("val/macc_best", self.val_macc_best.compute(),
                 prog_bar=True, rank_zero_only=True)
        self.log("val/cd_best", self.val_cd_best.compute(),
                 prog_bar=True, rank_zero_only=True)
        for iou, seen, name in zip(*epoch_cm.iou(), self.class_names):
            if seen:
                self.log(f"val/iou_{name}", iou, rank_zero_only=True)
        self.val_cm.reset()
        self.val_cd.reset()

    # ------------------------------------------------------------------ #
    #                          Test                                        #
    # ------------------------------------------------------------------ #

    def on_test_start(self):
        self.on_fit_start()

    def test_step(self, batch, batch_idx):
        total_loss, seg_loss, cd_loss, pred, target, has_target, cd_last, seg_last = \
            self.model_step(batch)

        if not has_target:
            self.test_has_target = False

        if self.test_has_target:
            self.test_loss(total_loss.detach())
            self.test_cd(cd_last.detach())
            self.test_seg_loss(seg_last.detach())
            if pred is not None:
                self.test_cm(pred, target)

        self.log("test/loss", self.test_loss,
                 on_step=False, on_epoch=True, prog_bar=True)
        self.log("test/cd_loss", self.test_cd,
                 on_step=False, on_epoch=True, prog_bar=True)
        self.log("test/seg_loss", self.test_seg_loss,
                 on_step=False, on_epoch=True, prog_bar=True)

    def on_test_epoch_end(self):
        if not self.test_has_target:
            self.test_cm.reset()
            return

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
        t_names = ['transformer_blocks', 'down_pool_block']
        lr = self.hparams.optimizer.keywords['lr']
        t_lr = lr * self.hparams.transformer_lr_scale
        param_dicts = [
            {"params": [
                p for n, p in self.named_parameters()
                if all(t not in n for t in t_names) and p.requires_grad]},
            {"params": [
                p for n, p in self.named_parameters()
                if any(t in n for t in t_names) and p.requires_grad],
             "lr": t_lr}]
        optimizer = self.hparams.optimizer(params=param_dicts)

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

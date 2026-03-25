from typing import Any, List
import numpy as np
import torch
from pytorch_lightning import LightningModule
from torchmetrics import MeanMetric, MinMetric, MaxMetric
from torchmetrics.classification import MulticlassJaccardIndex, MulticlassAccuracy


class SSCLitModule(LightningModule):
    def __init__(
        self,
        net: torch.nn.Module,
        loss: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler,
        num_classes: int,
        **kwargs,
    ):
        super().__init__()

        self.save_hyperparameters(logger=False, ignore=["net", "loss"])

        self.net = net

        # loss function
        self.criterion = loss

        # save num_classes for use in other methods
        self.num_classes = num_classes

        # metric objects for calculating and averaging acc,miou across batches
        self.train_mAcc = MulticlassAccuracy(num_classes)
        self.train_mIoU = MulticlassJaccardIndex(num_classes)
        self.val_mAcc = MulticlassAccuracy(num_classes)
        self.val_mIoU = MulticlassJaccardIndex(num_classes)
        self.test_mAcc = MulticlassAccuracy(num_classes)
        self.test_mIoU = MulticlassJaccardIndex(num_classes)

        # for averaging loss across batches
        self.train_cd = MeanMetric()
        self.train_seg = MeanMetric()
        self.val_cd = MeanMetric()
        self.val_seg = MeanMetric()
        self.test_cd = MeanMetric()
        self.test_seg = MeanMetric()

        self.val_cd_best = MinMetric()
        self.val_mIoU_best = MaxMetric()
        self.val_seg_best = MinMetric()
        self.val_mAcc_best = MaxMetric()
        
    def forward(self, x: torch.Tensor):
        return self.net(x)

    def _build_gt_dense(self, gt_nag, B=None):
        """Build (B, N_max, 3) xyz and (B, N_max) labels from gt_nag level-0."""
        gt_pos = gt_nag[0].pos
        gt_y = gt_nag[0].y  # (N_total,)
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
        
    def on_train_start(self):
        # by default lightning executes validation step sanity checks before training starts,
        # so we need to make sure val_acc_best doesn't store accuracy from these checks
        self.val_cd_best.reset()

    def model_step(self, batch: Any):
        x, y = batch
        logits = self.forward(x)
        B_model = logits[0].shape[0]
        gt_xyz, gt_labels = self._build_gt_dense(y, B=B_model)
        has_target = y[0].y is not None
        # Expand gt_labels to (B, max_n, 1) to match gt_xyz dimensions
        gt_labels_expanded = gt_labels.unsqueeze(-1)
        # Concatenate to get (B, max_n, 4): 3 for xyz, 1 for label
        y = torch.cat([gt_xyz, gt_labels_expanded], dim=2)
        loss = self.criterion(logits, y, self.current_epoch)
        sum_loss, last_cd, last_seg = (
            loss["sum_loss"],
            loss["last_cd"],
            loss["last_seg"],
        )
        preds, gt_seg = loss["pred_seg"], loss["gt_seg"]

        return (sum_loss, last_cd, last_seg), preds, gt_seg

    def training_step(self, batch: Any, batch_idx: int):
        loss, preds, targets = self.model_step(batch)
        loss, last_cd, last_seg = loss[0], loss[1], loss[2]
        preds = preds
        preds = preds.transpose(1, 2)

        # 更新和记录指标
        self.train_cd(last_cd)
        self.train_seg(last_seg)
        targets = targets
        _ = self.train_mAcc(preds, targets)
        _ = self.train_mIoU(preds, targets)
        self.log("train/cd", self.train_cd, on_step=False, on_epoch=True, prog_bar=True)
        self.log(
            "train/seg", self.train_seg, on_step=False, on_epoch=True, prog_bar=True
        )
        self.log(
            "train/mAcc", self.train_mAcc, on_step=False, on_epoch=True, prog_bar=True
        )
        self.log(
            "train/mIoU", self.train_mIoU, on_step=False, on_epoch=True, prog_bar=True
        )

        # 我们可以返回这里 dict with any tensors
        # 然后在一些回调函数中或者在 `training_epoch_end()` 中读取
        # 记住：从 `training_step()` 中总是返回 loss，否则反向传播会失败！
        return {"loss": loss, "preds": preds, "targets": targets}

    def validation_step(self, batch: Any, batch_idx: int):
        loss, preds, targets = self.model_step(batch)
        loss, last_cd, last_seg = loss[0], loss[1], loss[2]
        preds = preds
        preds = preds.transpose(1, 2)
        # update and log metrics
        self.val_cd(last_cd)
        self.val_seg(last_seg)
        targets = targets
        _ = self.val_mAcc(preds, targets)
        _ = self.val_mIoU(preds, targets)
        self.log("val/cd", self.val_cd, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/seg", self.val_seg, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/mAcc", self.val_mAcc, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/mIoU", self.val_mIoU, on_step=False, on_epoch=True, prog_bar=True)

        return {"loss": loss, "preds": preds, "targets": targets}

    def validation_epoch_end(self, outputs: List[Any]):
        val_cd = self.val_cd.compute()
        val_mIoU = self.val_mIoU.compute()
        val_seg = self.val_seg.compute()
        val_mAcc = self.val_mAcc.compute()
        
        self.val_cd_best(val_cd)  # update best so far val acc
        self.val_mIoU_best(val_mIoU)
        self.val_seg_best(val_seg)
        self.val_mAcc_best(val_mAcc)
        # val_best = self.val_cd_best.compute()
        # if val_cd == val_best:
            # log `val_acc_best` as a value through `.compute()` method, instead of as a metric object
            # otherwise metric would be reset by lightning after each epoch
        self.log("val_best/cd", self.val_cd_best.compute(), prog_bar=True)
        self.log("val_best/seg", self.val_seg_best.compute(), prog_bar=True)
        self.log("val_best/mAcc", self.val_mAcc_best.compute(), prog_bar=True)
        self.log("val_best/mIoU", self.val_mIoU_best.compute(), prog_bar=True)

    def test_step(self, batch: Any, batch_idx: int):
        loss, preds, targets = self.model_step(batch)
        loss, last_cd, last_seg = loss[0], loss[1], loss[2]
        preds = preds
        preds = preds.transpose(1, 2)
        # update and log metrics
        self.test_cd(last_cd)
        self.test_seg(last_seg)
        targets = targets
        _ = self.test_mAcc(preds, targets)
        _ = self.test_mIoU(preds, targets)
        # acc = accuracy_score(targets, preds)
        # miou = jaccard_score(targets, preds, average="macro")
        self.log("test/cd", self.test_cd, on_step=False, on_epoch=True, prog_bar=True)
        self.log("test/seg", self.test_seg, on_step=False, on_epoch=True, prog_bar=True)
        self.log(
            "test/mAcc", self.test_mAcc, on_step=False, on_epoch=True, prog_bar=True
        )
        self.log(
            "test/mIoU", self.test_mIoU, on_step=False, on_epoch=True, prog_bar=True
        )

        return {"loss": loss, "preds": preds, "targets": targets}

    def test_epoch_end(self, outputs: List[Any]):
        pass
    def lr_scheduler_step(self, scheduler, optimizer, metric):
        scheduler.step()
        
    def configure_optimizers(self):
        """Choose what optimizers and learning-rate schedulers to use in your optimization.
        Normally you'd need one. But in the case of GANs or similar you might have multiple.

        Examples:
            https://pytorch-lightning.readthedocs.io/en/latest/common/lightning_module.html#configure-optimizers
        """
        optimizer = self.hparams.optimizer(params=self.parameters())
        if self.hparams.scheduler is not None:
            scheduler = self.hparams.scheduler(optimizer=optimizer)
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": "val/loss",
                    "interval": "epoch",
                    "frequency": 1,
                },
            }
        return {"optimizer": optimizer}

"""Chamfer Distance and FPS utilities."""
import torch
from torch import nn
from pointops2.pointops2 import furthestsampling
from functools import partial
from .ChamferDistancePytorch.chamfer3D.dist_chamfer_3D import chamfer_3DDist
from .focal_loss import FocalLoss
chamfer_dist = chamfer_3DDist()


# def _chamfer_dist(p1, p2):
#     """Pairwise chamfer squared distances.

#     Args:
#         p1: (B, N, 3)
#         p2: (B, M, 3)
#     Returns:
#         d1: (B, N) - squared dist from each p1 point to nearest p2
#         d2: (B, M) - squared dist from each p2 point to nearest p1
#         idx1: (B, N) - index of nearest p2 point for each p1 point
#     """
#     dist_sq = torch.cdist(p1, p2).pow(2)    # (B, N, M)
#     # Compute d1 and idx1 together
#     d1, idx1 = dist_sq.min(dim=2)           # (B, N)
#     # Compute d2 from a separate distance computation to avoid shared autograd state
#     dist_sq2 = torch.cdist(p2, p1).pow(2)   # (B, M, N)
#     d2 = dist_sq2.min(dim=2).values          # (B, M)
#     return d1, d2, idx1.detach()


def chamfer_sqrt(p1, p2):
    # d1, d2, idx1 = _chamfer_dist(p1, p2)
    d1, d2, idx1, _ = chamfer_dist(p1, p2)
    d1 = torch.mean(torch.sqrt(d1 + 1e-8))
    d2 = torch.mean(torch.sqrt(d2 + 1e-8))
    return (d1 + d2) / 2, idx1


def chamfer(p1, p2):
    # d1, d2, idx1 = _chamfer_dist(p1, p2)
    d1, d2, idx1 = chamfer_dist(p1, p2)
    return torch.mean(d1) + torch.mean(d2), idx1


def fps_subsample(pcd, n_points=2048):
    """Farthest point sampling via pointops2 CUDA.

    Args:
        pcd: (B, N, C) with C >= 3
    Returns:
        (B, n_points, C)
    """
    B, N, C = pcd.shape
    if N <= n_points:
        return pcd
    device = pcd.device
    xyz = pcd[:, :, :3].contiguous().float()
    xyz_flat = xyz.reshape(B * N, 3).contiguous()
    offset = torch.arange(1, B + 1, device=device, dtype=torch.int32) * N
    new_offset = torch.arange(1, B + 1, device=device, dtype=torch.int32) * n_points
    idx_flat = furthestsampling(xyz_flat, offset, new_offset)  # (B*n_points,) int
    base = torch.arange(B, device=device, dtype=torch.long).unsqueeze(1) * N
    idx = idx_flat.long().reshape(B, n_points) - base  # (B, n_points) local
    return pcd.gather(1, idx.unsqueeze(-1).expand(-1, -1, C))

def seg_loss(pred, gt, idx, gamma, weight):
    gt_label = gt[:, :, 3].reshape(-1, gt.shape[1]).gather(1, idx.long())
    pred_label = pred[:, :, 3:]
    ls_seg = FocalLoss(gamma, alpha=weight)(pred_label, gt_label)
    return ls_seg, pred_label, gt_label


class Loss(nn.Module):
    def __init__(self, seg_weight, sqrt=True):
        super(Loss, self).__init__()

        self.cd_ls = chamfer_sqrt if sqrt else chamfer
        self.seg_ls = partial(seg_loss, weight=seg_weight)

    def forward(self, pcds_pred, gt, epoch):
        """loss function
        Args
            pcds_pred: List of predicted point clouds, order in [Pc, P1, P2, P3...]
        """

        gamma = max(min(5 * (epoch / 200), max(0, 20)), min(0, 20))
        cd_ls, seg_ls = [], []
        cd_i, seg_i, pred_label, gt_label = None, None, None, None
        for i, p_i in enumerate(pcds_pred):
            gt_i = (
                gt
                if i == 0 or i == len(pcds_pred) - 1
                else fps_subsample(gt, p_i.shape[1])
            )
            cd_i, idx_i = self.cd_ls(
                p_i[:, :, :3].contiguous(), gt_i[:, :, :3].contiguous()
            )

            seg_i, pred_label, gt_label = self.seg_ls(p_i, gt_i, idx_i, gamma)
            if i > 0:
                cd_ls.append(cd_i)
                seg_ls.append(seg_i)
        loss_cmp, loss_seg = sum(cd_ls) * 1e3, sum(seg_ls) * 1e2
        loss_all = loss_cmp + loss_seg

        return {
            "sum_loss": loss_all,
            "last_cd": cd_i,
            "last_seg": seg_i,
            "pred_seg": pred_label,
            "gt_seg": gt_label,
        }


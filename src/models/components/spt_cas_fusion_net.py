"""SPT-CAS Fusion Net: SPT encoder + CAS-Fusion decoder with MLP step feature extractor.

Architecture:
    NAG → SPT (encoder+decoder) → global feat (B, C, 1)
                                        ↓
    partial (B, 4096, 15) → CAS Decoder (SPD + LabelBranch + LocalBranch)
                                        ↓
                                  step_feat: MLPFeatureExtractor (replacing PointNet++)
"""
from typing import Callable, Optional

import torch
from torch import nn, einsum
from torch_scatter import scatter
import numpy as np
from pointops2.pointops2 import furthestsampling, knnquery, grouping
from src.models.components.cas_fusion_net_offset import Decoder as cas_decoder

# ──────────────── pointops2 CUDA wrappers (batched API) ──────────────────────
def _fps(xyz, n_points):
    """Farthest point sampling via pointops2 CUDA.
    Args:
        xyz: (B, N, 3)
    Returns:
        idx: (B, n_points) long
    """
    B, N, _ = xyz.shape
    device = xyz.device
    xyz_flat = xyz.reshape(B * N, 3).contiguous().float()
    offset = torch.arange(1, B + 1, device=device, dtype=torch.int32) * N
    new_offset = torch.arange(1, B + 1, device=device, dtype=torch.int32) * n_points
    idx_flat = furthestsampling(xyz_flat, offset, new_offset)  # (B*n_points,) int
    base = torch.arange(B, device=device, dtype=torch.long).unsqueeze(1) * N
    return idx_flat.long().reshape(B, n_points) - base


def _gather(features, idx):
    """Gather operation: index features along point dimension.
    Args:
        features: (B, C, N)
        idx: (B, n) long or int
    Returns:
        (B, C, n)
    """
    idx = idx.long().clone()
    return features.gather(2, idx.unsqueeze(1).expand(-1, features.size(1), -1))


def _grouping(features, idx_knn):
    """Grouping via pointops2 CUDA.
    Args:
        features: (B, C, N)
        idx_knn: (B, n, K) long or int
    Returns:
        (B, C, n, K)
    """
    B, C, N = features.shape
    n, K = idx_knn.shape[1], idx_knn.shape[2]
    feat_flat = features.permute(0, 2, 1).reshape(B * N, C).contiguous().float()
    base = torch.arange(B, device=features.device).reshape(B, 1, 1) * N
    idx_global = (idx_knn.long() + base).reshape(B * n, K).contiguous().int()
    out = grouping(feat_flat, idx_global)  # (B*n, K, C)
    # 核心修复：clone生成全新张量，切断视图依赖
    return out.reshape(B, n, K, C).permute(0, 3, 1, 2).contiguous().clone()


def _knn_query(ref, query, k):
    """Batched KNN via pointops2 CUDA.
    Args:
        ref: (B, N, D) - reference points
        query: (B, M, D) - query points
        k: int
    Returns:
        dist: (B, M, k)
        idx: (B, M, k) long
    """
    B, N, D = ref.shape
    M = query.shape[1]
    device = ref.device
    ref_flat = ref.reshape(B * N, D).contiguous().float()
    query_flat = query.reshape(B * M, D).contiguous().float()
    offset = torch.arange(1, B + 1, device=device, dtype=torch.int32) * N
    new_offset = torch.arange(1, B + 1, device=device, dtype=torch.int32) * M
    idx_flat, dist_flat = knnquery(k, ref_flat, query_flat, offset, new_offset)
    base = torch.arange(B, device=device, dtype=torch.long).reshape(B, 1, 1) * N
    idx = idx_flat.long().reshape(B, M, k) - base
    dist = dist_flat.reshape(B, M, k)
    return dist, idx.detach()


# ──────────────── PointNet++ Feature Extractor (ported from reference) ────────
class Conv2d(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size=(1, 1), stride=(1, 1),
                 if_bn=True, activation_fn: Optional[Callable] = torch.relu):
        super().__init__()
        self.conv = nn.Conv2d(in_channel, out_channel, kernel_size, stride=stride)
        self.if_bn = if_bn
        self.bn = nn.BatchNorm2d(out_channel)
        self.activation_fn = activation_fn

    def forward(self, x):
        out = self.conv(x)
        if self.if_bn:
            out = self.bn(out)
        if self.activation_fn is not None:
            out = self.activation_fn(out)
        return out


def sample_and_group_knn(xyz, points, npoint, k, use_xyz=True, idx=None):
    """FPS + KNN + grouping using pointops2 wrappers.
    Args:
        xyz: (B, 3, N), points: (B, f, N), npoint: int, k: int
    Returns:
        new_xyz: (B, 3, npoint), new_points: (B, f+3|f|3, npoint, k),
        idx: (B, npoint, k), grouped_xyz: (B, 3, npoint, k)
    """
    xyz_flipped = xyz.permute(0, 2, 1).contiguous()  # (B, N, 3)
    fps_idx = _fps(xyz_flipped, npoint)  # (B, npoint)
    new_xyz = _gather(xyz, fps_idx)  # (B, 3, npoint)
    if idx is None:
        new_xyz_flipped = new_xyz.permute(0, 2, 1).contiguous()  # (B, npoint, 3)
        _, idx = _knn_query(xyz_flipped, new_xyz_flipped, k)  # (B, npoint, k)
    grouped_xyz = _grouping(xyz, idx)  # (B, 3, npoint, k)
    grouped_xyz = grouped_xyz - new_xyz.unsqueeze(3).repeat(1, 1, 1, k)
    if points is not None:
        grouped_points = _grouping(points, idx)  # (B, f, npoint, k)
        if use_xyz:
            new_points = torch.cat([grouped_xyz, grouped_points], 1)
        else:
            new_points = grouped_points
    else:
        new_points = grouped_xyz
    return new_xyz, new_points, idx, grouped_xyz


def sample_and_group_all(xyz, points, use_xyz=True):
    """Group all points into a single set (pure PyTorch).
    Args:
        xyz: (B, 3, nsample), points: (B, f, nsample)
    Returns:
        new_xyz: (B, 3, 1), new_points: (B, f+3|f|3, 1, nsample),
        idx: (B, 1, nsample), grouped_xyz: (B, 3, 1, nsample)
    """
    b, _, nsample = xyz.shape
    device = xyz.device
    new_xyz = torch.zeros((1, 3, 1), dtype=torch.float, device=device).repeat(b, 1, 1)
    grouped_xyz = xyz.reshape((b, 3, 1, nsample))
    idx = torch.arange(nsample, device=device).reshape(1, 1, nsample).repeat(b, 1, 1)
    if points is not None:
        if use_xyz:
            new_points = torch.cat([xyz, points], 1)
        else:
            new_points = points
        new_points = new_points.unsqueeze(2)
    else:
        new_points = grouped_xyz
    return new_xyz, new_points, idx, grouped_xyz


class PointNetSaModuleKNN(nn.Module):
    def __init__(self, npoint, nsample, in_channel, mlp, if_bn=True,
                 group_all=False, use_xyz=True, if_idx=False):
        super().__init__()
        self.npoint = npoint
        self.nsample = nsample
        self.group_all = group_all
        self.use_xyz = use_xyz
        self.if_idx = if_idx
        if use_xyz:
            in_channel += 3
        last_channel = in_channel
        self.mlp_conv = []
        for out_channel in mlp[:-1]:
            self.mlp_conv.append(Conv2d(last_channel, out_channel, if_bn=if_bn))
            last_channel = out_channel
        self.mlp_conv.append(Conv2d(last_channel, mlp[-1], if_bn=False, activation_fn=None))
        self.mlp_conv = nn.Sequential(*self.mlp_conv)

    def forward(self, xyz, points, idx=None):
        if self.group_all:
            new_xyz, new_points, idx, grouped_xyz = sample_and_group_all(xyz, points, self.use_xyz)
        else:
            new_xyz, new_points, idx, grouped_xyz = sample_and_group_knn(
                xyz, points, self.npoint, self.nsample, self.use_xyz, idx=idx)
        new_points = self.mlp_conv(new_points)
        new_points = torch.max(new_points, 3)[0]
        if self.if_idx:
            return new_xyz, new_points, idx
        else:
            return new_xyz, new_points


class Transformer(nn.Module):
    def __init__(self, in_channel, dim=256, n_knn=16, pos_hidden_dim=64, attn_hidden_multiplier=4):
        super().__init__()
        self.n_knn = n_knn
        self.conv_key = nn.Conv1d(dim, dim, 1)
        self.conv_query = nn.Conv1d(dim, dim, 1)
        self.conv_value = nn.Conv1d(dim, dim, 1)
        self.pos_mlp = nn.Sequential(
            nn.Conv2d(3, pos_hidden_dim, 1), nn.BatchNorm2d(pos_hidden_dim), nn.ReLU(),
            nn.Conv2d(pos_hidden_dim, dim, 1))
        self.attn_mlp = nn.Sequential(
            nn.Conv2d(dim, dim * attn_hidden_multiplier, 1),
            nn.BatchNorm2d(dim * attn_hidden_multiplier), nn.ReLU(),
            nn.Conv2d(dim * attn_hidden_multiplier, dim, 1))
        self.linear_start = nn.Conv1d(in_channel, dim, 1)
        self.linear_end = nn.Conv1d(dim, in_channel, 1)

    def forward(self, x, pos):
        identity = x
        x = self.linear_start(x)
        b, dim, n = x.shape
        pos_flipped = pos.permute(0, 2, 1).contiguous()
        _, idx_knn = _knn_query(pos_flipped, pos_flipped, self.n_knn)
        key = self.conv_key(x)
        value = self.conv_value(x)
        query = self.conv_query(x)
        key = _grouping(key, idx_knn)
        qk_rel = query.reshape((b, -1, n, 1)) - key
        pos_rel = pos.reshape((b, -1, n, 1)) - _grouping(pos, idx_knn)
        pos_embedding = self.pos_mlp(pos_rel)
        attention = torch.softmax(self.attn_mlp(qk_rel + pos_embedding), -1)
        value = value.reshape((b, -1, n, 1)) + pos_embedding
        agg = einsum("b c i j, b c i j -> b c i", attention, value)
        return self.linear_end(agg) + identity


class FeatureExtractor(nn.Module):
    """PointNet++ encoder: 3 SA modules + 2 Transformers → (B, out_dim, 1)."""
    def __init__(self, feat_channel=3, out_dim=1024):
        super().__init__()
        self.feat_channel = feat_channel
        self.sa_module_1 = PointNetSaModuleKNN(512, 16, feat_channel, [64, 128],
                                                group_all=False, if_bn=False, if_idx=True)
        self.transformer_1 = Transformer(128, dim=64)
        self.sa_module_2 = PointNetSaModuleKNN(128, 16, 128, [128, 256],
                                                group_all=False, if_bn=False, if_idx=True)
        self.transformer_2 = Transformer(256, dim=64)
        self.sa_module_3 = PointNetSaModuleKNN(None, None, 256, [512, out_dim],
                                                group_all=True, if_bn=False)

    def forward(self, point_cloud):
        """point_cloud: (B, C, N) where C >= 3. Returns: (B, out_dim, 1)."""
        l0_xyz = point_cloud[:, 0:3, :].contiguous()
        l0_points = point_cloud  # 使用全部特征通道 (B, feat_channel, N)
        l1_xyz, l1_points, idx1 = self.sa_module_1(l0_xyz, l0_points)
        l1_points = self.transformer_1(l1_points, l1_xyz)
        l2_xyz, l2_points, idx2 = self.sa_module_2(l1_xyz, l1_points)
        l2_points = self.transformer_2(l2_points, l2_xyz)
        l3_xyz, l3_points = self.sa_module_3(l2_xyz, l2_points)
        return l3_points


class MlpRes(nn.Module):
    def __init__(self, in_dim=128, hidden_dim=None, out_dim=128):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = in_dim
        self.conv_1 = nn.Conv1d(in_dim, hidden_dim, 1)
        self.conv_2 = nn.Conv1d(hidden_dim, out_dim, 1)
        self.conv_shortcut = nn.Conv1d(in_dim, out_dim, 1)

    def forward(self, x):
        return self.conv_2(torch.relu(self.conv_1(x))) + self.conv_shortcut(x)


class MlpConv(nn.Module):
    def __init__(self, in_channel, layer_dims):
        super().__init__()
        layers = []
        last_channel = in_channel
        for out_channel in layer_dims[:-1]:
            layers.extend([nn.Conv1d(last_channel, out_channel, 1), nn.ReLU()])
            last_channel = out_channel
        layers.append(nn.Conv1d(last_channel, layer_dims[-1], 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, inputs):
        return self.mlp(inputs)


# ──────────────────────── SPT → Global Feature Bridge ────────────────────────
class SPTGlobalBridge(nn.Module):
    """Simplified SPT feature projection mimicking FeatureExtractor architecture.
    
    简化版SPT特征投影，仿照FeatureExtractor的SA模块结构：
    - 输入: SPT encoder输出 (B, N, 128)，N为超点数量
    - 处理: 通过3个SA模块逐步下采样点数，升维特征维度
    - 输出: (B, dim_feat, 1) 全局特征
    
    处理流程:
    - SA Module 1: (B, N, 128) -> (B, N//4, 256)
    - SA Module 2: (B, N//4, 256) -> (B, N//16, 512)
    - SA Module 3: (B, N//16, 512) -> (B, 1, dim_feat)
    """
    def __init__(self, spt_out_dim, dim_feat, n_spoints=None):
        """
        Args:
            spt_out_dim: SPT encoder输出维度 (通常为128)
            dim_feat: 目标特征维度 (通常为1024)
            n_spoints: 输入超点数量，None则自动推断
        """
        super().__init__()
        
        # 动态设置下采样的目标点数
        # 假设SPT输出大约有1024-4096个超点
        if n_spoints is None:
            self.sa1_npoints = 256
            self.sa2_npoints = 64
        else:
            self.sa1_npoints = n_spoints // 4
            self.sa2_npoints = n_spoints // 16
        
        # SA Module 1: (B, N, 128) -> (B, sa1_npoints, 256)
        self.sa_module_1 = PointNetSaModuleKNN(
            npoint=self.sa1_npoints,
            nsample=16,
            in_channel=spt_out_dim,
            mlp=[spt_out_dim * 2, 256],
            group_all=False,
            if_bn=False,
            if_idx=True
        )
        
        # SA Module 2: (B, sa1_npoints, 256) -> (B, sa2_npoints, 512)
        self.sa_module_2 = PointNetSaModuleKNN(
            npoint=self.sa2_npoints,
            nsample=16,
            in_channel=256,
            mlp=[256, 512],
            group_all=False,
            if_bn=False,
            if_idx=True
        )
        
        # SA Module 3: (B, sa2_npoints, 512) -> (B, 1, dim_feat)
        self.sa_module_3 = PointNetSaModuleKNN(
            npoint=None,  # group_all，聚合成1个点
            nsample=None,
            in_channel=512,
            mlp=[512, dim_feat],
            group_all=True,
            if_bn=False,
            if_idx=False
        )
    
    def forward(self, x, batch, nag):
        """
        Args:
            x: SPT encoder输出 (N_total, spt_out_dim)
            batch: batch向量 (N_total,)
        Returns:
            (B, dim_feat, 1): 全局特征
        """
        # 从稀疏格式转换为稠密格式
        B = int(batch.max().item()) + 1
        N_total, C = x.shape
        
        # 构建稠密特征: (B, N_max, C)
        max_n = max((batch == b).sum().item() for b in range(B))
        dense_feat = torch.zeros(B, max_n, C, device=x.device)
        dense_pos = torch.zeros(B, max_n, 3, device=nag[1].pos.device)
        for b in range(B):
            mask = (batch == b)
            n_b = mask.sum().item()
            dense_feat[b, :n_b, :] = x[mask]
            dense_pos[b, :n_b, :] = nag[1].pos[mask]
            
        
        # 转换为PointNet++格式: (B, C, N)
        l0_xyz = dense_pos.permute(0, 2, 1).contiguous()  # SPT没有坐标，用零填充
        l0_points = dense_feat.permute(0, 2, 1).contiguous()  # (B, spt_out_dim, N)
        
        # SA Module 1: 下采样 + 升维
        l1_xyz, l1_points, idx1 = self.sa_module_1(l0_xyz, l0_points)
        
        # SA Module 2: 下采样 + 升维
        l2_xyz, l2_points, idx2 = self.sa_module_2(l1_xyz, l1_points)
        
        # SA Module 3: 聚合所有点得到全局特征
        l3_xyz, l3_points = self.sa_module_3(l2_xyz, l2_points)
        
        return l3_points  # (B, dim_feat, 1)
        return feat.unsqueeze(2)


# ──────────────────────── CAS Decoder sub-modules ────────────────────────────
class SkipTransformer(nn.Module):
    def __init__(self, in_channel, pos_channel, dim=256, n_knn=16):
        super().__init__()
        self.mlp_v = MlpRes(in_channel * 2, in_channel, in_channel)
        self.n_knn = n_knn
        self.conv_key = nn.Conv1d(in_channel, dim, 1)
        self.conv_query = nn.Conv1d(in_channel, dim, 1)
        self.conv_value = nn.Conv1d(in_channel, dim, 1)
        self.pos_mlp = nn.Sequential(
            nn.Conv2d(pos_channel, 64, 1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, dim, 1),
        )
        self.attn_mlp = nn.Sequential(
            nn.Conv2d(dim, dim * 4, 1), nn.BatchNorm2d(dim * 4), nn.ReLU(),
            nn.Conv2d(dim * 4, dim, 1),
        )
        self.conv_end = nn.Conv1d(dim, in_channel, 1)

    def forward(self, pos, key, query):
        value = self.mlp_v(torch.cat([key, query], 1))
        identity = value
        key, query, value = self.conv_key(key), self.conv_query(query), self.conv_value(value)
        b, dim, n = value.shape
        
        # KNN query with gradient isolation
        pos_t = pos.permute(0, 2, 1).contiguous()
        _, idx_knn = _knn_query(pos_t, pos_t, self.n_knn)
        idx_knn = idx_knn.detach().clone()  # 核心修复：彻底隔离索引张量
        
        key = _grouping(key, idx_knn)
        qk_rel = query.reshape(b, -1, n, 1) - key
        pos_rel = pos.reshape(b, -1, n, 1) - _grouping(pos, idx_knn)
        
        pos_embedding = self.pos_mlp(pos_rel)
        attention = torch.softmax(self.attn_mlp(qk_rel + pos_embedding), -1)
        agg = torch.einsum(
            "bcij, bcij -> bci", attention,
            value.reshape(b, -1, n, 1) + pos_embedding)
        return self.conv_end(agg) + identity


class SPD(nn.Module):
    """Snowflake Point Deconvolution — coordinate branch."""
    def __init__(self, dim_feat=512, up_factor=2, i=0, radius=1.0):
        super().__init__()
        self.i, self.up_factor, self.radius = i, up_factor, radius
        self.mlp_1 = MlpConv(3, [64, 128])
        self.mlp_2 = MlpConv(128 * 2 + dim_feat, [256, 128])
        self.skip_transformer = SkipTransformer(128, 3, 64)
        self.mlp_ps = MlpConv(128, [64, 32])
        self.ps = nn.ConvTranspose1d(32, 128, up_factor, up_factor, bias=False)
        self.up_sampler = nn.Upsample(scale_factor=up_factor)
        self.mlp_delta_feature = MlpRes(256, 128, 128)
        self.mlp_delta = MlpConv(128, [64, 3])
        self.feat_extract = FeatureExtractor(3, dim_feat)

    def forward(self, pcd_prev, feat_global, k_prev=None):
        feat_1 = self.mlp_1(pcd_prev)
        feat_1 = torch.cat([
            feat_1,
            feat_1.max(2, keepdim=True)[0].expand_as(feat_1),
            feat_global.expand(-1, -1, feat_1.size(2)),
        ], 1)
        query = self.mlp_2(feat_1)
        hidden = self.skip_transformer(
            pcd_prev, k_prev if k_prev is not None else query, query)
        feat_child = self.ps(self.mlp_ps(hidden))
        hidden_up = self.up_sampler(hidden)
        k_curr = self.mlp_delta_feature(torch.cat([feat_child, hidden_up], 1))
        delta = torch.tanh(self.mlp_delta(torch.relu(k_curr))) / (self.radius ** self.i)
        pcd_child = self.up_sampler(pcd_prev)
        pcd_coarse = pcd_child + delta
        feat_coarse = self.feat_extract(pcd_coarse)
        return pcd_coarse, pcd_child, delta, k_curr, feat_coarse


class LabelBranch(nn.Module):
    """Label branch — replaces DGCNN with MLPFeatureExtractor."""
    def __init__(self, class_num, dim_feat, up_factor=2, i=0, probability=0.9):
        super().__init__()
        self.i, self.prob, self.cls = i, probability, class_num
        self.mlp_1 = MlpConv(class_num, [64, 128])
        self.label_feat_extract = FeatureExtractor(class_num, dim_feat)
        self.key_start = nn.Conv1d(dim_feat, dim_feat, 1)
        self.query_start = nn.Conv1d(dim_feat, dim_feat, 1)
        self.linear_end = nn.Conv1d(dim_feat, dim_feat, 1)
        self.dropout = nn.Dropout(0.1)
        self.mlp_2 = MlpConv(128 * 2 + dim_feat, [256, 128])
        self.mlp_ps = MlpConv(128, [64, 32])
        self.ps = nn.ConvTranspose1d(32, 128, up_factor, up_factor, bias=False)
        self.up_sampler = nn.Upsample(scale_factor=up_factor)
        self.skip_transformer = SkipTransformer(128, class_num, 64)
        self.mlp_delta_feature = MlpRes(256, 128, 128)
        self.mlp_delta = MlpConv(128, [64, class_num])

    def forward(self, pcd, feat_pcd, feat_cord, k_cmp):
        pcd_label = pcd[:, 3:, :].contiguous()
        parent_feat = self.mlp_1(pcd_label)
        feat_label = self.label_feat_extract(pcd)

        feat_query = self.query_start(feat_cord)
        feat_key = self.key_start(feat_label)
        attention = torch.softmax(
            torch.matmul(feat_query, feat_key.transpose(1, 2)) / np.sqrt(feat_key.size(1)), -1)
        feat_fuse = self.linear_end(
            torch.einsum("bdd, bdi -> bdi", self.dropout(attention), feat_pcd))

        parent_feat = self.mlp_2(torch.cat([
            parent_feat,
            parent_feat.max(2, keepdim=True)[0].expand_as(parent_feat),
            feat_fuse.expand(-1, -1, parent_feat.size(2)),
        ], 1))
        child_feat_up = self.ps(self.mlp_ps(parent_feat))
        child_label_up = self.up_sampler(pcd_label)
        child_trans_feat = self.skip_transformer(child_label_up, child_feat_up, k_cmp)
        child_trans_feat = self.mlp_delta_feature(
            torch.cat([child_trans_feat, child_feat_up], 1))
        child_trans = torch.tanh(
            self.mlp_delta(torch.relu(child_trans_feat))) / (self.prob ** self.i)
        return child_label_up + child_trans, child_label_up, child_trans, child_trans_feat


class LocalBranch(nn.Module):
    """Agent-based local refinement branch."""
    def __init__(self, class_num, i):
        super().__init__()
        self.cls, self.i, self.radius = class_num, i, 0.2
        _n_agents = [96, 64, 32]
        self.n_agent = _n_agents[min(i, len(_n_agents) - 1)]
        self.n_knn = 20
        self.agent_cord_mlp = nn.Sequential(
            nn.Conv2d(3, 32, 1), nn.ReLU(), nn.Conv2d(32, 64, 1))
        self.agent_label_mlp = nn.Sequential(
            nn.Conv2d(class_num, 32, 1), nn.ReLU(), nn.Conv2d(32, 64, 1))
        self.cmp_delta = nn.Sequential(
            nn.Conv1d(64, 128, 1), nn.ReLU(),
            nn.Conv1d(128, 64, 1), nn.ReLU(),
            nn.Conv1d(64, 3, 1))
        self.label_delta = nn.Sequential(
            nn.Conv1d(64, 128, 1), nn.ReLU(),
            nn.Conv1d(128, 64, 1), nn.ReLU(),
            nn.Conv1d(64, class_num, 1))

    def forward(self, pcd_coarse, trans_cord, k_prev):
        trans_dist = (trans_cord.transpose(1, 2) ** 2).sum(2)
        
        # Agent selection with gradient isolation
        if self.i == 0:
            idx_agent = torch.topk(trans_dist, self.n_agent, largest=True)[1].detach()
        else:
            idx_agent = torch.cat([
                torch.topk(trans_dist, self.n_agent // 2, largest=True)[1],
                torch.topk(trans_dist, self.n_agent // 2, largest=False)[1],
            ], 1).detach()
        
        pcd_agent = _gather(pcd_coarse.contiguous(), idx_agent)
        
        # KNN query with gradient isolation
        ref_t = pcd_coarse[:, :3].permute(0, 2, 1)
        query_t = pcd_agent[:, :3].permute(0, 2, 1)
        _, idx_knn = _knn_query(ref_t, query_t, self.n_knn)
        idx_knn = idx_knn.detach().clone()  # 核心修复：彻底隔离索引张量
        
        # Grouping with view dependency fix
        cord_patch = _grouping(pcd_coarse[:, :3].contiguous(), idx_knn)
        cord_patch = cord_patch - cord_patch[:, :, :, 0:1].clone()  # 核心修复：切断视图共享
        cord_patch = cord_patch.contiguous()
        
        label_patch = _grouping(pcd_coarse[:, 3:].contiguous(), idx_knn)
        label_patch = label_patch - label_patch[:, :, :, 0:1].clone()  # 核心修复：切断视图共享
        label_patch = label_patch.contiguous()
        
        # Agent feature extraction
        child_cmp = torch.tanh(self.cmp_delta(
            torch.relu(self.agent_cord_mlp(cord_patch).max(3)[0]))) * self.radius
        child_label = torch.tanh(self.label_delta(
            torch.relu(self.agent_label_mlp(label_patch).max(3)[0]))) * self.radius
        
        # Concatenation with gradient isolation
        pcd_local = torch.cat([
            pcd_coarse, 
            pcd_agent + torch.cat([child_cmp, child_label], 1)
        ], 2).clone()  # 核心修复：生成全新张量
        
        k_prev = torch.cat([
            k_prev, 
            _gather(k_prev.contiguous(), idx_agent)
        ], 2).clone()  # 核心修复：生成全新张量
        
        return pcd_local, k_prev


# ──────────────────────────── Decoder ────────────────────────────────────────
class Decoder(nn.Module):
    """CAS-Fusion decoder with MLPFeatureExtractor as step_feat_extract."""
    def __init__(self, class_num, dim_feat=512, num_p0=512, radius=1.0, up_factors=None):
        super().__init__()
        self.cls, self.num_p0 = class_num, num_p0
        self.up_factors = [1] + (list(up_factors) if up_factors else [])
        self.uppers = nn.ModuleList([
            SPD(dim_feat, f, i, radius) for i, f in enumerate(self.up_factors)])
        self.step_feat_extract = FeatureExtractor(class_num, dim_feat)
        self.label_uppers = nn.ModuleList([
            LabelBranch(class_num, dim_feat, f, i, radius)
            for i, f in enumerate(self.up_factors)])
        self.local_uppers = nn.ModuleList([
            LocalBranch(class_num, i) for i in range(len(self.up_factors))])

    def forward(self, feat, partial):
        arr_pcd = []
        partial_flip = partial.transpose(1, 2)
        xyz_for_fps = partial_flip[:, :3].transpose(1, 2).contiguous()
        
        # FPS with gradient isolation
        fps_idx = _fps(xyz_for_fps, self.num_p0).clone()  # 核心修复：生成全新索引张量
        pcd = _gather(partial_flip.contiguous(), fps_idx)
        arr_pcd.append(pcd.transpose(1, 2))

        k_prev, step_feat = None, feat
        for i, upper in enumerate(self.uppers):
            pcd_coarse, _, trans_coarse, k_prev_corse, feat_coarse = upper(
                pcd[:, :3].contiguous(), step_feat, k_prev)
            pcd_label, _, _, k_prev = self.label_uppers[i](
                pcd, step_feat, feat_coarse, k_prev_corse)
            pcd = torch.cat([pcd_coarse, pcd_label], 1)
            if i < len(self.uppers) - 1:
                pcd, k_prev = self.local_uppers[i](pcd, trans_coarse, k_prev)
            step_feat = self.step_feat_extract(pcd)
            arr_pcd.append(pcd.transpose(1, 2))
        return arr_pcd


# ──────────────────────────── Main Model ─────────────────────────────────────

class SPTCASFusionNet(nn.Module):
    """SPT encoder (full down+up) + CAS-Fusion decoder."""
    def __init__(
        self,
        class_num,
        spt_encoder,
        dim_feat=1024,
        num_p0=1024,
        n_target=4096,
        radius=1,
        up_factors=(2, 2, 2),
        feat_channel=8,
    ):
        super().__init__()
        self.cls = class_num
        self.n_target = n_target
        self.spt_encoder = spt_encoder
        self.output_stage_wise = False
        self.feat_channel = feat_channel

        spt_out_dim = spt_encoder.out_dim
        if isinstance(spt_out_dim, list):
            spt_out_dim = spt_out_dim[0]
        self._spt_out_dim = spt_out_dim
        self.spt_bridge = SPTGlobalBridge(spt_out_dim, dim_feat)
        self.feat_extractor = FeatureExtractor(feat_channel, dim_feat)
        cat_dim = 2*dim_feat
        self.feat_fuse = nn.Conv1d(cat_dim, dim_feat, 1)

        self.decoder = cas_decoder(
            class_num,
            k_num=20,
            dim_feat=dim_feat,
            num_p0=num_p0,
            radius=radius,
            up_factors=up_factors,
        )

        self.label_mlp = nn.Sequential(
            nn.Conv1d(dim_feat + feat_channel, 256, kernel_size=1),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Conv1d(256, 64, kernel_size=1),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Conv1d(64, self.cls, kernel_size=1),
        )

    @property
    def out_dim(self):
        return self.spt_encoder.out_dim

    @staticmethod
    def _sparse_to_batched(feat, batch_vec, n_target):
        """Convert PyG sparse (N_total, C) to dense (B, n_target, C) via FPS/repeat."""
        B = int(batch_vec.max().item()) + 1
        C = feat.size(1)
        if feat.size(0) == B * n_target:
            return feat.view(B, n_target, C)

        out = []
        for b in range(B):
            pts = feat[batch_vec == b]
            n = pts.size(0)
            if n >= n_target:
                idx = _fps(pts[:, :3].unsqueeze(0), n_target).squeeze(0)
                pts = pts[idx]
            else:
                repeat = (n_target + n - 1) // n
                pts = pts.repeat(repeat, 1)[:n_target]
            out.append(pts)
        return torch.stack(out, 0)

    def forward(self, nag):
        # SPT encoder → global feature
        spt_out = self.spt_encoder(nag)

        pos = nag[0].pos  # (N_total, 3)
        x = nag[0].x    # (N_total, D_extra) or None
        batch_vec = getattr(nag[0], 'batch', None)
        if batch_vec is None:
            batch_vec = torch.zeros(pos.shape[0], dtype=torch.long, device=pos.device)

        # spt_out对应level-1 superpoints，需要用nag[1].batch
        spt_batch = getattr(nag[1], 'batch', None)
        if spt_batch is None:
            spt_batch = torch.zeros(spt_out.shape[0], dtype=torch.long, device=spt_out.device)

        spt_feat = self.spt_bridge(spt_out, spt_batch, nag)

        # 拼接pos和额外特征
        if x is not None and self.feat_channel > 3:
            full_feat = torch.cat([pos, x], dim=1)
        else:
            full_feat = pos

        # 稀疏→稠密: FPS采样到固定n_target点 (B, n_target, feat_channel)
        dense = self._sparse_to_batched(full_feat, batch_vec, self.n_target)
        N = self.n_target
        pcd_bcn = dense.transpose(1, 2)  # (B, feat_channel, N)

        # feat_extractor: (B, dim_feat, 1)
        feat = self.feat_extractor(pcd_bcn)

        # 拼接spt_feat和feat，融合到dim_feat维度
        cat_feat = torch.cat([spt_feat, feat], dim=1)  # (B, spt_out_dim+dim_feat, 1)
        fused_feat = self.feat_fuse(cat_feat)  # (B, dim_feat, 1)

        # label_mlp（预测头）
        x_cat = torch.cat([pcd_bcn, fused_feat.expand(-1, -1, N)], dim=1)
        label = self.label_mlp(x_cat)  # (B, class_num, N)

        # 组装partial: (B, N, 3+class_num)
        pcd_bnc = dense[:, :, :3]
        partial = torch.cat([pcd_bnc, label.transpose(1, 2)], dim=2)

        # CAS解码器
        cas_outputs = self.decoder(fused_feat, partial)

        return cas_outputs
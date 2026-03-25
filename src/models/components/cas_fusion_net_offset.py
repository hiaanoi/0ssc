from typing import Callable, Optional

import numpy as np
import torch
import torch.nn.functional
from pointops2.pointops2 import furthestsampling, knnquery, grouping
from torch import nn, einsum


# ──────────────── pointops2 CUDA wrappers (batched API) ──────────────────────
def _fps(xyz, n_points):
    """Farthest point sampling. xyz: (B, N, 3) → idx: (B, n_points) long."""
    B, N, _ = xyz.shape
    device = xyz.device
    xyz_flat = xyz.reshape(B * N, 3).contiguous().float()
    offset = torch.arange(1, B + 1, device=device, dtype=torch.int32) * N
    new_offset = torch.arange(1, B + 1, device=device, dtype=torch.int32) * n_points
    idx_flat = furthestsampling(xyz_flat, offset, new_offset)
    base = torch.arange(B, device=device, dtype=torch.long).unsqueeze(1) * N
    return idx_flat.long().reshape(B, n_points) - base


def _gather(features, idx):
    """Gather: features (B, C, N), idx (B, n) → (B, C, n)."""
    idx = idx.long().clone()
    return features.gather(2, idx.unsqueeze(1).expand(-1, features.size(1), -1))


def _grouping(features, idx_knn):
    """Grouping: features (B, C, N), idx_knn (B, n, K) → (B, C, n, K)."""
    B, C, N = features.shape
    n, K = idx_knn.shape[1], idx_knn.shape[2]
    feat_flat = features.permute(0, 2, 1).reshape(B * N, C).contiguous().float()
    base = torch.arange(B, device=features.device).reshape(B, 1, 1) * N
    idx_global = (idx_knn.long() + base).reshape(B * n, K).contiguous().int()
    out = grouping(feat_flat, idx_global)
    return out.reshape(B, n, K, C).permute(0, 3, 1, 2).contiguous().clone()


def _knn_query(ref, query, k):
    """Batched KNN. ref (B, N, D), query (B, M, D) → dist (B, M, k), idx (B, M, k)."""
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


# ──────────────── Adapted helper functions ────────────────────────────────────
def sample_and_group_knn(xyz, points, npoint, k, use_xyz=True, idx=None):
    """FPS + KNN + grouping using pointops2 wrappers.
    xyz: (B, 3, N), points: (B, f, N) → new_xyz, new_points, idx, grouped_xyz
    """
    xyz_flipped = xyz.permute(0, 2, 1).contiguous()  # (B, N, 3)
    fps_idx = _fps(xyz_flipped, npoint)
    new_xyz = _gather(xyz, fps_idx)  # (B, 3, npoint)
    if idx is None:
        new_xyz_flipped = new_xyz.permute(0, 2, 1).contiguous()
        _, idx = _knn_query(xyz_flipped, new_xyz_flipped, k)
    grouped_xyz = _grouping(xyz, idx)  # (B, 3, npoint, k)
    grouped_xyz = grouped_xyz - new_xyz.unsqueeze(3).repeat(1, 1, 1, k)
    if points is not None:
        grouped_points = _grouping(points, idx)
        if use_xyz:
            new_points = torch.cat([grouped_xyz, grouped_points], 1)
        else:
            new_points = grouped_points
    else:
        new_points = grouped_xyz
    return new_xyz, new_points, idx, grouped_xyz


def sample_and_group_all(xyz, points, use_xyz=True):
    """Group all points into a single set (pure PyTorch)."""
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


def get_graph_feature(x, k=20, idx=None):
    """DGCNN graph feature using pointops2 KNN."""
    batch_size = x.size(0)
    num_points = x.size(2)
    x = x.view(batch_size, -1, num_points)
    if idx is None:
        x_t = x.transpose(1, 2).contiguous()  # (B, N, C)
        _, idx = _knn_query(x_t, x_t, k)  # (B, N, k)
    device = x.device
    idx_base = torch.arange(0, batch_size, device=device).view(-1, 1, 1) * num_points
    idx = (idx + idx_base).view(-1)
    _, num_dims, _ = x.size()
    x = x.transpose(2, 1).contiguous()
    feature = x.view(batch_size * num_points, -1)[idx, :]
    feature = feature.view(batch_size, num_points, k, num_dims)
    x = x.view(batch_size, num_points, 1, num_dims).repeat(1, 1, k, 1)
    feature = torch.cat((feature - x, x), dim=3).permute(0, 3, 1, 2).contiguous()
    return feature


class MlpRes(nn.Module):
    def __init__(self, in_dim=128, hidden_dim=None, out_dim=128):
        super(MlpRes, self).__init__()
        if hidden_dim is None:
            hidden_dim = in_dim
        self.conv_1 = nn.Conv1d(in_dim, hidden_dim, 1)
        self.conv_2 = nn.Conv1d(hidden_dim, out_dim, 1)
        self.conv_shortcut = nn.Conv1d(in_dim, out_dim, 1)

    def forward(self, x):
        """
        Args:
            x: (B, out_dim, n)
        """
        shortcut = self.conv_shortcut(x)
        out = self.conv_2(torch.relu(self.conv_1(x))) + shortcut
        return out


class MlpConv(nn.Module):
    def __init__(self, in_channel, layer_dims, bn=None):
        super(MlpConv, self).__init__()
        layers = []
        last_channel = in_channel
        for out_channel in layer_dims[:-1]:
            layers.append(nn.Conv1d(last_channel, out_channel, 1))
            if bn:
                layers.append(nn.BatchNorm1d(out_channel))
            layers.append(nn.ReLU())
            last_channel = out_channel
        layers.append(nn.Conv1d(last_channel, layer_dims[-1], 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, inputs):
        return self.mlp(inputs)


class Conv2d(nn.Module):
    def __init__(
        self,
        in_channel,
        out_channel,
        kernel_size=(1, 1),
        stride=(1, 1),
        if_bn=True,
        activation_fn: Optional[Callable] = torch.relu,
    ):
        super(Conv2d, self).__init__()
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


class PointNetSaModuleKNN(nn.Module):
    def __init__(
        self,
        npoint,
        nsample,
        in_channel,
        mlp,
        if_bn=True,
        group_all=False,
        use_xyz=True,
        if_idx=False,
    ):
        """
        Args:
            npoint: int, number of points to sample
            nsample: int, number of points in each local region
            in_channel: int, input channel of features(points)
            mlp: list of int,
        """
        super(PointNetSaModuleKNN, self).__init__()
        self.npoint = npoint
        self.nsample = nsample
        self.mlp = mlp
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
        self.mlp_conv.append(
            Conv2d(last_channel, mlp[-1], if_bn=False, activation_fn=None)
        )
        self.mlp_conv = nn.Sequential(*self.mlp_conv)

    def forward(self, xyz, points, idx=None):
        """
        Args:
            xyz: Tensor, (B, 3, N)
            points: Tensor, (B, f, N)
            idx: Tensor, (B, npoint, nsample)

        Returns:
            new_xyz: Tensor, (B, 3, npoint)
            new_points: Tensor, (B, mlp[-1], npoint)
        """
        if self.group_all:
            new_xyz, new_points, idx, grouped_xyz = sample_and_group_all(
                xyz, points, self.use_xyz
            )
        else:
            new_xyz, new_points, idx, grouped_xyz = sample_and_group_knn(
                xyz, points, self.npoint, self.nsample, self.use_xyz, idx=idx
            )

        new_points = self.mlp_conv(new_points)
        new_points = torch.max(new_points, 3)[0]

        if self.if_idx:
            return new_xyz, new_points, idx
        else:
            return new_xyz, new_points

class Transformer(nn.Module):
    def __init__(self, in_channel, dim=256, n_knn=16, pos_hidden_dim=64, attn_hidden_multiplier=4):
        super(Transformer, self).__init__()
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


class SkipTransformer(nn.Module):
    def __init__(self, in_channel, pos_channel, dim=256, n_knn=16,
                 pos_hidden_dim=64, attn_hidden_multiplier=4):
        super(SkipTransformer, self).__init__()
        self.mlp_v = MlpRes(in_dim=in_channel * 2, hidden_dim=in_channel, out_dim=in_channel)
        self.n_knn = n_knn
        self.conv_key = nn.Conv1d(in_channel, dim, 1)
        self.conv_query = nn.Conv1d(in_channel, dim, 1)
        self.conv_value = nn.Conv1d(in_channel, dim, 1)
        self.pos_mlp = nn.Sequential(
            nn.Conv2d(pos_channel, pos_hidden_dim, 1), nn.BatchNorm2d(pos_hidden_dim), nn.ReLU(),
            nn.Conv2d(pos_hidden_dim, dim, 1))
        self.attn_mlp = nn.Sequential(
            nn.Conv2d(dim, dim * attn_hidden_multiplier, 1),
            nn.BatchNorm2d(dim * attn_hidden_multiplier), nn.ReLU(),
            nn.Conv2d(dim * attn_hidden_multiplier, dim, 1))
        self.conv_end = nn.Conv1d(dim, in_channel, 1)

    def forward(self, pos, key, query):
        value = self.mlp_v(torch.cat([key, query], 1))
        identity = value
        key = self.conv_key(key)
        query = self.conv_query(query)
        value = self.conv_value(value)
        b, dim, n = value.shape
        pos_flipped = pos.permute(0, 2, 1).contiguous()
        _, idx_knn = _knn_query(pos_flipped, pos_flipped, self.n_knn)
        idx_knn = idx_knn.detach().clone()
        key = _grouping(key, idx_knn)
        qk_rel = query.reshape((b, -1, n, 1)) - key
        pos_rel = pos.reshape((b, -1, n, 1)) - _grouping(pos, idx_knn)
        pos_embedding = self.pos_mlp(pos_rel)
        attention = torch.softmax(self.attn_mlp(qk_rel + pos_embedding), -1)
        value = value.reshape((b, -1, n, 1)) + pos_embedding
        agg = einsum("b c i j, b c i j -> b c i", attention, value)
        return self.conv_end(agg) + identity


class FeatureExtractor(nn.Module):
    def __init__(self, feat_channel=3, out_dim=1024):
        """Encoder that encodes information of partial point cloud"""
        super(FeatureExtractor, self).__init__()
        self.feat_channel = feat_channel
        self.sa_module_1 = PointNetSaModuleKNN(
            512,
            16,
            self.feat_channel,
            [64, 128],
            group_all=False,
            if_bn=False,
            if_idx=True,
        )
        self.transformer_1 = Transformer(128, dim=64)
        self.sa_module_2 = PointNetSaModuleKNN(
            128, 16, 128, [128, 256], group_all=False, if_bn=False, if_idx=True
        )
        self.transformer_2 = Transformer(256, dim=64)
        self.sa_module_3 = PointNetSaModuleKNN(
            None, None, 256, [512, out_dim], group_all=True, if_bn=False
        )

    def forward(self, point_cloud):
        """
        Args:
             point_cloud: b, 3, n

        Returns:
            l3_points: (B, out_dim, 1)
        """
        l0_xyz = point_cloud[:, 0:3, :].contiguous()
        if self.feat_channel != 3:
            l0_points = point_cloud[:, 3:, :].contiguous()
        else:
            l0_points = point_cloud[:, 0:3, :].contiguous()

        l1_xyz, l1_points, idx1 = self.sa_module_1(
            l0_xyz, l0_points
        )  # (B, 3, 512), (B, 128, 512)
        l1_points = self.transformer_1(l1_points, l1_xyz)
        l2_xyz, l2_points, idx2 = self.sa_module_2(
            l1_xyz, l1_points
        )  # (B, 3, 128), (B, 256, 512)
        l2_points = self.transformer_2(l2_points, l2_xyz)
        l3_xyz, l3_points = self.sa_module_3(
            l2_xyz, l2_points
        )  # (B, 3, 1), (B, out_dim, 1)

        return l3_points


class SeedGenerator(nn.Module):
    def __init__(self, dim_feat=512, num_pc=256):
        super(SeedGenerator, self).__init__()
        self.ps = nn.ConvTranspose1d(dim_feat, 128, num_pc, bias=True)
        self.mlp_1 = MlpRes(in_dim=dim_feat + 128, hidden_dim=128, out_dim=128)
        self.mlp_2 = MlpRes(in_dim=128, hidden_dim=64, out_dim=128)
        self.mlp_3 = MlpRes(in_dim=dim_feat + 128, hidden_dim=128, out_dim=128)
        self.mlp_4 = nn.Sequential(
            nn.Conv1d(128, 64, 1), nn.ReLU(), nn.Conv1d(64, 3, 1)
        )

    def forward(self, feat):
        """
        Args:
            feat: Tensor (b, dim_feat, 1)
        """
        x1 = self.ps(feat)  # (b, 128, 256)
        x1 = self.mlp_1(torch.cat([x1, feat.repeat((1, 1, x1.size(2)))], 1))
        x2 = self.mlp_2(x1)
        x3 = self.mlp_3(
            torch.cat([x2, feat.repeat((1, 1, x2.size(2)))], 1)
        )  # (b, 128, 256)
        completion = self.mlp_4(x3)  # (b, 3, 256)
        return completion


class SPD(nn.Module):
    def __init__(self, dim_feat=512, up_factor=2, i=0, radius=1.0):
        """Snowflake Point Deconvolution"""
        super(SPD, self).__init__()
        self.i = i
        self.up_factor = up_factor
        self.radius = radius
        self.mlp_1 = MlpConv(in_channel=3, layer_dims=[64, 128])
        self.mlp_2 = MlpConv(in_channel=128 * 2 + dim_feat, layer_dims=[256, 128])

        self.skip_transformer = SkipTransformer(in_channel=128, pos_channel=3, dim=64)

        self.mlp_ps = MlpConv(in_channel=128, layer_dims=[64, 32])
        self.ps = nn.ConvTranspose1d(
            32, 128, up_factor, up_factor, bias=False
        )  # point-wise splitting

        self.up_sampler = nn.Upsample(scale_factor=up_factor)
        self.mlp_delta_feature = MlpRes(in_dim=256, hidden_dim=128, out_dim=128)

        self.mlp_delta = MlpConv(in_channel=128, layer_dims=[64, 3])
        self.feat_extract = FeatureExtractor(3, dim_feat)

    def forward(self, pcd_prev, feat_global, k_prev=None):
        """
        Args:
            pcd_prev: Tensor, (B, 3, N_prev)
            feat_global: Tensor, (B, dim_feat, 1)
            k_prev: Tensor, (B, 128, N_prev)

        Returns:
            pcd_child: Tensor, up sampled point cloud, (B, 3, N_prev * up_factor)
            K_curr: Tensor, displacement feature of current step, (B, 128, N_prev * up_factor)
        """
        b, _, n_prev = pcd_prev.shape  # (B, 3, N_prev)
        feat_1 = self.mlp_1(pcd_prev)  # (B, 128, N_prev)
        feat_1 = torch.cat(
            [
                feat_1,
                torch.max(feat_1, 2, keepdim=True)[0].repeat((1, 1, feat_1.size(2))),
                feat_global.repeat(1, 1, feat_1.size(2)),
            ],
            1,
        )  # (B, 128*2 + 512, N_prev)
        query = self.mlp_2(feat_1)  # (B, 128, N_prev)

        hidden = self.skip_transformer(
            pcd_prev, k_prev if k_prev is not None else query, query
        )  # (B, 128, N_prev) 内部做了差分嵌入

        feat_child = self.mlp_ps(hidden)  # (B, 32, N_prev)
        feat_child = self.ps(feat_child)  # (B, 128, N_prev * up_factor)
        hidden_up = self.up_sampler(hidden)  # (B, 128, N_prev * up_factor)
        k_curr = self.mlp_delta_feature(
            torch.cat([feat_child, hidden_up], 1)
        )  # (B, 128, N_prev * up_factor)

        delta = torch.tanh(self.mlp_delta(torch.relu(k_curr))) / (
            self.radius**self.i
        )  # (B, 3, N_prev * up_factor)
        pcd_child = self.up_sampler(pcd_prev)  # (B, 3, N_prev * up_factor)
        pcd_coarse = pcd_child + delta  # (B, 3, N_prev * up_factor)

        feat_coarse = self.feat_extract(pcd_coarse)  # (B, 512, 1)

        return (
            pcd_coarse,
            pcd_child,
            delta,
            k_curr,
            feat_coarse,
        )  # (B, 3, N_prev * up_factor), (B, 128, N_prev * up_factor), (B, 512, 1)


class DGCNN(nn.Module):
    def __init__(self, k_num, in_channel):
        super(DGCNN, self).__init__()
        self.k = k_num

        self.bn1 = nn.BatchNorm2d(64)
        self.bn2 = nn.BatchNorm2d(64)
        self.bn3 = nn.BatchNorm2d(128)
        self.bn4 = nn.BatchNorm2d(256)
        self.bn5 = nn.BatchNorm1d(1024)

        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channel * 2, 64, kernel_size=1, bias=False),
            self.bn1,
            nn.LeakyReLU(negative_slope=0.2),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(64 * 2, 64, kernel_size=1, bias=False),
            self.bn2,
            nn.LeakyReLU(negative_slope=0.2),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(64 * 2, 128, kernel_size=1, bias=False),
            self.bn3,
            nn.LeakyReLU(negative_slope=0.2),
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(128 * 2, 256, kernel_size=1, bias=False),
            self.bn4,
            nn.LeakyReLU(negative_slope=0.2),
        )
        self.conv5 = nn.Sequential(
            nn.Conv1d(512, 1024, kernel_size=1, bias=False),
            self.bn5,
            nn.LeakyReLU(negative_slope=0.2),
        )

    def forward(self, x):
        batch_size = x.size(0)
        # x = get_graph_feature(x, k=self.k)
        x = self.conv1(x)
        x1 = x.max(dim=-1, keepdim=False)[0]

        x = get_graph_feature(x1, k=self.k)
        x = self.conv2(x)
        x2 = x.max(dim=-1, keepdim=False)[0]

        x = get_graph_feature(x2, k=self.k)
        x = self.conv3(x)
        x3 = x.max(dim=-1, keepdim=False)[0]

        x = get_graph_feature(x3, k=self.k)
        x = self.conv4(x)
        x4 = x.max(dim=-1, keepdim=False)[0]

        x = torch.cat((x1, x2, x3, x4), dim=1)

        x = self.conv5(x)
        # x1 = F.adaptive_max_pool1d(x, 1).view(batch_size, -1)
        # x2 = F.adaptive_avg_pool1d(x, 1).view(batch_size, -1)
        # x = torch.cat((x1, x2), 1)
        x = nn.functional.adaptive_max_pool1d(x, 1).view(batch_size, -1)

        return x.reshape(batch_size, -1, 1)


class LocalBranch(nn.Module):
    def __init__(self, class_num, i):
        super(LocalBranch, self).__init__()
        self.cls = class_num
        self.radius = 0.2
        self.i = i
        if self.i == 0:
            self.n_agent = 96
        elif self.i == 1:
            self.n_agent = 64
        elif self.i == 2:
            self.n_agent = 32
        self.n_knn = 20
        self.agent_cord_mlp = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=1, stride=1), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=1, stride=1))
        self.agent_label_mlp = nn.Sequential(
            nn.Conv2d(self.cls, 32, kernel_size=1, stride=1), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=1, stride=1))
        self.cmp_delta = nn.Sequential(
            nn.Conv1d(64, 128, 1, 1), nn.ReLU(),
            nn.Conv1d(128, 64, 1, 1), nn.ReLU(),
            nn.Conv1d(64, 3, 1, 1))
        self.label_delta = nn.Sequential(
            nn.Conv1d(64, 128, 1, 1), nn.ReLU(),
            nn.Conv1d(128, 64, 1, 1), nn.ReLU(),
            nn.Conv1d(64, self.cls, 1, 1))

    def forward(self, pcd_coarse, trans_cord, k_prev):
        b, _, n_pts = pcd_coarse.shape
        if self.i == 0:
            trans_dist = torch.sum((trans_cord.transpose(1, 2)) ** 2, 2)
            _, idx_agent = torch.topk(trans_dist, self.n_agent, largest=True)
        else:
            trans_dist = torch.sum((trans_cord.transpose(1, 2)) ** 2, 2)
            _, idx_tk = torch.topk(trans_dist, self.n_agent // 2, largest=True)
            _, idx_bk = torch.topk(trans_dist, self.n_agent // 2, largest=False)
            idx_agent = torch.cat([idx_tk, idx_bk], dim=1)

        idx_agent = idx_agent.detach()
        pcd_agent = _gather(pcd_coarse.contiguous(), idx_agent)

        ref_t = pcd_coarse[:, 0:3, :].permute(0, 2, 1).contiguous()
        query_t = pcd_agent[:, 0:3, :].permute(0, 2, 1).contiguous()
        _, idx_agent_knn = _knn_query(ref_t, query_t, self.n_knn)
        idx_agent_knn = idx_agent_knn.detach().clone()

        agent_cord_patch = _grouping(pcd_coarse[:, 0:3, :].contiguous(), idx_agent_knn)
        agent_label_patch = _grouping(pcd_coarse[:, 3:, :].contiguous(), idx_agent_knn)
        agent_cord_patch = agent_cord_patch - agent_cord_patch[:, :, :, 0:1].clone()
        agent_cord_patch = agent_cord_patch.contiguous()
        agent_label_patch = agent_label_patch - agent_label_patch[:, :, :, 0:1].clone()
        agent_label_patch = agent_label_patch.contiguous()

        agent_cord_patch_feat = torch.max(self.agent_cord_mlp(agent_cord_patch), dim=3)[0]
        agent_label_patch_feat = torch.max(self.agent_label_mlp(agent_label_patch), dim=3)[0]
        child_cmp = torch.tanh(self.cmp_delta(torch.relu(agent_cord_patch_feat))) * self.radius
        child_label = torch.tanh(self.label_delta(torch.relu(agent_label_patch_feat))) * self.radius
        local_trans = torch.cat([child_cmp, child_label], dim=1)
        pcd_local = pcd_agent + local_trans

        pcd_local = torch.cat([pcd_coarse, pcd_local], dim=2).clone()
        k_prev_agent = _gather(k_prev.contiguous(), idx_agent)
        k_prev = torch.cat([k_prev, k_prev_agent], dim=2).clone()

        return pcd_local, k_prev


class LabelBranch(nn.Module):
    def __init__(self, class_num, k_num, dim_feat, up_factor=2, i=0, probability=0.9):
        super(LabelBranch, self).__init__()
        self.i = i
        self.prob = probability
        self.up_factor = up_factor
        self.cls = class_num
        self.mlp_1 = MlpConv(in_channel=self.cls, layer_dims=[64, 128])
        # self.feat_fuse = nn.Linear(dim_feat * 2, dim_feat)
        self.label_feat_extract = DGCNN(k_num, self.cls)
        self.d_k = 1.0
        self.key_start = nn.Conv1d(dim_feat, dim_feat, 1)
        self.query_start = nn.Conv1d(dim_feat, dim_feat, 1)
        self.dropout = nn.Dropout(0.1)
        self.linear_end = nn.Conv1d(dim_feat, dim_feat, 1)
        self.mlp_2 = MlpConv(in_channel=128 * 2 + dim_feat, layer_dims=[256, 128])
        self.mlp_ps = MlpConv(in_channel=128, layer_dims=[64, 32])
        self.ps = nn.ConvTranspose1d(
            32, 128, up_factor, up_factor, bias=False
        )  # point-wise splitting
        self.up_sampler = nn.Upsample(scale_factor=up_factor)
        self.skip_transformer = SkipTransformer(
            in_channel=128, pos_channel=self.cls, dim=64
        )
        self.mlp_delta_feature = MlpRes(in_dim=256, hidden_dim=128, out_dim=128)
        self.mlp_delta = MlpConv(in_channel=128, layer_dims=[64, self.cls])

    def forward(self, pcd, feat_pcd, feat_cord, k_cmp):
        xyz = pcd[:, 0:3, :].contiguous()
        pcd_label = pcd[:, 3:, :].contiguous()
        b, _, n = pcd_label.shape
        parent_feat = self.mlp_1(pcd_label)  # b,128,n

        xyz_t = xyz.transpose(1, 2).contiguous()
        _, idx = _knn_query(xyz_t, xyz_t, 20)
        label_nn = _grouping(pcd_label, idx)  # b, 12, n, k
        label_nn = label_nn.permute(0, 2, 3, 1)
        pcd_label_flip = pcd_label.transpose(1, 2).unsqueeze(2).repeat(1, 1, 20, 1)
        label_nn = (
            torch.cat([label_nn - pcd_label_flip, pcd_label_flip], dim=3)
            .permute(0, 3, 1, 2)
            .contiguous()
        )

        feat_label = self.label_feat_extract(label_nn)

        key = feat_label
        query = feat_cord
        value = feat_pcd
        feat_query = self.query_start(query)  # b,256
        feat_key = self.key_start(key)  # b,256
        attention = torch.matmul(feat_query, feat_key.transpose(1, 2)) / np.sqrt(
            self.d_k
        )  # b,512,512
        attention = torch.softmax(attention, -1)  # b,512,512
        attention = self.dropout(attention)  # b,512,512
        value = value  # b,512,1
        out = einsum("b d d, b d i -> b d i", attention, value)  # b,512,1
        out = self.linear_end(out)
        feat_fuse = out  # b,512,1

        parent_feat = torch.cat(
            [
                parent_feat,  # b,128,n
                torch.max(parent_feat, 2, keepdim=True)[0].repeat(
                    1, 1, parent_feat.shape[2]
                ),  # b,128,n
                feat_fuse.repeat(1, 1, parent_feat.shape[2]),
            ],
            dim=1,
        )  # b,512,n
        parent_feat = self.mlp_2(parent_feat)
        child_feat = self.mlp_ps(parent_feat)
        child_feat_up = self.ps(child_feat)
        child_label_up = self.up_sampler(pcd_label)

        child_trans_feat = self.skip_transformer(child_label_up, child_feat_up, k_cmp)
        child_trans_feat = self.mlp_delta_feature(
            torch.cat([child_trans_feat, child_feat_up], 1)
        )
        child_trans = torch.tanh(self.mlp_delta(torch.relu(child_trans_feat))) / (
            self.prob**self.i
        )
        child_label = child_label_up + child_trans

        return child_label, child_label_up, child_trans, child_trans_feat


class Decoder(nn.Module):
    def __init__(
        self,
        class_num,
        k_num=20,
        dim_feat=512,
        num_p0=512,
        radius=1.0,
        up_factors=None,
    ):
        super(Decoder, self).__init__()
        self.cls = class_num
        self.num_p0 = num_p0

        if up_factors is None:
            self.up_factors = [1]
        else:
            self.up_factors = [1] + list(up_factors)

        uppers = []
        for i, factor in enumerate(self.up_factors):
            uppers.append(SPD(dim_feat=dim_feat, up_factor=factor, i=i, radius=radius))
        self.uppers = nn.ModuleList(uppers)

        self.step_feat_extract = FeatureExtractor(
            feat_channel=self.cls, out_dim=dim_feat
        )

        label_uppers = []
        for i, factor in enumerate(self.up_factors):
            label_uppers.append(
                LabelBranch(
                    class_num,
                    k_num,
                    dim_feat,
                    up_factor=factor,
                    i=i,
                    probability=radius,
                )
            )
        self.label_uppers = nn.ModuleList(label_uppers)

        local_uppers = []
        for i, factor in enumerate(self.up_factors):
            local_uppers.append(LocalBranch(class_num, i=i))
        self.local_uppers = nn.ModuleList(local_uppers)

    def forward(self, feat, partial):
        """
        Args:
            feat: Tensor, (b, dim_feat, n)
            partial: Tensor, (b, n, 3)
        """
        arr_pcd = []
        partial_flip = partial.transpose(1, 2)  # (B, 3+12, n)
        xyz_for_fps = partial_flip[:, 0:3, :].transpose(1, 2).contiguous()  # (B, n, 3)
        fps_idx = _fps(xyz_for_fps, self.num_p0)
        pcd = _gather(partial_flip.contiguous(), fps_idx)  # (B, 3+12, num_p0)
        arr_pcd.append(pcd.permute(0, 2, 1).contiguous())

        k_prev = None
        step_feat = feat
        for i, upper in enumerate(self.uppers):
            pcd_coarse, coarse_child, trans_coarse, k_prev_corse, feat_coarse = upper(
                pcd[:, 0:3, :].contiguous(), step_feat, k_prev
            )  # (B, 3, N_prev * up_factor), (B, 128, N_prev * up_factor), (B, 512, 1)

            pcd_label, label_child, trans_label, k_prev = self.label_uppers[i](
                pcd, step_feat, feat_coarse, k_prev_corse
            )  # (B, 12, N_prev * up_factor), (B, 128, N_prev * up_factor)

            pcd = torch.cat(
                [pcd_coarse, pcd_label], dim=1
            )  # (B, 3 + 12, N_prev * up_factor)
            if i < len(self.uppers) - 1:
                pcd, k_prev = self.local_uppers[i](
                    pcd, trans_coarse, k_prev
                )  # (B, 3 + 12, 1024)
            step_feat = self.step_feat_extract(pcd)

            arr_pcd.append(pcd.permute(0, 2, 1).contiguous())

        return arr_pcd


class CasFusionNet(nn.Module):
    def __init__(
        self,
        class_num,
        dim_feat=1024,
        num_p0=1024,
        radius=1,
        up_factors=(2, 2, 2),
    ):
        """
        Args:
            dim_feat: int, dimension of global feature
            num_p0: int
            radius: searching radius
            up_factors: list of int
        """
        super(CasFusionNet, self).__init__()
        self.cls = class_num
        self.feat_extractor = FeatureExtractor(feat_channel=3, out_dim=dim_feat)
        self.decoder = Decoder(
            class_num,
            k_num=20,
            dim_feat=dim_feat,
            num_p0=num_p0,
            radius=radius,
            up_factors=up_factors,
        )

        self.label_mlp = nn.Sequential(
            nn.Conv1d(dim_feat + 3, 256, kernel_size=1),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Conv1d(256, 64, kernel_size=1),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Conv1d(64, self.cls, kernel_size=1),
        )

    def forward(self, point_cloud):
        """
        Args:
            point_cloud: (B, N, 3)
        """
        b, n, d = point_cloud.shape
        pcd_bnc = point_cloud  # (B, n, 3)
        point_cloud = point_cloud.permute(0, 2, 1).contiguous()  # (B, 3, N)
        feat = self.feat_extractor(point_cloud)  # (B, 512, 1)
        x = torch.cat((point_cloud, feat.repeat(1, 1, n)), dim=1)  # (B, 512+3, n)
        label = self.label_mlp(x)  # (B, 512+3, n) -> (B, 16, n)
        pcd_bnc = torch.cat([pcd_bnc, label.transpose(1, 2)], dim=2)  # (B, n, 3+12)
        out = self.decoder(feat, pcd_bnc)
        return out

# -*- coding: utf-8 -*-
import math

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init


def TimeEmbedding(timesteps: torch.Tensor, embedding_dim: int):
    """
    Sinusoidal diffusion-step embedding.
    """
    assert len(timesteps.shape) == 1

    half_dim = embedding_dim // 2
    emb = math.log(10000) / (half_dim - 1)
    emb = torch.exp(
        torch.arange(half_dim, dtype=torch.float32, device=timesteps.device) * -emb
    )
    emb = timesteps.float()[:, None] * emb[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
    if embedding_dim % 2 == 1:
        emb = F.pad(emb, (0, 1, 0, 0))
    return emb


def asym_adj(adj):
    adj = sp.coo_matrix(adj)
    rowsum = np.array(adj.sum(1)).flatten()
    d_inv = np.power(rowsum + 1e-6, -1).flatten()
    d_inv[np.isinf(d_inv)] = 0.
    d_mat = sp.diags(d_inv)
    return d_mat.dot(adj).astype(np.float32).todense()


def asym_adj_batch(adj: torch.Tensor):
    """
    Row-normalized random-walk adjacency for batched dynamic graphs.

    adj: [..., V, V]
    """
    rowsum = adj.sum(dim=-1, keepdim=True)
    return adj / (rowsum + 1e-6)


class SpatialBlock(nn.Module):
    def __init__(self, ks, c_in, c_out, topk=9):
        super().__init__()
        self.C_out = c_out
        self.topk = topk
        self.Wq = nn.Parameter(torch.randn(c_in, c_out))
        self.Wk = nn.Parameter(torch.randn(c_in, c_out))
        self.theta = nn.Parameter(torch.FloatTensor(c_in, c_out, ks))
        self.b = nn.Parameter(torch.FloatTensor(1, c_out, 1, 1))
        self.shortcut = nn.Conv2d(c_in, c_out, kernel_size=(1, 1)) if c_in != c_out else nn.Identity()
        self.reset_parameters()

    def reset_parameters(self):
        init.kaiming_uniform_(self.Wq, a=math.sqrt(5))
        init.kaiming_uniform_(self.Wk, a=math.sqrt(5))
        init.kaiming_uniform_(self.theta, a=math.sqrt(5))
        fan_in, _ = init._calculate_fan_in_and_fan_out(self.theta)
        bound = 1 / math.sqrt(fan_in)
        init.uniform_(self.b, -bound, bound)

    def forward(self, x, Lk):
        """
        x: [B, C, T, V]
        Lk: [K_global, V, V]
        """
        if len(Lk.shape) == 2:
            Lk = Lk.unsqueeze(0)

        B, _, T, V = x.shape
        topk = min(self.topk, V)

        x_ = x.permute(0, 2, 3, 1)  # [B, T, V, C]
        Q = torch.einsum("btvf,fg->btvg", x_, self.Wq)
        K = torch.einsum("btvf,fg->btvg", x_, self.Wk)

        A_dynamic = torch.softmax(
            torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.C_out),
            dim=-1
        )  # [B, T, V, V]

        topk_result = torch.topk(A_dynamic, k=topk, dim=-1)
        mask = torch.zeros_like(A_dynamic)
        mask.scatter_(-1, topk_result.indices, 1.0)
        A_dynamic = A_dynamic * mask

        A_dynamic1 = asym_adj_batch(A_dynamic)
        A_dynamic2 = asym_adj_batch(A_dynamic.transpose(-2, -1))
        A_dynamic_cat = torch.stack([A_dynamic1, A_dynamic2])  # [2, B, T, V, V]

        Lk = Lk.unsqueeze(1).unsqueeze(2).expand(-1, B, T, -1, -1)
        Lk_cat = torch.cat([Lk, A_dynamic_cat], dim=0)  # [K, B, T, V, V]

        x_c = torch.einsum("kbtnm,bitm->bitkn", Lk_cat, x)
        x_gc = torch.einsum("iok,bitkn->botn", self.theta, x_c) + self.b
        return torch.relu(x_gc + self.shortcut(x))


class Chomp(nn.Module):
    def __init__(self, chomp_size):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        if self.chomp_size == 0:
            return x
        return x[:, :, :, :-self.chomp_size]


class TcnBlock(nn.Module):
    def __init__(self, c_in, c_out, kernel_size, dilation_size=1, dropout=0.0):
        super().__init__()
        padding = (kernel_size - 1) * dilation_size
        self.net = nn.Sequential(
            nn.Conv2d(
                c_in,
                c_out,
                kernel_size=(3, kernel_size),
                padding=(1, padding),
                dilation=(1, dilation_size)
            ),
            Chomp(padding),
            nn.Dropout(dropout)
        )
        self.shortcut = nn.Conv2d(c_in, c_out, kernel_size=(1, 1)) if c_in != c_out else nn.Identity()

    def forward(self, x):
        return self.net(x) + self.shortcut(x)


class ResidualBlock(nn.Module):
    def __init__(self, c_in, c_out, config, kernel_size=3):
        super().__init__()
        dropout = config.get("noise_dropout", 0.0)
        topk = config.get("spatial_topk", 9)

        self.tcn1 = TcnBlock(c_in, c_out, kernel_size=kernel_size, dropout=dropout)
        self.tcn2 = TcnBlock(c_out, c_out, kernel_size=kernel_size, dropout=dropout)
        self.shortcut = nn.Identity() if c_in == c_out else nn.Conv2d(c_in, c_out, kernel_size=(1, 1))
        self.t_conv = nn.Conv2d(config.d_h, c_out, kernel_size=(1, 1))
        self.spatial = SpatialBlock(
            config.supports_len,
            c_out,
            c_out,
            topk=topk
        )
        self.norm = nn.LayerNorm([config.V, c_out])

    def forward(self, x, t, supports):
        h = self.tcn1(x)
        h = h + self.t_conv(t[:, :, None, None])
        h = self.tcn2(h)
        h = self.norm(h.transpose(1, 3)).transpose(1, 3)
        h = self.spatial(h.transpose(2, 3), supports).transpose(2, 3)
        return h + self.shortcut(x)


class DownBlock(nn.Module):
    def __init__(self, c_in, c_out, config):
        super().__init__()
        self.res = ResidualBlock(c_in, c_out, config, kernel_size=3)

    def forward(self, x, t, supports):
        return self.res(x, t, supports)


class Downsample(nn.Module):
    def __init__(self, c_in):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_in, kernel_size=(1, 3), stride=(1, 2), padding=(0, 1))

    def forward(self, x, t, supports):
        _ = t
        _ = supports
        return self.conv(x)


class UpBlock(nn.Module):
    def __init__(self, c_in, c_out, config):
        super().__init__()
        self.res = ResidualBlock(c_in + c_out, c_out, config, kernel_size=3)

    def forward(self, x, t, supports):
        return self.res(x, t, supports)


class Upsample(nn.Module):
    def __init__(self, c_in):
        super().__init__()
        self.conv = nn.ConvTranspose2d(c_in, c_in, kernel_size=(1, 4), stride=(1, 2), padding=(0, 1))

    def forward(self, x, t, supports):
        _ = t
        _ = supports
        return self.conv(x)


class MiddleBlock(nn.Module):
    def __init__(self, c_in, config):
        super().__init__()
        self.res1 = ResidualBlock(c_in, c_in, config, kernel_size=3)
        self.res2 = ResidualBlock(c_in, c_in, config, kernel_size=3)

    def forward(self, x, t, supports):
        x = self.res1(x, t, supports)
        return self.res2(x, t, supports)


def align_time_length(x, target_len):
    if x.shape[-1] == target_len:
        return x
    if x.shape[-1] > target_len:
        return x[..., :target_len]
    return F.pad(x, (0, target_len - x.shape[-1]))


class SupportGuidedDenoiser(nn.Module):
    """Support-guided diffusion denoiser."""

    def __init__(self, config) -> None:
        super().__init__()
        self.config = config
        d_h = self.d_h = config.d_h
        self.T_p = config.T_p
        self.T_h = config.T_h
        self.T = self.T_p + self.T_h
        self.F = config.F

        self.n_blocks = config.get("n_blocks", 1)
        n_resolutions = len(config.channel_multipliers)

        down = []
        out_channels = in_channels = d_h
        for i in range(n_resolutions):
            out_channels = in_channels * config.channel_multipliers[i]
            for _ in range(self.n_blocks):
                down.append(DownBlock(in_channels, out_channels, config))
                in_channels = out_channels
            if i < n_resolutions - 1:
                down.append(Downsample(in_channels))

        self.down = nn.ModuleList(down)
        self.middle = MiddleBlock(out_channels, config)

        up = []
        in_channels = out_channels
        for i in reversed(range(n_resolutions)):
            out_channels = in_channels
            for _ in range(self.n_blocks):
                up.append(UpBlock(in_channels, out_channels, config))

            out_channels = in_channels // config.channel_multipliers[i]
            up.append(UpBlock(in_channels, out_channels, config))
            in_channels = out_channels
            if i > 0:
                up.append(Upsample(in_channels))

        self.up = nn.ModuleList(up)

        self.x_proj = nn.Conv2d(self.F, d_h, kernel_size=(1, 1))
        self.context_proj = nn.Conv2d(d_h, d_h, kernel_size=(1, 1))
        self.out = nn.Sequential(
            nn.Conv2d(d_h, self.F, kernel_size=(1, 1)),
            nn.Linear(2 * self.T, self.T)
        )

        a1 = asym_adj(config.A)
        a2 = asym_adj(np.transpose(config.A))
        self.register_buffer("a1", torch.from_numpy(np.asarray(a1)).float().to(config.device))
        self.register_buffer("a2", torch.from_numpy(np.asarray(a2)).float().to(config.device))

    def forward(self, x: torch.Tensor, t: torch.Tensor, c, context_cond=None):
        if isinstance(c, (tuple, list)):
            x_masked = c[0]
        else:
            x_masked = c

        x = torch.cat((x, x_masked), dim=3)
        x = self.x_proj(x)

        if context_cond is not None:
            assert context_cond.shape == (x.shape[0], self.config.V, self.d_h), (
                f"context_cond should be [B,V,d_h], got {context_cond.shape}"
            )
            context_feature = context_cond.permute(0, 2, 1).unsqueeze(-1)
            x = x + self.context_proj(context_feature)

        t = TimeEmbedding(t, self.d_h)
        h = [x]
        supports = torch.stack([self.a1, self.a2])

        for module in self.down:
            x = module(x, t, supports)
            h.append(x)

        x = self.middle(x, t, supports)

        for module in self.up:
            if isinstance(module, Upsample):
                x = module(x, t, supports)
            else:
                skip = h.pop()
                x = align_time_length(x, skip.shape[-1])
                x = torch.cat((x, skip), dim=1)
                x = module(x, t, supports)

        return self.out(x)

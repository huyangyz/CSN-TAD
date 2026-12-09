# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F


def _l2_normalize(x, dim=-1):
    return F.normalize(x, p=2, dim=dim, eps=1e-6)


def local_conditional_support_scores(future, grain, eps=1e-4):
    """Measure whether the observed future is supported by the local context.

    future: [B,T,V,F] in normalized scale.
    grain["prototype_traj"]: [B,V,Tg,F]
    grain["local_var_traj"]: [B,V,Tg,F]

    Returns node-wise components [B,V]:
      U_density: context-neighborhood rarity.
      U_dispersion: disagreement among retrieved future trajectories.
      U_compat: Mahalanobis-style mismatch to the local conditional prototype.
      support_score: U_density + U_dispersion + U_compat.
    """
    prototype = grain["prototype_traj"]
    local_var = grain["local_var_traj"].clamp_min(eps)
    horizon = min(future.shape[1], prototype.shape[2])

    target = future[:, :horizon].permute(0, 2, 1, 3)
    prototype = prototype[:, :, :horizon]
    local_var = local_var[:, :, :horizon]

    compat = ((target - prototype).pow(2) / local_var).mean(dim=(-1, -2))
    support_score = grain["density_uncertainty"] + grain["dispersion_uncertainty"]
    return {
        "density": grain["density_uncertainty"],
        "dispersion": grain["dispersion_uncertainty"],
        "compatibility": compat,
        "support_score": support_score,
    }


class ContextSupportModule(nn.Module):
    """Context-supported local conditional distribution module.

    Retrieval uses only multi-granular context. The retrieved objects are the
    historical future trajectories associated with the matched contexts. These
    trajectories estimate a local conditional distribution p_hat(x | C), whose
    support can be used both as diffusion guidance and as an anomaly signal.
    """

    def __init__(self, config, memory_bank):
        super().__init__()
        self.d_h = config.model.d_h
        self.F = config.model.F
        self.top_k = config.context_top_k
        self.temperature = config.context_temperature
        self.lambda_time = config.lambda_time_support
        self.lambda_node = config.lambda_node_support

        time_dim = int(memory_bank["time"].shape[-1])
        node_dim = int(memory_bank["node"].shape[-1])

        self.time_encoder = nn.Sequential(
            nn.Linear(time_dim, self.d_h),
            nn.SiLU(),
            nn.Linear(self.d_h, self.d_h),
        )
        self.node_encoder = nn.Sequential(
            nn.Linear(node_dim, self.d_h),
            nn.SiLU(),
            nn.Linear(self.d_h, self.d_h),
        )
        self.prototype_encoder = nn.Sequential(
            nn.Linear(self.F, self.d_h),
            nn.SiLU(),
            nn.Linear(self.d_h, self.d_h),
        )
        self.gate_encoder = nn.Sequential(
            nn.Linear(1, self.d_h),
            nn.Sigmoid(),
        )
        self.future_head = nn.Sequential(
            nn.Linear(self.d_h, self.d_h),
            nn.SiLU(),
            nn.Linear(self.d_h, self.F),
        )

        self.register_buffer("memory_time", memory_bank["time"].float())
        self.register_buffer("memory_node", memory_bank["node"].float())
        self.register_buffer("memory_future", memory_bank["future"].float())
        self.register_buffer("memory_indices", memory_bank["indices"].long())

    def retrieve(self, time_ctx, node_ctx, sample_indices=None):
        """Retrieve context-supported grains and estimate local trajectories.

        time_ctx: [B,time_dim]
        node_ctx: [B,V,node_dim]
        sample_indices: [B], used to exclude self-neighbors during training.
        """
        B, V, _ = node_ctx.shape
        M = self.memory_time.shape[0]
        K = min(self.top_k, M - 1 if sample_indices is not None and M > 1 else M)

        time_q = _l2_normalize(time_ctx.float(), dim=-1)
        time_m = _l2_normalize(self.memory_time, dim=-1)
        sim_time = torch.matmul(time_q, time_m.t())  # [B,M]

        node_q = _l2_normalize(node_ctx.float(), dim=-1)
        node_m = _l2_normalize(self.memory_node, dim=-1)
        sim_node = torch.einsum("bvd,mvd->bvm", node_q, node_m)  # [B,V,M]

        support_sim = self.lambda_time * sim_time[:, None, :] + self.lambda_node * sim_node
        if sample_indices is not None:
            same = self.memory_indices[None, :] == sample_indices[:, None].to(self.memory_indices.device)
            support_sim = support_sim.masked_fill(same[:, None, :], -1e9)

        top_values, top_indices = torch.topk(support_sim, k=K, dim=-1)
        weights = torch.softmax(top_values / self.temperature, dim=-1)

        proto_traj = []
        var_traj = []
        memory_future_is_trajectory = self.memory_future.dim() == 4
        for v in range(V):
            if memory_future_is_trajectory:
                neigh = self.memory_future[top_indices[:, v, :], :, v, :]
                w = weights[:, v, :, None, None]
                mu_v = (w * neigh).sum(dim=1)
                var_v = (w * (neigh - mu_v[:, None, :, :]).pow(2)).sum(dim=1)
            else:
                neigh = self.memory_future[top_indices[:, v, :], v, :]
                w = weights[:, v, :, None]
                mu_point = (w * neigh).sum(dim=1)
                var_point = (w * (neigh - mu_point[:, None, :]).pow(2)).sum(dim=1)
                mu_v = mu_point[:, None, :]
                var_v = var_point[:, None, :]
            proto_traj.append(mu_v)
            var_traj.append(var_v)

        prototype_traj = torch.stack(proto_traj, dim=1)  # [B,V,Tg,F]
        local_var_traj = torch.stack(var_traj, dim=1)  # [B,V,Tg,F]
        prototype = prototype_traj.mean(dim=2)  # [B,V,F], for compact conditioning

        density_uncertainty = -torch.log(torch.sigmoid(top_values.mean(dim=-1)) + 1e-6)
        dispersion_uncertainty = torch.log1p(local_var_traj.mean(dim=(-1, -2)).clamp_min(0.0))
        csgu = density_uncertainty + dispersion_uncertainty
        support_degree = torch.exp(-csgu).clamp(0.0, 1.0)

        return {
            "prototype": prototype,
            "prototype_traj": prototype_traj,
            "local_var_traj": local_var_traj,
            "density_uncertainty": density_uncertainty,
            "dispersion_uncertainty": dispersion_uncertainty,
            "support_degree": support_degree,
            "csgu": csgu,
            "top_indices": top_indices,
            "top_weights": weights,
        }

    def forward(self, time_ctx, node_ctx, sample_indices=None):
        time_emb = self.time_encoder(time_ctx.float())[:, None, :]
        node_emb = self.node_encoder(node_ctx.float())

        grain = self.retrieve(time_ctx, node_ctx, sample_indices)
        proto_emb = self.prototype_encoder(grain["prototype"])
        gate = self.gate_encoder(grain["support_degree"].unsqueeze(-1))
        context_cond = node_emb + time_emb + gate * proto_emb

        future_pred = self.future_head(context_cond)
        grain["context_cond"] = context_cond
        grain["future_pred"] = future_pred
        return grain


def support_losses(grain, future, lambda_pred=0.1, lambda_proto=0.05):
    """Auxiliary losses for one-stage context support learning.

    future: [B,T_p,V,F] in normalized scale.
    """
    target = future.mean(dim=1).permute(0, 1, 2)
    proto_target = grain["prototype"].detach()
    rho = grain["support_degree"].detach()

    pred_loss = F.smooth_l1_loss(
        grain["future_pred"],
        target,
        reduction="none"
    ).mean(dim=-1)
    if lambda_proto == 0:
        proto_loss = torch.zeros_like(pred_loss)
    else:
        proto_loss = F.smooth_l1_loss(
            grain["future_pred"],
            proto_target,
            reduction="none"
        ).mean(dim=-1)

    pred_loss = (rho * pred_loss).mean()
    proto_loss = (rho * proto_loss).mean()
    return lambda_pred * pred_loss + lambda_proto * proto_loss, {
        "Lctx_pred": pred_loss.detach(),
        "Lctx_proto": proto_loss.detach(),
        "support": grain["support_degree"].mean().detach(),
        "csgu": grain["csgu"].mean().detach(),
        "density": grain["density_uncertainty"].mean().detach(),
        "dispersion": grain["dispersion_uncertainty"].mean().detach(),
    }

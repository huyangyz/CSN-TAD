# -*- coding: utf-8 -*-
import numpy as np

import torch
import torch.nn as nn
from typing import Tuple, Optional

from .denoiser import SupportGuidedDenoiser
from utils.common_utils import gather



class Diffusion_Pretrain(nn.Module):
    """
    Masked Diffusion Model
    """

    def __init__(self, config):
        super().__init__()
        self.config = config

        self.N = config.N
        self.sample_steps = config.sample_steps
        self.sample_strategy = self.config.sample_strategy
        self.device = config.device
        self.beta_start = config.get('beta_start', 0.0001)
        self.beta_end = config.get('beta_end', 0.02)
        self.beta_schedule = config.beta_schedule

        self.eps_model = SupportGuidedDenoiser(config).to(self.device)

        if self.beta_schedule == 'uniform':
            self.beta = torch.linspace(self.beta_start, self.beta_end, self.N).to(self.device)

        elif self.beta_schedule == 'quad':
            self.beta = torch.linspace(self.beta_start ** 0.5, self.beta_end ** 0.5, self.N) ** 2
            self.beta = self.beta.to(self.device)

        else:
            raise NotImplementedError

        self.alpha = 1.0 - self.beta

        self.alpha_bar = torch.cumprod(self.alpha, dim=0)

    def q_xt_x0(self, x0: torch.Tensor, t: torch.Tensor, eps: Optional[torch.Tensor] = None):
        """
        Sample from  q(x_t|x_0) ~ N(x_t; \sqrt\bar\alpha_t * x_0, (1 - \bar\alpha_t)I)
        """
        if eps is None:
            eps = torch.randn_like(x0)

        mean = gather(self.alpha_bar, t) ** 0.5 * x0
        var = 1 - gather(self.alpha_bar, t)

        return mean + eps * (var ** 0.5)

    def p_sample(self, xt: torch.Tensor, t: torch.Tensor, c, context_cond=None):
        """
        Sample from p(x_{t-1}|x_t, c)
        """
        eps_theta = self.eps_model(xt, t, c, context_cond=context_cond)

        alpha_coef = 1. / (gather(self.alpha, t) ** 0.5)
        eps_coef = gather(self.beta, t) / (1 - gather(self.alpha_bar, t)) ** 0.5
        mean = alpha_coef * (xt - eps_coef * eps_theta)

        var = (1 - gather(self.alpha_bar, t - 1)) / (1 - gather(self.alpha_bar, t)) * gather(self.beta, t)

        eps = torch.randn(xt.shape, device=xt.device)

        return mean + eps * (var ** 0.5)

    def p_sample_loop(self, c, context_cond=None):
        """
        :param c: is the masked input tensor, (B, T, V, D), in the prediction task, T = T_h + T_p
        :return: x: the predicted output tensor, (B, T, V, D)
        """
        x_masked = c
        B, _, V, T = x_masked.shape
        with torch.no_grad():
            x = torch.randn([B, self.config.F, V, T], device=self.device)
            for t in range(self.N, 0, -1):
                t = t - 1
                if t > 0:
                    x = self.p_sample(
                        x,
                        x.new_full((B,), t, dtype=torch.long),
                        c,
                        context_cond=context_cond
                    )
        return x

    def p_sample_loop_ddim(self, c, context_cond=None, return_all=False):
        x_masked = c
        B, F, V, T = x_masked.shape

        N = self.N
        timesteps = self.sample_steps
        skip_type = self.beta_schedule
        if skip_type == "uniform":
            skip = N // timesteps
            seq = range(0, N, skip)
        elif skip_type == "quad":
            seq = (np.linspace(0, np.sqrt(N * 0.8), timesteps) ** 2)
            seq = [int(s) for s in list(seq)]
        else:
            raise NotImplementedError

        x = torch.randn([B, self.config.F, V, T], device=self.device)
        xs, x0_preds = generalized_steps(
            x,
            seq,
            self.eps_model,
            self.beta,
            c,
            eta=1,
            context_cond=context_cond,
            return_all=return_all
        )
        return xs, x0_preds

    def evaluate(self, input, n_samples=16, context_cond=None):
        x_masked = input
        B, F, V, T = x_masked.shape
        if self.sample_strategy == 'ddim_multi':
            x_masked = x_masked.unsqueeze(1).repeat(1, n_samples, 1, 1, 1).reshape(-1, F, V, T)
            if context_cond is not None:
                context_cond = context_cond.unsqueeze(1).repeat(1, n_samples, 1, 1).reshape(-1, V, self.config.d_h)

            xs, x0_preds = self.p_sample_loop_ddim(x_masked, context_cond=context_cond)
            x = xs[-1]
            x = x.reshape(B, n_samples, F, V, T)
            return x
        elif self.sample_strategy == 'ddim_one':
            xs, x0_preds = self.p_sample_loop_ddim(
                x_masked,
                context_cond=context_cond,
                return_all=True
            )
            x = xs[-n_samples:]
            x = torch.stack(x, dim=1)
            return x
        if self.sample_strategy == 'ddpm':
            x_masked = x_masked.unsqueeze(1).repeat(1, n_samples, 1, 1, 1).reshape(-1, F, V, T)
            if context_cond is not None:
                context_cond = context_cond.unsqueeze(1).repeat(1, n_samples, 1, 1).reshape(-1, V, self.config.d_h)

            x = self.p_sample_loop(x_masked, context_cond=context_cond)
            x = x.reshape(B, n_samples, F, V, T)
            return x
        else:
            raise NotImplementedError

    def forward(self, input, n_samples=16, context_cond=None):

        return self.evaluate(input, n_samples, context_cond=context_cond)

    def loss(
        self,
        x0: torch.Tensor,
        c: Tuple,
        context_cond=None,
        support_weight=None,
        support_eta=0.5,
    ):
        """
        Loss calculation
        x0: (B, ...)
        c: The condition, c is a tuple of torch tensor, here c = (feature, pos_w, pos_d)
        """
        t = torch.randint(0, self.N, (x0.shape[0],), device=x0.device, dtype=torch.long)

        eps = torch.randn_like(x0)

        xt = self.q_xt_x0(x0, t, eps)
        eps_theta = self.eps_model(xt, t, c, context_cond=context_cond)
        err = (eps - eps_theta).pow(2)
        if support_weight is None:
            return err.mean()
        w = 1.0 + support_eta * support_weight
        w = w / w.mean().detach().clamp_min(1e-6)
        w = w.to(err.device).unsqueeze(1).unsqueeze(-1)
        return (w * err).mean()


def compute_alpha(beta, t):
    beta = torch.cat([torch.zeros(1).to(beta.device), beta], dim=0)
    a = (1 - beta).cumprod(dim=0).index_select(0, t + 1).view(-1, 1, 1, 1)
    return a

def generalized_steps(x, seq, model, b, c, **kwargs):
    with torch.no_grad():
        n = x.size(0)
        seq_next = [-1] + list(seq[:-1])
        return_all = kwargs.get("return_all", False)
        x0_preds = []
        xs = [x] if return_all else None
        xt = x
        for i, j in zip(reversed(seq), reversed(seq_next)):
            t = (torch.ones(n) * i).to(x.device)
            t = t.long()
            next_t = (torch.ones(n) * j).to(x.device)
            at = compute_alpha(b, t.long())
            at_next = compute_alpha(b, next_t.long())
            xt = xt.to(x.device)
            et = model(xt, t, c, context_cond=kwargs.get("context_cond", None))
            x0_t = (xt - et * (1 - at).sqrt()) / at.sqrt()
            if return_all:
                x0_preds.append(x0_t.to('cpu'))
            c1 = (
                    kwargs.get("eta", 0.2) * ((1 - at / at_next) * (1 - at_next) / (1 - at)).sqrt()
            )
            c2 = ((1 - at_next) - c1 ** 2).sqrt()
            xt_next = at_next.sqrt() * x0_t + c1 * torch.randn_like(x) + c2 * et
            if return_all:
                xs.append(xt_next.to('cpu'))
            xt = xt_next

    if return_all:
        return xs, x0_preds
    return [xt.to('cpu')], x0_preds


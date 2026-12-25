from __future__ import annotations
import math
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from cVAE import cVAE as BaseCVAE
from tools import torch_multi_power_whitened_es, torch_fair_energy_score, torch_fair_crps

class AuxScaleHead(nn.Module):
    """Training-only heteroscedastic local mean & scale estimator s_psi(x).

    Lives inside `ManifoldHybridLoss` (criterion) rather than `ManifoldcVAE` (model), so it is
    discarded at inference time and `ManifoldcVAE` keeps 100% identical `state_dict` keys to `cVAE.py`.
    """

    def __init__(self, c_dim: int = 4, o_dim: int = 8, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(c_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, o_dim * 2),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mu, raw_s = self.net(x).chunk(2, dim=-1)
        scale = F.softplus(raw_s) + 3e-3
        return mu, scale

class ManifoldcVAE(BaseCVAE):
    """Conditional VAE subclassing the exact `cVAE.py` Encoder and deterministic
    4-layer Decoder (`state_dict` keys are 100% identical to `cVAE.cVAE`).

    Adds safe latent `logvar` clamping in `forward` and a batched `.sample(x, n_draws)`
    helper, without any extra output projection layers so output-space support is
    identical to `MDN` and `FullCovMDN`.
    """

    def __init__(
        self,
        i_dim: int = 8,
        c_dim: int = 4,
        z_dim: int = 56,
        o_dim: int = 8,
        num_hidden: int = 1024,
        mode: str = "condition",
    ):
        super().__init__(
            i_dim=i_dim,
            c_dim=c_dim,
            z_dim=z_dim,
            o_dim=o_dim,
            num_hidden=num_hidden,
            mode=mode,
        )

    def forward(self, x: torch.Tensor, y: Optional[torch.Tensor] = None):
        if x.shape[-1] == self.i_dim + self.c_dim and self.mode == "condition":
            y = x[:, self.i_dim :]
            x = x[:, : self.i_dim]
        l_z_mu, l_z_logvar, _ = self.encoder(x, y)
        l_z_logvar = l_z_logvar.clamp(-10.0, 4.0)
        std = torch.exp(0.5 * l_z_logvar)
        z = l_z_mu + std * torch.randn_like(std)
        recon_x = self.decoder(z, y if self.mode == "condition" else None)
        return recon_x, l_z_mu, l_z_logvar

    @torch.no_grad()
    def sample(self, x: torch.Tensor, n_draws: int = 1) -> torch.Tensor:
        """Draw joint posterior samples via z ~ N(0, I_56) -> deterministic decoder."""
        B = x.shape[0]
        if n_draws == 1:
            z = torch.randn((B, self.z_dim), device=x.device, dtype=x.dtype)
            return self.decoder(z, x)
        x_rep = x.unsqueeze(1).expand(B, n_draws, -1).reshape(B * n_draws, -1)
        z = torch.randn((B * n_draws, self.z_dim), device=x.device, dtype=x.dtype)
        return self.decoder(z, x_rep).reshape(B, n_draws, self.o_dim)


class ManifoldHybridLoss(nn.Module):
    """Option A Training Objective: Per-sample conditional ELBO + Multi-Power Locally
    x-Whitened 8D Energy Score (strictly proper, zero CRPS in training!).

    Fixes `CombineLoss` in `cVAE.py` and resolves cross-parameter scale drowning:
      1. KLD is summed over `z_dim=56` and averaged over batch size `B`.
      2. `beta` is annealed externally across epochs without per-batch local reset.
      3. Uses a training-only `AuxScaleHead` s_psi(x) (detached inside Energy Score) so
         low-variance parameters (WRF, WMF, Earth/Kepler-78 b P_CMB) receive adaptive
         precision weighting comparable to Gaussian NLL while remaining strictly proper.
    """

    def __init__(
        self,
        elbo_weight: float = 0.15,
        es_weight: float = 1.00,
        crps_weight: float = 0.00,
        use_whitened_es: bool = True,
        whitened_weight: float = 0.08,
        aux_weight: float = 0.10,
        c_dim: int = 4,
        o_dim: int = 8,
    ):
        super().__init__()
        self.elbo_weight = elbo_weight
        self.es_weight = es_weight
        self.crps_weight = crps_weight
        self.use_whitened_es = use_whitened_es
        self.whitened_weight = whitened_weight
        self.aux_weight = aux_weight
        self.aux_scale_head = AuxScaleHead(c_dim=c_dim, o_dim=o_dim) if use_whitened_es else None

    def forward(
        self,
        recon_y: torch.Tensor,
        y_true: torch.Tensor,
        z_mu: torch.Tensor,
        z_logvar: torch.Tensor,
        prior_samples: torch.Tensor,
        x_cond: Optional[torch.Tensor] = None,
        beta: float = 1e-4,
        apply_whitening: bool = True,
    ):
        # 1. Per-sample normalized ELBO terms
        z_logvar_c = z_logvar.clamp(-10.0, 4.0)
        mse_recon = F.mse_loss(recon_y, y_true, reduction="mean")
        kld_per_sample = torch.mean(
            -0.5 * torch.sum(1.0 + z_logvar_c - z_mu.pow(2) - z_logvar_c.exp(), dim=-1)
        )
        elbo_term = mse_recon + beta * kld_per_sample

        # 2. Prior predictive strictly proper 8D Energy Score (Option A multi-power whitened ES)
        with torch.no_grad():
            raw_es_monitor = torch_fair_energy_score(prior_samples.detach(), y_true)

        aux_loss = torch.zeros((), device=y_true.device, dtype=y_true.dtype)
        if self.use_whitened_es and (self.aux_scale_head is not None) and (x_cond is not None):
            mu_aux, s_aux = self.aux_scale_head(x_cond)
            aux_loss = F.mse_loss(mu_aux, y_true) + F.l1_loss(s_aux, torch.abs(y_true - mu_aux.detach()))
            inv_s = (1.0 / s_aux.detach()).clamp(0.5, 50.0) if apply_whitening else None
            es_loss = torch_multi_power_whitened_es(
                prior_samples,
                y_true,
                inv_scale=inv_s,
                whitened_weight=self.whitened_weight,
            )
        else:
            es_loss = torch_fair_energy_score(prior_samples, y_true)

        if self.crps_weight > 0.0:
            crps_loss = torch_fair_crps(prior_samples, y_true)
        else:
            crps_loss = torch.zeros((), device=y_true.device, dtype=y_true.dtype)

        total_loss = (
            self.elbo_weight * elbo_term
            + self.es_weight * es_loss
            + self.crps_weight * crps_loss
            + self.aux_weight * aux_loss
        )
        return total_loss, mse_recon, kld_per_sample, raw_es_monitor, crps_loss
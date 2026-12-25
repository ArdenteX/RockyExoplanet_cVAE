"""Full-Covariance Mixture Density Network (FullCov-MDN; Agarwal et al. 2021).

Parameterizes each 8D Gaussian mixture component precision matrix via modified
precision-Cholesky factorization together with exact multivariate `FullCovNLLLoss`.
"""
from __future__ import annotations

from typing import Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class FullCovMDN(nn.Module):
    """MDN predicting K multivariate Gaussian components with full DxD covariance
    parameterized via Modified Precision Cholesky factorization:
        Sigma_k^{-1} = A_k^T diag(sigma_k^{-2}) A_k
    where A_k is unit lower-triangular (`diag(A_k) == 1`, strictly lower entries bounded)
    and `sigma_k >= min_std` are conditional standard deviations.

    This covers the full cone of symmetric positive-definite DxD covariance matrices
    while eliminating `solve_triangular` from the training forward/backward pass and
    preventing singular-covariance gradient explosion on degenerate physical hyperplanes
    such as `WRF + MRF + CRF = 1`.
    """

    def __init__(
        self,
        input_size: int = 4,
        output_size: int = 8,
        num_gaussian: int = 10,
        num_hidden: int = 512,
        min_std: float = 1e-2,
        max_slope: float = 4.0,
    ):
        super().__init__()
        self.i_s = input_size
        self.o_s = output_size
        self.n_g = num_gaussian
        self.n_h = num_hidden
        self.min_std = min_std
        self.max_slope = max_slope
        self.n_strict_tril = output_size * (output_size - 1) // 2

        tril_r, tril_c = torch.tril_indices(output_size, output_size, offset=-1)
        self.register_buffer("tril_r", tril_r)
        self.register_buffer("tril_c", tril_c)
        self.register_buffer("eye_d", torch.eye(output_size))

        self.root_layer = nn.Sequential(
            nn.Linear(self.i_s, self.n_h * 2),
            nn.SiLU(),
            nn.Linear(self.n_h * 2, self.n_h * 4),
            nn.SiLU(),
            nn.Linear(self.n_h * 4, self.n_h * 4),
            nn.SiLU(),
            nn.Linear(self.n_h * 4, self.n_h * 4),
            nn.SiLU(),
        )

        self.pi_head = nn.Sequential(
            nn.Linear(self.n_h * 4, self.n_h * 2),
            nn.SiLU(),
            nn.Linear(self.n_h * 2, self.n_h),
            nn.LayerNorm(self.n_h),
            nn.SiLU(),
            nn.Linear(self.n_h, self.n_h),
            nn.SiLU(),
            nn.Linear(self.n_h, self.n_g),
        )

        self.mu_head = nn.Sequential(
            nn.Linear(self.n_h * 4, self.n_h * 2),
            nn.SiLU(),
            nn.Linear(self.n_h * 2, self.n_h),
            nn.SiLU(),
            nn.Linear(self.n_h, self.n_h),
            nn.SiLU(),
            nn.Linear(self.n_h, self.n_g * self.o_s),
        )

        # Conditional std head (K * D) + strictly lower-triangular unit-Cholesky factor A (K * D*(D-1)/2)
        self.sigma_head = nn.Sequential(
            nn.Linear(self.n_h * 4, self.n_h * 2),
            nn.SiLU(),
            nn.Linear(self.n_h * 2, self.n_h),
            nn.SiLU(),
            nn.Linear(self.n_h, self.n_h),
            nn.SiLU(),
            nn.Linear(self.n_h, self.n_g * self.o_s),
        )

        self.tril_head = nn.Sequential(
            nn.Linear(self.n_h * 4, self.n_h * 2),
            nn.SiLU(),
            nn.Linear(self.n_h * 2, self.n_h),
            nn.SiLU(),
            nn.Linear(self.n_h, self.n_h),
            nn.SiLU(),
            nn.Linear(self.n_h, self.n_g * self.n_strict_tril),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns:
            pi_log:     (B, K) log mixture weights
            mu:         (B, K, D) component means
            sigma_cond: (B, K, D) conditional standard deviations (>= min_std)
            A:          (B, K, D, D) unit lower-triangular decorrelation factors (det(A) == 1)
        """
        B = x.shape[0]
        h = self.root_layer(x)
        pi_log = F.log_softmax(self.pi_head(h), dim=-1)
        mu = self.mu_head(h).reshape(B, self.n_g, self.o_s)

        raw_sig = self.sigma_head(h).reshape(B, self.n_g, self.o_s)
        sigma_cond = (F.softplus(raw_sig) + self.min_std).clamp(max=5.0)

        raw_off = self.tril_head(h).reshape(B, self.n_g, self.n_strict_tril)
        off_vals = self.max_slope * torch.tanh(raw_off / self.max_slope)

        A = self.eye_d.to(device=x.device, dtype=x.dtype).view(1, 1, self.o_s, self.o_s).expand(B, self.n_g, -1, -1).clone()
        A[:, :, self.tril_r, self.tril_c] = off_vals
        return pi_log, mu, sigma_cond, A

    @torch.no_grad()
    def sample(self, x: torch.Tensor, n_draws: int = 1) -> torch.Tensor:
        pi_log, mu, sigma_cond, A = self.forward(x)
        B = x.shape[0]
        probs = torch.exp(pi_log)
        probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
        row_sum = probs.sum(dim=-1, keepdim=True)
        probs = torch.where(row_sum > 0, probs / row_sum.clamp_min(1e-12), torch.full_like(probs, 1.0 / self.n_g))

        k_idx = torch.multinomial(probs, num_samples=n_draws, replacement=True)
        b_idx = torch.arange(B, device=x.device).unsqueeze(1).expand(B, n_draws)
        mu_sel = mu[b_idx, k_idx, :]                  # (B, n_draws, D)
        sig_sel = sigma_cond[b_idx, k_idx, :]         # (B, n_draws, D)
        A_sel = A[b_idx, k_idx, :, :]                 # (B, n_draws, D, D), unitriangular

        eps = torch.randn(B, n_draws, self.o_s, device=x.device, dtype=x.dtype)
        rhs = (sig_sel * eps).unsqueeze(-1)           # (B, n_draws, D, 1)
        # Unit lower-triangular solve: det(A_sel) == 1 identically, guaranteed non-singular
        delta = torch.linalg.solve_triangular(A_sel, rhs, upper=False, unitriangular=True).squeeze(-1)
        y_draw = mu_sel + delta
        return y_draw.squeeze(1) if n_draws == 1 else y_draw


class FullCovNLLLoss(nn.Module):
    """Exact multivariate Gaussian mixture NLL via Modified Precision Cholesky (zero matrix inverses)."""

    def forward(
        self,
        pi_log: torch.Tensor,
        mu: torch.Tensor,
        sigma_cond: torch.Tensor,
        A: torch.Tensor,
        y: torch.Tensor,
    ) -> torch.Tensor:
        D = y.shape[-1]
        diff = (y.unsqueeze(1) - mu).unsqueeze(-1)            # (B, K, D, 1)
        decorr = torch.matmul(A, diff).squeeze(-1)            # (B, K, D)
        z = decorr / sigma_cond                               # (B, K, D), sigma_cond >= min_std
        quad = torch.sum(z * z, dim=-1)                       # (B, K)
        log_det_half = torch.sum(torch.log(sigma_cond), dim=-1)  # (B, K), since det(A) == 1
        const = 0.5 * D * math.log(2.0 * math.pi)
        comp_loglik = -0.5 * quad - log_det_half - const      # (B, K)
        return (-torch.logsumexp(pi_log + comp_loglik, dim=-1)).mean()
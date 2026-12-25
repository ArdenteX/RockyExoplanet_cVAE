from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.spatial import distance
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler
from tortreinador.utils.preprocessing import legal_log_space

from config import (
    CHECKPOINT_PATH,
    DATASET_PATH,
    DEVICE,
    IMG_PATH,
    PlanetsDataGenerator,
    input_parameters,
    output_parameters,
)

PARAM_NAMES = list(output_parameters)
PARENT_DIR = Path(__file__).resolve().parent
DATASET_DIR = (PARENT_DIR / DATASET_PATH).resolve()
CKPT_DIR = (PARENT_DIR / CHECKPOINT_PATH).resolve()
IMG_DIR = (PARENT_DIR / IMG_PATH).resolve()

CKPT_DIR.mkdir(parents=True, exist_ok=True)
IMG_DIR.mkdir(parents=True, exist_ok=True)

UNCORR_BASE_LEVEL: Dict[str, str] = {
    "5th_uncorr": "5th",
    "50th_uncorr": "50th",
    "95th_uncorr": "95th",
}

ERROR_RATES: Dict[str, List[float]] = {
    "ori": [0.00, 0.00, 0.00, 0.00],
    "5th": [0.07, 0.02, 0.08, 0.10],
    "50th": [0.14, 0.04, 0.12, 0.13],
    "95th": [0.23, 0.10, 0.28, 0.38],
}

PLANET_LIST: Tuple[str, ...] = ("Earth", "Kepler78b", "Kepler10b", "HD3167b")

PLANET_TITLES: Dict[str, str] = {
    "Earth": "Earth",
    "Kepler78b": "Kepler-78 b",
    "Kepler10b": "Kepler-10 b",
    "HD3167b": "HD 3167 b",
}

EARTH_REFS: Dict[str, float] = {
    "WRF": 0.003,
    "MRF": 0.453,
    "CRF": 0.546,
    "WMF": 0.0005,
    "CMF": 0.325,
    "CPS": 0.136,
    "CTP": 2.70,
    "k2": 0.934,
}


def get_pred_mean(z, sample_num):
    sub_arrays = np.array_split(z, sample_num)
    mean_z = []

    for i in range(len(sub_arrays)):
        tmp_s = sub_arrays[i]
        mean_z.append(np.mean(tmp_s, axis=0))

    mean_z = np.vstack(mean_z)

    return mean_z


def get_cluster_center(z_2d, cluster_labels, dense_mask, mean_z, planet_x):
    cluster_center_z = []
    cluster_center_x = []

    for l in np.unique(dense_mask):
        z_2d_sel_1 = z_2d[cluster_labels == l]
        curr_dis = distance.cdist(z_2d_sel_1, z_2d_sel_1, "euclidean")
        dist_means = np.mean(curr_dis, axis=1)
        cluster_center_z.append(mean_z[cluster_labels == l, :][np.argmax(dist_means), :])
        cluster_center_x.append(planet_x[cluster_labels == l, :][np.argmax(dist_means), :])

    cluster_center_z = np.vstack(cluster_center_z)
    cluster_center_x = np.vstack(cluster_center_x)

    return cluster_center_z, cluster_center_x


def switch_rgb(hex_color, alpha=None):
    if hex_color.startswith("#"):
        hex_color = hex_color[1:]

    if alpha is not None:
        return tuple(int(hex_color[i : i + 2], 16) / 256 for i in (0, 2, 4)) + (alpha,)

    return tuple(int(hex_color[i : i + 2], 16) / 256 for i in (0, 2, 4))


@dataclass
class LoadedModel:
    """Standardized wrapper around any pretrained or retrained probabilistic model."""

    key: str
    label: str
    family: str       # 'manifold_cvae' | 'legacy_cvae' | 'mdn_joint' | 'fullcov_mdn'
    train_level: str  # 'ori' | '5th_uncorr' | '50th_uncorr' | '95th_uncorr'
    model: torch.nn.Module
    scaler_x: Any
    scaler_y: Any
    ckpt_path: Union[str, Path]
    is_retrained: bool = True


def _format_conservation_row(scope: str, model_label: str, phys_dict: Dict[str, float]) -> Dict[str, Any]:
    """Format a standardized spontaneous mass & radius conservation summary row."""
    return {
        "Scope": scope,
        "Model": model_label,
        "RF_Sum_MAE": round(phys_dict["rf_sum_mae"], 6),
        "RF_Sum_MedianAE": round(phys_dict["rf_sum_median_ae"], 6),
        "RF_Sum_RMSE": round(phys_dict["rf_sum_rmse"], 6),
        "RF_Sum_P99": round(phys_dict["simplex_err_p99"], 6),
        "RF_Within_1pct_%": round(phys_dict["rf_within_1pct_%"], 2),
        "RF_Within_5pct_%": round(phys_dict["rf_within_5pct_%"], 2),
        "MF_Closure_Valid_%": round(phys_dict["mf_closure_valid_%"], 2),
        "MF_Sum_Viol_%": round(phys_dict["mf_sum_viol_%"], 4),
        "MF_Sum_Max_Excess": round(phys_dict["mf_sum_max_excess"], 6),
        "Core_Density_Valid_%": round(phys_dict["core_density_valid_%"], 2),
        "Water_Density_Valid_%": round(phys_dict["water_density_valid_%"], 2),
        "Neg_Sample_%": round(phys_dict["neg_sample_rate_%"], 3),
        "Spontaneous_Cons_Pass_%": round(phys_dict["spontaneous_conservation_pass_%"], 2),
    }


def torch_fair_energy_score(samples: torch.Tensor, y_true: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Unbiased fair multivariate 8D Energy Score (Gneiting & Raftery 2007).

    ES(P, y) = E||Y_hat - y||_2 - 0.5 * E||Y_hat - Y_hat'||_2
    Uses smooth sqrt(||.||^2 + eps) so gradients remain finite when two draws coincide.
    """
    M = samples.shape[1]
    diff_true = samples - y_true.unsqueeze(1)  # (B, M, D)
    term1 = torch.sqrt(torch.sum(diff_true * diff_true, dim=-1) + eps).mean(dim=1)  # (B,)

    diff_pair = samples.unsqueeze(2) - samples.unsqueeze(1)  # (B, M, M, D)
    dist_pair = torch.sqrt(torch.sum(diff_pair * diff_pair, dim=-1) + eps)  # (B, M, M)
    eye = torch.eye(M, device=samples.device, dtype=torch.bool).unsqueeze(0)
    dist_pair = dist_pair.masked_fill(eye, 0.0)
    term2 = dist_pair.sum(dim=(1, 2)) / (2.0 * M * (M - 1))  # (B,)
    return torch.mean(term1 - term2)


def torch_multi_power_whitened_es(
    samples: torch.Tensor,
    y_true: torch.Tensor,
    inv_scale: Optional[torch.Tensor] = None,
    whitened_weight: float = 0.08,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Strictly proper multi-power (gamma in {0.5, 1.0}) + locally x-whitened 8D Energy Score
    (Gneiting & Raftery 2007, Theorem 2).

    `inv_scale` depends ONLY on conditioning observables `x` (detached), defining a fixed
    positive-definite linear metric W(x) on R^8 for each planet x so small-variance dimensions
    (e.g. WRF, WMF, low-mass P_CMB on Earth/Kepler-78 b) are not drowned out by MRF/CRF/CMF.
    """
    M = samples.shape[1]
    eye = torch.eye(M, device=samples.device, dtype=torch.bool).unsqueeze(0)

    def _es_multi_beta(s: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        d1 = torch.sqrt(torch.sum((s - y.unsqueeze(1)) ** 2, dim=-1) + eps)  # (B, M)
        dp = torch.sqrt(torch.sum((s.unsqueeze(2) - s.unsqueeze(1)) ** 2, dim=-1) + eps)  # (B, M, M)
        dp_1 = dp.masked_fill(eye, 0.0)
        es_b1 = torch.mean(d1.mean(dim=1) - dp_1.sum(dim=(1, 2)) / (2.0 * M * (M - 1)))

        d1_half = torch.sqrt(d1)
        dp_half = torch.sqrt(dp).masked_fill(eye, 0.0)
        es_b05 = torch.mean(d1_half.mean(dim=1) - dp_half.sum(dim=(1, 2)) / (2.0 * M * (M - 1)))
        return 0.5 * es_b1 + 0.5 * es_b05

    es_raw = _es_multi_beta(samples, y_true)
    if inv_scale is None or whitened_weight <= 0.0:
        return 0.5 * es_raw

    s_w = samples * inv_scale.unsqueeze(1)
    y_w = y_true * inv_scale
    es_w = _es_multi_beta(s_w, y_w)
    return 0.5 * es_raw + whitened_weight * es_w


def torch_fair_crps(samples: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
    """Exact O(M log M) unbiased fair ensemble CRPS averaged over batch & dimensions.

    Args:
        samples: (B, M, D) prior predictive draws (M >= 2).
        y_true:  (B, D) ground-truth target.
    """
    M = samples.shape[1]
    term1 = torch.mean(torch.abs(samples - y_true.unsqueeze(1)), dim=1)  # (B, D)
    sorted_s, _ = torch.sort(samples, dim=1)
    weights = (
        2.0 * torch.arange(1, M + 1, device=samples.device, dtype=samples.dtype) - M - 1.0
    ).view(1, M, 1)
    sum_abs = 2.0 * torch.sum(weights * sorted_s, dim=1)
    term2 = sum_abs / (2.0 * M * (M - 1))
    return torch.mean(term1 - term2)


# ---------------------------------------------------------------------------
# Checkpoint Resolution & Dataset Loading (strictly inside ./datasets & ./checkpoints)
# ---------------------------------------------------------------------------

def resolve_best_checkpoint(folder: Union[str, Path]) -> Optional[Path]:
    """Find `best_model.pth` or the most recently modified `*_best_model.pth` produced by `TorchTrainer`."""
    folder_p = Path(folder)
    if not folder_p.exists():
        return None
    canonical = folder_p / "best_model.pth"
    timestamped = sorted(folder_p.glob("*_best_model.pth"), key=lambda p: p.stat().st_mtime)
    if canonical.exists() and timestamped:
        return canonical if canonical.stat().st_mtime >= timestamped[-1].stat().st_mtime else timestamped[-1]
    if canonical.exists():
        return canonical
    if timestamped:
        return timestamped[-1]
    return None


def finalize_best_checkpoint(folder: Union[str, Path]) -> Optional[Path]:
    """Copy the latest `<timestamp>_best_model.pth` saved by `TorchTrainer` to canonical `best_model.pth`."""
    folder_p = Path(folder)
    timestamped = sorted(folder_p.glob("*_best_model.pth"), key=lambda p: p.stat().st_mtime)
    if not timestamped:
        return resolve_best_checkpoint(folder_p)
    latest = timestamped[-1]
    dst = folder_p / "best_model.pth"
    shutil.copy2(latest, dst)
    return dst


def log_space_noise_injection_uncorrelated(
    X: Union[pd.DataFrame, np.ndarray],
    error_rate: Union[List[float], np.ndarray],
    legal_check: bool = True,
    seed: int = 42,
):
    """Independent diagonal log-space observational uncertainty injection (Section 3)."""
    X_arr = X.to_numpy(dtype=np.float64) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=np.float64)
    err = np.asarray(error_rate, dtype=np.float64)
    r_cap = np.array([0.3, 0.046, 0.26, 0.23], dtype=np.float64)

    X_median = np.median(X_arr, axis=0)
    noise_floor = X_median * err
    noise_current = X_arr * err
    sigma_total = np.sqrt(noise_floor ** 2 + noise_current ** 2)

    r_eff = np.minimum(sigma_total / X_arr, r_cap)
    sigma_log = np.log1p(r_eff)

    rng = np.random.default_rng(seed)
    z = rng.standard_normal(X_arr.shape)
    eta = sigma_log * z  # diagonal covariance: independent perturbations across observables
    noisy_dataset = X_arr * np.exp(eta)

    if legal_check:
        legal_mask = legal_log_space(noisy_dataset)
        return noisy_dataset, legal_mask
    return noisy_dataset


def ensure_uncorrelated_dataset(level: str = "50th_uncorr") -> Path:
    """Ensure `datasets/data_<level>/` exists for level in {'5th_uncorr', '50th_uncorr', '95th_uncorr'}.

    If missing, constructs the split identically to Section 3–4 (72:8:20 split, random_state=42,
    MinMaxScaler fitted on training partition) from `datasets/data_chunk_{0,1}.parquet`.
    """
    if level in ("5th", "50th", "95th"):
        level = f"{level}_uncorr"
    if level not in UNCORR_BASE_LEVEL:
        raise ValueError(
            f"Unsupported uncorrelated dataset level '{level}'. "
            f"Valid choices: {tuple(UNCORR_BASE_LEVEL.keys())}"
        )
    base_lvl = UNCORR_BASE_LEVEL[level]
    out_dir = DATASET_DIR / f"data_{level}"
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "train_x.npy").exists() and (out_dir / "test_x.npy").exists():
        return out_dir

    chunk0 = DATASET_DIR / "data_chunk_0.parquet"
    chunk1 = DATASET_DIR / "data_chunk_1.parquet"
    if not (chunk0.exists() and chunk1.exists()):
        raise FileNotFoundError(
            f"Missing foundational parquet files in {DATASET_DIR}: expected {chunk0.name} and {chunk1.name}"
        )

    print(f"[Building] Creating independent-noise {base_lvl} dataset in {out_dir} ...")
    df0 = pd.read_parquet(chunk0)
    df1 = pd.read_parquet(chunk1)
    df_all = pd.concat([df0, df1], ignore_index=True)

    X_clean = df_all.loc[:, input_parameters]
    Y_clean = df_all.loc[:, output_parameters]
    X_uncorr, mask_uncorr = log_space_noise_injection_uncorrelated(
        X_clean, ERROR_RATES[base_lvl], legal_check=True, seed=42
    )
    mask_np = mask_uncorr.to_numpy()
    df_x = pd.DataFrame(X_uncorr[mask_np], columns=input_parameters).reset_index(drop=True)
    df_y = Y_clean.loc[mask_np].reset_index(drop=True)

    train_full_x = df_x.sample(frac=0.8, random_state=42)
    train_full_y = df_y.loc[train_full_x.index]
    test_x_df = df_x.drop(train_full_x.index)
    test_y_df = df_y.loc[test_x_df.index]
    val_x_df = train_full_x.sample(frac=0.1, random_state=42)
    val_y_df = train_full_y.loc[val_x_df.index]

    scaler_x = MinMaxScaler(feature_range=(0, 1))
    scaler_y = MinMaxScaler(feature_range=(0, 1))
    train_full_x_sc = pd.DataFrame(scaler_x.fit_transform(train_full_x), index=train_full_x.index)
    train_full_y_sc = pd.DataFrame(scaler_y.fit_transform(train_full_y), index=train_full_y.index)
    val_x_sc = pd.DataFrame(scaler_x.transform(val_x_df), index=val_x_df.index)
    val_y_sc = pd.DataFrame(scaler_y.transform(val_y_df), index=val_y_df.index)
    test_x_sc = pd.DataFrame(scaler_x.transform(test_x_df), index=test_x_df.index)
    test_y_sc = pd.DataFrame(scaler_y.transform(test_y_df), index=test_y_df.index)

    train_x_sc = train_full_x_sc.drop(val_x_df.index)
    train_y_sc = train_full_y_sc.drop(val_y_df.index)

    np.save(out_dir / "train_x.npy", train_x_sc.to_numpy(dtype=np.float32))
    np.save(out_dir / "train_y.npy", train_y_sc.to_numpy(dtype=np.float32))
    np.save(out_dir / "val_x.npy", val_x_sc.to_numpy(dtype=np.float32))
    np.save(out_dir / "val_y.npy", val_y_sc.to_numpy(dtype=np.float32))
    np.save(out_dir / "test_x.npy", test_x_sc.to_numpy(dtype=np.float32))
    np.save(out_dir / "test_y.npy", test_y_sc.to_numpy(dtype=np.float32))
    joblib.dump(scaler_x, out_dir / "scaler_x.save")
    joblib.dump(scaler_y, out_dir / "scaler_y.save")
    print(f"  Saved train={len(train_x_sc):,}, val={len(val_x_sc):,}, test={len(test_x_sc):,}")
    return out_dir


def ensure_uncorrelated_50th_dataset() -> Path:
    """Convenience wrapper for `ensure_uncorrelated_dataset('50th_uncorr')`."""
    return ensure_uncorrelated_dataset("50th_uncorr")


def get_level_data_dir(level: str) -> Path:
    """Resolve dataset directory inside `./datasets/` for EF (`ori`) or uncertainty tiers
    (`5th_uncorr`, `50th_uncorr`, `95th_uncorr`, or shorthand `5th`, `50th`, `95th`)."""
    if level == "ori":
        d = DATASET_DIR / "ori"
        if not d.exists():
            raise FileNotFoundError(f"Error-free dataset directory not found: {d}")
        return d
    if level in ("5th", "50th", "95th"):
        return ensure_uncorrelated_dataset(f"{level}_uncorr")
    if level in UNCORR_BASE_LEVEL:
        return ensure_uncorrelated_dataset(level)
    raise ValueError(
        f"Unsupported dataset level '{level}'. "
        f"Expected one of ('ori', '5th', '50th', '95th', '5th_uncorr', '50th_uncorr', '95th_uncorr')."
    )


def _resolve_split_dir(level: str) -> Path:
    """Resolve dataset directory strictly inside `./datasets/`."""
    return get_level_data_dir(level)


def load_test_split(level: str, max_n: Optional[int] = None, seed: int = 42):
    """Load normalized test_x, test_y and scalers from `datasets/ori/` or `datasets/data_<level>_uncorr/`."""
    d = _resolve_split_dir(level)
    scaler_x = joblib.load(d / "scaler_x.save")
    scaler_y = joblib.load(d / "scaler_y.save")
    test_x = np.load(d / "test_x.npy")
    test_y = np.load(d / "test_y.npy")
    if max_n is not None and max_n < len(test_x):
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(len(test_x), size=max_n, replace=False))
        test_x = test_x[idx]
        test_y = test_y[idx]
    return test_x, test_y, scaler_x, scaler_y


def load_mcmc_planet(planet: str) -> np.ndarray:
    """Load benchmark MCMC posterior samples for Earth, Kepler78b, Kepler10b, or HD3167b from `./datasets/`."""
    if planet == "Earth":
        df = pd.read_parquet(DATASET_DIR / "Earth.parquet")
    else:
        df = pd.read_csv(DATASET_DIR / f"{planet}_feo.csv")
    df["MRF"] = 1.0 - df["WRF"] - df["CRF"]
    arr = df.loc[:, PARAM_NAMES].to_numpy(dtype=np.float64)
    return scale_physical_units(arr)


# ---------------------------------------------------------------------------
# Batched Posterior Samplers & Model Loaders
# ---------------------------------------------------------------------------

@torch.no_grad()
def sample_mdn_joint_batch(
    model: torch.nn.Module,
    x_norm: np.ndarray,
    n_draws: int = 100,
    batch_size: int = 4096,
    seed: int = 42,
    device: Union[str, torch.device] = DEVICE,
) -> np.ndarray:
    """Sample (N, n_draws, D_y) jointly via Equation 18 (shared component k_i across 8 dims)."""
    dev = torch.device(device)
    model.eval()
    N = len(x_norm)
    D_y = len(output_parameters)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    out = np.empty((N, n_draws, D_y), dtype=np.float32)
    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        B = end - start
        xb = torch.from_numpy(x_norm[start:end]).float().to(dev)
        pi_log, mu, sigma = model(xb)
        probs = torch.exp(pi_log)
        probs = probs / probs.sum(dim=-1, keepdim=True)
        k_idx = torch.multinomial(probs, num_samples=n_draws, replacement=True, generator=gen)
        batch_idx = torch.arange(B, device=dev).unsqueeze(1).expand(B, n_draws)
        mu_sel = mu[batch_idx, k_idx, :]
        sigma_sel = sigma[batch_idx, k_idx, :]
        eps = torch.randn(mu_sel.shape, generator=gen, device=dev, dtype=mu_sel.dtype)
        out[start:end] = (mu_sel + sigma_sel * eps).cpu().numpy()
    return out


@torch.no_grad()
def sample_cvae_batch(
    model: torch.nn.Module,
    x_norm: np.ndarray,
    n_draws: int = 100,
    batch_size: int = 2048,
    seed: int = 42,
    device: Union[str, torch.device] = DEVICE,
) -> np.ndarray:
    """Sample (N, n_draws, D_y) in normalized space from Manifold-cVAE or Legacy cVAE."""
    dev = torch.device(device)
    model.eval()
    N = len(x_norm)
    D_y = len(output_parameters)
    z_dim = model.z_dim
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    out = np.empty((N, n_draws, D_y), dtype=np.float32)
    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        B = end - start
        xb = torch.from_numpy(x_norm[start:end]).float().to(dev)
        xb_rep = xb.unsqueeze(1).expand(B, n_draws, -1).reshape(B * n_draws, -1)
        z = torch.randn((B * n_draws, z_dim), generator=gen, device=dev, dtype=torch.float32)
        pred = model.decoder(z, xb_rep).reshape(B, n_draws, D_y)
        out[start:end] = pred.cpu().numpy()
    return out


@torch.no_grad()
def sample_generic_batch(
    model: torch.nn.Module,
    x_norm: np.ndarray,
    n_draws: int = 100,
    batch_size: int = 2048,
    seed: int = 42,
    device: Union[str, torch.device] = DEVICE,
) -> np.ndarray:
    """Sample (N, n_draws, D_y) from models implementing `.sample(x, n_draws=...)` (e.g., FullCov-MDN)."""
    dev = torch.device(device)
    model.eval()
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    N = len(x_norm)
    D_y = len(output_parameters)
    out = np.empty((N, n_draws, D_y), dtype=np.float32)
    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        xb = torch.from_numpy(x_norm[start:end]).float().to(dev)
        pred = model.sample(xb, n_draws=n_draws)
        if n_draws == 1 and pred.ndim == 2:
            pred = pred.unsqueeze(1)
        out[start:end] = pred.cpu().numpy()
    return out


def load_manifold_cvae_model(ckpt_path: Union[str, Path], device: Union[str, torch.device] = DEVICE) -> torch.nn.Module:
    """Load trained Manifold-cVAE checkpoint."""
    from manifold_cVAE import ManifoldcVAE

    dev = torch.device(device)
    model = ManifoldcVAE(
        i_dim=len(output_parameters),
        c_dim=len(input_parameters),
        z_dim=len(output_parameters) * 7,
        o_dim=len(output_parameters),
        num_hidden=1024,
    )
    model.load_state_dict(torch.load(ckpt_path, map_location=dev, weights_only=True))
    return model.to(dev).eval()


def load_mdn_model(
    ckpt_path: Union[str, Path],
    is_ori: bool = False,
    device: Union[str, torch.device] = DEVICE,
) -> torch.nn.Module:
    """Load Diagonal MDN checkpoint (either EF `tortreinador` architecture or `MDN.py`)."""
    from MDN import mdn as DiagMDN
    from tortreinador.models.MDN import mdn as DiagMDNOri

    dev = torch.device(device)
    cls = DiagMDNOri if is_ori else DiagMDN
    model = cls(
        input_size=len(input_parameters),
        output_size=len(output_parameters),
        num_gaussian=10,
        num_hidden=512,
    )
    model.load_state_dict(torch.load(ckpt_path, map_location=dev, weights_only=True))
    return model.to(dev).eval()


def load_fullcov_mdn_model(ckpt_path: Union[str, Path], device: Union[str, torch.device] = DEVICE) -> torch.nn.Module:
    """Load Full-Covariance MDN checkpoint."""
    from fullcov_MDN import FullCovMDN

    dev = torch.device(device)
    model = FullCovMDN(
        input_size=len(input_parameters),
        output_size=len(output_parameters),
        num_gaussian=10,
        num_hidden=512,
    )
    model.load_state_dict(torch.load(ckpt_path, map_location=dev, weights_only=True))
    return model.to(dev).eval()


def sample_model_batch(
    model: torch.nn.Module,
    model_type: str,
    x_norm: np.ndarray,
    n_draws: int = 20,
    batch_size: int = 2048,
    seed: int = 42,
    device: Union[str, torch.device] = DEVICE,
) -> np.ndarray:
    """Unified batched posterior sampler dispatching by `model_type`."""
    if model_type in ("cvae", "manifold_cvae", "legacy_cvae"):
        return sample_cvae_batch(model, x_norm, n_draws=n_draws, batch_size=batch_size, seed=seed, device=device)
    if model_type in ("mdn", "mdn_ori", "mdn_joint"):
        return sample_mdn_joint_batch(model, x_norm, n_draws=n_draws, batch_size=batch_size, seed=seed, device=device)
    if model_type == "fullcov_mdn":
        return sample_generic_batch(model, x_norm, n_draws=n_draws, batch_size=batch_size, seed=seed, device=device)
    raise ValueError(f"Unsupported model_type: {model_type}")


def sample_loaded_model(
    lm: LoadedModel,
    x_raw_or_norm: np.ndarray,
    is_raw_x: bool = False,
    n_draws: int = 100,
    batch_size: int = 2048,
    seed: int = 42,
    device: Union[str, torch.device] = DEVICE,
) -> np.ndarray:
    """Unified sampling entry point for any `LoadedModel` instance.
    Returns normalized predictions `(N, n_draws, 8)` in `lm.scaler_y` space."""
    x_norm = lm.scaler_x.transform(x_raw_or_norm) if is_raw_x else x_raw_or_norm
    return sample_model_batch(
        lm.model,
        model_type=lm.family,
        x_norm=x_norm,
        n_draws=n_draws,
        batch_size=batch_size,
        seed=seed,
        device=device,
    )


# ---------------------------------------------------------------------------
# Unit Scaling, Proper Scoring Rules, Conservation & Joint Posterior Metrics
# ---------------------------------------------------------------------------

def scale_physical_units(y_phys: np.ndarray) -> np.ndarray:
    """Convert CPS (GPa -> TPa) and CTP (K -> 10^3 K) to manuscript plotting units."""
    out = np.array(y_phys, dtype=np.float64, copy=True)
    out[..., 5] = out[..., 5] / 1000.0
    out[..., 6] = out[..., 6] / 1000.0
    return out


def inverse_samples_physical(samples_norm: np.ndarray, scaler_y, manuscript_units: bool = True) -> np.ndarray:
    """Inverse-transform (..., D) normalized predictions to physical units."""
    shape = samples_norm.shape
    flat = scaler_y.inverse_transform(samples_norm.reshape(-1, shape[-1]))
    if manuscript_units:
        flat = scale_physical_units(flat)
    return flat.reshape(shape)


def crps_ensemble(samples: np.ndarray, y_true: np.ndarray, fair: bool = True) -> np.ndarray:
    """Exact O(M log M) fair ensemble CRPS per parameter: returns (D,)."""
    samples = np.asarray(samples, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.float64)
    N, M, D = samples.shape
    term1 = np.mean(np.abs(samples - y_true[:, None, :]), axis=1)
    sorted_s = np.sort(samples, axis=1)
    weights = (2.0 * np.arange(1, M + 1, dtype=np.float64) - M - 1.0)[None, :, None]
    sum_abs_diff = 2.0 * np.sum(weights * sorted_s, axis=1)
    denom = 2.0 * M * (M - 1) if (fair and M > 1) else 2.0 * M * M
    term2 = sum_abs_diff / denom
    return np.mean(term1 - term2, axis=0)


def empirical_coverage(
    samples: np.ndarray,
    y_true: np.ndarray,
    levels: Tuple[float, ...] = (0.90,),
) -> Dict[float, np.ndarray]:
    """Equal-tailed predictive interval empirical coverage per parameter."""
    res: Dict[float, np.ndarray] = {}
    for alpha in levels:
        lo_q = 100.0 * (1.0 - alpha) / 2.0
        hi_q = 100.0 * (1.0 + alpha) / 2.0
        lo = np.percentile(samples, lo_q, axis=1)
        hi = np.percentile(samples, hi_q, axis=1)
        covered = (y_true >= lo) & (y_true <= hi)
        res[alpha] = np.mean(covered, axis=0)
    return res


def audit_spontaneous_conservation_phys(samples_phys: np.ndarray) -> Dict[str, float]:
    """Audit spontaneous physical & mass-radius conservation on physical samples `(..., 8)`
    in manuscript units: [WRF, MRF, CRF, WMF, CMF, P_CMB(TPa), T_CMB(10^3 K), k2].

    Checks four necessary geometric and stratification conditions obeyed 100% by the
    ExoPlex forward catalog without imposing any hard constraint layer on the models:
      1. 3-layer radius-fraction closure:  |WRF + MRF + CRF - 1| <= 0.01
      2. 3-layer mass-fraction closure:    0 <= WMF, CMF <= 1 and WMF + CMF <= 1 (MMF >= 0)
      3. Spherical-shell density ordering: CMF >= CRF^3 and WMF <= 1 - (1 - WRF)^3
      4. Domain positivity & fraction bounds: all 8 parameters >= 0, all 5 fractions <= 1
    """
    flat = np.asarray(samples_phys, dtype=np.float64).reshape(-1, len(output_parameters))
    wrf, mrf, crf, wmf, cmf = flat[:, 0], flat[:, 1], flat[:, 2], flat[:, 3], flat[:, 4]

    # 1. Radius-fraction closure: WRF + MRF + CRF = 1
    sum_rf = wrf + mrf + crf
    rf_err = np.abs(sum_rf - 1.0)
    rf_within_1pct = rf_err <= 0.01
    rf_within_5pct = rf_err <= 0.05

    # 2. Mass-fraction closure: WMF + CMF <= 1 (implied Mantle Mass Fraction MMF >= 0)
    sum_mf = wmf + cmf
    mf_excess = np.maximum(sum_mf - 1.0, 0.0)
    mf_sum_viol = sum_mf > 1.0 + 1e-6
    mf_closure_valid = (
        (wmf >= -1e-6) & (wmf <= 1.0 + 1e-6)
        & (cmf >= -1e-6) & (cmf <= 1.0 + 1e-6)
        & (~mf_sum_viol)
    )

    # 3. Spherical-shell gravitational density stratification
    wrf_clip = np.clip(wrf, 0.0, 1.0)
    crf_clip = np.clip(crf, 0.0, 1.0)
    core_density_valid = cmf >= (crf_clip ** 3) - 1e-6
    water_density_valid = wmf <= (1.0 - (1.0 - wrf_clip) ** 3) + 1e-6

    # 4. General positivity and unit-interval fraction bounds
    neg_any = np.any(flat < -1e-6, axis=1)
    over_one_frac = np.any(flat[:, :5] > 1.0 + 1e-6, axis=1)

    all_conserved = (
        rf_within_1pct
        & mf_closure_valid
        & core_density_valid
        & water_density_valid
        & (~neg_any)
        & (~over_one_frac)
    )

    return {
        "simplex_err_mean": float(np.mean(rf_err)),
        "simplex_err_p99": float(np.percentile(rf_err, 99.0)),
        "simplex_err_max": float(np.max(rf_err)),
        "simplex_viol_1pct_rate": float(np.mean(~rf_within_1pct) * 100.0),
        "simplex_viol_5pct_rate": float(np.mean(~rf_within_5pct) * 100.0),
        "neg_sample_rate_%": float(np.mean(neg_any) * 100.0),
        "frac_gt1_rate_%": float(np.mean(over_one_frac) * 100.0),
        "rf_sum_mae": float(np.mean(rf_err)),
        "rf_sum_median_ae": float(np.median(rf_err)),
        "rf_sum_rmse": float(np.sqrt(np.mean(rf_err ** 2))),
        "rf_within_1pct_%": float(np.mean(rf_within_1pct) * 100.0),
        "rf_within_5pct_%": float(np.mean(rf_within_5pct) * 100.0),
        "mf_closure_valid_%": float(np.mean(mf_closure_valid) * 100.0),
        "mf_sum_viol_%": float(np.mean(mf_sum_viol) * 100.0),
        "mf_sum_max_excess": float(np.max(mf_excess)),
        "core_density_valid_%": float(np.mean(core_density_valid) * 100.0),
        "water_density_valid_%": float(np.mean(water_density_valid) * 100.0),
        "spontaneous_conservation_pass_%": float(np.mean(all_conserved) * 100.0),
    }


def audit_physical_consistency(samples_norm: np.ndarray, scaler_y) -> Dict[str, float]:
    """Audit spontaneous physical & mass-radius conservation from normalized predictions."""
    flat_phys = inverse_samples_physical(samples_norm, scaler_y, manuscript_units=True).reshape(-1, len(output_parameters))
    return audit_spontaneous_conservation_phys(flat_phys)


def evaluate_radar_metrics(samples_norm: np.ndarray, y_true_norm: np.ndarray, scaler_y) -> Dict[str, float]:
    """Compute MeanR2, MeanMSE (multi-draw posterior mean), CRPS, Cov90%, and ConsPass."""
    post_mean = np.mean(samples_norm, axis=1)
    crps_mean = float(np.mean(crps_ensemble(samples_norm, y_true_norm, fair=True)))
    cov90_pct = float(np.mean(empirical_coverage(samples_norm, y_true_norm, levels=(0.90,))[0.90])) * 100.0
    phys_cons = audit_physical_consistency(samples_norm, scaler_y)
    return {
        "MeanR2": float(r2_score(y_true_norm, post_mean)),
        "MeanMSE": float(mean_squared_error(y_true_norm, post_mean)),
        "CRPS": crps_mean,
        "Cov90%": cov90_pct,
        "ConsPass": phys_cons["spontaneous_conservation_pass_%"],
    }


def _sliced_wasserstein_1d_equal_n(
    p_arr: np.ndarray,
    q_arr: np.ndarray,
    n_projections: int = 1000,
    seed: int = 42,
    proj_chunk: int = 200,
) -> float:
    """Exact Monte Carlo 8D Sliced Wasserstein-1 Distance using Haar-uniform directions on S^{D-1}.
    Requires `len(p_arr) == len(q_arr)` for exact vectorized sorted-quantile W1 evaluation."""
    p_arr = np.asarray(p_arr, dtype=np.float64)
    q_arr = np.asarray(q_arr, dtype=np.float64)
    D = p_arr.shape[1]
    rng = np.random.default_rng(seed)
    dirs = rng.standard_normal((D, n_projections))
    dirs /= np.linalg.norm(dirs, axis=0, keepdims=True)

    swd_sum = 0.0
    for start in range(0, n_projections, proj_chunk):
        end = min(start + proj_chunk, n_projections)
        theta = dirs[:, start:end]  # (D, K)
        p_proj = np.sort(p_arr @ theta, axis=0)  # (N, K)
        q_proj = np.sort(q_arr @ theta, axis=0)  # (N, K)
        swd_sum += float(np.sum(np.mean(np.abs(p_proj - q_proj), axis=0)))
    return swd_sum / n_projections


def compute_planetary_wd_swd(
    pred_phys: np.ndarray,
    mcmc_phys: np.ndarray,
    n_projections: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute planetary joint posterior discrepancy relative to benchmark MCMC (Equations 23–24):
      1. `SWD_Norm_ZScore`: standardized 8D Sliced Wasserstein-1 Distance in planet MCMC z-score space.
      2. `CorrFrob_vs_MCMC`: Frobenius norm of the difference between 8x8 Pearson correlation matrices.
    """
    pred_phys = np.asarray(pred_phys, dtype=np.float64).reshape(-1, len(PARAM_NAMES))
    mcmc_phys = np.asarray(mcmc_phys, dtype=np.float64).reshape(-1, len(PARAM_NAMES))

    rng = np.random.default_rng(seed)
    n_s = len(pred_phys)
    replace = len(mcmc_phys) < n_s
    mcmc_sub = mcmc_phys[rng.choice(len(mcmc_phys), size=n_s, replace=replace)]

    mu_q = np.mean(mcmc_phys, axis=0, keepdims=True)
    std_q = np.std(mcmc_phys, axis=0, keepdims=True) + 1e-12
    pred_norm_z = (pred_phys - mu_q) / std_q
    mcmc_norm_z = (mcmc_sub - mu_q) / std_q
    swd_norm_zscore = _sliced_wasserstein_1d_equal_n(
        pred_norm_z, mcmc_norm_z, n_projections=n_projections, seed=seed
    )

    diff_corr = np.corrcoef(pred_phys.T) - np.corrcoef(mcmc_phys.T)
    np.fill_diagonal(diff_corr, 0.0)
    corr_frob = float(np.linalg.norm(diff_corr, ord="fro"))

    return {
        "SWD_Norm_ZScore": swd_norm_zscore,
        "CorrFrob_vs_MCMC": corr_frob,
    }


def evaluate_planets_wd_and_conservation(
    models_to_eval: List[LoadedModel],
    test_cons_rows: Optional[List[Dict[str, Any]]] = None,
    out_dir: Optional[Union[str, Path]] = None,
    seed: int = 42,
    n_swd_proj: int = 1000,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Dict[str, np.ndarray]], Dict[str, np.ndarray]]:
    """Evaluate SWD, CorrFrob, and ConsPass across Earth, Kepler-78 b, Kepler-10 b, and HD 3167 b.

    Returns `(df_swd_all, df_cons_all, planet_model_samples, planet_mcmc_cache)`.
    """
    gen = PlanetsDataGenerator(size=1000)
    swd_rows: List[Dict[str, Any]] = []
    cons_rows: List[Dict[str, Any]] = list(test_cons_rows) if test_cons_rows else []
    planet_model_samples: Dict[str, Dict[str, np.ndarray]] = {p: {} for p in PLANET_LIST}
    planet_mcmc_cache: Dict[str, np.ndarray] = {}

    for planet in PLANET_LIST:
        np.random.seed(125)
        X_mc_raw = getattr(gen, planet)()  # (1000, 4)
        mcmc = load_mcmc_planet(planet)
        planet_mcmc_cache[planet] = mcmc

        mcmc_cons = audit_spontaneous_conservation_phys(mcmc)
        cons_rows.append(_format_conservation_row(f"Planet_{planet}", "MCMC (Reference)", mcmc_cons))

        for lm in models_to_eval:
            s_norm = sample_loaded_model(
                lm, X_mc_raw, is_raw_x=True, n_draws=20, batch_size=1024, seed=seed, device=DEVICE
            )
            s_phys = inverse_samples_physical(s_norm, lm.scaler_y, manuscript_units=True).reshape(-1, len(PARAM_NAMES))
            planet_model_samples[planet][lm.label] = s_phys

            wd_res = compute_planetary_wd_swd(s_phys, mcmc, n_projections=n_swd_proj, seed=seed)
            p_cons = audit_spontaneous_conservation_phys(s_phys)
            c_row = _format_conservation_row(f"Planet_{planet}", lm.label, p_cons)
            cons_rows.append(c_row)

            swd_rows.append(
                {
                    "Planet": PLANET_TITLES[planet],
                    "Model": lm.label,
                    "SWD": round(wd_res["SWD_Norm_ZScore"], 3),
                    "CorrFrob": round(wd_res["CorrFrob_vs_MCMC"], 3),
                    "ConsPass_%": round(c_row["Spontaneous_Cons_Pass_%"], 2),
                }
            )

    df_swd_planets = pd.DataFrame(swd_rows)
    swd_avg_rows = []
    for lm in models_to_eval:
        sub = df_swd_planets[df_swd_planets["Model"] == lm.label]
        if sub.empty:
            continue
        swd_avg_rows.append(
            {
                "Planet": "4-Planet Mean",
                "Model": lm.label,
                "SWD": round(float(sub["SWD"].mean()), 3),
                "CorrFrob": round(float(sub["CorrFrob"].mean()), 3),
                "ConsPass_%": round(float(sub["ConsPass_%"].mean()), 2),
            }
        )
    df_swd_all = pd.concat([df_swd_planets, pd.DataFrame(swd_avg_rows)], ignore_index=True)

    df_cons_raw = pd.DataFrame(cons_rows)
    cons_avg_rows = []
    planet_scopes = [f"Planet_{p}" for p in PLANET_LIST]
    for model_name in ["MCMC (Reference)"] + [lm.label for lm in models_to_eval]:
        sub = df_cons_raw[(df_cons_raw["Scope"].isin(planet_scopes)) & (df_cons_raw["Model"] == model_name)]
        if sub.empty:
            continue
        avg_c: Dict[str, Any] = {"Scope": "4-Planet Mean", "Model": model_name}
        for col in [c for c in df_cons_raw.columns if c not in ("Scope", "Model")]:
            digits = 6 if col.startswith("RF_Sum") or col == "MF_Sum_Max_Excess" else 2
            avg_c[col] = round(float(sub[col].mean()), digits)
        cons_avg_rows.append(avg_c)
    df_cons_all = pd.concat([df_cons_raw, pd.DataFrame(cons_avg_rows)], ignore_index=True)

    if out_dir is not None:
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        df_swd_all.to_csv(out_p / "planetary_swd_summary.csv", index=False)
        with open(out_p / "planetary_swd_summary.json", "w", encoding="utf-8") as f:
            json.dump(df_swd_all.to_dict(orient="records"), f, indent=2)
        df_cons_all.to_csv(out_p / "spontaneous_conservation_summary.csv", index=False)
        with open(out_p / "spontaneous_conservation_summary.json", "w", encoding="utf-8") as f:
            json.dump(df_cons_all.to_dict(orient="records"), f, indent=2)

    return df_swd_all, df_cons_all, planet_model_samples, planet_mcmc_cache

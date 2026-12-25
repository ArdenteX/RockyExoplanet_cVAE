"""Repository Integrity & Sanity Verification Script.

Verifies that all datasets in `./datasets/`, model checkpoints in `./checkpoints/`,
and output image directory `./imgs/` are present, properly formatted, and loadable
with finite forward/sampling outputs.

Usage:
    python checking.py
"""
from __future__ import annotations

import warnings

import joblib
import numpy as np
import torch
from sklearn.exceptions import InconsistentVersionWarning

from config import DEVICE, input_parameters, output_parameters
from tools import (
    CKPT_DIR,
    DATASET_DIR,
    IMG_DIR,
    PLANET_LIST,
    get_level_data_dir,
    load_fullcov_mdn_model,
    load_manifold_cvae_model,
    load_mcmc_planet,
    load_mdn_model,
    sample_model_batch,
)

warnings.filterwarnings("ignore", category=InconsistentVersionWarning)


def verify_datasets() -> None:
    print("=== 1. Verifying Datasets in ./datasets/ ===")
    for chunk in ("data_chunk_0.parquet", "data_chunk_1.parquet"):
        p = DATASET_DIR / chunk
        assert p.exists(), f"Missing foundational dataset file: {p}"
        print(f"  [OK] {p.relative_to(DATASET_DIR.parent)} ({p.stat().st_size / 1e6:.1f} MB)")

    for level in ("ori", "5th_uncorr", "50th_uncorr", "95th_uncorr"):
        d = get_level_data_dir(level)
        sx = joblib.load(d / "scaler_x.save")
        sy = joblib.load(d / "scaler_y.save")
        assert len(sx.data_min_) == len(input_parameters)
        assert len(sy.data_min_) == len(output_parameters)

        counts = {}
        for split in ("train", "val", "test"):
            x_arr = np.load(d / f"{split}_x.npy", mmap_mode="r")
            y_arr = np.load(d / f"{split}_y.npy", mmap_mode="r")
            assert x_arr.shape[0] == y_arr.shape[0]
            assert x_arr.shape[1] == len(input_parameters)
            assert y_arr.shape[1] == len(output_parameters)
            counts[split] = x_arr.shape[0]

        total = sum(counts.values())
        print(
            f"  [OK] {level:12s} | total={total:,} | "
            f"train={counts['train']/total:.3f}, val={counts['val']/total:.3f}, test={counts['test']/total:.3f}"
        )

    for planet in PLANET_LIST:
        arr = load_mcmc_planet(planet)
        assert arr.ndim == 2 and arr.shape[1] == len(output_parameters)
        assert np.isfinite(arr).all()
        print(f"  [OK] MCMC {planet:10s} | shape={arr.shape}")


def verify_checkpoints() -> None:
    print(f"\n=== 2. Verifying Model Checkpoints in ./checkpoints/ (device={DEVICE}) ===")
    specs = [
        ("Manifold-cVAE (EF)", "cvae", CKPT_DIR / "ManifoldcVAE_ori" / "best_model.pth"),
        ("Manifold-cVAE (5th)", "cvae", CKPT_DIR / "ManifoldcVAE_5th_uncorr" / "best_model.pth"),
        ("Manifold-cVAE (50th)", "cvae", CKPT_DIR / "ManifoldcVAE_50th_uncorr" / "best_model.pth"),
        ("Manifold-cVAE (95th)", "cvae", CKPT_DIR / "ManifoldcVAE_95th_uncorr" / "best_model.pth"),
        ("MDN (EF)", "mdn_ori", CKPT_DIR / "MDN_ori" / "best_model.pth"),
        ("MDN (50th)", "mdn", CKPT_DIR / "MDN_50th_uncorr" / "best_model.pth"),
        ("FullCov-MDN (50th)", "fullcov_mdn", CKPT_DIR / "FullCovMDN_50th_uncorr" / "best_model.pth"),
    ]

    x_dummy = np.full((2, len(input_parameters)), 0.5, dtype=np.float32)
    for label, m_type, ckpt in specs:
        assert ckpt.exists(), f"Missing checkpoint for {label}: {ckpt}"
        if m_type == "cvae":
            model = load_manifold_cvae_model(ckpt, device=DEVICE)
            n_inf = sum(p.numel() for p in model.decoder.parameters())
        elif m_type == "mdn_ori":
            model = load_mdn_model(ckpt, is_ori=True, device=DEVICE)
            n_inf = sum(p.numel() for p in model.parameters())
        elif m_type == "mdn":
            model = load_mdn_model(ckpt, is_ori=False, device=DEVICE)
            n_inf = sum(p.numel() for p in model.parameters())
        elif m_type == "fullcov_mdn":
            model = load_fullcov_mdn_model(ckpt, device=DEVICE)
            n_inf = sum(p.numel() for p in model.parameters())
        else:
            raise ValueError(m_type)

        n_total = sum(p.numel() for p in model.parameters())
        samples = sample_model_batch(model, m_type, x_dummy, n_draws=4, batch_size=2, seed=42, device=DEVICE)
        assert samples.shape == (2, 4, len(output_parameters))
        assert np.isfinite(samples).all(), f"Non-finite output detected for {label}"
        print(
            f"  [OK] {label:22s} | total={n_total:>10,} | inference={n_inf:>10,} | "
            f"ckpt={ckpt.relative_to(CKPT_DIR.parent)}"
        )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main() -> None:
    verify_datasets()
    verify_checkpoints()
    assert IMG_DIR.exists(), f"Missing output image directory: {IMG_DIR}"
    print(f"\n=== 3. Output Images Directory Ready: {IMG_DIR} ===")
    print("All dataset, checkpoint, and model sanity checks passed.")


if __name__ == "__main__":
    main()

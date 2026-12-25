"""Training Script: Full-Covariance Mixture Density Network (FullCov-MDN; Agarwal et al. 2021).

Trains a 10-component Full-Covariance MDN (modified precision-Cholesky factorization
of each 8x8 covariance matrix) using `TorchTrainer` with validation joint NLL selection.
Reads datasets from `./datasets/` and saves checkpoints to `./checkpoints/`.

Usage:
    python train_fullcov_MDN.py --level 50th_uncorr --epochs 150
    python train_fullcov_MDN.py --smoke_test
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from config import input_parameters, output_parameters
from fullcov_MDN import FullCovMDN, FullCovNLLLoss
from tools import CKPT_DIR, finalize_best_checkpoint, get_level_data_dir
from tortreinador.train import TorchTrainer, config_generator
from tortreinador.utils.metrics import r2_score
from tortreinador.utils.preprocessing import get_dataloader
from tortreinador.utils.Recorder import MetricDefine, MetricManager
from tortreinador.utils.View import init_weights, split_weights


def parse_args():
    ap = argparse.ArgumentParser(description="Train Full-Covariance MDN (Agarwal et al. 2021).")
    ap.add_argument(
        "--level",
        type=str,
        default="50th_uncorr",
        choices=["ori", "5th_uncorr", "50th_uncorr", "95th_uncorr"],
        help="Dataset tier to train on (default: 50th_uncorr).",
    )
    ap.add_argument("--uncorr", action="store_true", help="Backward-compatible flag (defaults to 50th_uncorr).")
    ap.add_argument("--data_dir", type=str, default=None)
    ap.add_argument("--save_dir", type=str, default=None)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch_size", type=int, default=1024)
    ap.add_argument("--num_gaussian", type=int, default=10)
    ap.add_argument("--num_hidden", type=int, default=512)
    ap.add_argument("--min_std", type=float, default=1e-2, help="Conditional std floor preventing singular covariance collapse.")
    ap.add_argument("--grad_clip", type=float, default=5.0, help="Elementwise gradient clamp protecting Cholesky updates.")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-5)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--smoke_test", action="store_true", help="Run 1 quick epoch on 4096 samples into _smoke_test/.")
    return ap.parse_args()


class FullCovMDNTrainer(TorchTrainer):
    """TorchTrainer subclass for Full-Covariance MDN."""

    def calculate(self, x, y, mode=1):
        pi_log, mu, sigma_cond, A = self.model(x)
        loss = self.criterion(pi_log, mu, sigma_cond, A, y)

        with torch.no_grad():
            y_pred = self.model.sample(x, n_draws=1)
            r2_val = r2_score(y, y_pred)

        if mode == 1:
            return_dict = {"train_loss": loss, "train_r2": r2_val}
        else:
            return_dict = {"val_loss": loss, "val_r2": r2_val}
        return self._standard_return(mode=mode, update_values=return_dict)


def main():
    args = parse_args()
    tag = "50th_uncorr" if args.uncorr else args.level
    data_dir = Path(args.data_dir) if args.data_dir else get_level_data_dir(tag)
    default_ckpt = (
        CKPT_DIR / "_smoke_test" / f"FullCovMDN_{tag}"
        if args.smoke_test
        else CKPT_DIR / f"FullCovMDN_{tag}"
    )
    save_dir = Path(args.save_dir) if args.save_dir else default_ckpt
    save_dir.mkdir(parents=True, exist_ok=True)

    train_x = np.load(data_dir / "train_x.npy")
    train_y = np.load(data_dir / "train_y.npy")
    val_x = np.load(data_dir / "val_x.npy")
    val_y = np.load(data_dir / "val_y.npy")

    if args.smoke_test:
        train_x, train_y = train_x[:4096], train_y[:4096]
        val_x, val_y = val_x[:1024], val_y[:1024]
        args.epochs = 1
        args.num_workers = 0

    t_loader = get_dataloader(
        torch.as_tensor(train_x).float(),
        torch.as_tensor(train_y).float(),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    v_loader = get_dataloader(
        torch.as_tensor(val_x).float(),
        torch.as_tensor(val_y).float(),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    model = FullCovMDN(
        input_size=len(input_parameters),
        output_size=len(output_parameters),
        num_gaussian=args.num_gaussian,
        num_hidden=args.num_hidden,
        min_std=args.min_std,
    )
    init_weights(model)
    # Zero-init off-diagonal head final layer so initial covariances start cleanly diagonal
    torch.nn.init.zeros_(model.tril_head[-1].weight)
    torch.nn.init.zeros_(model.tril_head[-1].bias)
    if args.grad_clip > 0:
        clip_v = float(args.grad_clip)
        for p in model.parameters():
            if p.requires_grad:
                p.register_hook(lambda g, c=clip_v: torch.nan_to_num(g, nan=0.0, posinf=c, neginf=-c).clamp(-c, c))
    criterion = FullCovNLLLoss()
    optimizer = torch.optim.Adam(split_weights(model), lr=args.lr, weight_decay=args.weight_decay)

    trainer_hps = {
        "epoch": args.epochs,
        "metric_manager": MetricManager([
            MetricDefine(metric_name="train_loss", metric_mode=1, use_as_criterion=True),
            MetricDefine(metric_name="train_r2", metric_mode=1),
            MetricDefine(metric_name="val_loss", metric_mode=2, use_as_valloss=True, use_for_log=True),
            MetricDefine(metric_name="val_r2", metric_mode=2, use_as_baseline=True),
        ]),
        "data_save_mode": "csv",
    }

    trainer_configs = {
        "warmup_epochs": 10 if not args.smoke_test else None,
        "best_loss": 100.0,
        "auto_save": 5,
        "validation_cycle": 1,
        "logger_on": True,
        "model_save_path": str(save_dir),
        "logger_dir": str(save_dir),
    }

    trainer = FullCovMDNTrainer(
        is_gpu=torch.cuda.is_available(),
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        **trainer_hps,
    )
    config = config_generator(**trainer_configs)
    result = trainer.fit(t_loader, v_loader, **config)
    best_p = finalize_best_checkpoint(save_dir)
    print(f"[Done] train_fullcov_MDN finished: {result}. Best model: {best_p}")


if __name__ == "__main__":
    main()

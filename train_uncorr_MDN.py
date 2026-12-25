"""Training Script: Diagonal Mixture Density Network (MDN).

Trains the 10-component diagonal-covariance MDN baseline with exact joint 8D
Gaussian-mixture negative log-likelihood (`NLLLoss`) using `TorchTrainer`.
Reads datasets from `./datasets/` and saves checkpoints to `./checkpoints/`.

Usage:
    python train_uncorr_MDN.py --level 50th_uncorr --epochs 150
    python train_uncorr_MDN.py --level ori --epochs 150
    python train_uncorr_MDN.py --smoke_test
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from config import input_parameters, output_parameters
from MDN import Mixture, NLLLoss, mdn
from tools import CKPT_DIR, finalize_best_checkpoint, get_level_data_dir
from tortreinador.train import TorchTrainer, config_generator
from tortreinador.utils.metrics import r2_score
from tortreinador.utils.preprocessing import get_dataloader
from tortreinador.utils.Recorder import MetricDefine, MetricManager
from tortreinador.utils.View import init_weights, split_weights


def parse_args():
    ap = argparse.ArgumentParser(description="Train Diagonal MDN on datasets in ./datasets/.")
    ap.add_argument(
        "--level",
        type=str,
        default="50th_uncorr",
        choices=["ori", "5th_uncorr", "50th_uncorr", "95th_uncorr"],
        help="Dataset tier to train on (default: 50th_uncorr).",
    )
    ap.add_argument("--data_dir", type=str, default=None, help="Override path to dataset split.")
    ap.add_argument("--save_dir", type=str, default=None, help="Override checkpoint output directory.")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch_size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=0.0001984)
    ap.add_argument("--weight_decay", type=float, default=1e-5)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--smoke_test", action="store_true", help="Run 1 quick epoch on 4096 samples into _smoke_test/.")
    return ap.parse_args()


class UncorrMDNTrainer(TorchTrainer):
    """Exact mirror of `Trainer` in `train_MDN.ipynb`."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mixture = Mixture()

    def calculate(self, x, y, mode=1):
        pi, mu, sigma = self.model(x)
        loss = self.criterion(pi, mu, sigma, y)
        with torch.no_grad():
            pdf = self.mixture(pi, mu, sigma)
            y_pred = pdf.sample()
            r2_result = r2_score(y, y_pred)

        if mode == 1:
            return_dict = {"train_loss": loss, "train_r2": r2_result}
        else:
            return_dict = {"val_loss": loss, "val_r2": r2_result}
        return self._standard_return(mode=mode, update_values=return_dict)


def main():
    args = parse_args()
    tag = args.level
    data_dir = Path(args.data_dir) if args.data_dir else get_level_data_dir(tag)
    default_ckpt = (CKPT_DIR / "_smoke_test" / f"MDN_{tag}") if args.smoke_test else (CKPT_DIR / f"MDN_{tag}")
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

    model = mdn(
        input_size=len(input_parameters),
        output_size=len(output_parameters),
        num_hidden=512,
        num_gaussian=10,
    )
    init_weights(model)
    criterion = NLLLoss()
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

    trainer = UncorrMDNTrainer(
        is_gpu=torch.cuda.is_available(),
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        **trainer_hps,
    )
    config = config_generator(**trainer_configs)
    result = trainer.fit(t_loader, v_loader, **config)
    best_p = finalize_best_checkpoint(save_dir)
    print(f"[Done] train_uncorr_MDN finished: {result}. Best model: {best_p}")


if __name__ == "__main__":
    main()

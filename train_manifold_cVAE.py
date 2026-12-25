"""Training Script: Manifold Conditional Variational Autoencoder (Manifold-cVAE).

Preserves the four-layer deterministic Decoder architecture (`cVAE.py`), while
training with per-sample normalized conditional ELBO (linear epoch-wise beta
warmup) coupled with a multi-power locally X-whitened 8D Energy Score,
warmup + cosine LR schedule, EMA weights, and optional bfloat16 mixed precision.

Reads datasets from `./datasets/` and saves checkpoints to `./checkpoints/`.

Usage:
    python train_manifold_cVAE.py --level 50th_uncorr --epochs 150
    python train_manifold_cVAE.py --level 5th_uncorr --epochs 150
    python train_manifold_cVAE.py --level 95th_uncorr --epochs 150
    python train_manifold_cVAE.py --level ori --epochs 150
    python train_manifold_cVAE.py --level all_uncorr --epochs 150
    python train_manifold_cVAE.py --level all --epochs 150
    python train_manifold_cVAE.py --level 50th_uncorr --smoke_test
"""
from __future__ import annotations

import argparse
import copy
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from config import input_parameters, output_parameters
from manifold_cVAE import ManifoldHybridLoss, ManifoldcVAE
from tools import (
    CKPT_DIR,
    finalize_best_checkpoint,
    get_level_data_dir,
    torch_fair_energy_score,
)
from tortreinador.train import EventType, TorchTrainer, config_generator
from tortreinador.utils.metrics import r2_score
from tortreinador.utils.preprocessing import get_dataloader
from tortreinador.utils.Recorder import MetricDefine, MetricManager
from tortreinador.utils.View import init_weights, split_weights

UNCORR_LEVELS = ("5th_uncorr", "50th_uncorr", "95th_uncorr")
ALL_LEVELS = ("ori", "5th_uncorr", "50th_uncorr", "95th_uncorr")


def parse_args():
    ap = argparse.ArgumentParser(description="Train Manifold-cVAE on Section 3 datasets in ./datasets/.")
    ap.add_argument(
        "--level",
        type=str,
        default="50th_uncorr",
        choices=["ori", "5th_uncorr", "50th_uncorr", "95th_uncorr", "all_uncorr", "all"],
        help="Dataset tier to train on (default: 50th_uncorr; 'all_uncorr' trains 5th/50th/95th_uncorr; 'all' trains ori + all_uncorr).",
    )
    ap.add_argument("--data_dir", type=str, default=None, help="Optional override for single-level data directory.")
    ap.add_argument("--save_dir", type=str, default=None, help="Optional override for single-level checkpoint directory.")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch_size", type=int, default=1024)
    ap.add_argument("--m_prior", type=int, default=12, help="Prior draws per planet during training scoring loss (>=2).")
    ap.add_argument("--val_draws", type=int, default=20, help="Prior draws per planet for validation ES selection.")
    ap.add_argument("--kl_warmup_epochs", type=int, default=10)
    ap.add_argument("--aux_warmup_epochs", type=int, default=2, help="Warmup epochs for AuxScaleHead before x-whitening.")
    ap.add_argument("--beta_max", type=float, default=1e-4, help="Per-sample KL weight balancing latent regularization.")
    ap.add_argument("--elbo_weight", type=float, default=0.15)
    ap.add_argument("--es_weight", type=float, default=1.00)
    ap.add_argument("--whitened_weight", type=float, default=0.08)
    ap.add_argument(
        "--crps_weight",
        type=float,
        default=0.00,
        help="Omitted (0.0) by default so held-out CRPS remains a strictly independent evaluation metric.",
    )
    ap.add_argument("--lr", type=float, default=3.5e-4, help="Peak learning rate after warmup.")
    ap.add_argument("--eta_min", type=float, default=1e-5, help="Final learning rate at end of cosine schedule.")
    ap.add_argument("--lr_warmup_epochs", type=int, default=6, help="Linear LR warmup epochs before cosine decay.")
    ap.add_argument("--ema_decay", type=float, default=0.999, help="Target EMA weight decay (0 disables EMA).")
    ap.add_argument("--weight_decay", type=float, default=1e-5)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--no_bf16", action="store_true", help="Disable bfloat16 Tensor Core mixed precision.")
    ap.add_argument("--no_whitening", action="store_true", help="Disable locally x-whitened multi-power ES.")
    ap.add_argument("--smoke_test", action="store_true", help="Run 1 quick epoch on 4096 samples into _smoke_test/.")
    return ap.parse_args()


def archive_previous_checkpoints(save_dir: Path) -> None:
    """Safely archive existing `*_best_model.pth` / `best_model.pth` into `save_dir/archive_prev/`
    before starting a fresh training run so previous runs are preserved without timestamp collisions."""
    existing = list(save_dir.glob("*best_model.pth")) + list(save_dir.glob("*best_optimizer.pth"))
    if not existing:
        return
    stamp = time.strftime("%Y%m%d_%H%M%S")
    arch = save_dir / "archive_prev" / stamp
    arch.mkdir(parents=True, exist_ok=True)
    for p in existing:
        shutil.move(str(p), str(arch / p.name))
    print(f"[Archive] Backed up {len(existing)} previous checkpoint file(s) to {arch}")


class _EventCallback:
    """Minimal adapter matching `tortreinador` EventManager's `.on_fire(event_type, **kwargs)` protocol."""

    def __init__(self, fn):
        self.fn = fn

    def on_fire(self, event_type, **kwargs):
        self.fn(**kwargs)


class ManifoldCVAETrainer(TorchTrainer):
    """Option A TorchTrainer with Cosine LR, step-adaptive EMA, bf16 AMP, and x-whitened ES."""

    def __init__(
        self,
        *args,
        m_prior: int = 12,
        val_draws: int = 20,
        kl_warmup_epochs: int = 10,
        aux_warmup_epochs: int = 2,
        beta_max: float = 1e-4,
        peak_lr: float = 3.5e-4,
        eta_min: float = 1e-5,
        lr_warmup_epochs: int = 6,
        total_steps: int = 1000,
        steps_per_epoch: int = 100,
        ema_decay: float = 0.999,
        use_bf16: bool = True,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.m_prior = max(2, m_prior)
        self.val_draws = max(4, val_draws)
        self.kl_warmup_epochs = max(1, kl_warmup_epochs)
        self.aux_warmup_epochs = max(0, aux_warmup_epochs)
        self.beta_max = beta_max

        self.peak_lr = peak_lr
        self.eta_min = eta_min
        self.total_steps = max(1, total_steps)
        self.warmup_steps = max(1, lr_warmup_epochs * steps_per_epoch)
        self.global_step = 0

        self.ema_decay = ema_decay
        self.use_ema = ema_decay > 0.0
        self.ema_model = copy.deepcopy(self.model).eval() if self.use_ema else None
        self._live_backup = None
        self._using_ema_weights = False

        self.use_bf16 = bool(
            use_bf16
            and torch.cuda.is_available()
            and hasattr(torch.cuda, "is_bf16_supported")
            and torch.cuda.is_bf16_supported()
        )

        # Register batch-end hook for smooth Cosine LR + EMA update, and epoch-start hook to restore live weights
        self.subscribe(EventType.TRAIN_BATCH_END, _EventCallback(self._on_train_batch_end))
        self.subscribe(EventType.TRAIN_EPOCH_START, _EventCallback(self._on_train_epoch_start))

    def _set_lr_for_step(self, step: int) -> None:
        if step < self.warmup_steps:
            lr = self.peak_lr * float(step + 1) / float(self.warmup_steps)
        else:
            progress = min(1.0, float(step - self.warmup_steps) / float(max(1, self.total_steps - self.warmup_steps)))
            lr = self.eta_min + 0.5 * (self.peak_lr - self.eta_min) * (1.0 + math.cos(math.pi * progress))
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr

    @torch.no_grad()
    def _on_train_batch_end(self, **kwargs) -> None:
        self.global_step += 1
        self._set_lr_for_step(self.global_step)

        if self.use_ema and self.ema_model is not None:
            if self.ema_model.encoder.z_x_mu.weight.device != self.device:
                self.ema_model.to(self.device)
            decay = min(self.ema_decay, float(1 + self.global_step) / float(10 + self.global_step))
            for p_ema, p_live in zip(self.ema_model.parameters(), self.model.parameters()):
                p_ema.data.mul_(decay).add_(p_live.data, alpha=1.0 - decay)
            for b_ema, b_live in zip(self.ema_model.buffers(), self.model.buffers()):
                b_ema.data.copy_(b_live.data)

    @torch.no_grad()
    def _swap_to_ema(self) -> None:
        if not self.use_ema or self.ema_model is None or self._using_ema_weights:
            return
        if self.ema_model.encoder.z_x_mu.weight.device != self.device:
            self.ema_model.to(self.device)
        self._live_backup = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        self.model.load_state_dict(self.ema_model.state_dict(), strict=True)
        self._using_ema_weights = True

    @torch.no_grad()
    def _restore_live_weights(self) -> None:
        if not self._using_ema_weights or self._live_backup is None:
            return
        self.model.load_state_dict(self._live_backup, strict=True)
        self._live_backup = None
        self._using_ema_weights = False

    def _on_train_epoch_start(self, **kwargs) -> None:
        self._restore_live_weights()
        if self.global_step == 0:
            self._set_lr_for_step(0)

    def _current_beta(self) -> float:
        ep = 0 if self.current_epoch is None else self.current_epoch
        return self.beta_max * min(1.0, float(ep + 1) / float(self.kl_warmup_epochs))

    def calculate(self, x, y, mode=1):
        B = x.shape[0]
        if mode == 1:
            if self._using_ema_weights:
                self._restore_live_weights()
            ep = 0 if self.current_epoch is None else self.current_epoch
            beta = self._current_beta()
            apply_whitening = ep >= self.aux_warmup_epochs

            z_prior = torch.randn((B * self.m_prior, self.model.z_dim), device=x.device, dtype=x.dtype)
            x_rep = x.unsqueeze(1).expand(B, self.m_prior, -1).reshape(B * self.m_prior, -1)

            if self.use_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    recon_y, z_mu, z_logvar = self.model(y, x)
                    y_prior = self.model.decoder(z_prior, x_rep).reshape(B, self.m_prior, self.model.o_dim)
                recon_y = recon_y.float()
                z_mu = z_mu.float()
                z_logvar = z_logvar.float()
                y_prior = y_prior.float()
            else:
                recon_y, z_mu, z_logvar = self.model(y, x)
                y_prior = self.model.decoder(z_prior, x_rep).reshape(B, self.m_prior, self.model.o_dim)

            loss, mse_recon, kld, raw_es, _ = self.criterion(
                recon_y,
                y,
                z_mu,
                z_logvar,
                y_prior,
                x_cond=x,
                beta=beta,
                apply_whitening=apply_whitening,
            )
            with torch.no_grad():
                post_mean = y_prior.mean(dim=1)
                r2_val = r2_score(y, post_mean)

            return_dict = {
                "train_loss": loss,
                "train_es": raw_es.detach(),
                "train_mse": mse_recon.detach(),
                "train_kld": kld.detach(),
                "train_r2": r2_val,
            }
        else:
            # Swap EMA weights into self.model so both validation metrics AND Tortreinador's
            # BestModelDetection checkpoint saver evaluate and save the exact EMA weights!
            self._swap_to_ema()
            with torch.no_grad():
                if self.use_bf16:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        samples = self.model.sample(x, n_draws=self.val_draws).float()
                else:
                    samples = self.model.sample(x, n_draws=self.val_draws)
                val_es = torch_fair_energy_score(samples, y)
                post_mean = samples.mean(dim=1)
                val_r2 = r2_score(y, post_mean)
            return_dict = {
                "val_es": val_es,
                "val_r2": val_r2,
            }
        return self._standard_return(mode=mode, update_values=return_dict)


def train_single_level(level: str, args) -> None:
    single_run = args.level not in ("all", "all_uncorr")
    data_dir = Path(args.data_dir) if (args.data_dir and single_run) else get_level_data_dir(level)
    default_ckpt = (
        CKPT_DIR / "_smoke_test" / f"ManifoldcVAE_{level}"
        if args.smoke_test
        else CKPT_DIR / f"ManifoldcVAE_{level}"
    )
    save_dir = Path(args.save_dir) if (args.save_dir and single_run) else default_ckpt
    save_dir.mkdir(parents=True, exist_ok=True)
    if not args.smoke_test:
        archive_previous_checkpoints(save_dir)

    train_x = np.load(data_dir / "train_x.npy")
    train_y = np.load(data_dir / "train_y.npy")
    val_x = np.load(data_dir / "val_x.npy")
    val_y = np.load(data_dir / "val_y.npy")

    epochs = 1 if args.smoke_test else args.epochs
    num_workers = 0 if args.smoke_test else args.num_workers
    lr_warmup_ep = 0 if args.smoke_test else args.lr_warmup_epochs
    if args.smoke_test:
        train_x, train_y = train_x[:4096], train_y[:4096]
        val_x, val_y = val_x[:1024], val_y[:1024]

    t_loader = get_dataloader(
        torch.as_tensor(train_x).float(),
        torch.as_tensor(train_y).float(),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    v_loader = get_dataloader(
        torch.as_tensor(val_x).float(),
        torch.as_tensor(val_y).float(),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    model = ManifoldcVAE(
        i_dim=len(output_parameters),
        c_dim=len(input_parameters),
        z_dim=len(output_parameters) * 7,
        o_dim=len(output_parameters),
        num_hidden=1024,
    )
    init_weights(model)

    criterion = ManifoldHybridLoss(
        elbo_weight=args.elbo_weight,
        es_weight=args.es_weight,
        crps_weight=args.crps_weight,
        use_whitened_es=not args.no_whitening,
        whitened_weight=args.whitened_weight,
        c_dim=len(input_parameters),
        o_dim=len(output_parameters),
    )

    param_groups = list(split_weights(model))
    aux_params = list(criterion.parameters())
    if aux_params:
        param_groups.append({"params": aux_params, "weight_decay": args.weight_decay})
    optimizer = torch.optim.Adam(param_groups, lr=args.lr, weight_decay=args.weight_decay)

    steps_per_epoch = max(1, len(t_loader))
    total_steps = epochs * steps_per_epoch
    bf16_active = (
        (not args.no_bf16)
        and torch.cuda.is_available()
        and hasattr(torch.cuda, "is_bf16_supported")
        and torch.cuda.is_bf16_supported()
    )

    print(f"\n==================================================================")
    print(f"  Training Option A Manifold-cVAE | Level: {level} | Epochs: {epochs}")
    print(f"  M_prior={args.m_prior} | PeakLR={args.lr} -> {args.eta_min} (Cosine) | EMA={args.ema_decay}")
    print(f"  Whitened Multi-Power ES={not args.no_whitening} | bfloat16 AMP={bf16_active}")
    print(f"  Data: {data_dir}")
    print(f"  Save: {save_dir}")
    print(f"==================================================================")

    trainer_hps = {
        "epoch": epochs,
        "metric_manager": MetricManager([
            MetricDefine(metric_name="train_loss", metric_mode=1, use_as_criterion=True),
            MetricDefine(metric_name="train_es", metric_mode=1, use_for_log=True),
            MetricDefine(metric_name="train_mse", metric_mode=1, use_for_log=True),
            MetricDefine(metric_name="train_kld", metric_mode=1),
            MetricDefine(metric_name="train_r2", metric_mode=1),
            MetricDefine(metric_name="val_es", metric_mode=2, use_as_valloss=True, use_for_log=True),
            MetricDefine(metric_name="val_r2", metric_mode=2, use_as_baseline=True),
        ]),
        "data_save_mode": "csv",
    }

    # Disable Tortreinador's built-in LR scheduler (`warmup_epochs=None`) since our batch hook drives Warmup+Cosine
    trainer_configs = {
        "warmup_epochs": None,
        "best_loss": 10.0,
        "auto_save": 5,
        "validation_cycle": 1,
        "logger_on": True,
        "model_save_path": str(save_dir),
        "logger_dir": str(save_dir),
    }

    trainer = ManifoldCVAETrainer(
        is_gpu=torch.cuda.is_available(),
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        m_prior=args.m_prior,
        val_draws=args.val_draws,
        kl_warmup_epochs=args.kl_warmup_epochs,
        aux_warmup_epochs=0 if args.smoke_test else args.aux_warmup_epochs,
        beta_max=args.beta_max,
        peak_lr=args.lr,
        eta_min=args.eta_min,
        lr_warmup_epochs=lr_warmup_ep,
        total_steps=total_steps,
        steps_per_epoch=steps_per_epoch,
        ema_decay=args.ema_decay,
        use_bf16=not args.no_bf16,
        **trainer_hps,
    )
    config = config_generator(**trainer_configs)
    result = trainer.fit(t_loader, v_loader, **config)
    trainer._swap_to_ema()
    best_p = finalize_best_checkpoint(save_dir)
    print(f"[Done] Option A ManifoldcVAE ({level}) finished: {result}. Best EMA model: {best_p}")


def main():
    args = parse_args()
    if args.level == "all":
        levels = ALL_LEVELS
    elif args.level == "all_uncorr":
        levels = UNCORR_LEVELS
    else:
        levels = (args.level,)
    for lvl in levels:
        train_single_level(lvl, args)


if __name__ == "__main__":
    main()

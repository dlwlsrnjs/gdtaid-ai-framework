"""Train the M1 baseline on synthetic windows or an approved local NPZ split.

NPZ keys: signals[N,C,T], optional observed_channels[N,C], optional labels[N].
Labels are required for supervised/joint objectives. Supply a training split;
subject separation and clinical validation are separate preparation/evaluation
steps. No source samples or participant identifiers are written to outputs.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from gdtaid.m1_biosignal import (
    BioConfig, BioTransformer, masked_reconstruction_loss,
    parameter_count, state_classification_loss,
)


def load_windows(path: Path, config: BioConfig) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    with np.load(path, allow_pickle=False) as archive:
        if "signals" not in archive:
            raise ValueError("NPZ must contain signals[N,C,T]")
        signals = torch.from_numpy(np.asarray(archive["signals"], dtype=np.float32).copy())
        if signals.ndim != 3 or signals.shape[1] != config.channels or signals.shape[0] == 0:
            raise ValueError("signals must be a nonempty [N,C,T] array matching config.channels")
        observed = torch.ones(signals.shape[:2], dtype=torch.bool)
        if "observed_channels" in archive:
            raw_observed = archive["observed_channels"]
            if raw_observed.dtype != np.bool_ or raw_observed.shape != tuple(signals.shape[:2]):
                raise ValueError("observed_channels must be a boolean [N,C] array")
            observed = torch.from_numpy(raw_observed.copy())
        labels = None
        if "labels" in archive:
            raw_labels = archive["labels"]
            if raw_labels.shape != (len(signals),) or raw_labels.dtype.kind not in "iu":
                raise ValueError("labels must be an integer [N] array")
            if (raw_labels < 0).any() or (raw_labels >= config.num_states).any():
                raise ValueError("labels must be in [0, num_states)")
            labels = torch.from_numpy(raw_labels.astype(np.int64, copy=True))
    return signals, observed, labels


def synthetic_windows(config: BioConfig, count: int = 16) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Procedural waveforms for software smoke checks, not clinical surrogates."""
    length = config.patch_size * min(config.max_patches, 8)
    times = torch.linspace(0, 2 * torch.pi, length)
    labels = torch.arange(count) % config.num_states
    frequencies = 1 + labels[:, None, None] + torch.arange(config.channels)[None, :, None] / 3
    signals = torch.sin(times[None, None, :] * frequencies) + 0.1 * torch.randn(count, config.channels, length)
    observed = torch.ones(count, config.channels, dtype=torch.bool)
    if config.channels > 1:
        observed[::3, -1] = False
        signals[::3, -1] = float("nan")
    return signals, observed, labels.long()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/m1_tiny.json"))
    parser.add_argument("--output", type=Path, default=Path(".local/runs/m1"))
    parser.add_argument("--data", type=Path, help="Approved local training NPZ; omitted means synthetic smoke")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--mask-ratio", type=float, default=0.4)
    parser.add_argument("--objective", choices=["pretrain", "supervised", "joint"], default="pretrain")
    args = parser.parse_args()
    if (args.steps <= 0 or args.batch_size <= 0
            or not math.isfinite(args.learning_rate) or args.learning_rate <= 0):
        parser.error("steps, batch-size, and learning-rate must be positive")
    if not 0 <= args.mask_ratio <= 1:
        parser.error("mask-ratio must be in [0,1]")
    if args.objective in {"pretrain", "joint"} and args.mask_ratio == 0:
        parser.error("Reconstruction training requires mask-ratio > 0")
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    config = BioConfig(**json.loads(args.config.read_text(encoding="utf-8")))
    signals, observed, labels = load_windows(args.data, config) if args.data else synthetic_windows(config)
    if args.objective in {"supervised", "joint"} and labels is None:
        parser.error("Supervised/joint training requires labels in the NPZ")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    model = BioTransformer(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    losses: list[float] = []
    model.train()
    for _ in range(args.steps):
        indices = torch.randperm(len(signals))[:args.batch_size]
        batch = signals[indices].to(device)
        availability = observed[indices].to(device)
        optimizer.zero_grad(set_to_none=True)
        output = model(batch, observed_channels=availability, mask_ratio=args.mask_ratio)
        loss = output.logits.sum() * 0
        if args.objective in {"pretrain", "joint"}:
            loss = loss + masked_reconstruction_loss(output, batch)
        if args.objective in {"supervised", "joint"}:
            assert labels is not None
            loss = loss + state_classification_loss(output, labels[indices].to(device))
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite training loss; inspect data and settings")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "module": "M1", "purpose": "synthetic_smoke" if args.data is None else "local_training",
        "clinical_validation": False, "synthetic": args.data is None,
        "seed": args.seed, "objective": args.objective, "steps": args.steps,
        "parameters": parameter_count(model), "training_losses": losses,
        "elapsed_seconds": elapsed,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "device": str(device), "torch_version": str(torch.__version__),
        "config": config.to_dict(),
    }
    # A weights-only compatible checkpoint; never includes raw signals or labels.
    torch.save({"model_state_dict": model.state_dict(), "metadata": metadata}, args.output / "model.pt")
    (args.output / "training_record.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()

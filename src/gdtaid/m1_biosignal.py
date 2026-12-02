"""M1: aligned biosignal patch transformer with masked reconstruction.

This is a research baseline, not a reproduction of PhysioWave and not a
clinically validated state estimator. Resampling and label definitions belong
to the approved, private data preparation workflow.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class BioConfig:
    channels: int = 4
    patch_size: int = 32
    d_model: int = 768
    n_heads: int = 12
    n_layers: int = 12
    ffn_dim: int = 3072
    num_states: int = 3
    max_patches: int = 64
    dropout: float = 0.1
    attention: str = "gated"

    def __post_init__(self) -> None:
        sizes = (self.channels, self.patch_size, self.d_model, self.n_heads,
                 self.n_layers, self.ffn_dim, self.max_patches)
        if any(not isinstance(x, int) or isinstance(x, bool) or x <= 0 for x in sizes):
            raise ValueError("Model dimensions must be positive integers")
        if (not isinstance(self.num_states, int) or isinstance(self.num_states, bool)
                or self.num_states < 2 or self.d_model % self.n_heads):
            raise ValueError("Need at least two states and d_model divisible by n_heads")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if self.attention not in {"dense", "gated", "directional"}:
            raise ValueError("attention must be dense, gated, or directional")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BioOutput:
    embedding: Tensor
    logits: Tensor
    probabilities: Tensor
    uncertainty: Tensor
    reconstruction: Tensor
    normalized_reconstruction: Tensor
    patch_targets: Tensor
    reconstruction_mask: Tensor


class BioTransformer(nn.Module):
    """Patch-level cross-channel attention over synchronized sensor windows.

    Input shape is [batch, channels, time]. ``observed_channels`` uses True for
    available sensors. ``quality`` is a caller supplied value in [0, 1]; it
    attenuates embeddings in gated mode and is not an estimated confidence.
    Directional mode prevents attending to future patches across all channels.
    """

    def __init__(self, config: BioConfig) -> None:
        super().__init__()
        self.config = config
        self.patch_projection = nn.Linear(config.patch_size, config.d_model)
        self.channel_embedding = nn.Parameter(torch.empty(config.channels, config.d_model))
        self.position_embedding = nn.Parameter(torch.empty(config.max_patches, config.d_model))
        self.mask_token = nn.Parameter(torch.empty(config.d_model))
        self.quality_gate = nn.Linear(1, config.d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=config.d_model, nhead=config.n_heads,
            dim_feedforward=config.ffn_dim, dropout=config.dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, config.n_layers, enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(config.d_model)
        self.reconstruction_head = nn.Linear(config.d_model, config.patch_size)
        self.state_head = nn.Linear(config.d_model, config.num_states)
        for parameter in (self.channel_embedding, self.position_embedding, self.mask_token):
            nn.init.normal_(parameter, std=0.02)

    def forward(
        self, signals: Tensor, observed_channels: Tensor | None = None,
        quality: Tensor | None = None, mask_ratio: float = 0.0,
    ) -> BioOutput:
        config = self.config
        if signals.ndim != 3 or signals.shape[1] != config.channels:
            raise ValueError(f"signals must have shape [B, {config.channels}, T]")
        if not signals.is_floating_point() or signals.shape[0] == 0:
            raise ValueError("signals must be a nonempty floating point batch")
        batch, channels, length = signals.shape
        if length == 0 or length % config.patch_size:
            raise ValueError("time length must be a positive multiple of patch_size")
        patches = length // config.patch_size
        if patches > config.max_patches:
            raise ValueError("Input exceeds max_patches; window it before inference")
        if not math.isfinite(mask_ratio) or not 0 <= mask_ratio <= 1:
            raise ValueError("mask_ratio must be in [0, 1]")
        if observed_channels is None:
            observed_channels = torch.ones((batch, channels), dtype=torch.bool, device=signals.device)
        if observed_channels.shape != (batch, channels) or observed_channels.dtype != torch.bool:
            raise ValueError("observed_channels must be a boolean [B, C] tensor")
        observed_channels = observed_channels.to(signals.device)
        if not observed_channels.any(dim=1).all():
            raise ValueError("Every window must have at least one observed channel")
        observed = observed_channels.unsqueeze(-1)
        if not torch.isfinite(signals.masked_select(observed.expand_as(signals))).all():
            raise ValueError("Observed channel values must be finite")
        if quality is None:
            quality = torch.ones((batch, channels), device=signals.device, dtype=signals.dtype)
        if quality.shape != (batch, channels):
            raise ValueError("quality must have shape [B, C]")
        quality = quality.to(device=signals.device, dtype=signals.dtype)
        if not torch.isfinite(quality).all() or ((quality < 0) | (quality > 1)).any():
            raise ValueError("quality values must be finite and in [0, 1]")

        # Missing channels may contain NaN sentinels; they never enter a loss or pool.
        clean = torch.where(observed, signals, torch.zeros_like(signals))
        mean = clean.mean(dim=-1, keepdim=True)
        scale = clean.var(dim=-1, keepdim=True, unbiased=False).add(1e-6).sqrt()
        targets = ((clean - mean) / scale).unfold(-1, config.patch_size, config.patch_size)
        valid = observed_channels.unsqueeze(-1).expand(batch, channels, patches)
        mask = (torch.rand(valid.shape, device=signals.device) < mask_ratio) & valid
        if mask_ratio > 0:
            # Guarantee a reconstruction target even for short synthetic windows.
            empty = ~mask.flatten(1).any(dim=1)
            first_valid = valid.flatten(1).to(torch.int64).argmax(dim=1)
            mask = mask.clone().reshape(batch, -1)
            rows = torch.arange(batch, device=signals.device)[empty]
            mask[rows, first_valid[empty]] = True
            mask = mask.reshape(batch, channels, patches)
        tokens = self.patch_projection(targets)
        tokens = torch.where(mask.unsqueeze(-1), self.mask_token, tokens)
        if config.attention == "gated":
            gate = torch.sigmoid(self.quality_gate(quality.unsqueeze(-1))).unsqueeze(2)
            tokens = tokens * gate * quality[:, :, None, None]
        tokens = tokens + self.channel_embedding[None, :, None, :]
        tokens = tokens + self.position_embedding[None, None, :patches, :]
        tokens = tokens.flatten(1, 2)
        causal_mask = None
        if config.attention == "directional":
            times = torch.arange(patches, device=signals.device).repeat(channels)
            causal_mask = times.unsqueeze(0) > times.unsqueeze(1)
        encoded = self.encoder(tokens, mask=causal_mask, src_key_padding_mask=~valid.flatten(1))
        encoded = self.final_norm(encoded).reshape(batch, channels, patches, config.d_model)
        weights = valid.unsqueeze(-1).to(encoded.dtype)
        embedding = (encoded * weights).sum(dim=(1, 2)) / weights.sum(dim=(1, 2))
        logits = self.state_head(embedding)
        probabilities = logits.softmax(dim=-1)
        uncertainty = -(probabilities * probabilities.clamp_min(1e-9).log()).sum(-1)
        uncertainty = uncertainty / math.log(config.num_states)
        reconstructed = self.reconstruction_head(encoded)
        return BioOutput(
            embedding=embedding, logits=logits, probabilities=probabilities,
            uncertainty=uncertainty,
            reconstruction=reconstructed.flatten(2) * scale + mean,
            normalized_reconstruction=reconstructed,
            patch_targets=targets, reconstruction_mask=mask,
        )


def masked_reconstruction_loss(output: BioOutput, signals: Tensor) -> Tensor:
    """MSE only on masked, observed patches in normalized signal units."""
    batch, channels, patches, patch_size = output.patch_targets.shape
    if signals.shape != (batch, channels, patches * patch_size):
        raise ValueError("signals shape does not match this output")
    per_patch = (output.normalized_reconstruction - output.patch_targets).square().mean(dim=-1)
    selected = per_patch.masked_select(output.reconstruction_mask)
    return selected.mean() if selected.numel() else per_patch.sum() * 0.0


def state_classification_loss(output: BioOutput, labels: Tensor) -> Tensor:
    if labels.shape != (output.logits.shape[0],) or labels.dtype != torch.long:
        raise ValueError("labels must be a long [B] tensor")
    return F.cross_entropy(output.logits, labels)


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())

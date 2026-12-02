"""Explicit bridge from class predictions to expert-defined semantic state coordinates."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from .contracts import UserState


def predict_state(checkpoint: str, signals_path: str, mapping_path: str, device: str = "cpu") -> UserState:
    import torch
    from .m1_biosignal import BioConfig, BioTransformer
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    model = BioTransformer(BioConfig(**saved["metadata"]["config"])).to(device)
    model.load_state_dict(saved["model_state_dict"])
    model.eval()
    mapping = json.loads(Path(mapping_path).read_text(encoding="utf-8"))
    if not isinstance(mapping.get("label_definition"), str) or not mapping["label_definition"].strip():
        raise ValueError("mapping requires documented label_definition; biosignal classes are not clinical diagnoses")
    coordinates = np.asarray(mapping["class_coordinates"], dtype=np.float32)
    if coordinates.shape != (model.config.num_states, 3) or not np.isfinite(coordinates).all() or ((coordinates < 0) | (coordinates > 1)).any():
        raise ValueError("class_coordinates must be [num_states,3] in [0,1]: arousal, negative_affect, engagement")
    with np.load(signals_path, allow_pickle=False) as archive:
        signals = np.asarray(archive["signals"], dtype=np.float32)
        if signals.ndim != 3 or signals.shape[0] != 1:
            raise ValueError("inference requires exactly one aligned sensor window [1,C,T]")
        observed = np.asarray(archive["observed_channels"]) if "observed_channels" in archive else np.ones(signals.shape[:2], dtype=bool)
        if observed.dtype.kind != "b":
            raise ValueError("observed_channels must be boolean")
    with torch.inference_mode():
        output = model(torch.as_tensor(signals, device=device), torch.as_tensor(observed, device=device))
    values = output.probabilities[0].cpu().numpy() @ coordinates
    # Entropy is a baseline score, not a calibrated clinical probability.
    confidence = float(np.clip(1 - output.uncertainty[0].cpu().item(), 0, 1))
    return UserState(*map(float, values), confidence, float(1 - observed.mean()), source="model_prediction")

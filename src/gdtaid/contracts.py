"""Versioned semantic interfaces; numeric state values require domain calibration."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import IntEnum
import math


class RiskLevel(IntEnum):
    LOW = 0
    REVIEW = 1
    HIGH = 2
    CRITICAL = 3


@dataclass(frozen=True)
class UserState:
    arousal: float
    negative_affect: float
    engagement: float
    confidence: float
    missing_fraction: float = 0.0
    source: str = "synthetic"
    schema_version: str = "1.0"

    def __post_init__(self):
        for name in ("arousal", "negative_affect", "engagement", "confidence", "missing_fraction"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be finite and in [0, 1]")
        if self.source not in {"synthetic", "expert_annotated", "model_prediction"}:
            raise ValueError("unknown state source")
        if self.schema_version != "1.0":
            raise ValueError("unsupported state schema")

    def features(self) -> list[float]:
        return [1.0, self.arousal, self.negative_affect, self.engagement, self.confidence, self.missing_fraction]

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class DialogueCandidate:
    action_id: str
    role: str
    text: str

    def __post_init__(self):
        if self.action_id not in ACTION_IDS or self.role not in {"empathic", "coaching", "environment", "perspective"}:
            raise ValueError("invalid candidate action or role")
        if not isinstance(self.text, str) or not self.text.strip() or len(self.text) > 2000:
            raise ValueError("candidate text must contain 1..2000 characters")


@dataclass(frozen=True)
class SafetyDecision:
    allowed: bool
    risk: RiskLevel
    reasons: tuple[str, ...]
    method: str


@dataclass(frozen=True)
class Intervention:
    action_id: str
    dialogue: DialogueCandidate
    scene: dict


ACTION_IDS = ("reflect", "ground", "plan")

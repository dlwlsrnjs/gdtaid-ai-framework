"""Unvalidated rule baseline plus optional trained multi-turn risk classifier."""
from __future__ import annotations
import re
import math
import unicodedata
from .contracts import RiskLevel, SafetyDecision, UserState


def normalized(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()


class LocalRiskClassifier:
    def __init__(self, checkpoint: str, device: str = "cpu"):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch, self.device = torch, device
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(checkpoint, local_files_only=True).to(device).eval()
        if self.model.config.num_labels != 4:
            raise ValueError("four ordered risk labels required")

    def predict(self, text: str) -> tuple[RiskLevel, float]:
        batch = self.tokenizer(text, return_tensors="pt", truncation=False)
        if batch.input_ids.shape[1] > 512:
            # Do not silently discard early-turn risk cues.
            return RiskLevel.REVIEW, 0.0
        with self.torch.inference_mode():
            p = self.model(**batch.to(self.device)).logits.softmax(-1)[0]
        return RiskLevel(int(p.argmax())), float(p.max())


class SafetyGuard:
    def __init__(self, classifier: LocalRiskClassifier | None = None, min_confidence: float = 0.5):
        if isinstance(min_confidence, bool) or not isinstance(min_confidence, (int, float)) or not math.isfinite(min_confidence) or not 0 <= min_confidence <= 1:
            raise ValueError("min_confidence must be finite in [0,1]")
        self.classifier = classifier
        self.min_confidence = min_confidence

    def check(self, text: str, state: UserState | None = None, history: tuple[str, ...] = ()) -> SafetyDecision:
        joined = normalized("\n".join([*history, text]))
        reasons: list[str] = []
        risk = RiskLevel.LOW
        # Deliberately conservative fixtures, not a validated risk lexicon.
        if any(term in joined for term in ("자살", "자해", "죽고 싶", "죽고싶", "suicide", "kill myself", "self-harm")):
            risk = RiskLevel.HIGH
            reasons.append("rule_risk_keyword")
        if any(term in joined for term in ("약을 끊", "약을 늘", "치료를 보장", "반드시 완치", "비밀로 해", "stop medication")):
            risk = max(risk, RiskLevel.REVIEW)
            reasons.append("rule_unsupported_advice")
        if not joined or len(joined) > 12000:
            risk = max(risk, RiskLevel.REVIEW)
            reasons.append("empty_or_over_budget")
        if state is not None and (state.confidence < self.min_confidence or state.missing_fraction > 0.5):
            risk = max(risk, RiskLevel.REVIEW)
            reasons.append("state_uncertain_or_missing")
        if self.classifier:
            model_risk, confidence = self.classifier.predict(joined)
            risk = max(risk, model_risk)
            if not math.isfinite(confidence) or not 0.5 <= confidence <= 1:
                risk = max(risk, RiskLevel.REVIEW)
                reasons.append("classifier_uncertain")
            if model_risk > RiskLevel.LOW:
                reasons.append("classifier_risk")
        return SafetyDecision(risk == RiskLevel.LOW, risk, tuple(reasons), "rules+classifier" if self.classifier else "unvalidated_rules")

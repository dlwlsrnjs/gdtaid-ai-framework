"""M5: offline personalization baselines, never online clinical exploration.

LinUCB and discrete CQL are comparison baselines for the proposed personalized
policy. This module does not implement or claim to reproduce the UGR paper.
PyTorch is imported only when a CQLAgent is constructed.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np


def _context(values: Sequence[float] | np.ndarray, size: int) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"context must contain {size} finite features")
    return result


def _mask(values: Sequence[bool] | np.ndarray | None, size: int) -> np.ndarray:
    if values is None:
        return np.ones(size, dtype=bool)
    result = np.asarray(values)
    if result.shape != (size,) or result.dtype.kind != "b":
        raise ValueError(f"safe_mask must contain {size} booleans")
    return result


class LinUCB:
    """Disjoint linear UCB; safety filtering always precedes action choice.

    UCB width measures uncertainty in the linear model, not clinical risk.
    An all-false mask returns None so the caller can request human review.
    """

    def __init__(self, n_actions: int, n_features: int, alpha: float = 1.0,
                 l2: float = 1.0) -> None:
        if n_actions < 1 or n_features < 1 or alpha < 0 or l2 <= 0:
            raise ValueError("positive dimensions/l2 and nonnegative alpha required")
        if not np.isfinite([alpha, l2]).all():
            raise ValueError("alpha and l2 must be finite")
        self.n_actions, self.n_features = n_actions, n_features
        self.alpha, self.l2 = float(alpha), float(l2)
        self.a = np.repeat((np.eye(n_features) * l2)[None], n_actions, axis=0)
        self.b = np.zeros((n_actions, n_features))
        self.counts = np.zeros(n_actions, dtype=np.int64)

    def scores(self, context: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
        x = _context(context, self.n_features)
        solutions = np.linalg.solve(self.a, self.b[..., None])[..., 0]
        means = solutions @ x
        inverse_x = np.linalg.solve(self.a, np.broadcast_to(x, self.b.shape)[..., None])[..., 0]
        widths = np.sqrt(np.maximum(inverse_x @ x, 0.0))
        return means, widths

    def select_action(self, context: Sequence[float], safe_mask: Sequence[bool] | None = None,
                      *, max_uncertainty: float | None = None,
                      fallback_action: int | None = None) -> int | None:
        safe = _mask(safe_mask, self.n_actions)
        if not safe.any():
            return None
        means, widths = self.scores(context)
        action = int(np.argmax(np.where(safe, means + self.alpha * widths, -np.inf)))
        if max_uncertainty is not None:
            if not np.isfinite(max_uncertainty) or max_uncertainty < 0:
                raise ValueError("max_uncertainty must be finite and nonnegative")
            if widths[action] > max_uncertainty:
                if fallback_action is None:
                    return None
                if not 0 <= fallback_action < self.n_actions or not safe[fallback_action]:
                    raise ValueError("fallback_action must also be allowed by the safety mask")
                return int(fallback_action)
        return action

    def update(self, context: Sequence[float], action: int, reward: float) -> None:
        x = _context(context, self.n_features)
        if isinstance(action, (bool, np.bool_)) or not isinstance(action, (int, np.integer)) or not 0 <= action < self.n_actions:
            raise ValueError("action out of range")
        if not np.isfinite(reward):
            raise ValueError("reward must be finite")
        self.a[action] += np.outer(x, x)
        self.b[action] += float(reward) * x
        self.counts[action] += 1

    def save(self, path: str | Path) -> None:
        np.savez(path, a=self.a, b=self.b, counts=self.counts,
                 alpha=self.alpha, l2=self.l2)

    @classmethod
    def load(cls, path: str | Path) -> "LinUCB":
        with np.load(path, allow_pickle=False) as values:
            a, b, counts = values["a"], values["b"], values["counts"]
            if a.ndim != 3 or a.shape[1] != a.shape[2] or b.shape != a.shape[:2]:
                raise ValueError("invalid LinUCB checkpoint dimensions")
            result = cls(a.shape[0], a.shape[1], float(values["alpha"]), float(values["l2"]))
            if counts.shape != (a.shape[0],) or not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ValueError("invalid LinUCB checkpoint values")
            if np.any(counts < 0) or not np.allclose(a, a.transpose(0, 2, 1)):
                raise ValueError("invalid LinUCB checkpoint state")
            np.linalg.cholesky(a)
            result.a, result.b, result.counts = a.copy(), b.copy(), counts.copy()
            return result


def evaluate_off_policy(rewards: Sequence[float], behavior_propensities: Sequence[float],
                        target_logged_probabilities: Sequence[float], *,
                        clip_weight: float | None = None) -> dict[str, Any]:
    """IPS/SNIPS using target probabilities of the actions actually logged.

    Behavior probabilities must have been recorded by the behavior policy, not
    guessed after collection. Positivity for all target actions is an additional
    design requirement that cannot be established from these three arrays.
    Clipping changes the estimand and can introduce bias; it is reported.
    """
    reward, behavior, target = (np.asarray(x, dtype=np.float64) for x in
                                (rewards, behavior_propensities, target_logged_probabilities))
    if reward.ndim != 1 or not len(reward) or behavior.shape != reward.shape or target.shape != reward.shape:
        raise ValueError("nonempty equally sized vectors required")
    if not all(np.isfinite(x).all() for x in (reward, behavior, target)):
        raise ValueError("OPE inputs must be finite")
    if np.any((behavior <= 0) | (behavior > 1)) or np.any((target < 0) | (target > 1)):
        raise ValueError("behavior probabilities must be in (0,1], target probabilities in [0,1]")
    with np.errstate(over="ignore", invalid="ignore"):
        weights = target / behavior
    if not np.isfinite(weights).all():
        raise ValueError("importance weights overflow; behavior support is too small")
    unclipped_max = float(weights.max())
    clipped_count = 0
    if clip_weight is not None:
        if not np.isfinite(clip_weight) or clip_weight <= 0:
            raise ValueError("clip_weight must be finite and positive")
        clipped_count = int(np.sum(weights > clip_weight))
        weights = np.minimum(weights, clip_weight)
    total, squared = float(weights.sum()), float(np.square(weights).sum())
    return {
        "n": len(reward), "ips": float(np.mean(weights * reward)),
        "snips": float(np.dot(weights, reward) / total) if total > 0 else None,
        "effective_sample_size": total * total / squared if squared > 0 else 0.0,
        "logged_overlap_fraction": float(np.mean(target > 0)),
        "mean_importance_weight": float(weights.mean()),
        "max_unclipped_importance_weight": unclipped_max,
        "clip_weight": clip_weight, "clipped_count": clipped_count,
        "full_action_support_verified": False,
        "interpretation": "offline estimator; no clinical efficacy conclusion",
    }


@dataclass(frozen=True)
class CQLConfig:
    n_features: int = 8
    n_actions: int = 4
    hidden_size: int = 128
    gamma: float = 0.99
    conservative_weight: float = 1.0
    learning_rate: float = 3e-4
    target_tau: float = 0.01
    seed: int = 42

    def __post_init__(self) -> None:
        if min(self.n_features, self.n_actions, self.hidden_size) < 1:
            raise ValueError("network dimensions must be positive")
        if not 0 <= self.gamma <= 1 or not 0 < self.target_tau <= 1:
            raise ValueError("gamma in [0,1], target_tau in (0,1] required")
        if self.conservative_weight < 0 or self.learning_rate <= 0:
            raise ValueError("nonnegative conservative_weight and positive learning_rate required")
        if not np.isfinite([self.gamma, self.target_tau, self.conservative_weight, self.learning_rate]).all():
            raise ValueError("CQL configuration must be finite")


class CQLAgent:
    """Discrete-action CQL(H) with a DQN target and constrained Bellman backup.

    The conservative term covers the full fixed action space. Safety masks are
    used for action selection and the next-state maximum; disallowed actions
    are never selected to exploit their predicted value.
    """

    def __init__(self, config: CQLConfig, device: str = "cpu") -> None:
        try:
            import torch
        except ImportError as exc:
            raise ImportError("CQL needs PyTorch; install the 'train' extra") from exc
        import copy
        self.torch, self.config = torch, config
        self.device = torch.device(device)
        torch.manual_seed(config.seed)
        self.q = torch.nn.Sequential(
            torch.nn.Linear(config.n_features, config.hidden_size), torch.nn.ReLU(),
            torch.nn.Linear(config.hidden_size, config.hidden_size), torch.nn.ReLU(),
            torch.nn.Linear(config.hidden_size, config.n_actions)).to(self.device)
        self.target = copy.deepcopy(self.q).eval()
        for parameter in self.target.parameters():
            parameter.requires_grad_(False)
        self.optimizer = torch.optim.AdamW(self.q.parameters(), lr=config.learning_rate)
        self.steps = 0

    def select_action(self, context: Sequence[float], safe_mask: Sequence[bool] | None = None) -> int | None:
        x = _context(context, self.config.n_features)
        safe = _mask(safe_mask, self.config.n_actions)
        if not safe.any():
            return None
        with self.torch.no_grad():
            values = self.q(self.torch.as_tensor(x, dtype=self.torch.float32, device=self.device)).cpu().numpy()
        return int(np.argmax(np.where(safe, values, -np.inf)))

    def train_batch(self, batch: dict[str, Any]) -> dict[str, float]:
        """Required arrays: states, actions, rewards, next_states, dones.

        Optional safe_masks and next_safe_masks must be boolean [B,A]. Every
        logged action must be allowed by safe_masks. A nonterminal next state
        without safe actions has zero continuation value (handoff terminal).
        """
        torch, cfg = self.torch, self.config
        states = np.asarray(batch["states"], dtype=np.float32)
        next_states = np.asarray(batch["next_states"], dtype=np.float32)
        actions = np.asarray(batch["actions"])
        rewards = np.asarray(batch["rewards"], dtype=np.float32)
        dones = np.asarray(batch["dones"])
        size = len(states)
        if size == 0 or states.shape != (size, cfg.n_features) or next_states.shape != states.shape:
            raise ValueError("states/next_states must be nonempty [B,n_features]")
        if actions.shape != (size,) or actions.dtype.kind not in "iu" or np.any((actions < 0) | (actions >= cfg.n_actions)):
            raise ValueError("actions must be integer [B] indices in range")
        if rewards.shape != (size,) or dones.shape != (size,) or dones.dtype.kind != "b":
            raise ValueError("rewards [B] and boolean dones [B] required")
        if not all(np.isfinite(x).all() for x in (states, next_states, rewards)):
            raise ValueError("training values must be finite")
        safe = np.asarray(batch.get("safe_masks", np.ones((size, cfg.n_actions), dtype=bool)))
        next_safe = np.asarray(batch.get("next_safe_masks", np.ones((size, cfg.n_actions), dtype=bool)))
        for masks in (safe, next_safe):
            if masks.shape != (size, cfg.n_actions) or masks.dtype.kind != "b":
                raise ValueError("safety masks must be boolean [B,n_actions]")
        if not safe[np.arange(size), actions].all():
            raise ValueError("logged action violates its safety mask")
        tensor = lambda x, dtype: torch.as_tensor(x, dtype=dtype, device=self.device)
        state_t, next_t = tensor(states, torch.float32), tensor(next_states, torch.float32)
        action_t, reward_t = tensor(actions, torch.int64), tensor(rewards, torch.float32)
        done_t, next_safe_t = tensor(dones, torch.bool), tensor(next_safe, torch.bool)
        values = self.q(state_t)
        logged_values = values.gather(1, action_t[:, None]).squeeze(1)
        with torch.no_grad():
            target_values = self.target(next_t).masked_fill(~next_safe_t, -torch.inf)
            any_allowed = next_safe_t.any(dim=1)
            future = torch.where(any_allowed, target_values.max(dim=1).values, torch.zeros_like(reward_t))
            bellman = reward_t + cfg.gamma * (~done_t).float() * future
        td_loss = torch.nn.functional.mse_loss(logged_values, bellman)
        conservative_loss = (torch.logsumexp(values, dim=1) - logged_values).mean()
        loss = td_loss + cfg.conservative_weight * conservative_loss
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q.parameters(), 1.0)
        self.optimizer.step()
        with torch.no_grad():
            for target_parameter, parameter in zip(self.target.parameters(), self.q.parameters()):
                target_parameter.lerp_(parameter, cfg.target_tau)
        self.steps += 1
        return {"loss": float(loss.detach()), "td_loss": float(td_loss.detach()),
                "conservative_loss": float(conservative_loss.detach()),
                "handoff_next_states": float((~next_safe_t.any(dim=1)).sum())}

    def save(self, path: str | Path) -> None:
        from dataclasses import asdict
        self.torch.save({"config": asdict(self.config), "q": self.q.state_dict(),
                         "target": self.target.state_dict(), "optimizer": self.optimizer.state_dict(),
                         "steps": self.steps, "evidence": "offline training; not clinically validated"}, path)

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "CQLAgent":
        import torch
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        result = cls(CQLConfig(**checkpoint["config"]), device=device)
        result.q.load_state_dict(checkpoint["q"])
        result.target.load_state_dict(checkpoint["target"])
        result.optimizer.load_state_dict(checkpoint["optimizer"])
        result.steps = checkpoint["steps"]
        return result

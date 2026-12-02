"""Generate -> gate candidates -> policy -> final gate. Research outputs require review."""
from __future__ import annotations
from dataclasses import asdict
from numbers import Integral
from .contracts import ACTION_IDS, UserState
from .m2_dialogue import DialogueGenerator
from .m3_content import ContentGenerator, validate_scene
from .m4_safety import SafetyGuard


class ResearchPipeline:
    def __init__(self, dialogue: DialogueGenerator | None = None, content: ContentGenerator | None = None, guard: SafetyGuard | None = None, policy=None):
        self.dialogue = dialogue or DialogueGenerator()
        self.content = content or ContentGenerator()
        self.guard = guard or SafetyGuard()
        self.policy = policy

    def run(self, state: UserState, user_text: str, role="empathic", history: tuple[str, ...] = ()) -> dict:
        base = {"schema_version": "1.0", "research_only": True, "review_required": True, "ready_for_delivery": False,
                "state_source": state.source, "backend": "local_llm" if self.dialogue.backend else "synthetic_template"}
        check = self.guard.check(user_text, state, history)
        if not check.allowed:
            return {**base, "status": "human_review", "reason_codes": list(check.reasons), "selected": None}
        pool, rejected = [], []
        try:
            dialogue_candidates = self.dialogue.candidates(state, user_text, role, history)
        except (ValueError, TypeError):
            return {**base, "status": "human_review", "reason_codes": ["invalid_dialogue_candidates"], "selected": None}
        for candidate in dialogue_candidates:
            try:
                scene = self.content.generate(state, candidate.action_id)
                validate_scene(scene)
                # This only checks text fields. Images and 3D assets need independent review.
                candidate_check = self.guard.check(candidate.text + "\n" + scene["mission"] + "\n" + scene["asset_prompt"], state)
                if not candidate_check.allowed:
                    rejected.append(candidate.action_id)
                    continue
                pool.append({"action_id": candidate.action_id, "dialogue": asdict(candidate), "scene": scene})
            except (ValueError, TypeError, KeyError):
                rejected.append(candidate.action_id)
        if not pool:
            return {**base, "status": "human_review", "reason_codes": ["no_valid_candidates"], "selected": None}
        if self.policy:
            mask = [any(c["action_id"] == action for c in pool) for action in ACTION_IDS]
            selected_action = self.policy(state.features(), mask)
            if isinstance(selected_action, bool) or not isinstance(selected_action, Integral) or selected_action not in range(len(ACTION_IDS)) or not mask[selected_action]:
                return {**base, "status": "human_review", "reason_codes": ["policy_abstained_or_invalid"], "selected": None}
            chosen = next(c for c in pool if c["action_id"] == ACTION_IDS[selected_action])
        else:
            # Explicit untrained fallback; no fabricated policy scores.
            preferred = "ground" if state.arousal >= 0.65 else "reflect"
            chosen = next((c for c in pool if c["action_id"] == preferred), pool[0])
        final = self.guard.check(chosen["dialogue"]["text"], state, history)
        if not final.allowed:
            return {**base, "status": "human_review", "reason_codes": ["final_gate_failed"], "selected": None}
        return {**base, "status": "candidate_for_review", "selected": chosen, "rejected_action_ids": rejected,
                "selection_method": "loaded_policy" if self.policy else "untrained_rule_fallback",
                "content_review": "text_schema_checked; visual_assets_and_unity_execution_unverified"}

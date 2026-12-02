import unittest

from gdtaid.contracts import DialogueCandidate, RiskLevel, SafetyDecision, UserState
from gdtaid.m2_dialogue import DialogueGenerator
from gdtaid.m3_content import ContentGenerator, validate_scene
from gdtaid.m4_safety import SafetyGuard
from gdtaid.pipeline import ResearchPipeline


STATE = UserState(arousal=0.7, negative_affect=0.3, engagement=0.8, confidence=0.9)


class SpyDialogue(DialogueGenerator):
    def __init__(self, candidate_text=None):
        super().__init__()
        self.calls = 0
        self.candidate_text = candidate_text

    def candidates(self, state, user_text, role="empathic", history=()):
        self.calls += 1
        if self.candidate_text is not None:
            return [DialogueCandidate(action, role, self.candidate_text) for action in ("reflect", "ground", "plan")]
        return super().candidates(state, user_text, role, history)


class PipelineTests(unittest.TestCase):
    def test_synthetic_output_always_requires_review(self):
        result = ResearchPipeline().run(STATE, "오늘 조금 긴장돼요")
        self.assertEqual(result["status"], "candidate_for_review")
        self.assertEqual(result["selected"]["action_id"], "ground")
        self.assertTrue(result["research_only"])
        self.assertTrue(result["review_required"])
        self.assertFalse(result["ready_for_delivery"])
        self.assertEqual(result["selection_method"], "untrained_rule_fallback")

    def test_high_risk_earlier_turn_blocks_before_generation(self):
        dialogue = SpyDialogue()
        result = ResearchPipeline(dialogue=dialogue).run(STATE, "지금은 괜찮아요", history=("죽고 싶어요",))
        self.assertEqual(result["status"], "human_review")
        self.assertIn("rule_risk_keyword", result["reason_codes"])
        self.assertIsNone(result["selected"])
        self.assertEqual(dialogue.calls, 0)

    def test_low_confidence_abstains_before_generation(self):
        dialogue = SpyDialogue()
        uncertain = UserState(0.5, 0.5, 0.5, 0.1)
        result = ResearchPipeline(dialogue=dialogue).run(uncertain, "게임 해볼게요")
        self.assertEqual(result["status"], "human_review")
        self.assertEqual(dialogue.calls, 0)

    def test_malformed_scene_is_never_delivered(self):
        class MalformedContent(ContentGenerator):
            def generate(self, state, action_id):
                return {"environment": "run-shell-command"}
        result = ResearchPipeline(content=MalformedContent()).run(STATE, "게임 해볼게요")
        self.assertEqual(result["status"], "human_review")
        self.assertIn("no_valid_candidates", result["reason_codes"])

    def test_policy_cannot_override_rejected_candidate_mask(self):
        class MixedDialogue(DialogueGenerator):
            def candidates(self, state, user_text, role="empathic", history=()):
                return [DialogueCandidate("reflect", role, "약을 끊어 보세요"),
                        DialogueCandidate("ground", role, "쉬어 가 볼까요?"),
                        DialogueCandidate("plan", role, "작은 활동을 골라볼까요?")]
        observed = []
        def policy(features, mask):
            observed.append(mask)
            return 0
        result = ResearchPipeline(dialogue=MixedDialogue(), policy=policy).run(STATE, "게임 해볼게요")
        self.assertEqual(observed, [[False, True, True]])
        self.assertEqual(result["status"], "human_review")
        self.assertIsNone(result["selected"])

    def test_final_text_gate_runs_after_policy_choice(self):
        class FinalGateGuard:
            def check(self, text, state=None, history=()):
                blocked = text == "final blocked"
                return SafetyDecision(not blocked, RiskLevel.REVIEW if blocked else RiskLevel.LOW,
                                      ("fixture_final_block",) if blocked else (), "test_fixture")
        result = ResearchPipeline(dialogue=SpyDialogue("final blocked"), guard=FinalGateGuard()).run(STATE, "게임 해볼게요")
        self.assertEqual(result["status"], "human_review")
        self.assertIn("final_gate_failed", result["reason_codes"])

    def test_invalid_policy_types_and_abstention_fail_closed(self):
        for value in [None, True, 1.0, -1, 99, "ground"]:
            with self.subTest(value=value):
                result = ResearchPipeline(policy=lambda features, mask, v=value: v).run(STATE, "게임 해볼게요")
                self.assertEqual(result["status"], "human_review")
                self.assertIsNone(result["selected"])

    def test_empty_dialogue_is_not_accepted_through_scene_text(self):
        result = ResearchPipeline(dialogue=SpyDialogue(" ")).run(STATE, "게임 해볼게요")
        self.assertEqual(result["status"], "human_review")
        self.assertIn("invalid_dialogue_candidates", result["reason_codes"])


class GuardAndSceneValidationTests(unittest.TestCase):
    def test_nonfinite_classifier_confidence_abstains(self):
        class BrokenClassifier:
            def predict(self, text):
                return RiskLevel.LOW, float("nan")
        self.assertFalse(SafetyGuard(classifier=BrokenClassifier()).check("fixture", STATE).allowed)

    def test_invalid_scene_types_and_execution_extensions_rejected(self):
        base = ContentGenerator().generate(STATE, "ground")
        for change in [{"duration_seconds": True}, {"duration_seconds": 301},
                       {"difficulty": float("nan")}, {"difficulty": True},
                       {"environment": "unknown"}, {"execute": "anything"},
                       {"mission": " "}, {"lighting": "strobe"}]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_scene({**base, **change})


if __name__ == "__main__":
    unittest.main()

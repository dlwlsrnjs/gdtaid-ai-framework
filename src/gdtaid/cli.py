from __future__ import annotations
import argparse
import json
from .contracts import UserState
from .data import write_json
from .m2_dialogue import DialogueGenerator, HuggingFaceBackend
from .m3_content import ContentGenerator
from .m4_safety import LocalRiskClassifier, SafetyGuard
from .pipeline import ResearchPipeline


def main():
    parser = argparse.ArgumentParser(description="Offline research pipeline; no clinical validation")
    parser.add_argument("command", choices=["demo", "infer"])
    parser.add_argument("--state", help="local JSON with calibrated state semantics")
    parser.add_argument("--biosignal-checkpoint")
    parser.add_argument("--biosignal-npz")
    parser.add_argument("--state-mapping")
    parser.add_argument("--text", default="오늘은 조금 긴장되지만 게임을 해 보고 싶어요.")
    parser.add_argument("--model", help="local HF causal language model directory")
    parser.add_argument("--adapter")
    parser.add_argument("--risk-classifier")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--role", default="empathic")
    parser.add_argument("--policy-file")
    parser.add_argument("--policy-type", choices=["linucb", "cql"], default="linucb")
    parser.add_argument("--max-policy-uncertainty", type=float, help="optional LinUCB width threshold; abstain above it")
    parser.add_argument("--output", default="artifacts/demo/result.json")
    args = parser.parse_args()
    if args.max_policy_uncertainty is not None and (not args.policy_file or args.policy_type != "linucb"):
        parser.error("uncertainty threshold requires a LinUCB checkpoint")
    biosignal_args = (args.biosignal_checkpoint, args.biosignal_npz, args.state_mapping)
    if any(biosignal_args) and (not all(biosignal_args) or args.state):
        parser.error("provide all three biosignal arguments or --state, exclusively")
    if args.command == "infer" and (not (args.state or all(biosignal_args)) or not args.model):
        parser.error("infer requires a state input and --model; no implicit synthetic fallback")
    if args.state:
        from pathlib import Path
        state = UserState(**json.loads(Path(args.state).read_text(encoding="utf-8")))
    elif all(biosignal_args):
        from .m1_adapter import predict_state
        state = predict_state(*biosignal_args, args.device)
    else:
        state = UserState(0.7, 0.35, 0.8, 0.9)
    backend = HuggingFaceBackend(args.model, args.adapter, args.device) if args.model else None
    classifier = LocalRiskClassifier(args.risk_classifier, args.device) if args.risk_classifier else None
    policy = None
    if args.policy_file:
        from .m5_policy import LinUCB, CQLAgent
        from .contracts import ACTION_IDS
        loaded = LinUCB.load(args.policy_file) if args.policy_type == "linucb" else CQLAgent.load(args.policy_file, args.device)
        features = loaded.n_features if args.policy_type == "linucb" else loaded.config.n_features
        actions = loaded.n_actions if args.policy_type == "linucb" else loaded.config.n_actions
        if features != len(state.features()) or actions != len(ACTION_IDS):
            parser.error("policy dimensions do not match the versioned state/action contract")
        if args.policy_type == "linucb":
            policy = lambda features, mask: loaded.select_action(features, mask, max_uncertainty=args.max_policy_uncertainty)
        else:
            policy = loaded.select_action
    result = ResearchPipeline(DialogueGenerator(backend), ContentGenerator(backend), SafetyGuard(classifier), policy).run(state, args.text, args.role)
    write_json(args.output, result)
    # Do not print clinical text or prompts to process logs.
    print(json.dumps({"status": result["status"], "review_required": True, "output_written": True}))


if __name__ == "__main__":
    main()

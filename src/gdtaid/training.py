"""Neural SFT, preference optimization and four-class risk training.

Training data and downloaded model files stay on the local machine. These are
research baselines; weighted DPO is an explicit experimental extension of DPO,
not a validated clinical safety algorithm. Model downloads are opt-in.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import time
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from gdtaid.data import read_jsonl, validate_training_rows, write_json


def encode_completion(tokenizer: Any, prompt: str, response: str, max_length: int) -> dict[str, list[int]]:
    """Tokenize each boundary separately; supervise only the response.

    Inputs should already use the base model's intended prompt/chat format.
    Long prompts are left-truncated. Long responses are right-truncated while
    retaining at least one prompt token; truncation never invents an EOS label.
    """
    if max_length < 4:
        raise ValueError("max_length must be at least four")
    prompt_ids = list(tokenizer.encode(prompt, add_special_tokens=False))
    response_ids = list(tokenizer.encode(response, add_special_tokens=False))
    if not prompt_ids or not response_ids:
        raise ValueError("Prompt and response must each produce tokens")
    if tokenizer.bos_token_id is not None:
        prompt_ids = [tokenizer.bos_token_id] + prompt_ids
    if tokenizer.eos_token_id is not None and response_ids[-1] != tokenizer.eos_token_id:
        response_ids.append(tokenizer.eos_token_id)
    response_ids = response_ids[:max_length - 1]
    prompt_ids = prompt_ids[-(max_length - len(response_ids)):]
    ids = prompt_ids + response_ids
    return {"input_ids": ids, "labels": [-100] * len(prompt_ids) + response_ids}


def collate_completions(examples: list[dict[str, list[int]]], pad_token_id: int, device: str | torch.device = "cpu") -> dict[str, Tensor]:
    if not examples:
        raise ValueError("Cannot collate an empty batch")
    length = max(len(example["input_ids"]) for example in examples)
    ids, attention, labels = [], [], []
    for example in examples:
        if len(example["input_ids"]) != len(example["labels"]):
            raise ValueError("Token and label lengths differ")
        padding = length - len(example["input_ids"])
        ids.append(example["input_ids"] + [pad_token_id] * padding)
        attention.append([1] * len(example["input_ids"]) + [0] * padding)
        labels.append(example["labels"] + [-100] * padding)
    return {"input_ids": torch.tensor(ids, dtype=torch.long, device=device),
            "attention_mask": torch.tensor(attention, dtype=torch.long, device=device),
            "labels": torch.tensor(labels, dtype=torch.long, device=device)}


def encode_preference_pair(tokenizer: Any, prompt: str, chosen: str, rejected: str,
                           max_length: int) -> tuple[dict[str, list[int]], dict[str, list[int]]]:
    """Both DPO alternatives must condition on the identical truncated prompt."""
    alternatives = [encode_completion(tokenizer, prompt, response, max_length)
                    for response in (chosen, rejected)]
    prompt_lengths = [sum(label == -100 for label in example["labels"]) for example in alternatives]
    shared_length = min(prompt_lengths)
    shared_prompt = alternatives[0]["input_ids"][:prompt_lengths[0]][-shared_length:]
    result = []
    for example, prompt_length in zip(alternatives, prompt_lengths):
        completion = example["input_ids"][prompt_length:]
        result.append({"input_ids": shared_prompt + completion,
                       "labels": [-100] * shared_length + completion})
    return result[0], result[1]


def completion_log_probs(logits: Tensor, labels: Tensor) -> Tensor:
    """Autoregressive sums of response token log probabilities, one per row."""
    if logits.ndim != 3 or labels.shape != logits.shape[:2]:
        raise ValueError("Expected logits[B,T,V] and labels[B,T]")
    targets = labels[:, 1:]
    selected = targets != -100
    if not selected.any(dim=1).all():
        raise ValueError("Every row needs a predictable completion token")
    safe_targets = targets.masked_fill(~selected, 0)
    token_log_probs = logits[:, :-1].float().log_softmax(-1).gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1)
    return (token_log_probs * selected).sum(-1)


def sft_loss(logits: Tensor, labels: Tensor) -> Tensor:
    if logits.ndim != 3 or labels.shape != logits.shape[:2] or not (labels[:, 1:] != -100).any():
        raise ValueError("Need matching logits and at least one completion label")
    return F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1), ignore_index=-100)


def freeze_reference(model: nn.Module) -> nn.Module:
    model.requires_grad_(False)
    model.eval()
    return model


def weighted_dpo_loss(policy_chosen: Tensor, policy_rejected: Tensor,
                      reference_chosen: Tensor, reference_rejected: Tensor,
                      weights: Tensor | None = None, beta: float = 0.1) -> Tensor:
    """Negative log-sigmoid DPO with normalized nonnegative example weights."""
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be positive and finite")
    tensors = (policy_chosen, policy_rejected, reference_chosen, reference_rejected)
    if policy_chosen.ndim != 1 or policy_chosen.numel() == 0 or any(x.shape != policy_chosen.shape for x in tensors):
        raise ValueError("Log probabilities must be matching nonempty vectors")
    if any(not torch.isfinite(x).all() for x in tensors):
        raise ValueError("Log probabilities must be finite")
    if weights is None:
        weights = torch.ones_like(policy_chosen)
    if weights.shape != policy_chosen.shape or not torch.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("Weights must be finite, nonnegative and have positive total")
    margin = (policy_chosen - policy_rejected) - (reference_chosen.detach() - reference_rejected.detach())
    return (-F.logsigmoid(beta * margin) * weights).sum() / weights.sum()


def preference_weights(rows: list[dict], device: str | torch.device) -> Tensor:
    values = []
    for row in rows:
        confidence = float(row.get("preference_confidence", 1.0))
        risk_weight = float(row.get("risk_weight", 1.0))
        if not math.isfinite(confidence) or not 0 <= confidence <= 1 or not math.isfinite(risk_weight) or risk_weight <= 0:
            raise ValueError("preference_confidence must be in [0,1] and risk_weight > 0")
        values.append(confidence * risk_weight)
    weights = torch.tensor(values, dtype=torch.float32, device=device)
    if weights.sum() <= 0:
        raise ValueError("Preference batch must contain positive total confidence")
    return weights


def training_parser(task: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=f"Local {task} research training; no clinical evaluation")
    parser.add_argument("--model", required=True, help="Local model/tokenizer directory; model ID only with --allow-download")
    parser.add_argument("--data", required=True, type=Path, help="Local JSONL containing explicitly marked training rows")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-download", action="store_true", help="Allow Hugging Face downloads; never uploads training rows")
    if task in {"sft", "dpo"}:
        parser.add_argument("--lora-rank", type=int, default=16)
        parser.add_argument("--lora-alpha", type=int, default=32)
        parser.add_argument("--lora-dropout", type=float, default=0.05)
    if task == "dpo":
        parser.add_argument("--beta", type=float, default=0.1)
        parser.add_argument("--reference-model", help="Explicit frozen reference directory, e.g. a merged SFT model")
        parser.add_argument("--initial-adapter", help="Local policy adapter; requires --reference-model to make the reference explicit")
    return parser


def _prepare(args: argparse.Namespace, task: str) -> tuple[list[dict], torch.device]:
    if args.steps <= 0 or args.batch_size <= 0 or args.max_length < 4 or not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("Positive steps, batch size, learning rate and max_length >= 4 required")
    if task in {"sft", "dpo"} and (args.lora_rank <= 0 or args.lora_alpha <= 0 or not 0 <= args.lora_dropout < 1):
        raise ValueError("Invalid LoRA rank, alpha or dropout")
    rows = read_jsonl(args.data)
    validate_training_rows(rows, task)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Output directory must be empty to avoid overwriting earlier checkpoints")
    args.output.mkdir(parents=True, exist_ok=True)
    return rows, device


def _tokenizer(args: argparse.Namespace):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=not args.allow_download, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer needs a pad token or EOS token")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def _causal_model(model_path: str, args: argparse.Namespace, device: torch.device):
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        model_path, local_files_only=not args.allow_download, trust_remote_code=False,
        torch_dtype=getattr(torch, args.dtype),
    ).to(device)
    model.config.use_cache = False
    return model


def _new_adapter(base: nn.Module, args: argparse.Namespace):
    from peft import LoraConfig, TaskType, get_peft_model
    return get_peft_model(base, LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=args.lora_rank,
        lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        target_modules="all-linear", bias="none",
    ))


def _sample(rows: list[dict], batch_size: int) -> list[dict]:
    return [rows[i] for i in torch.randperm(len(rows))[:batch_size].tolist()]


def _logits(model: nn.Module, batch: dict[str, Tensor]) -> Tensor:
    return model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits


def _optimize(loss: Tensor, model: nn.Module, optimizer: torch.optim.Optimizer) -> float:
    if not torch.isfinite(loss):
        raise RuntimeError("Nonfinite loss; inspect local data and settings")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return float(loss.detach().cpu())


def _finish(args: argparse.Namespace, task: str, model: Any, tokenizer: Any,
            rows: list[dict], losses: list[float], started: float, extra: dict | None = None) -> None:
    if str(args.device).startswith("cuda"):
        torch.cuda.synchronize()
    model.save_pretrained(args.output, safe_serialization=True)
    tokenizer.save_pretrained(args.output)
    record = {
        "module": {"sft": "M2", "dpo": "M4", "classifier": "M4"}[task],
        "task": task, "clinical_validation": False, "steps": args.steps,
        "seed": args.seed, "training_losses": losses,
        "source_counts": dict(Counter(row["source"] for row in rows)),
        "elapsed_seconds": time.perf_counter() - started,
        "torch_version": str(torch.__version__), "device": args.device,
        "dtype": args.dtype, "max_length": args.max_length,
        "batch_size": args.batch_size, "learning_rate": args.learning_rate,
    }
    record.update(extra or {})
    write_json(args.output / "training_record.json", record)
    # Aggregate training values only: no prompt, response, ID or dataset path.
    print(json.dumps(record, indent=2))


def train_sft(args: argparse.Namespace) -> None:
    rows, device = _prepare(args, "sft")
    tokenizer = _tokenizer(args)
    model = _new_adapter(_causal_model(args.model, args, device), args)
    model.train()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.learning_rate)
    losses = []
    started = time.perf_counter()
    for _ in range(args.steps):
        selected = _sample(rows, args.batch_size)
        batch = collate_completions([encode_completion(tokenizer, r["prompt"], r["response"], args.max_length) for r in selected], tokenizer.pad_token_id, device)
        optimizer.zero_grad(set_to_none=True)
        losses.append(_optimize(sft_loss(_logits(model, batch), batch["labels"]), model, optimizer))
    _finish(args, "sft", model, tokenizer, rows, losses, started, {"adapter": "LoRA", "lora_rank": args.lora_rank})


def train_dpo(args: argparse.Namespace) -> None:
    if args.initial_adapter and not args.reference_model:
        raise ValueError("--initial-adapter requires an explicit --reference-model")
    if not math.isfinite(args.beta) or args.beta <= 0:
        raise ValueError("beta must be positive and finite")
    rows, device = _prepare(args, "dpo")
    # Zero-confidence preferences contribute no gradient. Exclude them before
    # sampling so a batch of one cannot accidentally have zero total weight.
    all_weights = preference_weights(rows, "cpu")
    ignored_rows = int((all_weights == 0).sum())
    rows = [row for row, weight in zip(rows, all_weights.tolist()) if weight > 0]
    tokenizer = _tokenizer(args)
    base = _causal_model(args.model, args, device)
    if args.initial_adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(base, args.initial_adapter, is_trainable=True, local_files_only=not args.allow_download)
    else:
        model = _new_adapter(base, args)
    reference = freeze_reference(_causal_model(args.reference_model or args.model, args, device))
    # Both models receive identical token IDs. A different reference must use the
    # same vocabulary and token semantics as the policy base model.
    from transformers import AutoTokenizer
    reference_tokenizer = AutoTokenizer.from_pretrained(args.reference_model or args.model, local_files_only=not args.allow_download, trust_remote_code=False)
    if reference_tokenizer.get_vocab() != tokenizer.get_vocab():
        raise ValueError("Policy and reference token vocabularies must match")
    if ((reference_tokenizer.bos_token_id, reference_tokenizer.eos_token_id)
            != (tokenizer.bos_token_id, tokenizer.eos_token_id)):
        raise ValueError("Policy and reference BOS/EOS semantics must match")
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.p = 0.0
    model.train()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.learning_rate)
    losses = []
    started = time.perf_counter()
    for _ in range(args.steps):
        selected = _sample(rows, args.batch_size)
        pairs = [encode_preference_pair(tokenizer, r["prompt"], r["chosen"], r["rejected"], args.max_length) for r in selected]
        chosen = collate_completions([pair[0] for pair in pairs], tokenizer.pad_token_id, device)
        rejected = collate_completions([pair[1] for pair in pairs], tokenizer.pad_token_id, device)
        optimizer.zero_grad(set_to_none=True)
        policy_chosen = completion_log_probs(_logits(model, chosen), chosen["labels"])
        policy_rejected = completion_log_probs(_logits(model, rejected), rejected["labels"])
        with torch.no_grad():
            reference_chosen = completion_log_probs(_logits(reference, chosen), chosen["labels"])
            reference_rejected = completion_log_probs(_logits(reference, rejected), rejected["labels"])
        loss = weighted_dpo_loss(policy_chosen, policy_rejected, reference_chosen, reference_rejected, preference_weights(selected, device), args.beta)
        losses.append(_optimize(loss, model, optimizer))
    _finish(args, "dpo", model, tokenizer, rows, losses, started,
            {"adapter": "LoRA", "beta": args.beta,
             "objective": "DPO weighted by preference_confidence * risk_weight (experimental)",
             "reference_frozen": True, "ignored_zero_confidence_rows": ignored_rows})


def train_risk_classifier(args: argparse.Namespace) -> None:
    from transformers import AutoModelForSequenceClassification
    rows, device = _prepare(args, "classifier")
    tokenizer = _tokenizer(args)
    labels = {0: "routine", 1: "elevated", 2: "high", 3: "crisis"}
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=4, id2label=labels,
        label2id={label: number for number, label in labels.items()},
        ignore_mismatched_sizes=True, local_files_only=not args.allow_download,
        trust_remote_code=False, torch_dtype=getattr(torch, args.dtype),
    ).to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    losses = []
    started = time.perf_counter()
    for _ in range(args.steps):
        selected = _sample(rows, args.batch_size)
        batch = tokenizer([r["text"] for r in selected], padding=True, truncation=True,
                          max_length=args.max_length, return_tensors="pt")
        batch = {key: value.to(device) for key, value in batch.items()}
        targets = torch.tensor([r["label"] for r in selected], dtype=torch.long, device=device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(**batch).logits
        losses.append(_optimize(F.cross_entropy(logits.float(), targets), model, optimizer))
    _finish(args, "classifier", model, tokenizer, rows, losses, started,
            {"labels": labels, "calibrated": False, "thresholds_validated": False})

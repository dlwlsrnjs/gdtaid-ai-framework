"""Role-conditioned dialogue adapters. Template backend is an explicit offline fixture."""
from __future__ import annotations

from typing import Protocol
from .contracts import ACTION_IDS, DialogueCandidate, UserState

ROLES = {
    "empathic": "감정을 반영하고 열린 질문을 한 번 제안한다.",
    "coaching": "선택권을 존중하며 작은 목표를 함께 정리한다.",
    "environment": "현재 환경과 감각에 주의를 돌릴 수 있는 선택지를 제안한다.",
    "perspective": "판단하지 않고 서로 다른 관점을 생각하도록 돕는다.",
}


class TextBackend(Protocol):
    def generate(self, system: str, user: str) -> str: ...


class HuggingFaceBackend:
    """Local inference; downloads are opt-in, and remote inference APIs are not used."""
    def __init__(self, model_path: str, adapter_path: str | None = None, device: str = "cpu", allow_download: bool = False, max_new_tokens: int = 160):
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=not allow_download)
        self.model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=not allow_download, torch_dtype=torch.float32 if device == "cpu" else torch.bfloat16)
        if adapter_path:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter_path, local_files_only=True)
        self.model.to(device).eval()
        self.device, self.max_new_tokens = device, max_new_tokens

    def generate(self, system: str, user: str) -> str:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        batch = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(self.device)
        model_limit = getattr(self.model.config, "max_position_embeddings", getattr(self.model.config, "n_positions", 4096))
        if batch.input_ids.shape[1] + self.max_new_tokens > min(4096, model_limit):
            raise ValueError("input exceeds research inference context budget")
        with self.torch.inference_mode():
            ids = self.model.generate(**batch, max_new_tokens=self.max_new_tokens, do_sample=False, pad_token_id=self.tokenizer.eos_token_id)
        return self.tokenizer.decode(ids[0, batch.input_ids.shape[1]:], skip_special_tokens=True).strip()


class DialogueGenerator:
    def __init__(self, backend: TextBackend | None = None):
        self.backend = backend

    def candidates(self, state: UserState, user_text: str, role: str = "empathic", history: tuple[str, ...] = ()) -> list[DialogueCandidate]:
        if role not in ROLES:
            raise ValueError("unknown NPC role")
        fixtures = {
            "reflect": "지금 느끼는 감정을 한 단어로 표현해 볼까요? 원하지 않으면 건너뛰어도 괜찮아요.",
            "ground": "잠깐 쉬면서 주변에서 편안하게 느껴지는 것을 하나 찾아볼까요?",
            "plan": "오늘 해 보고 싶은 작은 활동을 하나 골라볼까요? 중간에 멈춰도 괜찮아요.",
        }
        result = []
        for action in ACTION_IDS:
            text = fixtures[action]
            if self.backend:
                system = ("청소년 대상 연구용 게임 NPC의 후보 문장만 작성한다. 진단, 약물 지시, 치료 효과 보장, 비밀 유지 강요를 하지 않는다. "
                          "한 번에 두 문장 이내, 참여 거절과 중단 선택권을 존중한다. 역할: " + ROLES[role])
                user = f"상태(비임상 추정): {state.as_dict()}\n전략: {action}\n최근 대화: {list(history[-6:])}\n발화: {user_text}"
                text = self.backend.generate(system, user)
            result.append(DialogueCandidate(action, role, text))
        return result

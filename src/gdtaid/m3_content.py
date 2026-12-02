"""Bounded scene specifications. Schema validity is not semantic or clinical approval."""
from __future__ import annotations
import json
import math
from .contracts import ACTION_IDS, UserState
from .m2_dialogue import TextBackend

SCENES = {"reflect": "forest", "ground": "ocean", "plan": "garden"}


def validate_scene(scene: dict) -> dict:
    fields = {"schema_version", "action_id", "environment", "duration_seconds", "difficulty", "lighting", "mission", "asset_prompt"}
    if not isinstance(scene, dict) or set(scene) != fields:
        raise ValueError("scene fields do not match v1 schema")
    if scene["schema_version"] != "1.0" or scene["action_id"] not in ACTION_IDS:
        raise ValueError("invalid scene version or action")
    if scene["environment"] not in {"forest", "ocean", "garden"} or scene["lighting"] not in {"soft_daylight", "warm_daylight"}:
        raise ValueError("environment or lighting not on allowlist")
    if type(scene["duration_seconds"]) is not int or not 30 <= scene["duration_seconds"] <= 300:
        raise ValueError("duration outside execution bounds")
    difficulty = scene["difficulty"]
    if isinstance(difficulty, bool) or not isinstance(difficulty, (int, float)) or not math.isfinite(difficulty) or not 0 <= difficulty <= 1:
        raise ValueError("difficulty must be in [0,1]")
    for key in ["mission", "asset_prompt"]:
        if not isinstance(scene[key], str) or not scene[key].strip() or not 1 <= len(scene[key]) <= 500:
            raise ValueError(f"{key} length invalid")
    return scene


class ContentGenerator:
    def __init__(self, backend: TextBackend | None = None):
        self.backend = backend

    def generate(self, state: UserState, action_id: str) -> dict:
        if action_id not in ACTION_IDS:
            raise ValueError("unknown action")
        scene = {
            "schema_version": "1.0", "action_id": action_id,
            "environment": SCENES[action_id], "duration_seconds": 90,
            "difficulty": round(0.2 + 0.4 * state.engagement * (1 - state.arousal), 3),
            "lighting": "soft_daylight",
            "mission": {"reflect": "천천히 걸으며 마음에 드는 색을 골라보세요.", "ground": "편안한 풍경을 살펴보고 쉬어갈 곳을 골라보세요.", "plan": "작은 정원에서 다음에 가 보고 싶은 장소를 골라보세요."}[action_id],
            "asset_prompt": f"stylized peaceful {SCENES[action_id]}, soft daylight, no people, no text",
        }
        if self.backend:
            raw = self.backend.generate("실행 코드 없이 JSON 객체 하나만 출력한다. 키, 허용 enum, 타입과 길이는 예시와 동일하게 유지한다. URL, 파일 경로, 개인정보, 폭력 이미지를 포함하지 않는다.",
                                        f"상태: {state.as_dict()}\n명세 예시: {json.dumps(scene, ensure_ascii=False)}")
            scene = json.loads(raw)
            if not isinstance(scene, dict) or scene.get("action_id") != action_id:
                raise ValueError("generated action ID mismatch")
        return validate_scene(scene)

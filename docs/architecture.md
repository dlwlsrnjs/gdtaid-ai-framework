# 시스템 구성과 코드 흐름

이 저장소는 다섯 연구 모듈을 공통 상태·행동 규격으로 연결합니다. 학습, 요청 처리, 이미지 생성, Unity 미리보기를 각각 명시적으로 실행하도록 구성했습니다. 전체 모델의 공동학습이나 임상 서비스 배포를 구현한 것으로 해석하지 않습니다.

![시스템 개요](assets/system_overview.jpg)

## 기본 모드와 로컬 모델 모드

| 항목 | 기본 `demo` | 선택적 로컬 모델 연결 |
| --- | --- | --- |
| 상태 | 코드에 정의된 합성 상태 | `--state` JSON 또는 M1 체크포인트·신호·라벨 매핑 |
| M2 대화 | 행동별 고정 예제 문장 | `--model`의 Hugging Face 모델, 선택적 `--adapter` |
| M3 장면 | 행동별 환경과 상태 조건 난도로 구성한 명세 | M2와 같은 로컬 LLM backend에 JSON 생성 요청 후 검증 |
| M4 점검 | 미검증 텍스트 규칙과 상태 신뢰도·결측 점검 | 기본 점검에 `--risk-classifier`의 4단계 분류기 추가 |
| M5 선택 | 각성도가 0.65 이상이면 `ground`, 아니면 `reflect` 우선; 없으면 첫 허용 후보 | `--policy-file`로 LinUCB/CQL 연결. LinUCB는 선택적 `--max-policy-uncertainty` 지원 |
| 산출물 | 연구자 검토용 JSON | 동일한 JSON 계약 사용. 자동 배포 승인으로 바뀌지 않음 |

기본 모드는 외부 모델 없이 코드 연결을 확인하기 위한 예제입니다. 로컬 모델 연결도 성능이 검증된 체크포인트를 자동으로 제공하지는 않습니다. 실제 실행 범위는 [검증 기록](validation.md)에 따릅니다.

## 공통 상태와 행동

[`contracts.py`](../src/gdtaid/contracts.py)의 `UserState`는 각성도(`arousal`), 부정 정서(`negative_affect`), 참여도(`engagement`), 신뢰도(`confidence`), 결측 비율(`missing_fraction`)을 유한한 0~1 값으로 받습니다. `source`와 `schema_version`도 검증합니다. 이 좌표의 임상적 의미와 시간 범위는 코드가 자동 결정하지 않습니다.

M5가 받는 문맥은 다음 6차원입니다.

```text
[1, arousal, negative_affect, engagement, confidence, missing_fraction]
```

세 행동은 `0=reflect`, `1=ground`, `2=plan`입니다. 이 인덱스는 M2 대화, M3 콘텐츠, M5 선택에서 공유합니다. 후보 점검을 통과한 행동만 `safe_mask`에서 true로 표시합니다. 여기서 true는 구현된 점검을 통과했다는 뜻이며 임상 안전성 판정이 아닙니다.

## 추론 호출 순서

1. [`cli.main()`](../src/gdtaid/cli.py)이 인수를 확인하고 상태를 구성합니다. `infer`는 모델과 실제 입력 경로를 요구하며 암묵적으로 합성 상태로 바꾸지 않습니다. 잘못된 JSON·상태 값·인수는 실행을 거부합니다.
2. 신호 입력을 선택하면 [`m1_adapter.predict_state()`](../src/gdtaid/m1_adapter.py)가 체크포인트를 읽고 한 개의 정렬된 윈도우 `[1,C,T]`를 추론합니다. 클래스 확률과 `[num_states,3]` 좌표표를 곱해 상태 좌표를 만듭니다. 좌표표에는 `label_definition`이 필요하며, 합성 라벨 매핑을 임상 데이터에 그대로 적용하지 않습니다.
3. CLI가 대화 backend, 선택적 위험분류기와 정책을 만들고 [`ResearchPipeline.run()`](../src/gdtaid/pipeline.py)을 호출합니다. M1은 이 함수 안에서 다시 학습하거나 호출되지 않습니다.
4. `SafetyGuard.check(user_text, state, history)`가 입력을 점검합니다. 위험 규칙, 낮은 상태 신뢰도 또는 높은 결측 비율로 검토가 필요하면 `human_review`를 반환합니다.
5. `DialogueGenerator.candidates()`가 세 행동의 대화 후보를 만듭니다. 역할은 `empathic/coaching/environment/perspective` 중 하나이며, 로컬 LLM에는 역할·상태·최근 이력이 프롬프트 조건으로 전달됩니다.
6. 각 후보마다 `ContentGenerator.generate(state, action_id)`가 장면 JSON을 생성하고 `validate_scene()`이 정확한 필드, enum, 길이와 숫자 범위를 검증합니다. 로컬 LLM 출력은 JSON 파싱과 검증을 거칩니다. JSON을 보장하는 constrained decoding을 구현한 것은 아닙니다.
7. 대화, 미션과 에셋 프롬프트를 합친 텍스트를 M4로 점검합니다. 유효한 후보만 남기며 후보가 없으면 `human_review`를 반환합니다.
8. 남은 행동을 마스크로 바꾸고 정책을 호출합니다. 정책 미연결 시 위 표의 기본 규칙을 사용합니다. 허용되지 않은 인덱스나 보류(`None`)는 `human_review`가 됩니다.
9. 선택된 대화와 이력을 최종 점검한 뒤 `candidate_for_review` JSON을 반환합니다. CLI는 이 결과를 로컬 파일에 저장하며 대화 원문을 프로세스 로그에 출력하지 않습니다.

## 결과와 실패 경로

| 결과 | 의미 |
| --- | --- |
| `candidate_for_review` | 구현된 텍스트·형식 점검을 통과한 후보. `selected.dialogue`와 `selected.scene` 포함 |
| `human_review` | 입력 게이트 실패, 유효 후보 없음, 정책 보류·잘못된 인덱스 또는 최종 점검 실패. `selected=null`과 사유 코드 포함 |
| 실행 오류 | 잘못된 CLI 인수, 입력 파일·JSON 형식 오류, 모델 로딩 실패 등. 항상 `human_review` JSON으로 변환되는 것은 아님 |

정상 후보에도 `research_only=true`, `review_required=true`, `ready_for_delivery=false`를 유지합니다. `backend`와 `selection_method`로 로컬 LLM 사용 여부와 정책/기본 규칙 선택을 확인할 수 있습니다.

## 학습과 추론의 연결

![코드 구성](assets/code_structure.jpg)

| 학습 진입점 | 학습 내용 | 이후 연결 |
| --- | --- | --- |
| `scripts.train_m1` | 복원 사전학습, 상태 지도학습 또는 공동 목적 | `--biosignal-checkpoint`와 별도 라벨 매핑 |
| `scripts.train_sft` | 응답 토큰만 대상으로 하는 LoRA/SFT | 기본 모델에 `--adapter` 연결 |
| `scripts.train_dpo` | 고정 참조모델 기반 LoRA DPO | 같은 기본 모델·토크나이저를 쓰는 정렬 어댑터 연결 |
| `scripts.train_risk_classifier` | 4단계 텍스트 분류 | `--risk-classifier` 연결 |
| `scripts.train_m5` | LinUCB 또는 이산 CQL | `--policy-file`과 `--policy-type` 연결 |
| `scripts.evaluate_policy` | 학습 없는 IPS/SNIPS 평가 | 분리된 로그에서 추정값과 진단 기록 저장 |

M1 복원만 학습한 체크포인트는 상태 분류 head의 지도학습을 완료한 모델이 아닙니다. SFT와 DPO는 어댑터 학습이며, 신청서에 제시된 전체 파라미터 학습이나 분산학습과 구분합니다. 네 역할의 프롬프트를 지원하지만 역할별 어댑터를 자동 전환하는 라우터는 없습니다. 학습기의 상세 입력과 손실은 [모델 문서](models.md)를 참고하세요.

## 이미지 생성과 Unity 연결

`scripts.generate_assets`는 장면의 `asset_prompt`를 받아 로컬 FLUX 가중치로 이미지를 추론하는 별도 명령입니다. 통합 요청마다 자동 실행하지 않으며, 조건 어댑터 학습은 포함하지 않습니다. M4는 텍스트를 점검하고 생성 이미지·3D 에셋의 시각적 안전성이나 임상 적합성을 검증하지 않습니다.

[`unity/GDTaidBridge.cs`](../unity/GDTaidBridge.cs)는 중첩 결과 JSON을 파싱해 검토 대기 상태로 보관하는 예제입니다. 호스트가 별도 검토를 확인한 뒤 이벤트를 받아 미리보기를 표시하도록 연결해야 합니다. 게임 엔진·NPC·LLMUnity 실행은 구현 예제만으로 완료되지 않으며, Unity 컴파일·런타임 검증도 남아 있습니다. [Unity 안내](../unity/README.md)를 따릅니다.

임상 데이터는 공개하지 않습니다. 참가자 분할, 원문·출력·가중치 관리와 공개 범위는 [데이터 정책](data_policy.md) 및 [데이터 스키마](data_schema.md)에 정리했습니다.

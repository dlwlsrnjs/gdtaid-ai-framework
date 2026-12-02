# 로컬 데이터 인터페이스

공개 예제는 `examples/synthetic/`에만 둡니다. 임상 원문은 저장소 밖 또는 Git에서 제외한 로컬 경로에 유지합니다. 여기의 필드 정의는 데이터 이용 승인이나 비식별 처리 완료를 뜻하지 않습니다.

## 공통 상태와 행동

`UserState`의 `arousal`, `negative_affect`, `engagement`, `confidence`, `missing_fraction`은 유한한 0~1 값입니다. `source`는 `synthetic`, `expert_annotated`, `model_prediction` 중 하나이며 `schema_version`은 `1.0`입니다. 각 좌표의 라벨 정의와 시간 범위는 별도 연구 프로토콜로 확정해야 합니다.

M5의 공통 문맥 순서는 `[1, arousal, negative_affect, engagement, confidence, missing_fraction]`이며 행동 인덱스는 `0=reflect`, `1=ground`, `2=plan`입니다. `configs/m5.json`은 이 6차원·3행동 규격입니다. 이 행동은 대화·콘텐츠 선택 전략이며 의료행위나 약물 지시가 아닙니다.

## M1 NPZ

| 키 | 형식 | 의미 |
| --- | --- | --- |
| `signals` | float `[N,C,T]` | 공통 시간축으로 정렬·리샘플링한 센서 윈도우. `T`는 patch_size의 양의 배수 |
| `observed_channels` | 선택적 bool `[N,C]` | 이용 가능한 센서만 true. 모두 결측인 윈도우는 거부 |
| `labels` | 지도학습 시 integer `[N]` | 0부터 num_states-1까지의 연구용 상태 라벨 |

관측 채널에는 NaN/Inf를 허용하지 않습니다. 결측 채널의 NaN은 마스크로 제외합니다. 기본 채널 수는 4입니다. 각 채널의 의미·단위·주파수·필터 설정은 로컬 데이터 사전에 기록하세요. 이 코드가 원시 장비 데이터를 자동 동기화하거나 HRV를 검증해 추출하지는 않습니다.

NPZ는 **학습 분할만** 따로 저장해야 합니다. M1 학습기는 사용자 식별자를 읽지 않으므로, 윈도우를 저장하기 전에 참가자 단위 분리를 수행해야 합니다. 단일 윈도우 통합 추론에는 `[1,C,T]`를 사용합니다.

## M2·M4 JSONL

각 행에 `subject_id`(가명), `source`(`synthetic`/`public`/`clinical_local`), `split`이 필요합니다. 학습기는 `split=train`만 받습니다. 분할 해시는 가명화나 개인정보 보호 기법이 아니며, 공개 데이터셋에 공식 분할이 있으면 이를 우선합니다.

| 작업 | 추가 필드 |
| --- | --- |
| LoRA SFT | `prompt`, `response`의 비어 있지 않은 문자열 |
| DPO | `prompt`, `chosen`, `rejected`; 선택적 `preference_confidence`(0~1), `risk_weight`(양수) |
| 위험 분류 | `text`, `label`(정수 0~3; 낮음·검토·고위험·긴급 순서) |

SFT/DPO의 prompt는 실제 추론에 쓰는 모델별 chat template과 동일한 형식으로 준비합니다. 학습기는 prompt를 마스킹하고 응답 토큰만 학습합니다. 두 DPO 응답은 같은 잘린 prompt를 공유합니다. 기본 DPO는 가중치 1이며, 비균일 위험·신뢰도 가중치는 검증이 필요한 실험적 확장입니다. 예제 분류 문장은 소프트웨어 테스트용이며 유효한 위기 탐지 학습 데이터가 아닙니다.

## M5 행동 로그 JSONL

| 키 | 형식 |
| --- | --- |
| `subject_id`, `source`, `split` | 위 공통 메타데이터. 학습은 train, 평가 명령은 validation/test |
| `context`, `next_context` | 길이 6의 유한 숫자 벡터 |
| `action` | 실제 기록된 정수 행동 인덱스 0~2 |
| `reward` | 유한 숫자. 정의·범위·관측 시점은 연구 프로토콜에 기록 |
| `propensity` | 행동 수집 당시 기록한 선택 확률, 0보다 크고 1 이하 |
| `done` | 실제 종료 여부 bool |
| `safe_mask`, `next_safe_mask` | 길이 3의 bool 목록 |

현재 상태의 기록 행동은 `safe_mask`에서 true여야 합니다. 다음 상태에 허용 행동이 없으면 CQL은 이후 가치를 0으로 처리해 보류 종료로 해석합니다. 결측 propensity를 임의의 값으로 채워 오프라인 평가하지 마세요. 단순 IPS/SNIPS는 장기 다회차 정책 효과 전체를 추정하는 방법이 아닙니다.

평가 명령은 제공된 학습·평가 파일의 참가자 중복을 차단합니다. 이 검사만으로 체크포인트가 실제로 어떤 데이터로 학습됐는지 증명되지는 않으므로 데이터 버전·분할 manifest와 모델의 학습 이력을 로컬에서 함께 관리해야 합니다.

## 출력

통합 JSON은 `selected.dialogue`와 `selected.scene`을 포함합니다. 파이프라인의 안전 게이트 실패 또는 유효 후보가 없는 경우 `selected=null`, `status=human_review`입니다. CLI 입력 JSON·상태 스키마 형식 오류는 예외로 실행을 거부하며 결과 파일이 생성되지 않을 수 있습니다. 정상적인 후보도 `ready_for_delivery=false`를 유지합니다. 학습 기록에는 손실·설정·시간 등 집계값만 저장하지만 체크포인트 자체에 학습 정보가 남을 수 있으므로 공개 범위는 별도 검토해야 합니다.

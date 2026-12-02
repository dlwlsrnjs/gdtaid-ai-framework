# 모델, 입출력과 학습 목적

이 문서는 현재 소스 코드에 구현된 기본선을 설명합니다. 공개 저장소에는 사전학습 모델 가중치, 임상 데이터 또는 임상 데이터로 학습한 체크포인트를 포함하지 않습니다. 소형 무작위 모델·합성 데이터의 실행 확인은 [검증 기록](validation.md)에 별도로 남겼습니다.

사람의 여러 센서 데이터가 AI 학습에 쓰이는 개념은 [Figure 0](model_figures.md#figure-0-human-multisensor-training-concept), 실제 신경망의 텐서 흐름·분기·학습 대상은 [Figure 1·2 및 논문용 영문 캡션](model_figures.md)에서 설명합니다. 시스템 배치도는 [시스템 문서](architecture.md)에서 확인합니다.

## 모델별 요약

| 파트 | 구조·구현 | 입력 | 출력 | 학습 목적·현재 상태 | 관련 문헌 |
| --- | --- | --- | --- | --- | --- |
| M1 | 다채널 시간 패치 Transformer. 표준 설정 85,162,787 파라미터 | 정렬된 `signals[B,C,T]`, 채널 관측 마스크, 선택적 품질 값 | 상태 logits·확률, embedding, 정규화 엔트로피, 복원 신호 | 마스킹된 관측 패치의 MSE + 선택적 상태 CE. 소형 합성 학습 확인; 표준 구조의 임상 학습 없음 | PhysioWave는 표현학습 연구 배경이며 동일 구조 재현 아님 |
| M2 | 로컬 Hugging Face causal LM와 선택적 LoRA | 역할, 공통 상태, 사용자 발화, 최근 이력, 행동 전략 | `reflect/ground/plan`별 대화 후보 | 응답 토큰만의 causal CE로 LoRA/SFT. 기본 실행은 고정 문장; 소형 무작위 모델 학습·연결 확인 | LoRA 직접 기본선; MindApt·persona RL은 설계 배경 |
| M3 | 상태 조건 명세 생성기, 선택적 로컬 LLM·FLUX 연결 | 공통 상태와 행동; 이미지 추론 시 검증된 `asset_prompt` | 범위를 제한한 장면 JSON; 별도 명령의 이미지 후보 | JSON 생성에는 별도 학습 손실 없음. FLUX는 로컬 추론 연결만 준비; 조건 어댑터 학습·이미지 실행 미검증 | Premier·GameGen-X는 조건 생성 배경이며 전체 재현 아님 |
| M4 정렬 | LoRA 정책과 고정 참조 causal LM | 동일 prompt의 chosen/rejected 쌍, 선택적 신뢰도·위험 가중치 | 정렬 어댑터와 학습 기록 | 가중 DPO 손실. 소형 합성 학습 확인; 안전성 개선 미검증 | DPO 직접 기본선, DPO Landscape는 튜닝 배경 |
| M4 분류·게이트 | 호환 HF encoder의 4단계 분류기 + 미검증 규칙 | 텍스트·이력, 상태 신뢰도·결측 | `LOW/REVIEW/HIGH/CRITICAL`, 허용 여부·사유 | 분류 CE. 소형 무작위 BERT 학습 확인; mDeBERTa 사전학습 가중치·임상 탐지율 미검증 | Safety Neurons는 배경; neuron patching 구현 아님 |
| M5 LinUCB | 행동별 선형 보상 모델과 신뢰구간 | 6차원 문맥과 3행동 마스크 | 행동 인덱스 또는 보류 | 관측 보상으로 행렬·벡터 누적 갱신. 합성 로그 학습·연결 확인 | LinUCB 직접 기본선 |
| M5 CQL | `6→128→128→3` MLP와 target network | 현재/다음 문맥, 기록 행동·보상·종료·행동 마스크 | 행동 가치와 허용 행동 선택 | TD MSE + 보수적 Q 정규화. 합성 로그 학습·연결 확인; 임상 정책 가치 미검증 | CQL 직접 기본선; UGR는 불확실성 고려의 배경 |

원문 링크와 방법별 차이는 [참고문헌](references.md) 및 [`references.bib`](../references.bib)에 있습니다. 관련 논문의 성능을 이 저장소의 성능으로 사용하지 않습니다.

## M1: 생체신호 표현과 상태 연결

![Figure 1. M1 BioTransformer](assets/figure1_bio_transformer.jpg)

Figure 1은 표준 gated 설정의 실제 신경망 구조를 나타냅니다. [SVG 원본](assets/figure1_bio_transformer.svg) · [영문 캡션과 코드 대응](model_figures.md#figure-1-m1-biotransformer)

[`BioTransformer`](../src/gdtaid/m1_biosignal.py)는 입력의 각 채널을 윈도우 단위로 정규화한 뒤 시간 패치로 나눕니다. 패치를 투영하고 채널·위치 embedding을 더해 Transformer encoder에 넣습니다. 관측되지 않은 채널은 attention key와 pooling 및 복원 손실에서 제외합니다. 관측 채널의 값은 유한해야 하며 모든 채널이 결측인 윈도우는 거부합니다.

| 설정 | 표준 `m1_85m.json` | 소형 `m1_tiny.json` |
| --- | --- | --- |
| 채널 수 / 상태 수 | 4 / 3 | 4 / 3 |
| 패치 길이 / 최대 패치 수 | 32 / 64 | 16 / 16 |
| hidden / heads / layers | 768 / 12 / 12 | 32 / 4 / 2 |
| FFN / dropout | 3072 / 0.1 | 64 / 0.0 |
| 기본 attention | gated | gated |
| 파라미터 수 | 85,162,787 | 19,059 |

attention 선택지는 `dense`, 품질 값으로 토큰을 줄이는 `gated`, attention에서 미래 패치와의 연결을 가리는 `directional`입니다. 윈도우 전체를 사용하는 정규화가 있으므로 `directional`만으로 스트리밍 인과성을 보장하지 않습니다. 채널 품질 값은 호출자가 제공하는 입력이며 모델이 자동 추정한 임상 신뢰도가 아닙니다. 원시 장비 동기화·리샘플링과 센서별 전처리는 외부에서 수행해야 합니다.

`scripts.train_m1`의 목적은 `pretrain`(마스킹 복원 MSE), `supervised`(상태 CE), `joint`(두 손실의 합)입니다. 복원 손실은 마스킹된 관측 패치에만 적용합니다. 상태 head는 별도 지도학습이 필요하며 복원 사전학습만으로 의미 있는 상태 라벨을 얻었다고 가정하지 않습니다.

[`predict_state()`](../src/gdtaid/m1_adapter.py)는 클래스 확률 `p`와 외부의 `class_coordinates[num_states,3]`를 곱해 세 상태 좌표를 만듭니다. `confidence=1−정규화 엔트로피`는 보정되지 않은 기본 점수입니다. 임상 상태 해석에는 라벨 정의·좌표 매핑·보정 검증이 필요합니다.

## M2: 대화 모델과 LoRA/SFT

![Figure 2. LoRA SFT, DPO and discrete CQL](assets/figure2_alignment_policy.jpg)

Figure 2는 M2 LoRA/SFT, M4 DPO·선택적 위험분류기 및 M5 CQL을 함께 보여줍니다. 하나의 공동학습 신경망을 뜻하지 않습니다. [SVG 원본](assets/figure2_alignment_policy.svg) · [영문 캡션과 코드 대응](model_figures.md#figure-2-adaptation-alignment-and-policy-learning)

[`DialogueGenerator`](../src/gdtaid/m2_dialogue.py)는 `empathic`, `coaching`, `environment`, `perspective` 네 역할을 지원합니다. 각 역할 아래에서 세 행동 전략의 문장을 생성합니다. 역할은 프롬프트 조건이며, 역할별 학습 어댑터 네 개가 함께 배포되거나 자동 선택되는 구조는 아닙니다.

`HuggingFaceBackend`는 로컬 causal LM와 선택적 어댑터를 읽고 모델의 chat template으로 생성합니다. `Qwen3`와 `Llama-3.1`은 계획 설정에 기재된 후보이며 실제 사전학습 가중치 실행을 이번 소형 검증과 동일시하지 않습니다. CLI의 `--model`과 `--adapter`를 명시적으로 지정합니다.

`scripts.train_sft`는 `prompt/response` JSONL을 읽고 prompt·padding의 label을 `-100`으로 가립니다. 다음 토큰 예측 CE는 response에만 적용합니다. 기본 LoRA 설정은 rank 16, alpha 32이며 호환 선형 계층을 대상으로 합니다. 학습용 prompt는 추론 모델과 같은 chat format으로 준비해야 합니다.

## M3: 명세 생성과 이미지 추론

[`ContentGenerator`](../src/gdtaid/m3_content.py)의 기본 경로는 행동에 따라 `forest/ocean/garden`을 고르고 상태로 난도를 계산합니다. 로컬 LLM을 연결하면 예시 명세와 상태를 조건으로 JSON을 요청합니다. 키, 행동 ID, 허용 환경·조명, 30~300초의 길이, 0~1의 난도 및 문자열 길이를 검증합니다.

이 검증은 출력 형식과 수치 범위를 확인합니다. 콘텐츠의 의미적 정합성이나 치료 적합성은 별도 평가 대상입니다. LLM JSON 생성 자체를 학습하는 파이프라인이나 Premier의 preference adapter는 포함하지 않습니다.

`scripts.generate_assets`는 로컬 FLUX 가중치와 선택적 기존 LoRA로 이미지 후보를 만드는 별도 추론 명령입니다. 이미지용 의존성은 `python -m pip install -e '.[images]'`로 설치합니다. 공개 모델의 접근 권한·이용 조건은 별도로 확인해야 하며, 이 코드가 해당 권한을 제공하지 않습니다.

## M4: 선호 학습과 실행 점검

[`training.py`](../src/gdtaid/training.py)의 DPO는 정책과 참조모델의 응답 로그확률 합을 비교합니다.

```text
margin = (log π(chosen) − log π(rejected))
       − (log π_ref(chosen) − log π_ref(rejected))
loss = weighted_mean(−log sigmoid(beta × margin))
```

참조모델은 gradient를 끄고 평가 모드로 고정합니다. chosen/rejected는 동일하게 잘린 prompt를 공유하며 response 토큰만 합산합니다. 기본 가중치는 1입니다. 선택적 `preference_confidence × risk_weight`는 이 과제용 실험적 확장이며, 선호 신뢰도 0인 행은 학습에서 제외합니다. 정책·참조 토크나이저의 어휘와 BOS/EOS가 일치해야 합니다.

DPO는 모델 학습 방법이고 [`SafetyGuard`](../src/gdtaid/m4_safety.py)는 실행 점검기입니다. DPO를 학습했다고 위험 응답이 자동 차단되는 것은 아닙니다. 추론에 정렬 어댑터를 연결한 뒤 별도 안전성 평가가 필요합니다.

`scripts.train_risk_classifier`는 mDeBERTa 또는 호환 encoder를 4단계 CE로 학습합니다. 실행 점검은 규칙과 분류 결과 중 더 높은 위험 수준을 사용합니다. 분류 신뢰도가 낮거나 분류기 입력이 512토큰을 넘으면 검토 수준으로 처리합니다. 규칙의 키워드와 임계값은 검증된 임상 기준이 아닙니다. M4는 이미지·음성·3D 에셋을 분석하지 않습니다.

## M5: 정책 선택과 로그 평가

LinUCB는 행동별 `A`와 `b`를 누적하고 `추정 평균 + alpha × 구간 폭`으로 점수를 계산합니다. 먼저 허용 행동 마스크를 적용하며 허용 행동이 없으면 보류합니다. 선택적 구간 폭 임계값을 넘을 때도 보류할 수 있습니다. 이 폭은 선형 모델의 통계량이며 M1의 엔트로피 신뢰도나 임상 위험 확률과 다릅니다.

CQL은 다음 목표를 사용합니다.

```text
target = reward + gamma × (1−done) × max_allowed Q_target(next_state)
loss = MSE(Q(state, logged_action), target)
     + conservative_weight × mean(logsumexp(Q(state, all_actions))
                                  − Q(state, logged_action))
```

다음 상태에 허용 행동이 없으면 이후 가치를 0으로 처리합니다. 보수적 정규화는 고정된 전체 행동 공간에 적용하고, 실제 선택과 target 최대값에는 마스크를 적용합니다. 현재 구현은 CQL에 별도의 ensemble 불확실성 추정을 추가하지 않았습니다.

`scripts.evaluate_policy`는 학습·평가 파일의 가명 참가자 중복을 확인하고 실제 기록 확률로 IPS/SNIPS, 로그상 겹침, 유효 표본수와 가중치 진단을 계산합니다. 이는 단일 기록 행동의 보상 추정 기본선이며, 전체 행동 지원이나 장기 치료 효과를 입증하지 않습니다. 결측 propensity를 임의로 채우지 않습니다.

## 구현·검증 범위

모든 학습 진입점은 단일 프로세스 기본선입니다. 4GPU DDP/FSDP/ZeRO-3, 전체 파라미터 14B 학습, 상담 보상모델·내담자 시뮬레이터·다회차 PPO/GRPO, FLUX 조건 어댑터 학습과 원 논문 전체 재현은 포함하지 않습니다. 임상 데이터 학습·임계값 보정·H100 성능·Unity 실행은 별도 검증이 필요합니다.

파트별 실행 명령은 [README](../README.md), 파일 형식은 [데이터 스키마](data_schema.md), 비공개 자료 취급은 [데이터 정책](data_policy.md)을 참고하세요.

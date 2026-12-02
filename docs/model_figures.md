# 센서 학습 개념도·AI 모델 구조 Figure와 논문용 캡션

**Figure 0은 개념 이미지**, **Figure 1·2는 실제 모델 구조 이미지**입니다. Figure 0은 사람에게 부착한 여러 센서와 파형이 Transformer 학습으로 연결되는 개념을 보여줍니다. Figure 1·2는 현재 코드의 텐서 입력·학습 가능한 계층·고정 계층·손실함수를 설명합니다. 영문 레이블의 JPG와 확대·편집용 벡터 SVG를 함께 제공하며 모두 새로 작성했습니다. 출판된 논문 Figure를 복사하거나 그 논문의 실험 결과를 본 코드의 성능으로 표시한 자료가 아닙니다.

| Figure | JPG | 벡터 SVG | 생성 소스 |
| --- | --- | --- | --- |
| 0. Human multisensor training concept | [JPG](assets/figure0_human_sensor_training.jpg) | [SVG](assets/figure0_human_sensor_training.svg) | [`draw_sensor_figure.py`](../scripts/draw_sensor_figure.py) |
| 1. M1 BioTransformer | [JPG](assets/figure1_bio_transformer.jpg) | [SVG](assets/figure1_bio_transformer.svg) | [`draw_m1_figure.py`](../scripts/draw_m1_figure.py) |
| 2. Adaptation, alignment and policy learning | [JPG](assets/figure2_alignment_policy.jpg) | [SVG](assets/figure2_alignment_policy.svg) | [`draw_alignment_figure.py`](../scripts/draw_alignment_figure.py) |

## Figure 0. Human multisensor training concept

![Figure 0. Conceptual illustration of human multisensor data for AI training](assets/figure0_human_sensor_training.jpg)

**English caption**

**Figure 0. Conceptual illustration of multisensor physiological data for offline AI training.** A generic instrumented participant is shown with chest ECG electrodes, a thoracic respiration belt, an upper-arm blood-pressure cuff, and a wrist EDA/GSR sensor. Color-matched illustrative waveforms represent the four physiological input channels, which are aligned, resampled, and organized into multimodal windows before BioTransformer training. The model supports masked reconstruction and optional labeled-state classification objectives. The human illustration is schematic and all plotted traces are procedurally generated examples, not clinical measurements. De-identified clinical signals are not distributed with the public repository; public examples are synthetic. This concept illustration does not depict a real patient, real-time diagnosis, completed clinical data collection, or validated treatment efficacy.

이 그림은 **사람→여러 센서 신호→Transformer 학습**을 설명하는 개념 이미지입니다. 센서별 신호 획득·타임스탬프 정렬·리샘플링·라벨 정의·기관의 데이터 이용 절차는 별도 연구 과정입니다. 학습 코드가 원시 센서 장비를 직접 제어하거나 외부 전처리를 자동 수행하지 않습니다. 모델 내부의 정규화와 결측 마스크 처리는 Figure 1과 [모델 문서](models.md)에 대응합니다. 비식별 처리 완료나 심의·반출 승인을 이미 확보했다는 증빙으로 사용할 수 없습니다.

## Figure 1. M1 BioTransformer

![Figure 1. Implemented M1 BioTransformer architecture](assets/figure1_bio_transformer.jpg)

**English caption**

**Figure 1. Architecture of the implemented M1 BioTransformer baseline.** Aligned multichannel signals are normalized per channel and divided into temporal patches. In the standard configuration, four channels use patches of 32 samples, a hidden dimension of 768, and at most 64 patches per channel. Projected patch or mask-token representations pass through a quality gate, receive channel and position embeddings, and enter 12 pre-norm Transformer encoder blocks with 12 attention heads and a 3,072-dimensional feed-forward layer. An observed-channel mask excludes missing sensors from attention keys and pooling. Token-wise reconstruction and pooled state-classification heads support masked reconstruction MSE and optional classification cross-entropy. State probabilities can be mapped to externally defined semantic coordinates; normalized entropy provides an uncalibrated uncertainty score. The standard model contains 85,162,787 parameters. The figure describes the implemented architecture and does not report clinical performance or completed training of the standard model.

**코드 대응**

| 그림의 요소 | 실제 구현 |
| --- | --- |
| Signal input and patching | [`BioTransformer.forward()`](../src/gdtaid/m1_biosignal.py)의 `[B,C,T]` 입력, 윈도우별 정규화, `unfold` 패치 |
| Quality gate and embeddings | `quality_gate`, `channel_embedding`, `position_embedding`, `mask_token` |
| Encoder and missing-channel mask | `TransformerEncoderLayer(norm_first=True)`, `src_key_padding_mask`, 최종 LayerNorm |
| Reconstruction head | 공유 선형 head의 패치 복원. 손실은 마스킹된 관측 패치의 정규화 값에만 적용 |
| State head | 관측 토큰 평균 pooling, 상태 logits·softmax와 정규화 엔트로피 |
| Semantic state mapping | [`m1_adapter.py`](../src/gdtaid/m1_adapter.py)의 클래스 확률 × 외부 `class_coordinates` |
| Standard dimensions | [`configs/m1_85m.json`](../configs/m1_85m.json) |

기본 Figure는 `gated` 설정입니다. `dense`와 미래 패치 접근을 제한하는 `directional`은 코드의 선택 설정입니다. 채널 품질은 외부 입력이며 자동으로 추정한 생리학적 신뢰도가 아닙니다. 상태 좌표도 명시적인 라벨 정의와 매핑이 필요합니다. 복원 사전학습만 수행한 경우 상태 분류 head의 지도학습이 완료된 것으로 해석하지 않습니다.

## Figure 2. Adaptation, alignment and policy learning

![Figure 2. Implemented LoRA SFT, frozen-reference DPO and discrete CQL](assets/figure2_alignment_policy.jpg)

**English caption**

**Figure 2. Implemented adaptation, alignment, and offline policy-learning components.** LoRA adapts a frozen causal language model through trainable rank-16 low-rank matrices, with scaling alpha/r and alpha=32. Supervised fine-tuning masks prompt and padding labels and applies causal cross-entropy only to completion tokens. Preference optimization compares chosen and rejected completion log-probabilities under the LoRA policy and a separate frozen reference model; optional preference-confidence and risk weights scale the DPO objective. The discrete CQL component maps a six-dimensional state context through two 128-unit ReLU layers to three action values, using a frozen target network for masked Bellman targets and a conservative log-sum-exp regularizer. A separate optional four-class text-risk encoder complements the runtime rule baseline. These components are trained through separate entry points and do not form a jointly trained end-to-end network. The figure depicts code structure, without claiming clinical safety, efficacy, or full reproduction of the cited studies.

**코드 대응**

| 그림의 요소 | 실제 구현 |
| --- | --- |
| Frozen base + trainable low-rank matrices | [`training._new_adapter()`](../src/gdtaid/training.py)의 PEFT LoRA. 기본 `r=16`, `alpha=32`, `target_modules="all-linear"` |
| Completion-only SFT | `encode_completion()`, `sft_loss()`, `train_sft()`와 [`scripts/train_sft.py`](../scripts/train_sft.py) |
| Frozen-reference preference learning | `freeze_reference()`, `encode_preference_pair()`, `weighted_dpo_loss()`, `train_dpo()` |
| Six-dimensional policy input | `[1, arousal, negative_affect, engagement, confidence, missing_fraction]` |
| Three action outputs | `0=reflect`, `1=ground`, `2=plan`. 모듈 공통 행동 인덱스 |
| Discrete Q network and target | [`CQLAgent`](../src/gdtaid/m5_policy.py)의 `6→128→128→3` MLP, target network 및 soft update |
| CQL objective and masks | 기록 행동의 TD MSE + `logsumexp(Q)−Q(logged action)`; 선택·target 최대값에 허용 행동 마스크 적용 |
| Optional text-risk classifier | `train_risk_classifier()`와 [`LocalRiskClassifier`](../src/gdtaid/m4_safety.py)의 4단계 분류 경로 |

LoRA는 코드에서 호환되는 선형 계층을 대상으로 하며 특정 query/value projection에만 제한하지 않습니다. SFT 기본 dropout은 0.05이며 DPO 학습에서는 정책의 dropout을 끕니다. DPO 가중치의 비균일 설정은 과제용 실험적 확장입니다. CQL target은 optimizer로 직접 갱신하지 않고 정책 Q network에서 soft update합니다. CQL에는 별도의 ensemble 불확실성 추정이 없습니다. LinUCB는 CQL의 대안이며, 신경망이 아닌 선형 모델이라 이 MLP 구조와 구분합니다.

## 선행연구와의 차이

| 선행연구 | 이 Figure와 현재 코드의 범위 |
| --- | --- |
| PhysioWave | Figure 1에는 학습형 wavelet 전단이나 PhysioWave의 전용 모달리티 분기·가중 융합을 그리지 않았습니다. 실제 구현은 시간 패치 Transformer 기본선입니다. |
| MindApt / persona RL | Figure 2의 LoRA/SFT는 대화 모델을 조정하는 기본선입니다. 내담자 시뮬레이터·상담 보상모델·다회차 PPO/GRPO의 완료를 표현하지 않습니다. |
| Premier / GameGen-X | M3는 명세 JSON과 선택적 로컬 이미지 추론 연결입니다. 새로운 preference adapter, 학습형 사용자 embedding, 생성 비디오 모델을 그리거나 구현했다고 주장하지 않습니다. |
| Safety Neurons | 선택적 텍스트 분류기는 별도 경로입니다. safety-neuron 탐색이나 activation patching을 수행하는 그림이 아닙니다. |
| DPO / CQL / LoRA | 해당 기본 알고리즘을 코드의 범위에서 구현했습니다. 모델 크기·학습 데이터·평가 조건은 외부 논문의 설정과 같다고 가정하지 않습니다. |
| UGR | M5 CQL·LinUCB는 UGR의 생성 추천·난도 가중 최적화·명시적 신뢰도 정렬 모델과 구분합니다. |

서지정보와 확인한 원문은 [참고문헌](references.md)에 있습니다. 논문·학위논문에 사용할 때는 구현 버전과 실험 조건을 함께 밝히고, 합성 데이터 실행 확인을 임상 성능으로 기재하지 않습니다. 실제 수행한 검증은 [검증 기록](validation.md), 모듈별 입력·손실은 [모델 문서](models.md)에 정리했습니다.

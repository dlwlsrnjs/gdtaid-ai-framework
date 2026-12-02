# gDTaid AI Research Framework

생체신호 상태인식, 상태 조건 대화·콘텐츠 생성, 안전정렬, 개인화 정책을 분리하고 공통 인터페이스로 연결한 **연구용 기본선 코드**입니다. 신청서의 M1–M5 구성을 기준으로 작성했습니다.

[빠른 실행](#빠른-실행) · [센서 학습 개념도·모델 Figure](docs/model_figures.md) · [시스템·코드 흐름](docs/architecture.md) · [모델별 입출력·학습](docs/models.md) · [데이터 형식](docs/data_schema.md) · [실행 검증](docs/validation.md) · [개발 현황 문안](docs/development_status_ko.md)

**임상 유래 생체신호·치료 대화·행동 로그는 개인정보 및 민감정보 보호를 위해 공개하지 않습니다.** 이 저장소에는 코드, 설정, 스키마와 직접 만든 합성 예제만 포함합니다. 실제 임상 데이터와 기존 임상 학습 체크포인트는 제공받지 않았습니다.

현재 제공하는 것은 실행 가능한 기본선과 학습 진입점입니다. 대형 모델의 임상 데이터 학습, 임상적 유효성, H100 성능 및 Unity 실행 완료를 의미하지 않습니다. [실제로 실행한 검증](docs/validation.md), [신청서용 개발 현황 문안](docs/development_status_ko.md), [데이터 정책](docs/data_policy.md)을 함께 확인하세요.

## 개념 이미지: 사람의 다중 센서 데이터로 AI 학습

![Figure 0. Conceptual illustration of human multisensor data used for offline AI training](docs/assets/figure0_human_sensor_training.jpg)

**Figure 0. 다중 생체신호 기반 AI 학습 개념도.** 사람의 흉부 ECG 전극, 호흡 벨트, 상완 혈압 커프와 손목 EDA 센서에서 얻는 여러 신호를 모아 Transformer를 학습하는 개념을 보여줍니다. 사람은 일반화한 도식이며 파형은 실제 측정값이 아닌 예시입니다. 임상 데이터는 공개하지 않고 공개 예제는 합성 데이터만 제공합니다. [벡터 SVG](docs/assets/figure0_human_sensor_training.svg) · [영문 캡션](docs/model_figures.md#figure-0-human-multisensor-training-concept)

## 모델 구조 이미지: 실제 구현 신경망

![Figure 1. Implemented M1 BioTransformer neural architecture](docs/assets/figure1_bio_transformer.jpg)

**Figure 1. M1 BioTransformer.** 실제 코드의 다채널 시간 패치 입력, 품질 게이트·관측 마스크, **12개 Transformer 층(hidden 768, 12 heads, FFN 3072)**과 복원·상태 분류 head를 나타냅니다. 표준 설정은 **85,162,787 파라미터**입니다. PhysioWave의 wavelet 구조를 복제한 그림이 아니며, 구조의 규모가 학습 완료나 임상 성능을 뜻하지 않습니다. [벡터 SVG](docs/assets/figure1_bio_transformer.svg) · [논문용 영문 캡션](docs/model_figures.md#figure-1-m1-biotransformer)

![Figure 2. Implemented LoRA SFT, frozen-reference DPO and discrete CQL architectures](docs/assets/figure2_alignment_policy.jpg)

**Figure 2. M2·M4·M5 학습 구조.** 고정 기본 모델과 rank-16 저랭크 행렬을 사용하는 LoRA/SFT, 고정 참조모델 DPO, **6→128→128→3** 이산 CQL 및 별도 선택적 위험분류기의 구조입니다. 각 학습은 독립된 진입점에서 실행합니다. 두 Figure는 현재 소스에서 새로 작성한 도식이며 출판된 논문 Figure나 임상 성능 결과를 재사용한 것이 아닙니다. [벡터 SVG](docs/assets/figure2_alignment_policy.svg) · [논문용 영문 캡션](docs/model_figures.md#figure-2-adaptation-alignment-and-policy-learning)

## 모듈별 구현

| 파트 | 코드 | 구현 내용 |
| --- | --- | --- |
| M1 상태인식 | `src/gdtaid/m1_biosignal.py` | 다채널 시계열 패치 Transformer, 채널 결측 마스크·품질 게이트, dense/gated/directional 설정, 마스킹 복원 및 상태 분류. 표준 설정 **85,162,787 파라미터**, 실행 확인용 소형 설정 별도 제공 |
| M2 대화 | `src/gdtaid/m2_dialogue.py`, `training.py` | 4개 역할의 상태·이력 조건 입력, 로컬 Hugging Face 모델·LoRA 어댑터 연결, completion-only LoRA/SFT 학습 |
| M3 콘텐츠 | `src/gdtaid/m3_content.py` | 상태 조건 JSON 콘텐츠 명세, 실행 범위·enum 검증, 로컬 LLM 연결, 선택적 로컬 FLUX 이미지 추론, Unity 미리보기 브리지 |
| M4 안전정렬 | `src/gdtaid/m4_safety.py`, `training.py` | 참조모델을 고정하는 DPO, 선호 신뢰도·위험 가중치 실험, 4단계 텍스트 위험분류 학습, 입력·후보·최종 출력 게이트 |
| M5 정책 | `src/gdtaid/m5_policy.py` | LinUCB, 이산 CQL, 안전 행동 마스크, LinUCB의 선택적 불확실성 임계값에 따른 보류, 기록 확률 기반 IPS/SNIPS·유효 표본수 평가 |
| 통합 | `src/gdtaid/contracts.py`, `m1_adapter.py`, `pipeline.py`, `cli.py` | 버전이 있는 공통 상태·행동 규격, M1 체크포인트→상태 연결, 후보 생성→검증→정책 선택→최종 검증 |

## 한 번의 요청이 처리되는 순서

![M1–M5 시스템 구성과 연구자 검토까지의 데이터 흐름](docs/assets/system_overview.jpg)

1. **입력:** CLI가 사용자 발화와 상태 JSON을 읽습니다. 생체신호를 사용할 때는 정렬된 NPZ, M1 체크포인트와 라벨 매핑을 함께 읽습니다.
2. **상태:** M1 클래스 확률을 명시적으로 정의한 `arousal / negative_affect / engagement` 좌표로 변환합니다. 상태 JSON을 제공하면 이 단계를 건너뜁니다.
3. **입력 점검:** M4가 발화·대화 이력과 상태 신뢰도·결측 비율을 확인합니다. 검토가 필요하면 생성을 진행하지 않습니다.
4. **대화·콘텐츠:** M2가 세 행동별 대화 후보를 만들고, 각 후보에 대해 M3가 대응하는 장면 JSON을 만듭니다. 기본 모드는 고정 문장·명세이며 로컬 LLM 연결은 선택 사항입니다.
5. **후보 점검:** 장면의 키·enum·범위를 검증하고, 대화·미션·에셋 프롬프트의 텍스트를 M4로 점검합니다.
6. **정책 선택:** 남은 후보를 행동 마스크로 바꾼 뒤 M5의 LinUCB/CQL 또는 명시적인 기본 규칙으로 하나를 고릅니다.
7. **최종 점검:** 선택된 대화와 이력을 다시 확인합니다. 통과한 경우에도 결과는 연구자 검토용입니다.
8. **출력:** `candidate_for_review` 또는 `human_review` JSON을 저장합니다. 이미지 생성과 Unity 미리보기는 별도 단계입니다.

M1 분류 라벨을 공통 상태로 변환하려면 별도 라벨 정의가 필요합니다. 생체신호만으로 충동성·정신건강 상태를 진단할 수 있다고 가정하지 않습니다. 기본 데모의 상태와 응답은 **합성 고정 예제**이며 LLM 추론 결과가 아닙니다. 기본 정책도 학습된 정책이 아닌 명시적인 규칙입니다.

## 코드 구조

![실행 진입점, M1–M5 모듈과 지원 파일의 코드 구성](docs/assets/code_structure.jpg)

```text
gdtaid-research/
├─ src/gdtaid/
│  ├─ cli.py                 # demo/infer 진입점과 로컬 모델 연결
│  ├─ contracts.py           # 공통 상태, 위험 수준, 세 행동의 정의
│  ├─ pipeline.py            # 생성→검증→선택→최종 점검 순서
│  ├─ m1_biosignal.py        # 신호 패치 Transformer·복원/분류 손실
│  ├─ m1_adapter.py          # 클래스 확률→공통 상태 좌표
│  ├─ m2_dialogue.py         # 역할·상태 조건 대화와 로컬 LLM
│  ├─ m3_content.py          # 장면 JSON 생성·검증
│  ├─ m4_safety.py           # 미검증 규칙과 선택적 위험분류기
│  ├─ m5_policy.py           # LinUCB·CQL·IPS/SNIPS
│  ├─ training.py            # LoRA/SFT·DPO·위험분류 학습 공통 구현
│  └─ data.py                # 로컬 파일·학습 행 검증·참가자 분할 도구
├─ scripts/                  # 파트별 학습·정책평가·이미지 추론·배포 묶음
├─ configs/                  # M1 크기/주의집중 설정, M5 차원, 연구 계획값
├─ schemas/                  # 장면 명세 JSON Schema
├─ examples/synthetic/       # 임상 자료가 아닌 직접 만든 입력 예제
├─ tests/                    # 모듈·수학·데이터·통합 동작 검증
├─ unity/                    # 별도 검토 후 미리보기용 C# 연결 예제
├─ docs/                     # 시스템·모델·데이터·검증·참고문헌
│  └─ assets/                # GitHub에서 볼 수 있는 설명용 JPG
└─ references.bib            # 외부 선행연구 서지정보
```

실행의 중심은 [`ResearchPipeline.run()`](src/gdtaid/pipeline.py)입니다. 학습 코드는 이 요청 처리 흐름과 분리되어 체크포인트를 만들고, CLI가 명시적으로 지정한 체크포인트만 추론에 연결합니다. [상세 호출 흐름](docs/architecture.md)과 [모델·손실함수 표](docs/models.md)에서 각 파일의 역할을 확인할 수 있습니다.

## 빠른 실행

Python 3.10 이상을 사용합니다. PowerShell 예시입니다.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
python -m gdtaid.cli demo --output artifacts/demo/result.json
```

결과 JSON에는 선택된 대화·장면 명세와 `research_only=true`, `review_required=true`, `ready_for_delivery=false`가 포함됩니다. `human_review`이면 선택 결과는 `null`입니다. 개인정보가 포함될 수 있는 입력·출력 파일은 Git에 추가하지 마세요.

신경망 학습을 실행하려면 추가 패키지를 설치합니다. GPU용 PyTorch 설치는 장비의 CUDA 환경에 맞춰 [공식 설치 안내](https://pytorch.org/get-started/locally/)를 따르세요.

```powershell
python -m pip install -e '.[train]'
python -m unittest discover -s tests -v
python -m scripts.train_m1 --config configs/m1_tiny.json --steps 3 --objective joint --output artifacts/m1
python -m scripts.train_m5 --algorithm linucb --output artifacts/m5-linucb
python -m scripts.train_m5 --algorithm cql --steps 3 --output artifacts/m5-cql
python -m gdtaid.cli demo --policy-file artifacts/m5-linucb/linucb.npz --output artifacts/demo/with-policy.json
```

위 M1·M5 명령에서 `--data`를 생략하면 합성 데이터로만 실행합니다. 학습 손실은 실행 진단값이며 평가 정확도나 치료 효과가 아닙니다.

## 파트별 실제 로컬 데이터 연결

형식은 [데이터 인터페이스](docs/data_schema.md)에 정의했습니다. 공개 예제 파일에 실제 데이터를 덮어쓰지 말고 `private_data/` 등 별도 비공개 경로를 사용하세요. 참가자 단위로 분리한 학습 데이터만 최적화에 사용하고, 평가 데이터와 참가자가 겹치지 않도록 확인합니다.

```powershell
# M1: 타임스탬프 정렬·리샘플링을 마친 학습 NPZ
python -m scripts.train_m1 --config configs/m1_85m.json --data private_data/m1_train.npz --objective pretrain --steps 1000 --device cuda --output checkpoints/m1

# M2: 모델별 chat template으로 준비한 prompt와 response
python -m scripts.train_sft --model models/qwen3-8b --data private_data/sft_train.jsonl --output checkpoints/m2 --steps 1000 --device cuda --dtype bfloat16

# M4: 같은 기본 모델을 참조모델로 사용하는 LoRA DPO 기본선
python -m scripts.train_dpo --model models/qwen3-8b --data private_data/preference_train.jsonl --output checkpoints/m4-dpo --steps 1000 --beta 0.1 --device cuda --dtype bfloat16

# M4: 0~3의 순서 있는 위험 라벨 정의 필요
python -m scripts.train_risk_classifier --model models/mdeberta-v3-base --data private_data/risk_train.jsonl --output checkpoints/m4-classifier --steps 1000 --device cuda

# M5: 실제 기록 확률이 있는 행동 로그
python -m scripts.train_m5 --algorithm cql --data private_data/policy_train.jsonl --device cuda --steps 1000 --output checkpoints/m5
```

위 단계 수는 실행 예시이며 최적 하이퍼파라미터·GPU 시간 산정값이 아닙니다. 모델 경로는 사용자가 확보한 로컬 모델 디렉터리입니다. 학습 스크립트의 `--allow-download`를 명시할 때만 모델 다운로드를 허용합니다. 임상 데이터 업로드 기능은 구현하지 않았습니다. SFT 이후 DPO를 이어 하려면 동일 토크나이저를 쓰는 SFT 병합 모델을 정책·참조모델로 사용하거나, `--initial-adapter`와 명시적인 `--reference-model`을 제공해야 합니다.

모든 학습 스크립트는 현재 **단일 프로세스 기본선**입니다. 신청서의 H100 4장 DDP/FSDP/ZeRO-3, 전체 파라미터 14B 학습, 다회차 PPO/GRPO, 상담 보상모델·내담자 시뮬레이터, FLUX 조건 어댑터 학습은 후속 연구·검증 범위입니다. 해당 기능이나 논문 전체 재현을 완료했다고 표시하지 않습니다.

## 학습 모델로 통합 추론

```powershell
python -m gdtaid.cli infer --state private_data/state.json --model models/qwen3-8b --adapter checkpoints/m2 --risk-classifier checkpoints/m4-classifier --policy-file checkpoints/m5/cql.pt --policy-type cql --device cuda --output artifacts/inference/result.json
```

M1까지 연결하려면 `--state` 대신 아래 세 인수를 사용합니다.

LinUCB 체크포인트에는 선택적으로 `--max-policy-uncertainty`를 지정할 수 있습니다. 이는 선형 모델 신뢰구간 폭의 연구용 임계값이며 임상 위험 확률이 아닙니다. CQL에는 동일한 불확실성 추정 기능을 구현하지 않았습니다.

```powershell
python -m gdtaid.cli infer --biosignal-checkpoint checkpoints/m1/model.pt --biosignal-npz private_data/single_window.npz --state-mapping private_data/label_mapping.json --model models/qwen3-8b --device cuda --output artifacts/inference/result.json
```

`examples/synthetic/m1_state_mapping.json`은 합성 라벨 연결 예제입니다. 그대로 임상 라벨에 적용하면 안 됩니다. M1 엔트로피 기반 신뢰도는 보정되지 않았으며 낮은 신뢰도에서는 자동 선택을 보류합니다.

M3 생성 명세는 `schemas/scene.schema.json`과 Python 검증기로 검사합니다. `scripts/generate_assets.py`는 승인된 로컬 FLUX 가중치와 선택적 기존 LoRA를 사용하는 **이미지 추론 연결**입니다. 새 조건 어댑터 학습은 포함하지 않습니다. 이미지의 시각적 안전성 검토는 별도이며 [Unity 연결 방법](unity/README.md)도 실행 검증이 남아 있습니다.

## 논문 활용·평가·공개 범위

- 신청서의 PhysioWave, MindApt, persona RL, Premier, GameGen-X, Safety Neurons, DPO Landscape, UGR는 [논문별 활용 범위](docs/references.md)에 연결했습니다. 직접 적용한 기본 알고리즘은 LoRA·DPO·CQL·LinUCB이며, 원 논문의 모델·데이터·결과를 본 코드의 성과로 주장하지 않습니다.
- 현재 안전 규칙은 미검증 기본선입니다. 규칙 통과, JSON 유효성 또는 분류기 출력이 임상 안전성을 보장하지 않습니다. 이미지·게임 콘텐츠는 별도 검토 대상입니다.
- M5 평가 예: `python -m scripts.evaluate_policy --policy checkpoints/m5/cql.pt --algorithm cql --training-data private_data/policy_train.jsonl --data private_data/policy_test.jsonl`. 알려진 행동 기록 확률과 참가자 분리가 필요하며, 전체 행동 지원·장기 효과는 이 추정만으로 확인할 수 없습니다.
- 모델·데이터셋의 접근 권한과 이용 조건은 각각 확인해야 합니다. 본 저장소는 모델 가중치나 외부 데이터셋을 재배포하지 않습니다.
- 공개용 묶음: `python -m scripts.package_release`. 코드·문서·설정·합성 예제만 `outputs/gdtaid-research.zip`에 담습니다. 원본 신청서, 임상 데이터, 가중치, 실행 산출물은 포함하지 않습니다.

## 모델 다운로드 없는 학습 스크립트 점검

```powershell
python -m scripts.make_tiny_models
python -m scripts.train_sft --model .local/tiny-models/causal --data examples/synthetic/sft.jsonl --output .local/smoke/sft --steps 2 --max-length 128
python -m scripts.train_dpo --model .local/tiny-models/causal --data examples/synthetic/preferences.jsonl --output .local/smoke/dpo --steps 2 --max-length 128
python -m scripts.train_risk_classifier --model .local/tiny-models/classifier --data examples/synthetic/risk.jsonl --output .local/smoke/risk --steps 2 --max-length 128
```

이 모델들은 무작위 가중치로 직접 만든 작은 테스트 모델입니다. 사전학습 지식이나 임상 판단 능력이 없습니다. 학습 출력 디렉터리는 이전 결과 덮어쓰기를 방지하기 위해 비어 있어야 합니다.

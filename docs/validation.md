# 실행 검증 기록

검증일: 2026-12-02. Windows, Python 3.12.14, NumPy 2.3.5, CPU PyTorch 2.6.0으로 실행했습니다. Hugging Face 연결 확인에는 Transformers 4.57.6, PEFT 0.17.1, Accelerate 1.10.1을 사용했습니다. 패키지는 작업 폴더의 비공개 테스트 경로에 설치했으며 배포 ZIP에는 넣지 않습니다.

## 확인한 내용

| 검증 | 결과 | 의미와 한계 |
| --- | --- | --- |
| unittest | **40개 통과, 건너뜀 없음** | 데이터 8, M1 5, M5 10, 통합·안전 10, SFT/DPO 수학·마스킹 7 |
| M1 소형 모델 | 합성 입력으로 복원+분류 공동 목적 3-step 학습, backward·저장 성공 | 19,059 파라미터 테스트 설정. 손실은 실행 진단값이며 임상 평가 결과가 아님 |
| M1 표준 설정 | meta device에서 실제 모델을 구성하여 **85,162,787 파라미터** 확인 | 구조의 규모만 확인. 85M 모델의 학습·성능·GPU 메모리 실측은 수행하지 않음 |
| M1 상태 연결 | 저장한 소형 체크포인트·합성 단일 윈도우·합성 라벨 매핑을 통합 파이프라인에 연결 | 보정되지 않은 낮은 신뢰도로 `human_review` 반환. 실제 상태 진단 아님 |
| M2 LoRA/SFT | 무작위 소형 GPT-2 구조+로컬 토크나이저로 2-step 학습·어댑터 저장 성공 | 외부 모델 가중치 다운로드 없음. Qwen/Llama 대형 모델 학습과 구분 |
| 로컬 LLM 어댑터 재연결 | 저장한 LoRA 어댑터를 로드하고 짧은 생성 호출 성공 | 무작위 모델의 출력 의미·품질은 평가하지 않음 |
| M4 DPO | 동일 로컬 소형 모델에서 2-step 학습·어댑터 저장 성공 | 고정 참조모델, 동일 prompt, completion-only 로그확률. 임상 안전성 개선의 근거가 아님 |
| M4 분류기 | 무작위 소형 BERT 구조로 4단계 분류 2-step 학습·저장 성공 | mDeBERTa 대형 가중치를 학습한 결과가 아님. 임계값·라벨·탐지율 미검증 |
| M5 LinUCB/CQL | 각각 합성 로그로 학습·저장, 학습 정책을 통합 CLI에 연결 성공 | 임상 상호작용이나 실제 온라인 탐색 없음 |
| M5 오프라인 평가 | 별도 가명 분할의 합성 로그에서 평가 CLI 실행 성공 | IPS/SNIPS·ESS 산식 확인. 행동 지원 전체나 치료 효과를 확인하지 않음 |
| 통합 데모 | 상태→대화·장면 후보→게이트→정책→최종 점검 JSON 저장 성공 | 검토용 결과이며 `ready_for_delivery=false` |
| LinUCB 불확실성 보류 | CLI에서 임계값을 지정해 `human_review` 반환 확인 | 선형 모델의 구간 폭 기준이며 임상 위험 판단 아님 |
| 정적 점검 | `compileall` 통과, 공개 설정·스키마 JSON 구문 확인 | Unity/C# 컴파일은 포함하지 않음 |

테스트는 결측 채널의 불변성, 복원·분류 gradient, 위험 발화가 이전 턴에 있는 경우의 생성 차단, 낮은 상태 신뢰도의 보류, 잘못된 콘텐츠·정책 인덱스·NaN의 차단, 안전 마스크 우선 적용, DPO 참조모델 동결, 정확한 IPS/SNIPS 산식과 CQL 종료 상태 처리를 포함합니다.

## 다시 실행

```powershell
python -m unittest discover -s tests -v
python -m scripts.train_m1 --config configs/m1_tiny.json --steps 3 --objective joint
python -m scripts.train_m5 --algorithm cql --steps 3
python -m gdtaid.cli demo
```

LoRA/SFT·DPO·분류 학습의 다운로드 없는 점검은 README의 `make_tiny_models` 명령과 세 개의 학습 명령을 사용합니다. 소형 모델과 합성 예제는 소프트웨어 검증용입니다. 단순히 손실이 계산되거나 감소한 사실을 모델 품질 개선으로 해석하지 않습니다.

## 수행하지 않은 검증

- 실제 임상 데이터의 보유량·라벨 신뢰도·IRB 및 반출 승인 상태 확인
- 임상 데이터 학습, 독립 임상 평가, Macro-F1·ECE·위기신호 Precision/Recall 등의 성능 측정
- Qwen·Llama·mDeBERTa·FLUX 공개 사전학습 가중치의 다운로드·전체 실행
- FLUX 이미지 생성·조건 어댑터 학습, 시각적 안전성 평가
- Unity 컴파일·런타임 실행·LLMUnity NPC 통합
- H100/L40S 속도 비교, CUDA 학습, 분산학습 또는 GPU-hours 실측
- 내담자 시뮬레이터·보상모델·PPO/GRPO 및 외부 논문의 전체 재현

이 기록은 이번 공개 코드의 실행 확인이며, 신청서에 적힌 과거 연구 실적을 입증하거나 임상 안전성·치료 효과를 보증하지 않습니다.

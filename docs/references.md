# 참고문헌과 코드 적용 범위

확인일: 2026-12-02. 신청서 19쪽의 참고문헌을 논문 저자 및 학회가 제공하는 원문으로 대조했다. 아래의 연구는 외부 선행연구이며 이 저장소의 연구 실적이나 검증 결과를 뜻하지 않는다. 원문 코드·데이터·모델 가중치를 복제하거나 재배포하지 않는다.

## 신청서에 기재된 선행연구

| 모듈 | 확인한 논문과 원문 | 확인 상태 | 이 저장소에서 활용하는 범위와 차이 |
| --- | --- | --- | --- |
| M1 | Chen et al., **PhysioWave: A Multi-Scale Wavelet-Transformer for Physiological Signal Representation**. [NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/f7a7bb369e48f10e85fce85b67d8c516-Abstract-Conference.html), [arXiv:2506.10351v4](https://arxiv.org/abs/2506.10351v4). | 제목·연도·학회 일치. | 생체신호 표현학습과 마스킹 복원 사전학습의 연구 배경. 본 저장소의 시간 패치 Transformer는 독립적인 기본선이며, PhysioWave의 학습형 wavelet 전단·가중 다중모달 융합을 동일하게 재현하지 않는다. |
| M2 | Yang et al., **Empathy in Diversity: Personalized Depression and Anxiety Therapy via Dialogue State Tracking and Patient-Aware Planning**. [ACL 2026 원문](https://aclanthology.org/2026.acl-long.424/). | 제목·학회 확인. `MindApt`는 논문 제목이 아닌 프레임워크 이름. | 대화 상태와 개인별 이력을 반영하는 상담 대화 구조의 연구 배경. LoRA/SFT와 상태 조건 프롬프트는 기본선이다. MindData를 포함하지 않으며 논문의 임상 결과를 본 코드의 성능으로 주장하지 않는다. |
| M2 | Abdulhai et al., **Consistently Simulating Human Personas with Multi-Turn Reinforcement Learning**. [NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/4c91443877f8388d8190c938ac5a4d4d-Abstract-Conference.html), [arXiv:2511.00222](https://arxiv.org/abs/2511.00222). | 제목·저자·학회 확인. | 내담자 시뮬레이터의 persona 일관성과 다회차 평가를 설계할 때 참고한다. 논문의 PPO 학습·자동 평가기·보상모델을 완전 재현한 구현으로 표시하지 않는다. |
| M3 | Wang et al., **Premier: Personalized Preference Modulation with Learnable User Embedding in Text-to-Image Generation**. [arXiv:2603.20725v2](https://arxiv.org/abs/2603.20725v2), [CVPR 2026 공식 수록 목록](https://openaccess.thecvf.com/CVPR2026?day=2026-06-07). | 제목·CVPR 2026 수록 확인. | 사용자 선호를 생성 조건에 반영하는 연구 배경. 상태 조건 콘텐츠 명세·프롬프트·선택적 이미지 생성 연결은 Premier의 사용자 임베딩·preference adapter·dispersion loss 재현과 구분한다. |
| M3 | Che et al., **GameGen-X: Interactive Open-world Game Video Generation**. [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/5d2e24df9cfaad3189833b819c40b392-Abstract-Conference.html), [arXiv:2411.00769](https://arxiv.org/abs/2411.00769). | 제목·학회 확인. | 게임 콘텐츠 생성·조건 제어의 배경과 연산 규모 참고. 본 저장소의 구조화 콘텐츠 명세나 Unity 연동은 게임 비디오 diffusion model 또는 게임 엔진 전체를 재현하지 않는다. |
| M4 | Chen et al., **Towards Understanding Safety Alignment: A Mechanistic Perspective from Safety Neurons**. [NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/12a00d85a76fe258e1242c3aced03250-Abstract-Conference.html). | 신청서의 축약명 `Safety Neurons`에 대응하는 원문 확인. | 안전성과 유용성의 균형에 관한 연구 배경. DPO와 텍스트 위험도 분류는 별도 방법이다. 원문의 activation contrasting·dynamic activation patching을 구현했다고 주장하지 않는다. |
| M4 | Mahadik et al., **The Shape of the DPO Hyperparameter Landscape: What to Measure, How It Moves with Scale, and When Not to Transfer It**. [arXiv:2610.27895v2](https://arxiv.org/abs/2610.27895v2). | 제목·사전공개 확인. 이 확인에서는 학회 게재를 단정하지 않음. | 모델·데이터별 학습률 및 DPO beta 탐색과 별도 안전성 평가의 근거. 논문의 실험 결과나 최적 설정을 본 임상 대화 데이터로 그대로 전이할 수 있다고 가정하지 않는다. |
| M5 | Fan et al., **Uncertainty-aware Generative Recommendation**. [arXiv:2602.11719v2](https://arxiv.org/abs/2602.11719v2). | 제목 일치. 저자 arXiv comments에 KDD 2026 채택 명시. | 불확실성을 정책 선택에 반영할 필요성의 배경. 본 저장소의 LinUCB 신뢰구간 및 보수적 CQL은 UGR의 생성 추천·난도 가중 최적화·명시적 신뢰도 정렬과 다른 기본선이다. |

## 직접적인 알고리즘 기본선

| 모듈 | 원문 | 코드에 대응하는 원리 |
| --- | --- | --- |
| M2 | Hu et al., [**LoRA: Low-Rank Adaptation of Large Language Models**](https://arxiv.org/abs/2106.09685) (2021 사전공개). | 사전학습 가중치를 고정하고 저랭크 행렬을 학습하는 어댑터. 실제 대형 모델 학습에는 별도 모델 접근 권한과 로컬 학습 데이터가 필요하다. |
| M4 | Rafailov et al., [**Direct Preference Optimization: Your Language Model is Secretly a Reward Model**](https://arxiv.org/abs/2305.18290) (2023 사전공개). | 고정 참조정책에 대한 chosen/rejected 응답 로그확률 비율의 차이에 sigmoid 손실을 적용한다. 위험도 가중치는 본 과제용 실험적 확장이며 원 논문의 검증 결과와 구분한다. |
| M5 | Kumar et al., [**Conservative Q-Learning for Offline Reinforcement Learning**](https://arxiv.org/abs/2006.04779) (2020). | Bellman 손실과 보수적 Q 정규화의 결합. 구현은 이산 행동용 기본선이며, 로그에 없는 개입의 임상 안전성을 보장하지 않는다. |
| M5 | Li et al., [**A Contextual-Bandit Approach to Personalized News Article Recommendation**](https://arxiv.org/abs/1003.0146) (WWW 2010). | 선형 보상 추정에 신뢰구간을 더하는 disjoint LinUCB 기본선. 임상 환경의 온라인 탐색 실행 권한을 뜻하지 않는다. |

## 신청서의 연산량을 인용할 때

선행연구의 GPU 종류·장수·시간은 해당 논문의 조건이다. 본 코드의 실행시간 또는 지원 자원에서의 실측값으로 사용할 수 없다.

신청서의 DPO Landscape `8,011 H100 GPU-hours`는 확인한 v2와 일치하지 않는다. [v2 Appendix C.1.1, Table 5](https://arxiv.org/html/2610.27895v2)는 학습 8,454, 평가 3,395, 합계 11,849 H100 GPU-hours를 보고한다. 신청서 수치를 유지하려면 해당 버전과 집계 범위를 별도로 확인해야 한다. 이 저장소에는 그 수치를 실측 성과로 사용하지 않는다.

임상 데이터, 대화 원문, 참가자 정보 및 임상 데이터로 학습한 체크포인트는 제공받지 않았으며 공개하지 않는다. 공개 합성 예제는 인터페이스와 코드 실행 확인을 위한 것으로, 논문 재현 성능 또는 임상적 유효성의 근거가 아니다.

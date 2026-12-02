# Unity 연구용 미리보기 브리지

`GDTaidBridge.cs`는 Python 통합 파이프라인의 중첩 JSON(`selected.dialogue`, `selected.scene`)을 읽는 연결 예제입니다. Unity 프로젝트와 편집기가 제공되지 않아 **Unity 컴파일·장면 실행은 검증하지 않았습니다.** LLMUnity 설치·연동 완료나 실제 NPC 실행 결과를 의미하지 않습니다.

1. Unity 프로젝트에 공식 Newtonsoft JSON 패키지(`com.unity.nuget.newtonsoft-json`)를 설치하고 스크립트를 `Assets` 아래에 복사합니다.
2. 빈 GameObject에 `GDTaidBridge`를 추가합니다. 호스트 애플리케이션에서 로컬 결과 문자열을 `LoadCandidateJson(json)`에 전달합니다. 파일 읽기와 네트워크 요청은 브리지에 포함되지 않습니다.
3. `LastStatus == "pending_review"`이면 담당자가 원문 대화·장면 명세·시각 에셋을 별도로 검토합니다. `human_review` 출력은 미리보기 대상으로 전환할 수 없습니다.
4. 검토자가 승인한 경우에만 호스트 UI에서 `AcknowledgeReviewAndPreview("review acknowledged")`를 호출합니다. `PreviewReviewed` 이벤트를 구독한 호스트 코드가 미리보기를 표시합니다. 검토자 인증과 감사 기록은 호스트 애플리케이션이 담당합니다.

브리지는 `ready_for_delivery: false`, `research_only: true`, `review_required: true`를 확인하며 검토 전에는 미리보기 이벤트를 보내지 않습니다. 승인 이후에도 임상 배포 승인을 뜻하지 않습니다. 새 JSON을 읽을 때 이전 검토 대기 상태를 지웁니다.

장면 환경은 `forest/ocean/garden`, 조명은 `soft_daylight/warm_daylight`, 길이는 30~300초, 난도는 유한한 0~1 값으로 제한합니다. 대화·미션은 UI의 일반 텍스트로 취급하고, TextMeshPro를 사용할 경우 `richText = false`로 설정합니다. `AssetPromptForSeparateReview`는 에셋 생성기가 실행할 명령이 아니라 별도 검토용 문자열입니다. 임의 URL·파일 경로를 열거나 입력 문자열을 코드·셸·장면 이름으로 실행하지 마세요.

실제 연결 전에는 Unity에서 정상 결과, `human_review` 결과, `ready_for_delivery: true`, 미지원 enum, 범위 초과 난도·길이, 누락/중복/추가 JSON 키, 승인 전 이벤트 차단을 검증해야 합니다. Python 테스트 통과는 Unity 실행 검증을 대체하지 않습니다.

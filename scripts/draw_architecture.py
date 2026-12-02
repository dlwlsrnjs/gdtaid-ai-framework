"""Rebuild the two Korean architecture JPGs with Pillow; no network access.

Run from the repository root: python -m scripts.draw_architecture
Use --font/--bold-font with Korean-capable TrueType fonts on other platforms.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
BG = "#F2F5FA"
NAVY = "#172B46"
TEXT = "#26394E"
MUTED = "#586C82"
LINE = "#C7D2DF"
TEAL = "#0B7C82"
BLUE = "#3769AC"
PURPLE = "#7157AC"
ORANGE = "#A66B26"
RED = "#AA3E4B"


class Diagram:
    def __init__(self, width: int, height: int, regular: Path, bold: Path):
        self.image = Image.new("RGB", (width, height), BG)
        self.draw = ImageDraw.Draw(self.image)
        self.regular, self.bold = str(regular), str(bold)
        self.fonts = {}

    def font(self, size, bold=False):
        key = (size, bold)
        if key not in self.fonts:
            self.fonts[key] = ImageFont.truetype(self.bold if bold else self.regular, size)
        return self.fonts[key]

    def text(self, xy, value, size=36, color=TEXT, bold=False, max_width=None, anchor=None):
        font = self.font(size, bold)
        while max_width and self.draw.textlength(value, font=font) > max_width and size > 26:
            size -= 1
            font = self.font(size, bold)
        self.draw.text(xy, value, font=font, fill=color, anchor=anchor)

    def badge(self, xy, value, color, size=29, background=None):
        x, y = xy
        font = self.font(size, True)
        width = self.draw.textlength(value, font=font) + 38
        self.draw.rounded_rectangle((x, y, x + width, y + 53), radius=18,
                                    fill=background or color)
        self.text((x + 19, y + 6), value, size, "white" if background is None else color, True)
        return width

    def arrow(self, points, color=NAVY, dashed=False, width=6):
        for start, end in zip(points, points[1:]):
            if dashed:
                dx, dy = end[0] - start[0], end[1] - start[1]
                length = math.hypot(dx, dy)
                for offset in range(0, int(length), 28):
                    a, b = offset / length, min(offset + 16, length) / length
                    self.draw.line((start[0] + dx * a, start[1] + dy * a,
                                    start[0] + dx * b, start[1] + dy * b), fill=color, width=width)
            else:
                self.draw.line((start, end), fill=color, width=width)
        start, end = points[-2], points[-1]
        angle = math.atan2(end[1] - start[1], end[0] - start[0])
        head = 19
        self.draw.polygon([end,
            (end[0] - head * math.cos(angle - 0.5), end[1] - head * math.sin(angle - 0.5)),
            (end[0] - head * math.cos(angle + 0.5), end[1] - head * math.sin(angle + 0.5))], fill=color)

    def card(self, box, overline, title, lines, color=BLUE, body_size=35, line_gap=54):
        x, y, right, bottom = box
        self.draw.rounded_rectangle((x + 3, y + 9, right + 3, bottom + 9), radius=30, fill="#E3E9F1")
        self.draw.rounded_rectangle(box, radius=30, fill="white", outline=LINE, width=2)
        self.draw.rounded_rectangle((x, y, x + 12, bottom), radius=6, fill=color)
        self.text((x + 35, y + 27), overline, 29, color, True, right - x - 70)
        self.text((x + 35, y + 82), title, 43, NAVY, True, right - x - 70)
        for number, line in enumerate(lines):
            self.text((x + 35, y + 159 + number * line_gap), line, body_size,
                      RED if "human_review" in line else TEXT,
                      max_width=right - x - 70)

    def header(self, kicker, title, subtitle):
        width = self.image.width
        self.draw.rectangle((0, 0, width, 249), fill=NAVY)
        self.text((90, 31), kicker, 30, "#8FD7D9", True)
        self.text((90, 78), title, 73, "white", True)
        self.text((92, 182), subtitle, 34, "#D2DDEB")

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.image.save(path, "JPEG", quality=95, subsampling=0, optimize=True, dpi=(200, 200))


def system_overview(regular: Path, bold: Path, output: Path):
    d = Diagram(3200, 2090, regular, bold)
    d.header("SYSTEM OVERVIEW  /  M1–M5", "gDTaid 통합 연구 파이프라인",
             "상태인식 → 입력 안전 확인 → 후보 생성 → 검증·정책 선택 → 연구자 검토용 결과")
    x = 90
    for value, color in [("기본: 합성 템플릿 데모", TEAL), ("선택: 로컬 학습 모델", BLUE), ("오프라인 연구용", PURPLE)]:
        x += d.badge((x, 292), value, color) + 26
    d.text((2180, 302), "실선: 기본 흐름   점선: 선택적 연결", 31, MUTED)

    xs = [90, 865, 1640, 2415]
    width, top, height = 695, 420, 450
    cards = [
        ("01  INPUT / M1", "입력과 사용자 상태", ["발화·대화 이력 + 정렬 생체신호", "M1 모델 → 확률 → 상태 좌표 매핑", "또는 --state 로 상태 JSON 입력", "공통 UserState: 상태·신뢰도·결측률"], TEAL),
        ("02  M4 INPUT GUARD", "입력 안전 확인", ["규칙 + 선택적 로컬 위험 분류기", "상태 신뢰도·결측·누적 위험 확인", "허용 상태만 후보 생성으로 전달", "검사 실패 → human_review"], RED),
        ("03  M2 DIALOGUE", "대화 후보와 행동 생성", ["역할 + 상태 + 대화 이력 조건", "reflect / ground / plan 후보", "합성 템플릿 또는 로컬 LLM/LoRA", "m2_dialogue.py"], BLUE),
        ("04  M3 CONTENT", "상태 조건부 장면 명세", ["행동별 환경·미션·난도 JSON", "합성 템플릿 또는 로컬 LLM", "허용된 enum·범위·키만 사용", "m3_content.py"], PURPLE),
    ]
    for xpos, (overline, title, lines, color) in zip(xs, cards):
        d.card((xpos, top, xpos + width, top + height), overline, title, lines, color)
    for left in xs[:-1]:
        d.arrow([(left + width + 8, 645), (left + 767, 645)])

    lower_top, lower_height = 1060, 405
    lower = [
        ("08  RESEARCH OUTPUT", "연구자 검토용 JSON", ["status: candidate_for_review", "review_required: true", "ready_for_delivery: false", "대화·장면·선택방법을 함께 저장"], TEAL),
        ("07  M4 FINAL GUARD", "최종 대화 안전 재확인", ["선택된 대화 + 이전 이력 확인", "학습과 별도로 추론 시 재검사", "실패·위험 증가 → human_review"], RED),
        ("06  M5 POLICY", "허용 후보에서 정책 선택", ["로컬 LinUCB 또는 CQL 가중치", "안전 마스크 밖 행동 선택 금지", "정책 기권·높은 불확실성 → 검토", "가중치 없음: 명시적 규칙 fallback"], ORANGE),
        ("05  CANDIDATE GATES", "텍스트·JSON 후보 검증", ["대화·미션·asset_prompt 안전 검사", "장면 스키마와 값 범위 검사", "탈락 후보 제거 → 행동 마스크", "유효 후보 없음 → human_review"], PURPLE),
    ]
    for xpos, (overline, title, lines, color) in zip(xs, lower):
        d.card((xpos, lower_top, xpos + width, lower_top + lower_height), overline, title, lines, color, line_gap=49)
    d.arrow([(2762, 878), (2762, 1050)])
    d.badge((2630, 933), "후보별 검사", PURPLE, 28, BG)
    for right in xs[1:]:
        d.arrow([(right - 8, 1250), (right - 72, 1250)])
    d.text((92, 941), "흐름은 위쪽 왼쪽 → 오른쪽, 아래쪽 오른쪽 → 왼쪽으로 이어집니다.", 34, MUTED)

    # Optional branches are deliberately kept outside the main safety/selection path.
    d.arrow([(437, 1475), (437, 1560)], MUTED, dashed=True)
    d.card((90, 1570, 785, 1845), "OPTIONAL  /  검토 후", "Unity 미리보기 브리지",
           ["GDTaidBridge.cs · 연결 예제", "Unity 컴파일·장면 실행 미검증"], MUTED, 33, 48)
    d.draw.rounded_rectangle((865, 1570, 2335, 1845), radius=30, fill="#FCEFF0", outline="#E7BAC0", width=2)
    d.text((904, 1598), "검사 실패·정책 기권 → human_review", 42, RED, True)
    d.text((904, 1673), "위험 신호 · 낮은 신뢰도 · 유효 후보 없음 · 최종 검사 실패", 34, RED)
    d.text((904, 1734), "selected: null  ·  결과 생성을 중단하고 담당자 검토로 전환", 34, TEXT)
    d.arrow([(3118, 645), (3154, 645), (3154, 1690), (3118, 1690)], MUTED, dashed=True)
    d.card((2415, 1570, 3110, 1845), "OPTIONAL  /  M3 ASSET", "선택적 FLUX 이미지 추론",
           ["generate_assets.py · 로컬 가중치", "별도 시각 검토 · 모델 학습 구현 아님"], MUTED, 32, 48)

    d.draw.line((90, 1910, 3110, 1910), fill=LINE, width=2)
    d.text((90, 1940), "공개 범위: 코드·설정·합성 예제  |  임상 데이터·실제 대화·학습 가중치는 공개하지 않습니다.", 34, MUTED)
    d.text((90, 2000), "합성 데모와 로컬 모델 실행을 구분합니다. 온라인 자동학습 경로가 없으며 임상적 유효성은 검증하지 않았습니다.", 32, MUTED)
    d.save(output)


def code_structure(regular: Path, bold: Path, output: Path):
    d = Diagram(3200, 2300, regular, bold)
    d.header("CODE MAP  /  REPOSITORY", "코드 구조와 실행·학습 연결",
             "핵심 모듈은 src/gdtaid/ 에, 학습 실행은 scripts/ 에 분리되어 있으며 공통 규격으로 연결됩니다.")
    d.badge((90, 294), "진입점", NAVY)
    d.text((265, 301), "python -m gdtaid.cli demo / infer", 37, NAVY, True)
    d.arrow([(1120, 323), (1240, 323)])
    d.text((1280, 301), "cli.py", 37, BLUE, True)
    d.arrow([(1480, 323), (1600, 323)])
    d.text((1640, 301), "ResearchPipeline", 37, PURPLE, True)
    d.arrow([(2075, 323), (2195, 323)])
    d.text((2235, 301), "검토용 result.json", 37, TEAL, True)

    left = (90, 420, 1550, 1645)
    d.card(left, "CORE  /  src/gdtaid/", "상태·대화·콘텐츠·안전·정책 실행 엔진", [], BLUE)
    rows = [
        ("cli.py", "실행 옵션 · 로컬 모델·정책 선택"),
        ("contracts.py", "UserState · 행동 ID · 안전 판정 규격"),
        ("pipeline.py", "후보 생성 → 검증 → 선택 → 최종 확인"),
        ("m1_biosignal.py", "M1  생체신호 Transformer · 약 85.16M 설정"),
        ("m1_adapter.py", "M1  클래스 확률 → 명시적 상태 좌표 매핑"),
        ("m2_dialogue.py", "M2  역할별 대화 · 로컬 LLM/LoRA"),
        ("m3_content.py", "M3  제한된 JSON 장면 생성·검증"),
        ("m4_safety.py", "M4  규칙 + 선택적 로컬 위험 분류기"),
        ("m5_policy.py", "M5  LinUCB · CQL · 행동 마스크"),
        ("data.py", "로컬 데이터 읽기 · 사용자 단위 분할"),
        ("training.py", "completion SFT · 가중 DPO · 4단계 분류"),
    ]
    for index, (filename, meaning) in enumerate(rows):
        y = 608 + index * 90
        if index % 2 == 0:
            d.draw.rounded_rectangle((116, y - 8, 1524, y + 70), radius=14, fill="#F2F6FB")
        d.text((128, y + 4), filename, 34, BLUE, True, 420)
        d.text((565, y + 4), meaning, 33, TEXT, max_width=950)

    d.card((1650, 420, 3110, 965), "TRAINING  /  scripts/", "학습과 오프라인 평가 실행", [], ORANGE)
    train_rows = [
        ("train_m1.py", "M1  마스킹 복원·상태분류"),
        ("train_sft.py / train_dpo.py", "M2·M4  LoRA·선호최적화"),
        ("train_risk_classifier.py", "M4  위험 수준 분류"),
        ("train_m5.py / evaluate_policy.py", "M5  정책 학습·오프라인 평가"),
    ]
    for index, (filename, meaning) in enumerate(train_rows):
        y = 603 + index * 77
        d.text((1690, y), filename, 33, ORANGE, True, 750)
        d.text((2460, y), meaning, 31, TEXT, max_width=610)

    d.card((1650, 1035, 3110, 1645), "SUPPORTING FILES", "설정·명세·합성 예제·검증·연결", [], PURPLE)
    support = [
        ("configs/", "모델 크기 · 역할 · 안전 · 정책 설정"),
        ("schemas/scene.schema.json", "게임 장면 JSON 인터페이스 규격"),
        ("examples/synthetic/", "임상 데이터가 아닌 합성 예제"),
        ("tests/", "학습·데이터·모듈·안전 경로 테스트"),
        ("docs/", "개발현황 · 참고논문 · 데이터 정책"),
        ("unity/GDTaidBridge.cs", "담당자 검토 후 미리보기 연결 예제"),
    ]
    for index, (filename, meaning) in enumerate(support):
        y = 1220 + index * 62
        d.text((1690, y), filename, 32, PURPLE, True, 640)
        d.text((2345, y), meaning, 32, TEXT, max_width=720)

    d.text((90, 1713), "오프라인 학습과 추론의 경계", 43, NAVY, True)
    steps = [
        (90, "1  승인 범위의 로컬 데이터", ["임상 데이터는 별도 보관", "공개 예제는 synthetic 만 사용"], MUTED),
        (865, "2  scripts/ 로 학습 실행", ["학습용 split 만 최적화", "학습 기록·설정·가중치 저장"], ORANGE),
        (1640, "3  로컬 체크포인트", ["M1 · LoRA · 분류기 · 정책", "공개 저장소에서 가중치 제외"], BLUE),
        (2415, "4  infer 로 명시적 로딩", ["모델·어댑터·정책 옵션 지정", "검토가 필요한 연구용 결과 출력"], TEAL),
    ]
    for xpos, title, lines, color in steps:
        box = (xpos, 1802, xpos + 695, 2050)
        d.draw.rounded_rectangle(box, radius=24, fill="white", outline=LINE, width=2)
        d.text((xpos + 29, 1830), title, 35, color, True, 637)
        for i, line in enumerate(lines):
            d.text((xpos + 29, 1900 + i * 55), line, 32, TEXT, max_width=637)
    for xpos in [90, 865, 1640]:
        d.arrow([(xpos + 705, 1925), (xpos + 765, 1925)])

    d.draw.line((90, 2120, 3110, 2120), fill=LINE, width=2)
    d.text((90, 2154), "선택적 이미지: scripts/generate_assets.py → 로컬 FLUX 추론 → 별도 시각 검토", 34, MUTED)
    d.text((90, 2210), "임상 데이터 비공개  ·  자동 온라인학습 없음  ·  Unity 실행·임상적 유효성은 검증하지 않았습니다.", 32, MUTED)
    d.save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", type=Path, default=Path("C:/Windows/Fonts/malgun.ttf"))
    parser.add_argument("--bold-font", type=Path, default=Path("C:/Windows/Fonts/malgunbd.ttf"))
    parser.add_argument("--output-dir", type=Path, default=ROOT / "docs" / "assets")
    args = parser.parse_args()
    if not args.font.is_file() or not args.bold_font.is_file():
        parser.error("Provide Korean-capable TrueType fonts with --font and --bold-font")
    system_overview(args.font, args.bold_font, args.output_dir / "system_overview.jpg")
    code_structure(args.font, args.bold_font, args.output_dir / "code_structure.jpg")
    print("Wrote system_overview.jpg (3200x2090) and code_structure.jpg (3200x2300)")


if __name__ == "__main__":
    main()

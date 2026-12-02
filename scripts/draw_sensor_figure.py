"""Draw an original human/sensor-to-Transformer concept figure as JPG and SVG.

All traces are procedural illustrations, not measurements or clinical records.
Requires Pillow; uses Windows Arial by default, or --font/--bold-font elsewhere.
"""
from __future__ import annotations

import argparse
import html
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT = 4000, 2200
INK, MUTED, BORDER = "#20344B", "#65758A", "#DCE3EB"
BODY, BODY_EDGE = "#E4EAF0", "#A6B4C3"
ECG, RESP, BP, EDA = "#C25160", "#317FB3", "#8E62AD", "#2A9278"
MODEL = "#385F91"


class Canvas:
    def __init__(self, font: str, bold: str):
        self.image = Image.new("RGB", (WIDTH, HEIGHT), "white")
        self.draw = ImageDraw.Draw(self.image)
        self.font_path, self.bold_path = font, bold
        self.fonts = {}
        self.svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}">',
                    '<title>Conceptual multisensor physiological data for AI training</title>',
                    '<desc>Generic human silhouette with ECG electrodes, respiration belt, blood-pressure cuff and wrist EDA sensor. Illustrative waveforms feed offline BioTransformer training. No real person or clinical measurement is shown.</desc>',
                    f'<rect width="{WIDTH}" height="{HEIGHT}" fill="white"/>']

    def text(self, x, y, value, size=36, color=INK, bold=False, center=False):
        key = (size, bold)
        if key not in self.fonts:
            self.fonts[key] = ImageFont.truetype(self.bold_path if bold else self.font_path, size)
        font = self.fonts[key]
        self.draw.text((x, y), value, fill=color, font=font, anchor="mt" if center else "lt")
        anchor = ' text-anchor="middle"' if center else ""
        weight = "700" if bold else "400"
        self.svg.append(f'<text x="{x}" y="{y}" font-family="Arial, Helvetica, sans-serif" font-size="{size}" font-weight="{weight}" fill="{color}" dominant-baseline="text-before-edge"{anchor}>{html.escape(value)}</text>')

    def rect(self, box, fill="white", edge=None, width=3, radius=0):
        x0, y0, x1, y1 = box
        if radius:
            self.draw.rounded_rectangle(box, radius=radius, fill=fill, outline=edge, width=width)
        else:
            self.draw.rectangle(box, fill=fill, outline=edge, width=width)
        self.svg.append(f'<rect x="{x0}" y="{y0}" width="{x1-x0}" height="{y1-y0}" rx="{radius}" fill="{fill}" stroke="{edge or "none"}" stroke-width="{width}"/>')

    def ellipse(self, box, fill, edge=None, width=3):
        x0, y0, x1, y1 = box
        self.draw.ellipse(box, fill=fill, outline=edge, width=width)
        self.svg.append(f'<ellipse cx="{(x0+x1)/2}" cy="{(y0+y1)/2}" rx="{(x1-x0)/2}" ry="{(y1-y0)/2}" fill="{fill}" stroke="{edge or "none"}" stroke-width="{width}"/>')

    def polygon(self, points, fill, edge=None, width=3):
        self.draw.polygon(points, fill=fill)
        if edge:
            self.draw.line(points + [points[0]], fill=edge, width=width, joint="curve")
        values = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
        self.svg.append(f'<polygon points="{values}" fill="{fill}" stroke="{edge or "none"}" stroke-width="{width}" stroke-linejoin="round"/>')

    def line(self, points, color=INK, width=4, dashed=False, rounded=False):
        if dashed:
            for start, end in zip(points, points[1:]):
                dx, dy = end[0] - start[0], end[1] - start[1]
                length = math.hypot(dx, dy)
                if not length:
                    continue
                for offset in range(0, int(length), 24):
                    a, b = offset / length, min(offset+12, length) / length
                    self.draw.line([(start[0]+dx*a, start[1]+dy*a), (start[0]+dx*b, start[1]+dy*b)], fill=color, width=width)
        else:
            self.draw.line(points, fill=color, width=width, joint="curve")
            if rounded:
                r = width/2
                for x, y in (points[0], points[-1]):
                    self.draw.ellipse((x-r, y-r, x+r, y+r), fill=color)
        values = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
        dash = ' stroke-dasharray="12 12"' if dashed else ""
        cap = "round" if rounded else "butt"
        self.svg.append(f'<polyline points="{values}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="{cap}"{dash}/>')

    def arrow(self, points, color=INK, width=5):
        self.line(points, color, width)
        a, b = points[-2], points[-1]
        theta = math.atan2(b[1]-a[1], b[0]-a[0])
        size = 20
        self.polygon([b, (b[0]-size*math.cos(theta-.45), b[1]-size*math.sin(theta-.45)),
                      (b[0]-size*math.cos(theta+.45), b[1]-size*math.sin(theta+.45))], color)

    def save(self, stem: Path):
        stem.parent.mkdir(parents=True, exist_ok=True)
        self.image.save(stem.with_suffix(".jpg"), "JPEG", quality=96, subsampling=0, optimize=True, dpi=(300, 300))
        stem.with_suffix(".svg").write_text("\n".join(self.svg + ["</svg>"]), encoding="utf-8")


def human(c: Canvas):
    # A generic front-facing silhouette. It is not a photograph or patient image.
    for points in [[(459, 832), (344, 1080), (298, 1356)], [(759, 832), (872, 1080), (913, 1356)]]:
        c.line(points, BODY_EDGE, 116, rounded=True)
        c.line(points, BODY, 108, rounded=True)
    c.ellipse((247, 1321, 347, 1476), BODY, BODY_EDGE)
    c.ellipse((863, 1321, 963, 1476), BODY, BODY_EDGE)
    c.polygon([(466, 1338), (600, 1355), (579, 1590), (557, 1810), (439, 1810), (443, 1580)], BODY, BODY_EDGE)
    c.polygon([(611, 1355), (746, 1338), (771, 1580), (777, 1810), (659, 1810), (634, 1590)], BODY, BODY_EDGE)
    c.ellipse((419, 1770, 559, 1841), BODY, BODY_EDGE)
    c.ellipse((657, 1770, 797, 1841), BODY, BODY_EDGE)
    c.rect((555, 692, 653, 812), BODY, BODY_EDGE, radius=35)
    c.polygon([(459, 788), (526, 760), (681, 760), (759, 788), (795, 994),
               (764, 1207), (739, 1405), (472, 1405), (441, 1207), (412, 994)], BODY, BODY_EDGE)
    c.ellipse((485, 470, 723, 739), BODY, BODY_EDGE, 4)
    # Facial landmarks establish a human form without depicting an identity.
    c.line([(550, 588), (566, 588)], BODY_EDGE, 5, rounded=True)
    c.line([(641, 588), (657, 588)], BODY_EDGE, 5, rounded=True)
    c.line([(606, 601), (601, 639), (614, 639)], BODY_EDGE, 3)
    c.line([(576, 670), (635, 670)], BODY_EDGE, 3, rounded=True)

    # ECG chest electrodes and lead wires.
    c.line([(528, 916), (578, 1045), (658, 1089)], ECG, 4)
    c.line([(680, 916), (658, 1089)], ECG, 4)
    for x, y in [(528, 916), (680, 916), (658, 1089)]:
        c.ellipse((x-24, y-24, x+24, y+24), "white", ECG, 5)
        c.ellipse((x-8, y-8, x+8, y+8), ECG)

    # Respiration belt around the torso, including a visible sensor unit.
    c.rect((433, 1164, 777, 1212), "#BBDCED", RESP, 4, radius=10)
    c.rect((641, 1148, 723, 1228), "white", RESP, 5, radius=12)
    c.line([(655, 1187), (671, 1170), (687, 1202), (706, 1187)], RESP, 4)

    # Upper-arm oscillometric blood-pressure cuff; follows the arm angle.
    c.polygon([(336, 923), (430, 969), (388, 1078), (292, 1035)], "#DCCCE8", BP, 5)
    c.polygon([(359, 953), (399, 973), (371, 1042), (332, 1024)], "white", BP, 3)
    c.line([(299, 1020), (231, 1067), (222, 1145)], BP, 5, rounded=True)
    c.ellipse((195, 1136, 248, 1189), "white", BP, 4)

    # Wrist EDA unit and paired skin electrodes.
    c.rect((864, 1325, 962, 1377), "#BDE4D7", EDA, 4, radius=12)
    c.rect((890, 1313, 938, 1390), "white", EDA, 4, radius=10)
    for x in (902, 923):
        c.ellipse((x-5, 1345, x+5, 1355), EDA)

    # Four sensor callouts. Lines terminate at the physical attachments.
    c.line([(696, 901), (800, 821), (834, 691)], ECG, 4)
    c.text(846, 640, "ECG", 40, ECG, True)
    c.text(846, 690, "Chest electrodes", 29, MUTED)
    c.line([(722, 1182), (827, 1115), (846, 1037)], RESP, 4)
    c.text(856, 994, "Respiration", 40, RESP, True)
    c.text(856, 1045, "Thoracic belt", 29, MUTED)
    c.line([(335, 944), (242, 845), (107, 845)], BP, 4)
    c.text(105, 733, "Blood pressure", 39, BP, True)
    c.text(105, 787, "Upper-arm cuff", 29, MUTED)
    c.line([(933, 1377), (1022, 1467), (1088, 1467)], EDA, 4)
    c.text(920, 1510, "EDA / GSR", 40, EDA, True)
    c.text(920, 1562, "Wrist sensor", 29, MUTED)
    c.text(605, 1890, "Generic instrumented participant", 33, MUTED, center=True)


def waveform(c: Canvas, x, y, name, detail, color, kind):
    c.text(x, y, name, 42, color, True)
    c.text(x+460, y+8, detail, 27, MUTED)
    box = (x, y+68, x+1050, y+252)
    c.rect(box, "#FBFCFE", BORDER, 2, radius=12)
    for gx in range(x+30, x+1040, 80):
        c.line([(gx, y+78), (gx, y+242)], "#EDF1F6", 1)
    for gy in (y+102, y+156, y+210):
        c.line([(x+14, gy), (x+1035, gy)], "#EDF1F6", 1)
    points = []
    for i in range(700):
        t = i/699
        if kind == "ecg":
            phase = (t*6) % 1
            value = (.10*math.exp(-((phase-.17)/.055)**2)
                     -.18*math.exp(-((phase-.36)/.023)**2)
                     +1.05*math.exp(-((phase-.40)/.014)**2)
                     -.30*math.exp(-((phase-.44)/.025)**2)
                     +.22*math.exp(-((phase-.68)/.10)**2))
            offset = -70*value
        elif kind == "resp":
            offset = -57*math.sin(t*math.pi*7) - 6*math.sin(t*math.pi*17)
        elif kind == "bp":
            envelope = math.sin(math.pi*t)**1.4
            offset = 58*(t-.5) - 33*envelope*math.sin(t*math.pi*38)
        else:
            value = .1*t + .65*math.exp(-max(0, t-.24)/.14)*(1-math.exp(-max(0, t-.24)/.015))
            value += .80*math.exp(-max(0, t-.65)/.16)*(1-math.exp(-max(0, t-.65)/.018))
            offset = 35-100*value + 2*math.sin(t*math.pi*31)
        points.append((x+18+t*1014, y+172+offset))
    c.line(points, color, 5, rounded=True)
    c.arrow([(x+1068, y+160), (2585, y+160), (2680, 1055)], color, 5)


def transformer(c: Canvas):
    # A large visual stack rather than a text-only flow box.
    for dx, dy, fill in [(62, -66, "#ECF2F9"), (31, -33, "#E2EBF6"), (0, 0, "#F7FAFD")]:
        c.rect((2920+dx, 675+dy, 3810+dx, 1320+dy), fill, "#A8BBD1", 3, radius=30)
    c.text(3365, 720, "BioTransformer", 61, MODEL, True, center=True)
    c.text(3365, 802, "OFFLINE TRAINING", 28, MUTED, True, center=True)
    # Self-attention: three token rows with cross-token connections.
    xs = [3055, 3195, 3335, 3475, 3615, 3755]
    for row, yy in enumerate((914, 1054, 1194)):
        if row:
            for i, xx in enumerate(xs):
                for j in (i, (i+1) % len(xs), (i+3) % len(xs)):
                    c.line([(xx, yy-140+19), (xs[j], yy-19)], "#B9CBDD", 2)
        for i, xx in enumerate(xs):
            c.ellipse((xx-20, yy-20, xx+20, yy+20), "white", MODEL, 4)
    c.text(3365, 1390, "12 encoder layers  |  hidden dimension 768", 32, INK, True, center=True)
    c.text(3365, 1442, "12 attention heads  |  85.16M parameters", 31, MUTED, center=True)
    c.arrow([(2682, 1055), (2902, 1055)], MODEL, 8)
    c.text(2750, 942, "[B, 4, T]", 31, MODEL, True, center=True)
    c.text(2750, 990, "windows", 29, MUTED, center=True)
    c.ellipse((2666, 1041, 2694, 1069), MODEL)

    c.arrow([(3365, 1488), (3365, 1585)], MODEL, 6)
    c.text(3365, 1621, "Learn from multimodal signals", 39, INK, True, center=True)
    c.rect((2860, 1710, 3350, 1880), "#F3F8FD", "#AFC4DC", 3, radius=20)
    c.rect((3410, 1710, 3900, 1880), "#F3F8FD", "#AFC4DC", 3, radius=20)
    c.text(3105, 1735, "Masked reconstruction", 30, MODEL, True, center=True)
    c.text(3105, 1784, "Self-supervised MSE", 28, MUTED, center=True)
    c.text(3655, 1735, "Labeled-state learning", 30, MODEL, True, center=True)
    c.text(3655, 1784, "Optional classification CE", 28, MUTED, center=True)
    c.arrow([(3365, 1668), (3365, 1693), (3105, 1693), (3105, 1710)], MODEL, 4)
    c.arrow([(3365, 1668), (3365, 1693), (3655, 1693), (3655, 1710)], MODEL, 4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", default="C:/Windows/Fonts/arial.ttf")
    parser.add_argument("--bold-font", default="C:/Windows/Fonts/arialbd.ttf")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/assets/figure0_human_sensor_training")
    args = parser.parse_args()
    c = Canvas(args.font, args.bold_font)
    c.text(90, 70, "Multisensor physiological data for AI training", 76, INK, True)
    c.text(94, 178, "Conceptual illustration: an instrumented participant, physiological waveforms, and offline Transformer learning", 34, MUTED)
    c.line([(90, 260), (3910, 260)], BORDER, 3)
    c.text(90, 306, "A", 42, INK, True)
    c.text(145, 309, "Instrumented participant", 40, INK, True)
    c.text(1400, 306, "B", 42, INK, True)
    c.text(1455, 309, "Multimodal sensor signals", 40, INK, True)
    c.text(2900, 306, "C", 42, INK, True)
    c.text(2955, 309, "AI model training", 40, INK, True)
    c.text(1400, 383, "Illustrative traces, not measured clinical data", 29, MUTED)
    human(c)
    for y, color in ((640, ECG), (960, RESP), (1280, BP), (1600, EDA)):
        c.arrow([(1190, y), (1374, y)], color, 5)
    waveform(c, 1400, 480, "ECG", "electrical cardiac activity", ECG, "ecg")
    waveform(c, 1400, 800, "Respiration", "thoracic expansion", RESP, "resp")
    waveform(c, 1400, 1120, "Blood pressure", "illustrative cuff recording", BP, "bp")
    waveform(c, 1400, 1440, "EDA / GSR", "skin conductance", EDA, "eda")

    c.rect((1380, 1794, 2580, 1959), "#F7F9FC", BORDER, 2, radius=18)
    # Dataset sheets convey stored offline recordings rather than a live diagnosis.
    c.rect((1414, 1834, 1476, 1914), "white", "#94A8BE", 3, radius=5)
    c.rect((1428, 1823, 1490, 1903), "white", "#94A8BE", 3, radius=5)
    for y in (1843, 1862, 1881):
        c.line([(1441, y), (1479, y)], "#94A8BE", 3)
    c.text(1520, 1816, "De-identified clinical signals (not distributed)", 32, INK, True)
    c.text(1520, 1870, "External alignment / resampling / subject-level split", 28, MUTED)
    c.text(1520, 1914, "Windowing + missing-channel mask; normalization in model", 27, MUTED)
    transformer(c)
    c.line([(90, 2030), (3910, 2030)], BORDER, 3)
    c.text(94, 2072, "Schematic person and synthetic waveforms only. Public examples are synthetic; clinical signals are not distributed.", 30, MUTED)
    c.text(94, 2122, "Offline training concept, not real-time diagnosis. Sensor acquisition, label definitions and clinical validation are separate study procedures.", 29, MUTED)
    c.save(args.output)
    print(f"Created {args.output.with_suffix('.jpg')} ({WIDTH} x {HEIGHT}) and editable SVG")


if __name__ == "__main__":
    main()

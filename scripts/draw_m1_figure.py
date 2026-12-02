"""Draw the implemented M1 neural architecture as editable SVG and high-res JPG.

The diagram follows src/gdtaid/m1_biosignal.py and configs/m1_85m.json.
No clinical signal samples or model outputs are used. All waveforms are drawn
procedurally as schematic illustrations. Run: python -m scripts.draw_m1_figure
"""
from __future__ import annotations

import argparse
from html import escape
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
INK = "#1E2C3A"
EDGE = "#314254"
MUTED = "#5B6876"
BLUE = "#E2EFFB"
BLUE_EDGE = "#3D6A9B"
GRAY = "#F3F5F7"
GREEN = "#DFF2EC"
GREEN_EDGE = "#2E7A6B"
WHITE = "#FFFFFF"


class Figure:
    """One primitive list emitted simultaneously as SVG and raster artwork."""
    def __init__(self, width, height, font, bold):
        self.width, self.height = width, height
        self.image = Image.new("RGB", (width, height), WHITE)
        self.draw = ImageDraw.Draw(self.image)
        self.font_path, self.bold_path = str(font), str(bold)
        self.fonts = {}
        self.svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
                    '<title>Implemented BioTransformer neural architecture</title>',
                    '<desc>Gated four-channel biosignal patch transformer with twelve pre-norm encoder layers, state classification, entropy uncertainty and masked reconstruction.</desc>',
                    f'<rect width="{width}" height="{height}" fill="white"/>']

    def font(self, size, bold=False):
        key = (size, bold)
        if key not in self.fonts:
            self.fonts[key] = ImageFont.truetype(self.bold_path if bold else self.font_path, size)
        return self.fonts[key]

    def text(self, x, y, value, size=36, bold=False, color=INK, center=False):
        # Coordinates specify a typographic centre vertically in both formats.
        self.draw.text((x, y), value, font=self.font(size, bold), fill=color,
                       anchor="mm" if center else "lm")
        self.svg.append(f'<text x="{x}" y="{y}" font-family="Arial, Helvetica, sans-serif" font-size="{size}" font-weight="{700 if bold else 400}" fill="{color}" text-anchor="{"middle" if center else "start"}" dominant-baseline="central">{escape(value)}</text>')

    def rect(self, box, fill=GRAY, border=EDGE, width=3, radius=8, dashed=False):
        x, y, right, bottom = box
        self.draw.rounded_rectangle(box, radius=radius, fill=fill, outline=border, width=width)
        dash = ' stroke-dasharray="15 10"' if dashed else ''
        self.svg.append(f'<rect x="{x}" y="{y}" width="{right-x}" height="{bottom-y}" rx="{radius}" fill="{fill}" stroke="{border}" stroke-width="{width}"{dash}/>')

    def line(self, points, color=EDGE, width=4, dashed=False):
        for a, b in zip(points, points[1:]):
            length = math.dist(a, b)
            if dashed:
                for offset in range(0, int(length), 25):
                    first, last = offset / length, min(offset + 14, length) / length
                    self.draw.line((a[0] + (b[0]-a[0])*first, a[1] + (b[1]-a[1])*first,
                                    a[0] + (b[0]-a[0])*last, a[1] + (b[1]-a[1])*last), fill=color, width=width)
            else:
                self.draw.line((a, b), fill=color, width=width)
        point_string = " ".join(f"{x},{y}" for x, y in points)
        dash = ' stroke-dasharray="14 11"' if dashed else ''
        self.svg.append(f'<polyline points="{point_string}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round"{dash}/>')

    def arrow(self, points, color=EDGE, dashed=False, width=4):
        self.line(points, color, width, dashed)
        a, b = points[-2], points[-1]
        angle = math.atan2(b[1]-a[1], b[0]-a[0])
        head = 18
        triangle = [b, (b[0]-head*math.cos(angle-0.48), b[1]-head*math.sin(angle-0.48)),
                    (b[0]-head*math.cos(angle+0.48), b[1]-head*math.sin(angle+0.48))]
        self.draw.polygon(triangle, fill=color)
        self.svg.append(f'<polygon points="{" ".join(f"{x},{y}" for x,y in triangle)}" fill="{color}"/>')

    def circle(self, center, radius=35, value="+"):
        x, y = center
        self.draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=WHITE, outline=EDGE, width=4)
        self.svg.append(f'<circle cx="{x}" cy="{y}" r="{radius}" fill="white" stroke="{EDGE}" stroke-width="4"/>')
        self.text(x, y-1, value, 49, center=True)

    def node(self, x, y, width, height, lines, trainable=False, loss=False, size=36):
        fill, edge = (GREEN, GREEN_EDGE) if loss else (BLUE, BLUE_EDGE) if trainable else (GRAY, EDGE)
        self.rect((x, y, x+width, y+height), fill, edge)
        gap = size * 1.34
        for index, value in enumerate(lines):
            yy = y + height/2 + (index-(len(lines)-1)/2)*gap
            self.text(x+width/2, yy, value, size, bold=index==0, center=True)

    def point(self, x, y):
        self.draw.ellipse((x-7,y-7,x+7,y+7), fill=EDGE)
        self.svg.append(f'<circle cx="{x}" cy="{y}" r="7" fill="{EDGE}"/>')

    def save(self, output):
        output.mkdir(parents=True, exist_ok=True)
        (output / "figure1_bio_transformer.svg").write_text("\n".join(self.svg + ["</svg>"]), encoding="utf-8")
        self.image.save(output / "figure1_bio_transformer.jpg", "JPEG", quality=96, subsampling=0, optimize=True, dpi=(300,300))


def draw_figure(font: Path, bold: Path, output: Path):
    f = Figure(4200, 3010, font, bold)
    f.text(95, 85, "Figure 1  |  BioTransformer: gated multichannel biosignal baseline", 61, True)
    f.text(98, 165, "Implemented configuration: C = 4, patch size = 32, D = 768, 12 layers, 12 heads, FFN = 3072; 85,162,787 parameters", 35, color=MUTED)
    f.line([(90,222),(4110,222)], "#B9C3CE", 2)

    # Panel (a): exact forward order up to the transformer encoder.
    f.text(95, 290, "(a)  Input conditioning and token sequence", 44, True)
    f.text(105, 420, "Aligned sensor windows", 36, True)
    f.text(105, 475, "X: [B, 4, T]", 34)
    waveform_colors = ["#3D6A9B", "#2E7A6B", "#7A68A3", "#B07D44"]
    for channel in range(4):
        y = 610 + channel*95
        f.text(105, y, f"ch {channel+1}", 28, color=MUTED)
        points = []
        for step in range(140):
            xx = 210 + step*2.8
            phase = step/139*math.pi*6
            yy = y + 24*math.sin(phase*(1+channel*0.18)) + 5*math.sin(phase*4+channel)
            points.append((xx, yy))
        f.line(points, waveform_colors[channel], 4)
    f.text(110, 1040, "Schematic waveforms; not clinical samples", 27, color=MUTED)
    f.arrow([(610,740),(715,740)])
    f.node(730, 640, 385, 200, ["Zero missing channels", "Per-channel norm"], size=32)
    f.text(922, 910, "(x - mean) / sqrt(var + 1e-6)", 27, color=MUTED, center=True)
    f.arrow([(1125,740),(1230,740)])
    f.node(1245, 640, 300, 200, ["Patchify", "T / 32 = P"], size=36)
    f.text(1395, 900, "[B, 4, P, 32]", 32, center=True)
    f.text(1395, 955, "1 ≤ P ≤ 64", 30, color=MUTED, center=True)
    f.arrow([(1555,740),(1670,740)])
    f.node(1685, 640, 300, 200, ["Linear", "32 → 768"], trainable=True, size=37)
    f.arrow([(1995,740),(2100,740)])
    f.node(2115, 640, 360, 200, ["Replace masked", "patch embeddings"], size=33)
    f.node(2125, 390, 340, 130, ["Learned mask token", "[768]"], trainable=True, size=30)
    f.arrow([(2295,530),(2295,630)], BLUE_EDGE)
    f.text(2295, 940, "M = Bernoulli(r) AND observed", 28, color=MUTED, center=True)
    f.text(2295, 982, "At least one target when r > 0", 26, color=MUTED, center=True)
    f.arrow([(2295,900),(2295,850)], MUTED, dashed=True)
    f.arrow([(2485,740),(2595,740)])
    f.node(2610, 640, 425, 200, ["Quality gate", "z · q · sigmoid(Wq + b)"], trainable=True, size=31)
    f.node(2610, 1015, 425, 120, ["Quality q: [B, 4], 0…1"], size=30)
    f.arrow([(2822,1005),(2822,850)], MUTED, dashed=True)
    f.arrow([(3045,740),(3120,740)])
    f.circle((3155,740), 35)
    f.node(2910, 390, 490, 130, ["Channel + position embeddings", "[4, 768] + [64, 768]"], trainable=True, size=29)
    f.arrow([(3155,530),(3155,695)], BLUE_EDGE)
    f.arrow([(3200,740),(3280,740)])
    for row in range(4):
        for column in range(6):
            fill = BLUE if row != 3 else "#E8ECEF"
            f.rect((3300+column*40,635+row*49,3332+column*40,674+row*49), fill, BLUE_EDGE if row != 3 else "#9AA7B3", 2, 2)
    f.text(3418, 900, "Flatten C × P", 32, center=True)
    f.text(3418, 950, "Z0: [B, 4P, 768]", 30, center=True)
    f.arrow([(3560,740),(3710,740)])
    for offset in [28,14,0]:
        f.rect((3740+offset,605-offset,4065+offset,875-offset), BLUE, BLUE_EDGE, 3, 7)
    f.text(3900, 675, "Encoder", 42, True, center=True)
    f.text(3900, 745, "12 ×", 46, True, center=True)
    f.text(3900, 815, "detail in (b)", 29, color=MUTED, center=True)
    f.arrow([(3900,900),(3900,1280),(3150,1280),(3150,1430)])
    f.text(3730, 1180, "Z12: [B, 4P, 768]", 31, color=MUTED, center=True)

    f.node(110, 1120, 500, 110, ["Observed-channel mask m: [B, 4]"], size=28)
    f.arrow([(610,1175),(690,1175),(690,890),(820,890),(820,850)], MUTED, dashed=True)
    f.text(800, 1080, "m also masks attention keys, pooling and reconstruction targets.", 31, color=MUTED)
    f.text(800, 1145, "At least one observed channel per sample; inputs must already be aligned.", 30, color=MUTED)
    f.line([(90,1330),(4110,1330)], "#B9C3CE", 2)

    # Panel (b): norm_first=True TransformerEncoderLayer in the precise residual order.
    f.text(95, 1400, "(b)  One pre-norm encoder layer (12 independent layers)", 42, True)
    f.text(135, 1570, "z_l", 38, True)
    f.arrow([(135,1700),(235,1700)])
    f.node(250, 1620, 255, 160, ["LayerNorm", "D = 768"], trainable=True, size=33)
    f.arrow([(515,1700),(605,1700)])
    f.node(620, 1600, 440, 200, ["Multi-head attention", "12 heads × 64 dims", "attention dropout = 0.1"], trainable=True, size=30)
    f.arrow([(1070,1700),(1165,1700)])
    f.node(1180, 1620, 245, 160, ["Dropout", "p = 0.1"], size=34)
    f.arrow([(1435,1700),(1530,1700)])
    f.circle((1570,1700), 35)
    f.line([(145,1700),(145,1510),(1570,1510),(1570,1650)])
    f.arrow([(1570,1620),(1570,1665)])
    f.point(145,1700)
    f.text(850, 1468, "residual connection", 28, color=MUTED, center=True)
    f.arrow([(1570,1745),(1570,2140)])
    f.point(1570,1950)
    f.node(1420, 2155, 300, 170, ["LayerNorm", "D = 768"], trainable=True, size=34)
    f.arrow([(1405,2240),(1270,2240)])
    f.node(760, 2120, 495, 240, ["Linear 768 → 3072", "GELU → Dropout(0.1)", "Linear 3072 → 768"], trainable=True, size=32)
    f.arrow([(745,2240),(655,2240)])
    f.node(400, 2160, 240, 160, ["Dropout", "p = 0.1"], size=34)
    f.arrow([(385,2240),(235,2240)])
    f.circle((190,2240), 35)
    f.arrow([(1570,1950),(1840,1950),(1840,2500),(190,2500),(190,2280)])
    f.arrow([(190,2200),(190,1990)])
    f.text(190, 1935, "z_(l+1)", 35, True, center=True)
    f.text(900, 1880, "key padding mask", 29, color=MUTED)
    f.text(900, 1925, "repeat(NOT m, P)", 29, color=MUTED)
    f.arrow([(840,1950),(840,1810)], MUTED, dashed=True)
    f.text(1040, 2560, "FFN width: 3072    •    GELU activation    •    Two residual additions", 28, color=MUTED, center=True)
    f.text(1040, 2620, "Gated preset uses dense cross-channel attention; no causal attention mask.", 28, color=MUTED, center=True)
    f.line([(2020,1380),(2020,2745)], "#CED5DD", 2)

    # Panel (c): final norm is applied once after the stack, before either readout.
    f.text(2090, 1400, "(c)  State and reconstruction objectives", 42, True)
    f.node(2680, 1450, 960, 130, ["Final LayerNorm (768)"], trainable=True, size=36)
    f.arrow([(3160,1590),(3160,1640)])
    f.node(2680, 1655, 960, 115, ["Reshape H: [B, 4, P, 768]"], size=35)
    f.arrow([(3160,1780),(3160,1840),(2565,1840),(2565,1910)])
    f.arrow([(3160,1840),(3650,1840),(3650,1910)])
    f.point(3160,1840)
    f.node(2140, 1925, 850, 150, ["Mean pooling over observed (c, p)", "h: [B, 768]"], size=33)
    f.node(3315, 1925, 700, 150, ["Reconstruction head", "Linear 768 → 32 per token"], trainable=True, size=32)
    f.arrow([(2565,2085),(2565,2130),(2325,2130),(2325,2180)])
    f.node(2150, 2195, 350, 145, ["State head", "Linear 768 → 3"], trainable=True, size=31)
    f.arrow([(2510,2267),(2635,2267)])
    f.node(2650, 2195, 350, 145, ["Softmax", "p: [B, 3]"], size=33)
    f.arrow([(2825,2350),(2825,2410)])
    f.node(2635, 2425, 380, 145, ["Entropy uncertainty", "-sum(p log p) / log 3"], size=28)
    f.text(2825, 2620, "Uncalibrated research score", 28, color=MUTED, center=True)
    f.arrow([(2325,2350),(2325,2530)], GREEN_EDGE)
    f.node(2140, 2545, 370, 150, ["L_state = CE", "Expert-defined labels y"], loss=True, size=28)
    f.arrow([(3650,2085),(3650,2230)])
    f.text(3650, 2150, "Normalized patches: [B, 4, P, 32]", 29, center=True)
    f.node(3315, 2245, 700, 210, ["L_recon = masked MSE", "Only M AND observed targets", "Compared with normalized input patches"], loss=True, size=29)
    f.text(3650, 2535, "Reconstruction output may be de-normalized", 28, color=MUTED, center=True)
    f.text(3650, 2585, "to [B, 4, T]; the MSE stays normalized.", 28, color=MUTED, center=True)
    f.text(2085, 2745, "Semantic state mapping is external and explicit; class IDs are not clinical diagnoses.", 30, color=MUTED)

    f.line([(90,2810),(4110,2810)], "#B9C3CE", 2)
    f.rect((100,2850,145,2890), BLUE, BLUE_EDGE, 2, 4)
    f.text(165,2870,"Trainable parameters",30)
    f.rect((620,2850,665,2890), GRAY, EDGE, 2, 4)
    f.text(685,2870,"Operation / no parameters",30)
    f.rect((1190,2850,1235,2890), GREEN, GREEN_EDGE, 2, 4)
    f.text(1255,2870,"Training objective",30)
    f.line([(1700,2870),(1810,2870)], MUTED, 4, True)
    f.text(1830,2870,"Mask / conditioning",30)
    f.text(100,2950,"Implemented baseline in m1_biosignal.py; independently drawn, not a figure reproduced from PhysioWave or another paper. No clinical validation claimed.",29,color=MUTED)
    f.save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", type=Path, default=Path("C:/Windows/Fonts/arial.ttf"))
    parser.add_argument("--bold-font", type=Path, default=Path("C:/Windows/Fonts/arialbd.ttf"))
    parser.add_argument("--output-dir", type=Path, default=ROOT / "docs" / "assets")
    args = parser.parse_args()
    if not args.font.is_file() or not args.bold_font.is_file():
        parser.error("Provide a Unicode TrueType --font and --bold-font")
    draw_figure(args.font, args.bold_font, args.output_dir)
    print("Wrote editable figure1_bio_transformer.svg and 4200x3010 JPG")


if __name__ == "__main__":
    main()

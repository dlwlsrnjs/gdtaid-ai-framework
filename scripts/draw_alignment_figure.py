"""Draw the implemented LoRA, DPO and discrete CQL computational graphs.

Both outputs are rendered from the same vector-like primitives. Requires
Pillow only; no model, data, network service or external figure is used.
Run from the repository root: python -m scripts.draw_alignment_figure
"""
from __future__ import annotations

from html import escape
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "assets"
SCALE = 2
WIDTH, HEIGHT = 2100, 1800
INK = "#1E2C3A"
EDGE = "#314254"
BLUE = "#E2EFFB"
BLUE_EDGE = "#3D6A9B"
GRAY = "#F3F5F7"
GREEN = "#DFF2EC"
GREEN_EDGE = "#2E7A6B"
MUTED = "#607384"
PALE_EDGE = "#BCC9D4"


class Figure:
    def __init__(self):
        self.image = Image.new("RGB", (WIDTH * SCALE, HEIGHT * SCALE), "white")
        self.draw = ImageDraw.Draw(self.image)
        self.svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH*SCALE}" height="{HEIGHT*SCALE}" viewBox="0 0 {WIDTH} {HEIGHT}">',
                    '<rect width="100%" height="100%" fill="white"/>',
                    '<title>Implemented neural architectures and objectives for LoRA SFT, weighted DPO, risk classification, and discrete CQL</title>',
                    '<desc>Three computational graph panels. Backbone architectures are selected from local Hugging Face models at runtime. Only implemented paths are shown.</desc>']
        self.fonts = {}

    def font(self, size, bold=False):
        key = size, bold
        if key not in self.fonts:
            candidates = [Path("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"),
                          Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")]
            path = next((p for p in candidates if p.exists()), None)
            if path is None:
                raise RuntimeError("Install Arial or DejaVu Sans to reproduce this figure")
            self.fonts[key] = ImageFont.truetype(str(path), int(size * SCALE))
        return self.fonts[key]

    def text(self, x, y, value, size=18, bold=False, color=INK, anchor="middle"):
        # y denotes the visual middle, matching SVG's dominant-baseline.
        # Arial does not cover Unicode math subscripts/superscripts reliably.
        # Use the same explicit ASCII indices in both the raster and SVG output.
        value = str(value).replace("θ̄", "theta_target").translate(str.maketrans({
            "₀": "0", "ₜ": "_t", "ᵢ": "_i", "⁺": "+", "⁻": "-", "⁶": "^6", "²": "^2", "∈": " in "}))
        self.draw.text((x*SCALE, y*SCALE), value, font=self.font(size, bold),
                       fill=color, anchor={"middle": "mm", "start": "lm", "end": "rm"}[anchor])
        self.svg.append(f'<text x="{x}" y="{y}" font-family="Arial, DejaVu Sans, sans-serif" font-size="{size}" font-weight="{"700" if bold else "400"}" fill="{color}" text-anchor="{anchor}" dominant-baseline="central">{escape(value)}</text>')

    def lines(self, x, y, values, size=18, gap=25, bold=False, color=INK):
        first = y - (len(values)-1) * gap / 2
        for index, value in enumerate(values):
            self.text(x, first + index*gap, value, size, bold, color)

    def line(self, points, color=EDGE, width=1.6, dashed=False):
        flat = [(x*SCALE, y*SCALE) for x, y in points]
        if dashed:
            for (x1, y1), (x2, y2) in zip(flat, flat[1:]):
                length = math.hypot(x2-x1, y2-y1)
                if length == 0:
                    continue
                for start in range(0, int(length), 13*SCALE):
                    end = min(start+7*SCALE, length)
                    self.draw.line([(x1+(x2-x1)*start/length, y1+(y2-y1)*start/length),
                                    (x1+(x2-x1)*end/length, y1+(y2-y1)*end/length)], fill=color, width=max(1,int(width*SCALE)))
        else:
            self.draw.line(flat, fill=color, width=max(1,int(width*SCALE)), joint="curve")
        attr = ' stroke-dasharray="7 6"' if dashed else ""
        self.svg.append(f'<polyline points="{" ".join(f"{x},{y}" for x,y in points)}" fill="none" stroke="{color}" stroke-width="{width}"{attr}/>')

    def arrow(self, points, color=EDGE, width=1.7, dashed=False, head=9):
        self.line(points, color, width, dashed)
        x, y = points[-1]
        px, py = points[-2]
        angle = math.atan2(y-py, x-px)
        triangle = [(x, y), (x-head*math.cos(angle)+head*.45*math.sin(angle), y-head*math.sin(angle)-head*.45*math.cos(angle)),
                    (x-head*math.cos(angle)-head*.45*math.sin(angle), y-head*math.sin(angle)+head*.45*math.cos(angle))]
        self.draw.polygon([(a*SCALE,b*SCALE) for a,b in triangle], fill=color)
        self.svg.append(f'<polygon points="{" ".join(f"{a},{b}" for a,b in triangle)}" fill="{color}"/>')

    def box(self, x, y, w, h, fill=GRAY, stroke=EDGE, dashed=False, radius=3, width=1.5):
        self.draw.rounded_rectangle((x*SCALE,y*SCALE,(x+w)*SCALE,(y+h)*SCALE), radius=radius*SCALE,
                                    fill=fill, outline=None if dashed else stroke, width=max(1,int(width*SCALE)))
        attr = ' stroke-dasharray="7 6"' if dashed else ""
        self.svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{fill}" stroke="{stroke}" stroke-width="{width}"{attr}/>')
        if dashed:
            self.line([(x,y),(x+w,y),(x+w,y+h),(x,y+h),(x,y)],stroke,width,True)

    def node(self, x, y, r=8, fill=BLUE, stroke=BLUE_EDGE):
        self.draw.ellipse(((x-r)*SCALE,(y-r)*SCALE,(x+r)*SCALE,(y+r)*SCALE), fill=fill, outline=stroke, width=2*SCALE)
        self.svg.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="2"/>')

    def panel(self, y, label, title):
        self.line([(60,y-21),(2040,y-21)], "#C7D0D8", 1)
        self.text(70,y,label,24,True,anchor="start")
        self.text(125,y,title,24,True,anchor="start")

    def save(self):
        OUT.mkdir(parents=True, exist_ok=True)
        self.svg.append("</svg>")
        (OUT/"figure2_alignment_policy.svg").write_text("\n".join(self.svg)+"\n", encoding="utf-8")
        self.image.save(OUT/"figure2_alignment_policy.jpg", quality=96, subsampling=0, dpi=(300,300))


def draw_sft(f):
    f.panel(155,"(a)","M2 · LoRA supervised fine-tuning")
    # Token sequence with explicit completion-only labels.
    f.text(220,238,"Tokenized prompt + response",19,True)
    f.box(85,275,160,62,GRAY)
    f.box(245,275,120,62,BLUE,BLUE_EDGE)
    f.text(165,306,"x: prompt",19)
    f.text(305,306,"y: response",18)
    f.text(225,365,"labels: −100 on prompt / padding",17,color=MUTED)
    f.text(225,392,"response tokens remain supervised",17,color=MUTED)
    f.arrow([(365,306),(420,306)])
    # Opaque, user-selected backbone; show one actually adapted linear layer.
    f.box(425,210,835,290,"white",PALE_EDGE,dashed=True)
    f.text(842,236,"Local HF causal LM · architecture selected at runtime",21,True)
    f.text(488,334,"h",22,True)
    f.arrow([(510,334),(565,334),(565,299),(630,299)])
    f.arrow([(565,334),(565,416),(600,416)])
    f.box(630,265,160,68,GRAY,EDGE,dashed=True)
    f.lines(710,299,["W₀", "frozen linear"],18,23)
    f.box(600,386,120,60,GRAY)
    f.lines(660,416,["Dropout", "p = 0.05"],17,21)
    f.arrow([(720,416),(755,416)])
    f.box(755,386,105,60,BLUE,BLUE_EDGE)
    f.lines(807,416,["A: d → r", "r = 16"],16,21)
    f.arrow([(860,416),(895,416)])
    f.box(895,386,105,60,BLUE,BLUE_EDGE)
    f.lines(947,416,["B: r → d′", "trainable"],16,21)
    f.arrow([(1000,416),(1035,416)])
    f.box(1035,386,105,60,GRAY)
    f.lines(1087,416,["× α/r", "α = 32"],17,21)
    f.node(1160,334,24,"white",EDGE)
    f.text(1160,334,"+",26)
    f.arrow([(790,299),(1160,299),(1160,310)])
    f.arrow([(1140,416),(1160,416),(1160,358)],BLUE_EDGE)
    f.arrow([(1184,334),(1230,334)])
    f.text(842,474,"h′ = W0 h + (α/r) B A Dropout(h) · all-linear targets",17)
    f.arrow([(1260,334),(1320,334)])
    f.box(1320,285,180,98,GRAY)
    f.lines(1410,334,["Token logits", "pθ(y_t | x,y_<t)"],19,27)
    f.arrow([(1500,334),(1580,334)])
    f.box(1580,272,440,124,GREEN,GREEN_EDGE)
    f.lines(1800,334,["L_SFT = CE(logits, labels)", "Only completion tokens contribute", "Prompt / pad labels are ignored"],19,29)
    f.text(1800,435,"Train A,B; keep base weights frozen",18,color=BLUE_EDGE)
    f.text(1800,464,"LoRA r = 16, α = 32 by default",17,color=MUTED)


def draw_dpo(f):
    f.panel(555,"(b)","M4 · Weighted DPO and optional risk classification")
    f.box(85,680,270,130,GRAY)
    f.lines(220,745,["Shared prompt x", "chosen y⁺ / rejected y⁻", "identical truncated prompt"],19,30)
    f.line([(355,745),(410,745)])
    f.node(410,745,4,EDGE,EDGE)
    f.arrow([(410,745),(410,655),(475,655)])
    f.arrow([(410,745),(410,855),(475,855)])
    f.box(475,607,300,96,BLUE,BLUE_EDGE)
    f.lines(625,655,["Policy πθ: causal LM + LoRA", "A,B trainable; W₀ frozen"],19,29)
    f.box(475,807,300,96,GRAY,EDGE,dashed=True)
    f.lines(625,855,["Reference πref: full causal LM", "frozen · no gradient"],19,29)
    f.text(625,742,"DPO disables all nn.Dropout",17,color=MUTED)
    f.text(625,946,"Same token vocabulary and BOS/EOS",17,color=MUTED)
    # Four explicit response log-probability streams.
    for sy,y,expression,color in [(635,625,"ℓθ⁺ = log πθ(y⁺|x)",BLUE_EDGE),
                                  (675,695,"ℓθ⁻ = log πθ(y⁻|x)",BLUE_EDGE),
                                  (835,825,"ℓref⁺ = log πref(y⁺|x)",EDGE),
                                  (875,895,"ℓref⁻ = log πref(y⁻|x)",EDGE)]:
        f.arrow([(775,sy),(825,sy),(825,y),(875,y)],color)
        f.box(875,y-23,300,46,"white",color)
        f.text(1025,y,expression,19,color=color)
    f.text(1025,953,"ℓ = sum over response-token log probabilities",16,color=MUTED)
    f.box(1280,660,315,215,GRAY)
    f.lines(1437,767,["mθ = ℓθ⁺ − ℓθ⁻", "mref = ℓref⁺ − ℓref⁻", "z = β(mθ − mref)", "default β = 0.1"],22,43)
    for y,ey in [(625,700),(695,731),(825,802),(895,833)]:
        f.arrow([(1175,y),(1225,y),(1225,ey),(1280,ey)])
    f.arrow([(1595,767),(1660,767)])
    f.box(1660,695,370,145,GREEN,GREEN_EDGE)
    f.lines(1845,767,["L_DPO = − Σᵢ wᵢ log σ(zᵢ)", "/ Σᵢ wᵢ", "wᵢ = confidenceᵢ × risk_weightᵢ"],20,35)
    f.text(1845,640,"Nonnegative preference weights",18,color=MUTED)
    f.text(1845,902,"Reference streams are detached",17,color=MUTED)
    # Compact separate encoder classifier: architecture comes from local checkpoint.
    f.text(90,1026,"Optional classifier:",18,True,anchor="start")
    f.box(300,996,175,60,GRAY)
    f.text(387,1026,"Text tokens",18)
    f.arrow([(475,1026),(535,1026)])
    f.box(535,985,510,82,BLUE,BLUE_EDGE)
    f.lines(790,1026,["Local HF encoder + classification head", "full fine-tuning · checkpoint-defined architecture"],17,24)
    f.arrow([(1045,1026),(1110,1026)])
    f.box(1110,996,240,60,GRAY)
    f.text(1230,1026,"4 ordered risk logits",18)
    f.arrow([(1350,1026),(1415,1026)])
    f.box(1415,996,390,60,GREEN,GREEN_EDGE)
    f.text(1610,1026,"L_risk = CE(logits, risk label)",19)


def dense_layer(f,x,ys,fill=BLUE,stroke=BLUE_EDGE):
    for y in ys:
        f.node(x,y,11,fill,stroke)


def dense_edges(f,x1,ys1,x2,ys2):
    for y1 in ys1:
        for y2 in ys2:
            f.line([(x1+11,y1),(x2-11,y2)],PALE_EDGE,.7)


def draw_cql(f):
    f.panel(1130,"(c)","M5 · Discrete CQL with a target network and constrained action selection")
    input_ys=[1260,1290,1320,1350,1380,1410]
    hidden_ys=[1245,1275,1305,1335,1365,1395,1425]
    q_ys=[1285,1335,1385]
    f.box(80,1265,220,140,GRAY)
    f.lines(190,1335,["State s ∈ R⁶", "[1, a, n, e, c, m]", "fixed semantic features"],20,33)
    f.arrow([(300,1335),(335,1335)])
    dense_edges(f,360,input_ys,570,hidden_ys)
    dense_edges(f,570,hidden_ys,790,hidden_ys)
    dense_edges(f,790,hidden_ys,1010,q_ys)
    dense_layer(f,360,input_ys,GRAY,EDGE)
    dense_layer(f,570,hidden_ys)
    dense_layer(f,790,hidden_ys)
    dense_layer(f,1010,q_ys)
    f.text(360,1200,"6",20,True)
    f.text(570,1200,"Linear 6 → 128",20,True)
    f.text(790,1200,"Linear 128 → 128",20,True)
    f.text(1010,1200,"Linear 128 → 3",20,True)
    f.text(570,1460,"ReLU",19)
    f.text(790,1460,"ReLU",19)
    f.text(680,1490,"Hidden nodes shown schematically; each hidden layer has 128 units",16,color=MUTED)
    f.text(1085,1263,"reflect",16,anchor="start")
    f.text(1085,1335,"ground",16,anchor="start")
    f.text(1085,1363,"plan",16,anchor="start")
    # Runtime mask is a separate operator, not a change to the output dimension.
    f.arrow([(1021,1285),(1160,1285),(1160,1240),(1210,1240)])
    f.box(1210,1198,385,84,GREEN,GREEN_EDGE)
    f.lines(1402,1240,["Safety-constrained argmax", "a* = argmax a∈A_safe Qθ(s,a)"],19,29)
    f.arrow([(1595,1240),(1650,1240)])
    f.box(1650,1198,380,84,GRAY)
    f.lines(1840,1240,["A_safe empty → abstain", "return None / human review"],19,29)
    # Exact discrete CQL(H) objective: the conservative sum is unmasked.
    f.arrow([(1021,1385),(1160,1385),(1160,1395),(1210,1395)])
    f.box(1210,1322,820,147,GREEN,GREEN_EDGE)
    f.lines(1620,1395,["L = E[(Qθ(s,a_log) − y)²]", "+ λ E[log Σ_a exp Qθ(s,a) − Qθ(s,a_log)]", "λ = 1.0 · conservative sum uses all 3 actions"],21,38)
    # Frozen target path for next-state Bellman values.
    f.box(80,1560,180,82,GRAY)
    f.lines(170,1601,["Next state s′", "logged r, done d"],18,27)
    f.arrow([(260,1601),(335,1601)])
    f.box(335,1550,610,102,GRAY,EDGE,dashed=True)
    f.lines(640,1601,["Frozen Q_target · same 6 → 128 → 128 → 3 network", "ReLU after each hidden layer · no gradient"],18,29)
    f.arrow([(945,1601),(1010,1601)])
    f.box(1010,1550,490,102,GREEN,GREEN_EDGE)
    f.lines(1255,1601,["V(s′) = max over safe a of Q_target(s′,a)", "V = 0 when no next action is allowed"],19,30)
    f.arrow([(1500,1601),(1550,1601)])
    f.box(1550,1550,480,102,GRAY)
    f.lines(1790,1601,["y = r + γ(1 − d)V(s′)", "γ = 0.99 · stop-gradient target"],20,31)
    f.arrow([(1790,1550),(1790,1496),(1920,1496),(1920,1469)])
    f.arrow([(790,1440),(790,1520),(640,1520),(640,1550)],BLUE_EDGE,dashed=True)
    f.text(640,1700,"Polyak: theta_target ← (1 − τ) theta_target + τθ,  τ = 0.01",19,color=BLUE_EDGE)
    f.text(1545,1700,"Masks constrain selection and Bellman maxima, not logsumexp",18,color=MUTED)


def main():
    f=Figure()
    f.text(65,54,"Neural architectures and learning objectives",32,True,anchor="start")
    f.text(65,98,"Implemented baseline graphs · local Hugging Face backbones and offline policy learning",19,color=MUTED,anchor="start")
    legend_y=54
    for x,fill,stroke,label,dashed in [(1400,BLUE,BLUE_EDGE,"trainable",False),(1600,GRAY,EDGE,"frozen",True),(1790,GREEN,GREEN_EDGE,"loss / gate",False)]:
        f.box(x,legend_y-12,32,24,fill,stroke,dashed)
        f.text(x+43,legend_y,label,17,anchor="start")
    draw_sft(f)
    draw_dpo(f)
    draw_cql(f)
    f.text(65,1760,"a: arousal · n: negative affect · e: engagement · c: confidence · m: missing fraction",17,color=MUTED,anchor="start")
    f.text(2035,1760,"Research architecture; synthetic execution checks do not establish clinical efficacy.",16,color=MUTED,anchor="end")
    f.save()
    print("Wrote docs/assets/figure2_alignment_policy.svg and .jpg (4200 × 3600).")


if __name__ == "__main__":
    main()

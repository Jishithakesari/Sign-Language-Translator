"""Draws Fig. 1 and Fig. 2 as SVG (stdlib only) and, if results exist,
Figs. 3-5 (confusion matrices). Render to PNG with render_figs.sh (Edge)."""
import json
import os
import sys
from xml.sax.saxutils import escape

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")
os.makedirs(OUT, exist_ok=True)
FONT = "Arial, Helvetica, sans-serif"
C = dict(conv="#d6e4f5", pool="#eeeeee", lstm="#fbdcbc", dense="#e4e4e4",
         soft="#d3ecd3", inp="#c9dcf2", eval="#f3f3f3", line="#333333")


def svg_open(w, h):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
            f'viewBox="0 0 {w} {h}" font-family="{FONT}">',
            f'<rect width="{w}" height="{h}" fill="white"/>',
            '<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" '
            'markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#333"/></marker></defs>']


def rect(s, x, y, w, h, fill, text, fs=11, bold=False, rx=4):
    s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" '
             f'stroke="{C["line"]}" stroke-width="0.9"/>')
    lines = text.split("\n")
    lh = fs * 1.18
    y0 = y + h / 2 - lh * (len(lines) - 1) / 2 + fs * 0.36
    for i, ln in enumerate(lines):
        s.append(f'<text x="{x + w / 2}" y="{y0 + i * lh:.1f}" font-size="{fs}" '
                 f'text-anchor="middle" font-weight="{"bold" if bold else "normal"}">'
                 f'{escape(ln)}</text>')


def arrow(s, x1, y1, x2, y2):
    s.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#333" '
             f'stroke-width="1" marker-end="url(#a)"/>')


def line(s, x1, y1, x2, y2):
    s.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#333" stroke-width="1"/>')


def fig1():
    W, H = 504, 556
    s = svg_open(W, H)
    rect(s, 40, 8, 424, 40, C["inp"],
         "Normalized landmark sequence\n30 frames × 221 values (hand, arm and lips)",
         fs=11.5, bold=True)
    conv1 = ("conv", "Conv1D 32, k=3 + MaxPool 4\n(applied to each frame)")
    conv2 = ("conv", "Conv1D 64, k=3 + MaxPool 4\n(applied to each frame)")
    flat = ("pool", "Flatten (each frame)")
    cols = [
        ("CNN", 8, [conv1, conv2, flat, ("pool", "Average over 30 frames\n(no temporal order)"),
                    ("dense", "Dense 64, ReLU\n+ Dropout 0.5"), ("soft", "Dense 19, Softmax")]),
        ("CNN-LSTM", 172, [conv1, conv2, flat, ("lstm", "LSTM 64 (sequence)\n+ Batch normalization"),
                           ("lstm", "LSTM 32"), ("dense", "Dense 32, ReLU\n+ Dropout 0.5"),
                           ("soft", "Dense 19, Softmax")]),
        ("RNN-LSTM", 336, [("lstm", "LSTM 128 (sequence)\n+ Dropout 0.5"),
                           ("lstm", "LSTM 256 (sequence)\n+ Dropout 0.5"),
                           ("lstm", "LSTM 128\n+ Batch normalization"),
                           ("dense", "Dense 128, ReLU\n+ Dropout 0.3"), ("soft", "Dense 19, Softmax")]),
    ]
    bw, bh, gap = 160, 34, 16
    line(s, 88, 60, 416, 60)
    line(s, 252, 48, 252, 60)
    top = 80
    for name, x, layers in cols:
        cx = x + bw / 2
        arrow(s, cx, 60, cx, top)
        rect(s, x, top, bw, 26, "white", name + " model", fs=12, bold=True)
        step = 52
        y = top + 26 + 16
        prev = top + 26
        for kind, txt in layers:
            arrow(s, cx, prev, cx, y)
            rect(s, x, y, bw, bh, C[kind], txt, fs=10.5)
            prev = y + bh
            y += step
        arrow(s, cx, prev, cx, 486)
    rect(s, 8, 486, 488, 30, C["eval"],
         "Same input, folds, test videos and metrics for all three models", fs=11)
    # legend
    lx, ly = 18, 532
    for kind, lab in [("conv", "Convolution"), ("pool", "Pooling / reshaping"),
                      ("lstm", "LSTM"), ("dense", "Dense"), ("soft", "Output")]:
        s.append(f'<rect x="{lx}" y="{ly}" width="14" height="11" fill="{C[kind]}" '
                 f'stroke="#333" stroke-width="0.7"/>')
        s.append(f'<text x="{lx + 18}" y="{ly + 9.5}" font-size="10.5">{lab}</text>')
        lx += 18 + len(lab) * 5.6 + 16
    s.append("</svg>")
    open(os.path.join(OUT, "fig1.svg"), "w", encoding="utf-8").write("\n".join(s))
    return W, H


def fig2():
    W, H = 504, 330
    s = svg_open(W, H)
    rect(s, 8, 10, 140, 62, C["inp"], "Input\nwebcam frames or\ndataset recording", fs=11)
    rect(s, 182, 10, 140, 62, C["inp"], "MediaPipe Holistic\nskeletal landmarks\n(pose, face, hands)", fs=11)
    rect(s, 356, 10, 140, 62, C["inp"], "Pre-processing\nmouth-centred normalization,\n30 frames × 221\nvalues", fs=10)
    arrow(s, 148, 41, 182, 41)
    arrow(s, 322, 41, 356, 41)
    # fan out to models
    line(s, 426, 72, 426, 92)
    line(s, 78, 92, 426, 92)
    xs = [8, 182, 356]
    names = [("CNN model", C["conv"]), ("CNN-LSTM model", "#e7dfef"), ("RNN-LSTM model", C["lstm"])]
    for x, (n, col) in zip(xs, names):
        arrow(s, x + 70, 92, x + 70, 112)
        rect(s, x, 112, 140, 40, col, n, fs=11.5, bold=True)
        arrow(s, x + 70, 152, x + 70, 176)
    rect(s, 8, 176, 488, 40, C["soft"],
         "Softmax output of each model: predicted sign label and confidence", fs=11)
    arrow(s, 252, 216, 252, 240)
    rect(s, 8, 240, 488, 80, C["eval"],
         "Comparison on identical test recordings (5-fold cross-validation)\n"
         "Accuracy, precision, recall, F1-score, confusion matrix\n"
         "Parameters, model size and CPU inference latency", fs=11)
    s.append("</svg>")
    open(os.path.join(OUT, "fig2.svg"), "w", encoding="utf-8").write("\n".join(s))
    return W, H


def cm_fig(cm, classes, fname, title, palette):
    n = len(classes)
    cell = 24
    left, topm = 80, 30
    W, H = left + n * cell + 60, topm + n * cell + 92
    s = svg_open(W, H)
    s.append(f'<text x="{left + n * cell / 2}" y="18" font-size="12" text-anchor="middle" '
             f'font-weight="bold">{escape(title)}</text>')
    vmax = max(max(r) for r in cm) or 1
    for i in range(n):
        for j in range(n):
            v = cm[i][j]
            t = v / vmax
            col = palette(t)
            x, y = left + j * cell, topm + i * cell
            s.append(f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" fill="{col}" '
                     f'stroke="#ffffff" stroke-width="0.5"/>')
            tc = "white" if t > 0.55 else "#222"
            fsz = 8 if v >= 100 else 9.5
            s.append(f'<text x="{x + cell / 2}" y="{y + cell / 2 + 3.2}" font-size="{fsz}" '
                     f'text-anchor="middle" fill="{tc}">{v}</text>')
        s.append(f'<text x="{left - 4}" y="{topm + i * cell + cell / 2 + 3.8}" font-size="10" '
                 f'text-anchor="end">{escape(classes[i].upper())}</text>')
        x = left + i * cell + cell / 2 + 3.5
        y = topm + n * cell + 4
        s.append(f'<text transform="translate({x},{y}) rotate(-60)" font-size="10" '
                 f'text-anchor="end">{escape(classes[i].upper())}</text>')
    s.append(f'<text x="{left + n * cell / 2}" y="{H - 4}" font-size="11" '
             f'text-anchor="middle">Predicted class</text>')
    s.append(f'<text transform="translate(12,{topm + n * cell / 2}) rotate(-90)" font-size="11" '
             f'text-anchor="middle">True class</text>')
    s.append("</svg>")
    open(os.path.join(OUT, fname), "w", encoding="utf-8").write("\n".join(s))
    return W, H


def blues(t):
    a, b = (247, 251, 255), (8, 48, 107)
    return "#%02x%02x%02x" % tuple(int(a[k] + (b[k] - a[k]) * t) for k in range(3))


def greens(t):
    a, b = (247, 252, 245), (0, 90, 50)
    return "#%02x%02x%02x" % tuple(int(a[k] + (b[k] - a[k]) * t) for k in range(3))


def oranges(t):
    a, b = (255, 245, 235), (127, 39, 4)
    return "#%02x%02x%02x" % tuple(int(a[k] + (b[k] - a[k]) * t) for k in range(3))


if __name__ == "__main__":
    sizes = {"fig1": fig1(), "fig2": fig2()}
    res_dir = sys.argv[1] if len(sys.argv) > 1 else None
    if res_dir and os.path.exists(os.path.join(res_dir, "results.json")):
        import numpy as np
        classes = json.load(open(os.path.join(res_dir, "folds.json")))["classes"]
        for name, fn, pal in [("RNN-LSTM", "fig3", oranges), ("CNN-LSTM", "fig4", greens),
                              ("CNN", "fig5", blues)]:
            cm = np.load(os.path.join(res_dir, f"cm_{name}.npy")).tolist()
            sizes[fn] = cm_fig(cm, classes, fn + ".svg",
                               f"{name} confusion matrix (7,080 test recordings)", pal)
    json.dump(sizes, open(os.path.join(OUT, "sizes.json"), "w"))
    print(sizes)

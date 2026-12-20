"""Redraws Fig. 1 (architectures) and Fig. 2 (workflow) without typos, and
draws Figs. 3-5 (confusion matrices) from the re-run results.
Usage: python make_figures.py <results_dir> <out_dir>"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import seaborn as sns

RES, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.family"] = "DejaVu Sans"


def box(ax, x, y, w, h, text, fc, ec="#333333", fs=7.2, bold=False, tc="black"):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle="round,pad=0.008,rounding_size=0.012",
                                fc=fc, ec=ec, lw=0.8))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=tc,
            fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", lw=0.9, color="#333333",
                                shrinkA=0, shrinkB=0))


# ------------------------------------------------------------------ Fig. 1
def fig1():
    fig, ax = plt.subplots(figsize=(7.0, 5.0), dpi=300)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    box(ax, 0.5, 0.95, 0.62, 0.07,
        "MediaPipe Holistic landmark sequence\n30 frames × 1,662 features (pose, face, both hands)",
        "#dbe8f6", bold=True, fs=7.6)
    cols = {
        "CNN": (0.17, "#e8e8e8", [
            "TimeDistributed Conv1D (32, k=3)\n+ MaxPool (4)",
            "TimeDistributed Conv1D (64, k=3)\n+ MaxPool (4)",
            "TimeDistributed Flatten",
            "Global average pooling\nover 30 frames",
            "Dense (64, ReLU) + Dropout 0.5",
            "Dense (19, Softmax)"]),
        "CNN-LSTM": (0.5, "#dcefdc", [
            "TimeDistributed Conv1D (32, k=3)\n+ MaxPool (4)",
            "TimeDistributed Conv1D (64, k=3)\n+ MaxPool (4)",
            "TimeDistributed Flatten",
            "LSTM (64, return sequences)\n+ Batch normalization",
            "LSTM (32)",
            "Dense (32, ReLU) + Dropout 0.5",
            "Dense (19, Softmax)"]),
        "RNN-LSTM": (0.83, "#fbe5cf", [
            "LSTM (128, return sequences)\n+ Dropout 0.5",
            "LSTM (256, return sequences)\n+ Dropout 0.5",
            "LSTM (128)\n+ Batch normalization",
            "Dense (128, ReLU) + Dropout 0.3",
            "Dense (19, Softmax)"]),
    }
    top = 0.84
    for name, (x, fc, layers_) in cols.items():
        arrow(ax, 0.5 if name == "CNN-LSTM" else x, 0.915, x, top + 0.035)
        if name != "CNN-LSTM":
            ax.plot([0.5, x], [0.915, 0.915], lw=0.9, color="#333333")
        box(ax, x, top, 0.3, 0.05, name + " model", fc, bold=True, fs=8)
        y = top - 0.075
        step = 0.085 if len(layers_) == 7 else (0.1 if len(layers_) == 6 else 0.12)
        prev = top - 0.025
        for lt in layers_:
            arrow(ax, x, prev, x, y + 0.03)
            box(ax, x, y, 0.3, 0.06, lt, fc, fs=6.6)
            prev = y - 0.03
            y -= step
        arrow(ax, x, prev, x, 0.115)
    box(ax, 0.5, 0.075, 0.9, 0.075,
        "Same 5-fold video-level test protocol for all models: accuracy, precision, recall, "
        "F1-score, confusion matrix, parameters, TensorFlow Lite latency",
        "#f4f4f4", fs=7)
    fig.savefig(os.path.join(OUT, "fig1_architectures.png"), bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ Fig. 2
def fig2():
    fig, ax = plt.subplots(figsize=(7.0, 3.3), dpi=300)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    steps = [
        ("Input\nWebcam frames or\nWLASL video", "#dbe8f6"),
        ("MediaPipe Holistic\nskeletal landmarks\n(1,662 per frame)", "#dbe8f6"),
        ("Pre-processing\n30-frame sequence,\nNumPy array,\nstandardization", "#dbe8f6"),
    ]
    xs = [0.1, 0.32, 0.54]
    for (t, c), x in zip(steps, xs):
        box(ax, x, 0.62, 0.18, 0.3, t, c, fs=7)
    for a, b in zip(xs[:-1], xs[1:]):
        arrow(ax, a + 0.09, 0.62, b - 0.09, 0.62)
    mx = 0.76
    for i, (m, c) in enumerate([("CNN", "#e8e8e8"), ("CNN-LSTM", "#dcefdc"),
                                ("RNN-LSTM", "#fbe5cf")]):
        y = 0.84 - i * 0.22
        box(ax, mx, y, 0.15, 0.14, m + "\nmodel", c, bold=True, fs=7.2)
        arrow(ax, xs[-1] + 0.09, 0.62, mx - 0.075, y)
        arrow(ax, mx + 0.075, y, 0.875, 0.62)
    box(ax, 0.935, 0.62, 0.11, 0.3, "Softmax\nprediction\n(sign label +\nconfidence)",
        "#f4f4f4", fs=6.8)
    box(ax, 0.5, 0.14, 0.9, 0.16,
        "Evaluation: identical test videos for every model (5-fold, split by video)  |  "
        "accuracy, precision, recall, F1-score, confusion matrix  |  "
        "parameters and CPU inference latency",
        "#f4f4f4", fs=7)
    arrow(ax, 0.76, 0.27, 0.76, 0.22)
    fig.savefig(os.path.join(OUT, "fig2_workflow.png"), bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ Figs. 3-5
def cms():
    res = json.load(open(os.path.join(RES, "results.json")))
    classes = json.load(open(os.path.join(RES, "folds.json")))["classes"]
    styles = {"RNN-LSTM": ("Blues", "fig3_cm_rnn_lstm.png"),
              "CNN-LSTM": ("viridis", "fig4_cm_cnn_lstm.png"),
              "CNN": ("Blues", "fig5_cm_cnn.png")}
    for name, (cmap, fn) in styles.items():
        cm = np.load(os.path.join(RES, f"cm_{name}.npy"))
        fig, ax = plt.subplots(figsize=(6.4, 5.4), dpi=300)
        sns.heatmap(cm, annot=True, fmt="d", cmap=cmap, xticklabels=classes,
                    yticklabels=classes, ax=ax, annot_kws={"size": 6.5},
                    cbar_kws={"shrink": 0.8})
        ax.set_title(f"{name} confusion matrix (203 test videos, 5 folds)", fontsize=9)
        ax.set_xlabel("Predicted", fontsize=8); ax.set_ylabel("True", fontsize=8)
        ax.tick_params(labelsize=6.5)
        fig.savefig(os.path.join(OUT, fn), bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    fig1(); fig2()
    if os.path.exists(os.path.join(RES, "results.json")):
        cms()
    print("figures written to", OUT)

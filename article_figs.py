#!/usr/bin/env python3
"""Figures for the article page (web/article.html), written to web/article/.

  chroma.png      a passage as notes over time: the Grey Havens theme and its sung form in
                  'Into the West', before and after moving the second one by the detected key shift
  tracks.png      track x track: the longest passage shared by each pair of tracks
  zoom_<key>.png  for each example in EXAMPLES, the similarity map around the matched passage

Figures have a transparent background and grey text, so they read on the light and dark page.
Needs the cached features (~/ResearchData). Usage: .venv/bin/python article_figs.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle

from ssm import P, pair_block, raw_feats
from ssm_v1 import load_tracks

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "web" / "article"
DATA = json.loads((ROOT / "web" / "data" / "data.json").read_text())
TEXT, GRID = "#808080", (0.5, 0.5, 0.5, 0.35)
BLUE, ORANGE, GREY = "#2f86e6", "#ee6c2b", "#8f8f8f"
NOTES = ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"]

# key -> segment id in data.json (the passage pairs discussed in the article)
EXAMPLES = {"shire": 49, "fellowship": 68, "rohan": 88, "evil": 27, "greyhavens": 132, "isengard": 6}

plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "text.color": TEXT,
                     "axes.labelcolor": TEXT, "xtick.color": TEXT, "ytick.color": TEXT,
                     "axes.edgecolor": GRID, "savefig.transparent": True})


def mmss(t):
    return f"{int(t // 60)}:{int(t % 60):02d}"


def alpha_cmap(hex_color):
    rgb = matplotlib.colors.to_rgb(hex_color)
    a = np.linspace(0, 1, 256)
    return ListedColormap(np.c_[np.tile(rgb, (256, 1)), a])


def chroma_figure(stems):
    s = next(x for x in DATA["segments"] if x["id"] == EXAMPLES["greyhavens"])
    i, j, k = s["i"], s["j"], s["shift"]
    fps = P["fps"]
    X = raw_feats(stems[i])[0][:, int(s["a0"] * fps):int(s["a1"] * fps)]
    Y = raw_feats(stems[j])[0][:, int(s["b0"] * fps):int(s["b1"] * fps)]
    ti, tj = DATA["tracks"][i], DATA["tracks"][j]
    fig, axs = plt.subplots(1, 3, figsize=(9.6, 2.7), sharey=True, constrained_layout=True)
    panels = [(X, f"{ti['title']}\n{mmss(s['a0'])}–{mmss(s['a1'])}", BLUE),
              (Y, f"{tj['title']}\n{mmss(s['b0'])}–{mmss(s['b1'])}", ORANGE),
              (np.roll(Y, k, axis=0), f"{tj['title']}, moved by {k} semitones\nnow lines up with the first", BLUE)]
    for ax, (M, title, col) in zip(axs, panels):
        ax.imshow(np.clip(M, 0, None), aspect="auto", origin="lower", cmap=alpha_cmap(col),
                  extent=[0, M.shape[1] / fps, -0.5, 11.5], interpolation="nearest")
        ax.set_title(title, fontsize=9, color=TEXT)
        ax.set_xlabel("seconds into the passage")
        ax.set_yticks(range(12), NOTES, fontsize=7)
        for sp in ax.spines.values():
            sp.set_color(GRID)
    fig.savefig(OUT / "chroma.png", dpi=200)
    plt.close(fig)


def tracks_figure():
    T = DATA["tracks"]
    n = len(T)
    S = np.array(DATA["score"], float)
    cue = np.array(DATA["same_cue"], bool)
    np.fill_diagonal(S, np.nan)
    vmax = np.nanquantile(S, 0.98)
    fig, ax = plt.subplots(figsize=(7.4, 6.6), constrained_layout=True)
    ax.imshow(np.clip(S / vmax, 0, 1) ** 1.6, cmap=alpha_cmap(BLUE), vmin=0, vmax=1, interpolation="nearest")
    for a, b in zip(*np.nonzero(np.triu(cue, 1))):
        for r, c in ((a, b), (b, a)):
            ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, lw=1.2, ec=GREY, ls="--"))
    labels = [f"{t['n']}. {t['title'][:26]}" for t in T]
    ax.set_xticks(range(n), [str(t["n"]) for t in T], fontsize=7)
    ax.set_yticks(range(n), labels, fontsize=7)
    ax.xaxis.tick_top()
    films = [t["film"] for t in T]
    for k in range(1, n):
        if films[k] != films[k - 1]:
            ax.axhline(k - 0.5, color=TEXT, lw=0.8)
            ax.axvline(k - 0.5, color=TEXT, lw=0.8)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.savefig(OUT / "tracks.png", dpi=200)
    plt.close(fig)


def zoom_figure(stems, key, seg_id, pad=14.0):
    s = next(x for x in DATA["segments"] if x["id"] == seg_id)
    i, j = s["i"], s["j"]
    S, _ = pair_block(stems, i, j)
    fps, thr = P["fps"], DATA["meta"]["threshold"]
    r0, r1 = max(0, int((s["a0"] - pad) * fps)), min(S.shape[0], int((s["a1"] + pad) * fps))
    c0, c1 = max(0, int((s["b0"] - pad) * fps)), min(S.shape[1], int((s["b1"] + pad) * fps))
    Z = S[r0:r1, c0:c1]
    col = GREY if s["same_cue"] else BLUE if s["shift"] == 0 else ORANGE
    lo = thr - 0.25
    fig, ax = plt.subplots(figsize=(4.6, 4.6 * (r1 - r0) / (c1 - c0) + 0.6))
    ext = [c0 / fps, c1 / fps, r1 / fps, r0 / fps]
    ax.imshow(np.clip((Z - lo) / (thr - lo), 0, 1) * 0.35, cmap=alpha_cmap(TEXT), vmin=0, vmax=1,
              extent=ext, aspect="equal", interpolation="nearest")
    hi = np.where(Z >= thr, 0.45 + 0.55 * np.clip((Z - thr) / (Z.max() - thr + 1e-9), 0, 1), 0)
    ax.imshow(hi, cmap=alpha_cmap(col), vmin=0, vmax=1, extent=ext, aspect="equal", interpolation="nearest")
    ax.add_patch(Rectangle((s["b0"], s["a0"]), s["b1"] - s["b0"], s["a1"] - s["a0"],
                           fill=False, ec=TEXT, lw=0.9, ls=(0, (3, 2))))
    ti, tj = DATA["tracks"][i], DATA["tracks"][j]
    ax.set_xlabel(f"{tj['n']}. {tj['title']}")
    ax.set_ylabel(f"{ti['n']}. {ti['title']}")
    for axis, (a, b) in ((ax.xaxis, (c0, c1)), (ax.yaxis, (r0, r1))):
        ticks = np.arange(np.ceil(a / fps / 10) * 10, b / fps, 10)
        axis.set_ticks(ticks, [mmss(t) for t in ticks], fontsize=7)
    for sp in ax.spines.values():
        sp.set_color(GRID)
    fig.savefig(OUT / f"zoom_{key}.png", dpi=200, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return dict(key=key, id=seg_id, a=[s["a0"], s["a1"]], b=[s["b0"], s["b1"]], shift=s["shift"],
                sim=s["sim"], len=s["len"], same_cue=s["same_cue"], ta=ti["n"], tb=tj["n"])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    _, stems = load_tracks()
    chroma_figure(stems)
    tracks_figure()
    info = [zoom_figure(stems, k, v) for k, v in EXAMPLES.items()]
    for x in info:
        print(x)


if __name__ == "__main__":
    main()

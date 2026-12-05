#!/usr/bin/env python3
"""Self-similarity of the soundtrack from cached chroma features.

Similarity between two moments is computed on *sequences*, not single frames:
  1. frame similarity  S_k = X^T roll(Y, k)   (cosine on L2-normalised CENS) for each of
     the 12 chroma shifts k (transposition invariance);
  2. path enhancement: average along diagonals over a window of `seq_s` seconds, for several
     tempo slopes (Y is time-stretched by 1/slope before filtering, then mapped back);
     slope 1 alone is equivalent to time-delay embedding;
  3. max over slopes and shifts (argmax shift is kept: "in which key the material returns");
  4. near-silent frames (low RMS) are zeroed.

Outputs (in --out, default ~/ResearchData/lotr_ssm/):
  overview.npz   corpus SSM at `--fps` (1 frame/s), best shift, track boundaries
  tracks.npz     30x30 track-to-track score + best shift per pair
  figures/       overview.png, tracks.png, pair_<a>_<b>.png

Usage:
  .venv/bin/python ssm.py                    # overview + 30x30 + default zoom pair
  .venv/bin/python ssm.py --pair 2 29        # zoom on tracks 2 and 29 only
"""
import argparse
import csv
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np

from extract_features import DATA, load_features

FEATS = DATA / "lotr_features"
TRACKLIST = DATA / "lotr_tracks" / "tracklist.csv"
DEFAULTS = dict(fps=1.0, zoom_fps=5.0, seq_s=3.0, slopes=(0.7, 0.85, 1.0, 1.2, 1.5),
                top=0.05, silence_db=-35.0)
VALIDATION = [  # pairs that share well-known themes (1-based track numbers)
    (2, 29, "Shire"), (14, 20, "Rohan"), (14, 15, "Rohan"), (1, 10, "Fellowship"),
    (9, 10, "Fellowship"), (22, 28, "Gondor"),
]


# ---------------------------------------------------------------- data
def load_tracks():
    with open(TRACKLIST, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    stems = sorted(p.stem for p in FEATS.glob("*.npz"))
    assert len(stems) == len(rows), "features and tracklist disagree"
    return rows, stems


def pooled(stem, fps):
    """CENS + RMS of one track, averaged into blocks of 1/fps seconds."""
    f = load_features(stem)
    step = max(1, int(round(float(f["frame_rate"]) / fps)))
    C, r = f["chroma_cens"], f["rms"]
    n = C.shape[1] // step
    C = C[:, :n * step].reshape(12, n, step).mean(axis=2)
    r = r[:n * step].reshape(n, step).mean(axis=1)
    C /= np.linalg.norm(C, axis=0, keepdims=True) + 1e-9
    return C.astype(np.float32), r.astype(np.float32)


# ---------------------------------------------------------------- core
def stretch(Y, slope):
    """Resample Y (d, M) in time to round(M / slope) frames (linear interpolation)."""
    M = Y.shape[1]
    Ms = max(2, int(round(M / slope)))
    src = np.linspace(0, M - 1, Ms)
    i0 = np.floor(src).astype(int)
    i1 = np.minimum(i0 + 1, M - 1)
    w = (src - i0).astype(np.float32)
    Z = Y[:, i0] * (1 - w) + Y[:, i1] * w
    return Z / (np.linalg.norm(Z, axis=0, keepdims=True) + 1e-9)


def diag_mean(S, L):
    """Centred moving average of S along its main-diagonal direction (window L)."""
    if L <= 1:
        return S
    h = L // 2
    P = np.pad(S, h)
    N, M = S.shape
    out = np.zeros_like(S)
    for k in range(-h, L - h):
        out += P[h + k:h + k + N, h + k:h + k + M]
    return out / L


def enhanced_ssm(X, Y, L, slopes):
    """Max over 12 chroma shifts and tempo slopes of path-enhanced similarity.

    Returns (S, shift): S (N, M) float32, shift (N, M) int8 = semitones Y must be rotated
    up to match X.
    """
    N, M = X.shape[1], Y.shape[1]
    best = np.full((N, M), -1.0, dtype=np.float32)
    shift = np.zeros((N, M), dtype=np.int8)
    stretched = [(s, stretch(Y, s)) for s in slopes]
    for k in range(12):
        Sk = np.full((N, M), -1.0, dtype=np.float32)
        for s, Ys in stretched:
            Ss = diag_mean(X.T @ np.roll(Ys, k, axis=0), L)
            cols = np.clip(np.round(np.arange(M) / s).astype(int), 0, Ss.shape[1] - 1)
            np.maximum(Sk, Ss[:, cols], out=Sk)
        upd = Sk > best
        best[upd] = Sk[upd]
        shift[upd] = k
    return best, shift


def threshold_rows(S, top):
    """Keep the top `top` fraction per row (and column, symmetrically); scale kept to [0, 1]."""
    q = 1.0 - top
    tr = np.quantile(S, q, axis=1)[:, None]
    tc = np.quantile(S, q, axis=0)[None, :]
    thr = 0.5 * (tr + tc)
    keep = S >= thr
    out = np.zeros_like(S)
    lo, hi = thr.min(), S.max()
    out[keep] = np.clip((S[keep] - lo) / (hi - lo + 1e-9), 0, 1)
    return out


def track_scores(S, shift, bounds, fps, exclude_s=10.0, topk_s=10.0):
    """30x30 score: mean of the top `topk_s` seconds of similarity in each block."""
    n = len(bounds) - 1
    score = np.zeros((n, n), np.float32)
    best_shift = np.zeros((n, n), np.int8)
    k = max(1, int(topk_s * fps))
    ex = int(exclude_s * fps)
    for i in range(n):
        for j in range(n):
            B = S[bounds[i]:bounds[i + 1], bounds[j]:bounds[j + 1]].copy()
            if i == j:  # ignore the trivial main diagonal of a track with itself
                a, b = np.indices(B.shape)
                B[np.abs(a - b) <= ex] = -1
            flat = B.ravel()
            idx = np.argpartition(flat, -k)[-k:]
            score[i, j] = flat[idx].mean()
            sh = shift[bounds[i]:bounds[i + 1], bounds[j]:bounds[j + 1]].ravel()[idx]
            best_shift[i, j] = np.bincount(sh, minlength=12).argmax()
    return score, best_shift


# ---------------------------------------------------------------- plots
def short(title, n=22):
    return title if len(title) <= n else title[:n - 1] + "…"


def plot_overview(S, bounds, rows, fps, path):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(13, 12), dpi=150)
    ax.imshow(S, cmap="Greys", origin="upper", interpolation="nearest", vmin=0, vmax=1)
    films = [i for i in range(1, len(rows)) if rows[i]["film"] != rows[i - 1]["film"]]
    for i, b in enumerate(bounds[1:-1], start=1):
        lw, c = (1.2, "#c0392b") if i in films else (0.3, "#9aa5b1")
        ax.axhline(b - 0.5, color=c, lw=lw)
        ax.axvline(b - 0.5, color=c, lw=lw)
    mids = [(bounds[i] + bounds[i + 1]) / 2 for i in range(len(rows))]
    labels = [f"{r['n']}. {short(r['title'])}" for r in rows]
    ax.set_yticks(mids, labels, fontsize=6)
    ax.set_xticks(mids, [r["n"] for r in rows], fontsize=6)
    ax.tick_params(length=0)
    ax.set_title(f"Soundtrack self-similarity (CENS, transposition- and tempo-invariant, "
                 f"{fps:g} frame/s, top {int(DEFAULTS['top'] * 100)}% per row)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_tracks(score, rows, path):
    import matplotlib.pyplot as plt
    n = len(rows)
    off = score[~np.eye(n, dtype=bool)]
    fig, ax = plt.subplots(figsize=(11, 9.5), dpi=150)
    im = ax.imshow(score, cmap="Blues", vmin=np.percentile(off, 5), vmax=np.percentile(off, 99))
    labels = [f"{r['n']}. {short(r['title'], 28)}" for r in rows]
    ax.set_xticks(range(n), [r["n"] for r in rows], fontsize=7)
    ax.set_yticks(range(n), labels, fontsize=7)
    films = [i for i in range(1, n) if rows[i]["film"] != rows[i - 1]["film"]]
    for b in films:
        ax.axhline(b - 0.5, color="#c0392b", lw=1)
        ax.axvline(b - 0.5, color="#c0392b", lw=1)
    ax.tick_params(length=0)
    fig.colorbar(im, ax=ax, shrink=0.7, label="mean of strongest 10 s of shared material")
    ax.set_title("Track × track: strongest shared melodic/harmonic material", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_pair(S, ra, rb, fps, path):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 9), dpi=150)
    N, M = S.shape
    ax.imshow(S, cmap="Greys", origin="lower", aspect="auto", vmin=0, vmax=1,
              extent=[0, M / fps, 0, N / fps])
    ax.set_xlabel(f"{rb['n']}. {rb['title']} (s)")
    ax.set_ylabel(f"{ra['n']}. {ra['title']} (s)")
    ax.set_title(f"Cross-similarity at {fps:g} frames/s, top {int(DEFAULTS['top'] * 100)}% per row",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- main
def run_pair(a, b, rows, stems, out, p):
    Xa, ra_ = pooled(stems[a - 1], p["zoom_fps"])
    Xb, rb_ = pooled(stems[b - 1], p["zoom_fps"])
    L = int(round(p["seq_s"] * p["zoom_fps"]))
    S, _ = enhanced_ssm(Xa, Xb, L, p["slopes"])
    S = threshold_rows(S, p["top"])
    S[db(ra_) < p["silence_db"], :] = 0
    S[:, db(rb_) < p["silence_db"]] = 0
    path = out / "figures" / f"pair_{a:02d}_{b:02d}.png"
    plot_pair(S, rows[a - 1], rows[b - 1], p["zoom_fps"], path)
    return path


def db(r):
    return 20 * np.log10(r / (r.max() + 1e-12) + 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DATA / "lotr_ssm" / "v1")
    ap.add_argument("--pair", type=int, nargs=2, metavar=("A", "B"))
    a = ap.parse_args()
    p = DEFAULTS
    (a.out / "figures").mkdir(parents=True, exist_ok=True)
    rows, stems = load_tracks()

    if a.pair:
        print(run_pair(*a.pair, rows, stems, a.out, p))
        return

    t0 = time.time()
    parts = [pooled(s, p["fps"]) for s in stems]
    X = np.concatenate([c for c, _ in parts], axis=1)
    rms = np.concatenate([r for _, r in parts])
    bounds = np.cumsum([0] + [c.shape[1] for c, _ in parts])
    L = int(round(p["seq_s"] * p["fps"]))
    print(f"overview: {X.shape[1]} frames, window {L}, {len(p['slopes'])} slopes × 12 shifts")
    S, shift = enhanced_ssm(X, X, L, p["slopes"])
    silent = db(rms) < p["silence_db"]
    S[silent, :] = -1
    S[:, silent] = -1
    print(f"  SSM in {time.time() - t0:.0f} s; silent frames: {silent.sum()}")

    score, best_shift = track_scores(S, shift, bounds, p["fps"])
    np.savez_compressed(a.out / "tracks.npz", score=score, shift=best_shift)
    St = threshold_rows(S, p["top"])
    np.savez_compressed(a.out / "overview.npz", S=St.astype(np.float16), shift=shift,
                        bounds=bounds, fps=p["fps"])
    plot_overview(St, bounds, rows, p["fps"], a.out / "figures" / "overview.png")
    plot_tracks(score, rows, a.out / "figures" / "tracks.png")

    # validation: rank of each known pair among the other tracks of row i
    n = len(rows)
    print("validation (rank of the expected partner in its row, 1 = most similar of 29):")
    for i, j, theme in VALIDATION:
        r = score[i - 1].copy()
        r[i - 1] = -np.inf
        rank = int((r > r[j - 1]).sum()) + 1
        print(f"  {theme:10s} {i:2d} ↔ {j:2d}  rank {rank:2d}/{n - 1}  "
              f"score {score[i - 1, j - 1]:.3f}  shift {best_shift[i - 1, j - 1]}")
    print("  pair:", run_pair(2, 29, rows, stems, a.out, p))
    print(f"done in {time.time() - t0:.0f} s -> {a.out}")


if __name__ == "__main__":
    main()

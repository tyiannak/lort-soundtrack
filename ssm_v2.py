#!/usr/bin/env python3
"""Self-similarity v2: phrase-level melodic similarity between all pairs of tracks.

Changes from v1 (ssm_v1.py), which mostly measured shared key/texture:
  * features: chroma_cqt (not CENS), log-compressed, centred per frame (cosine can go
    negative) and with the track's mean chroma removed (key profile out, motion in);
  * 5 frames/s and a 7 s window: a leitmotif is a phrase, not a chord;
  * pair score = longest continuous path of high similarity (in seconds), found by a
    DTW-like recursion allowing tempo ratios between 1/2 and 2, instead of the mean of
    the 10 most similar seconds;
  * computed pair by pair (in parallel); the corpus overview is assembled from the pair
    blocks, max-pooled to 1 frame/s.

Similarity of two moments = max over 12 chroma shifts and 5 tempo slopes of the
diagonal average (window `seq_s`) of frame cosines. A cell is "on" when it exceeds a
global threshold: the `q` quantile of similarities in a random sample of pairs.

Outputs in ~/ResearchData/lotr_ssm/v2/: tracks.npz, overview.npz, figures/*.png
Usage: .venv/bin/python ssm.py [--jobs 6] [--pair A B]
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np

from extract_features import DATA, load_features
from ssm_v1 import VALIDATION, load_tracks, short, stretch

OUT = DATA / "lotr_ssm" / "v2"
P = dict(fps=22050 / 2048 / 2,  # 2 cached frames per frame: 5.38 fps (not 5.0)
         seq_s=7.0, slopes=(0.7, 0.85, 1.0, 1.2, 1.5), q=0.99,
         silence_db=-35.0, min_gap_s=10.0, log_gamma=10.0, sample_pairs=24, seed=0)
V1_RANKS = {(2, 29): 3, (14, 20): 15, (14, 15): 9, (1, 10): 25, (9, 10): 26, (22, 28): 18}


# ---------------------------------------------------------------- features
@lru_cache(maxsize=None)
def track_feats(stem):
    f = load_features(stem)
    step = max(1, int(round(float(f["frame_rate"]) / P["fps"])))
    C, r = f["chroma_cqt"], f["rms"]
    n = C.shape[1] // step
    C = C[:, :n * step].reshape(12, n, step).mean(axis=2)
    r = r[:n * step].reshape(n, step).mean(axis=1)
    C = np.log1p(P["log_gamma"] * C)
    C -= C.mean(axis=0, keepdims=True)          # per frame: cosine no longer always positive
    C -= C.mean(axis=1, keepdims=True)          # per track: remove the key profile
    C /= np.linalg.norm(C, axis=0, keepdims=True) + 1e-9
    silent = 20 * np.log10(r / (r.max() + 1e-12) + 1e-12) < P["silence_db"]
    return C.astype(np.float32), silent


# ---------------------------------------------------------------- core
def diag_mean(S, L):
    """Centred moving average along the main-diagonal direction, O(N·M) via diagonal cumsum."""
    h = L // 2
    Pd = np.pad(S, h)
    C = np.zeros((Pd.shape[0] + 1, Pd.shape[1] + 1), np.float32)
    for i in range(Pd.shape[0]):
        C[i + 1, 1:] = Pd[i] + C[i, :-1]
    N, M = S.shape
    return (C[L:L + N, L:L + M] - C[0:N, 0:M]) / L


def enhanced(X, Y):
    L = max(1, int(round(P["seq_s"] * P["fps"])))
    N, M = X.shape[1], Y.shape[1]
    best = np.full((N, M), -1.0, np.float32)
    shift = np.zeros((N, M), np.int8)
    stretched = [(s, stretch(Y, s)) for s in P["slopes"]]
    for k in range(12):
        Sk = np.full((N, M), -1.0, np.float32)
        for s, Ys in stretched:
            Ss = diag_mean(X.T @ np.roll(Ys, k, axis=0), L)
            cols = np.clip(np.round(np.arange(M) / s).astype(int), 0, Ss.shape[1] - 1)
            np.maximum(Sk, Ss[:, cols], out=Sk)
        upd = Sk > best
        best[upd] = Sk[upd]
        shift[upd] = k
    return best, shift


def longest_path(B):
    """Longest chain of 'on' cells with steps (1,1), (1,2), (2,1); length in rows of B."""
    N, M = B.shape
    R = np.zeros((N + 2, M + 2), np.int32)
    for n in range(N):
        prev = np.maximum.reduce([R[n + 1, 1:M + 1], R[n + 1, 0:M], R[n, 1:M + 1]])
        R[n + 2, 2:] = np.where(B[n], prev + 1, 0)
    R = R[2:, 2:]
    idx = np.unravel_index(np.argmax(R), R.shape)
    return int(R[idx]), idx


def pair_block(stems, i, j):
    X, sx = track_feats(stems[i])
    Y, sy = track_feats(stems[j])
    S, sh = enhanced(X, Y)
    S[sx, :] = -1
    S[:, sy] = -1
    if i == j:  # the trivial diagonal of a track with itself
        a, b = np.indices(S.shape)
        S[np.abs(a - b) <= int(P["min_gap_s"] * P["fps"])] = -1
    return S, sh


def pool(S, f):
    n, m = S.shape[0] // f, S.shape[1] // f
    return S[:n * f, :m * f].reshape(n, f, m, f).max(axis=(1, 3))


def score_pair(args):
    stems, i, j, thr = args
    S, sh = pair_block(stems, i, j)
    length, (n, m) = longest_path(S >= thr)
    f = int(round(P["fps"]))
    return i, j, length / P["fps"], int(sh[n, m]), pool(S, f).astype(np.float16)


def sample_threshold(stems, rng):
    vals = []
    n = len(stems)
    for _ in range(P["sample_pairs"]):
        i, j = rng.choice(n, 2, replace=False)
        S, _ = pair_block(stems, i, j)
        v = S[S > -1].ravel()
        vals.append(rng.choice(v, min(200_000, v.size), replace=False))
    return float(np.quantile(np.concatenate(vals), P["q"]))


# ---------------------------------------------------------------- plots
def plot_tracks(score, rows, path, title, label):
    import matplotlib.pyplot as plt
    n = len(rows)
    fig, ax = plt.subplots(figsize=(11, 9.5), dpi=150)
    off = score[~np.eye(n, dtype=bool)]
    im = ax.imshow(score, cmap="Blues", vmin=0, vmax=np.percentile(off, 99))
    ax.set_xticks(range(n), [r["n"] for r in rows], fontsize=7)
    ax.set_yticks(range(n), [f"{r['n']}. {short(r['title'], 28)}" for r in rows], fontsize=7)
    for b in [i for i in range(1, n) if rows[i]["film"] != rows[i - 1]["film"]]:
        ax.axhline(b - 0.5, color="#c0392b", lw=1)
        ax.axvline(b - 0.5, color="#c0392b", lw=1)
    ax.tick_params(length=0)
    fig.colorbar(im, ax=ax, shrink=0.7, label=label)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_overview(O, bounds, rows, thr, path):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(13, 12), dpi=150)
    D = np.clip((O - thr) / (O.max() - thr + 1e-9), 0, 1)
    N = D.shape[0]
    f = int(np.ceil(N / 1600))  # max-pool to screen resolution so thin diagonals survive
    D = pool(np.pad(D, (0, (-N) % f)), f)
    ax.imshow(D, cmap="Greys", interpolation="nearest", vmin=0, vmax=1,
              extent=[-0.5, N - 0.5, N - 0.5, -0.5])
    films = [i for i in range(1, len(rows)) if rows[i]["film"] != rows[i - 1]["film"]]
    for i, b in enumerate(bounds[1:-1], start=1):
        lw, c = (1.2, "#c0392b") if i in films else (0.3, "#9aa5b1")
        ax.axhline(b - 0.5, color=c, lw=lw)
        ax.axvline(b - 0.5, color=c, lw=lw)
    mids = [(bounds[i] + bounds[i + 1]) / 2 for i in range(len(rows))]
    ax.set_yticks(mids, [f"{r['n']}. {short(r['title'])}" for r in rows], fontsize=6)
    ax.set_xticks(mids, [r["n"] for r in rows], fontsize=6)
    ax.tick_params(length=0)
    ax.set_title("Soundtrack self-similarity v2 (centred chroma, 7 s phrases, key- and "
                 "tempo-invariant; above the 99th percentile, max-pooled to 1 s)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_pair(S, ra, rb, thr, path):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 9), dpi=150)
    N, M = S.shape
    D = np.clip((S - thr) / (S.max() - thr + 1e-9), 0, 1)
    ax.imshow(D, cmap="Greys", origin="lower", aspect="auto", vmin=0, vmax=1,
              extent=[0, M / P["fps"], 0, N / P["fps"]])
    ax.set_xlabel(f"{rb['n']}. {rb['title']} (s)")
    ax.set_ylabel(f"{ra['n']}. {ra['title']} (s)")
    ax.set_title("Cross-similarity v2, above the global 99th percentile", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--pair", type=int, nargs="*", metavar="A B")
    a = ap.parse_args()
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    rows, stems = load_tracks()
    n = len(stems)
    t0 = time.time()

    thr_file = OUT / "threshold.npy"
    if thr_file.exists():
        thr = float(np.load(thr_file))
    else:
        thr = sample_threshold(stems, np.random.default_rng(P["seed"]))
        np.save(thr_file, thr)
    print(f"threshold (q={P['q']}): {thr:.3f}  [{time.time() - t0:.0f} s]")

    pairs = [tuple(x) for x in np.array(a.pair).reshape(-1, 2)] if a.pair else \
        list(VALIDATION_PAIRS())
    if a.pair:
        for i, j in pairs:
            S, _ = pair_block(stems, i - 1, j - 1)
            pth = OUT / "figures" / f"pair_{i:02d}_{j:02d}.png"
            plot_pair(S, rows[i - 1], rows[j - 1], thr, pth)
            print(pth)
        return

    jobs = [(stems, i, j, thr) for i in range(n) for j in range(i, n)]
    score = np.zeros((n, n), np.float32)
    shift = np.zeros((n, n), np.int8)
    blocks = {}
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        for k, (i, j, sec, sh, blk) in enumerate(ex.map(score_pair, jobs, chunksize=4), 1):
            score[i, j] = score[j, i] = sec
            shift[i, j], shift[j, i] = sh, (-sh) % 12
            blocks[(i, j)] = blk
            if k % 50 == 0:
                print(f"  {k}/{len(jobs)} pairs  [{time.time() - t0:.0f} s]", flush=True)

    sizes = [blocks[(i, i)].shape[0] for i in range(n)]
    bounds = np.cumsum([0] + sizes)
    O = np.full((bounds[-1], bounds[-1]), -1, np.float16)
    for (i, j), blk in blocks.items():
        h, w = sizes[i], sizes[j]
        O[bounds[i]:bounds[i] + h, bounds[j]:bounds[j] + w] = blk[:h, :w]
        O[bounds[j]:bounds[j] + w, bounds[i]:bounds[i] + h] = blk[:h, :w].T
    np.savez_compressed(OUT / "tracks.npz", score=score, shift=shift, threshold=thr)
    np.savez_compressed(OUT / "overview.npz", S=O, bounds=bounds, fps=P["fps"] / int(round(P["fps"])), threshold=thr)

    plot_tracks(score, rows, OUT / "figures" / "tracks.png",
                "Track × track v2: longest shared passage (key- and tempo-invariant)",
                "longest shared passage (s)")
    plot_overview(O.astype(np.float32), bounds, rows, thr, OUT / "figures" / "overview.png")
    for i, j, _ in VALIDATION:
        S, _ = pair_block(stems, i - 1, j - 1)
        plot_pair(S, rows[i - 1], rows[j - 1], thr, OUT / "figures" / f"pair_{i:02d}_{j:02d}.png")

    print("validation (rank of the expected partner in its row, 1 = best of 29):")
    for i, j, theme in VALIDATION:
        r = score[i - 1].copy()
        r[i - 1] = -np.inf
        rank = int((r > r[j - 1]).sum()) + 1
        print(f"  {theme:10s} {i:2d} ↔ {j:2d}  v2 rank {rank:2d}  (v1 {V1_RANKS[(i, j)]:2d})  "
              f"longest {score[i - 1, j - 1]:5.1f} s  shift {shift[i - 1, j - 1]}")
    print(f"done in {time.time() - t0:.0f} s -> {OUT}")


def VALIDATION_PAIRS():
    return [(i, j) for i, j, _ in VALIDATION]


if __name__ == "__main__":
    main()

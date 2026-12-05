#!/usr/bin/env python3
"""Self-similarity v3: phrase-level melodic similarity between all pairs of tracks.

v3 changes over v2 (ssm_v2.py), after listening to the v2 clips:
  * static passages (held chords, drones) no longer count: a window whose chroma barely
    moves is excluded (bottom `static_q` of mean chroma flux over the 7 s window, corpus-wide);
  * a match in another key must beat the threshold by `shift_penalty` (cuts "any major
    chord matches any major chord" across transpositions);
  * same-cue check: correlation of the semitone CQT spectrograms along the matched path
    (robust to mix and phase, unlike the v2 waveform check); pairs at or above `cue_r`
    are marked as the same cue (same recorded music), not as a recurring theme.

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

OUT = DATA / "lotr_ssm" / "v3"
P = dict(fps=22050 / 2048 / 2,  # 2 cached frames per frame: 5.38 fps (not 5.0)
         seq_s=7.0, slopes=(0.7, 0.85, 1.0, 1.2, 1.5), q=0.99,
         silence_db=-35.0, min_gap_s=10.0, log_gamma=10.0, sample_pairs=24, seed=0,
         static_q=0.25, shift_penalty=0.05, cue_r=0.6)
V1_RANKS = {(2, 29): 3, (14, 20): 15, (14, 15): 9, (1, 10): 25, (9, 10): 26, (22, 28): 18}
V2_RANKS = {(2, 29): 5, (14, 20): 10, (14, 15): 7, (1, 10): 25, (9, 10): 12, (22, 28): 9}


# ---------------------------------------------------------------- features
@lru_cache(maxsize=None)
def raw_feats(stem):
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
    return C.astype(np.float32), silent, window_motion(C)


def window_motion(C):
    """Mean chroma flux (1 - cosine of consecutive frames) over the centred `seq_s` window."""
    flux = np.concatenate([[0.0], 1.0 - np.sum(C[:, 1:] * C[:, :-1], axis=0)])
    L = max(1, int(round(P["seq_s"] * P["fps"])))
    return np.convolve(flux, np.ones(L) / L, mode="same").astype(np.float32)


@lru_cache(maxsize=1)
def static_threshold():
    _, stems = load_tracks()
    return float(np.quantile(np.concatenate([raw_feats(s)[2] for s in stems]), P["static_q"]))


def track_feats(stem):
    C, silent, motion = raw_feats(stem)
    return C, silent | (motion < static_threshold())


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
        if k:
            Sk -= P["shift_penalty"]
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


def longest_path_span(B):
    """(start_n, start_m, end_n, end_m) of the longest chain with steps (1,1),(1,2),(2,1)."""
    N, M = B.shape
    R = np.zeros((N + 2, M + 2), np.int32)
    for n in range(N):
        prev = np.maximum.reduce([R[n + 1, 1:M + 1], R[n + 1, 0:M], R[n, 1:M + 1]])
        R[n + 2, 2:] = np.where(B[n], prev + 1, 0)
    n, m = np.unravel_index(np.argmax(R), R.shape)
    end = (n - 2, m - 2)
    while R[n, m] > 1:
        for dn, dm in ((1, 1), (1, 2), (2, 1)):
            if R[n - dn, m - dm] == R[n, m] - 1:
                n, m = n - dn, m - dm
                break
        else:
            break
    return n - 2, m - 2, end[0], end[1]


def cue_similarity(stem_a, stem_b, span, max_lag=3):
    """Correlation of semitone-CQT spectrograms of the two matched passages (full frame rate).

    Same recorded music gives r close to 1 even with a different mix; a different performance
    of the same theme gives clearly less. Best over small lags (±max_lag frames)."""
    n0, m0, n1, m1 = span
    fa, fb = load_features(stem_a), load_features(stem_b)
    k = float(fa["frame_rate"]) / P["fps"]
    A = fa["cqt_db"][:, int(n0 * k):int((n1 + 1) * k)]
    B = fb["cqt_db"][:, int(m0 * k):int((m1 + 1) * k)]
    if A.shape[1] < 10 or B.shape[1] < 10:
        return 0.0
    idx = np.linspace(0, B.shape[1] - 1, A.shape[1]).round().astype(int)
    B = B[:, idx]
    best = -1.0
    for lag in range(-max_lag, max_lag + 1):
        a = A[:, max(0, lag):A.shape[1] + min(0, lag)]
        b = B[:, max(0, -lag):B.shape[1] + min(0, -lag)]
        a, b = a - a.mean(axis=1, keepdims=True), b - b.mean(axis=1, keepdims=True)
        r = float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
        best = max(best, r)
    return best


def score_pair(args):
    stems, i, j, thr = args
    S, sh = pair_block(stems, i, j)
    span = longest_path_span(S >= thr)
    n0, m0, n1, m1 = span
    length = n1 - n0 + 1 if (S >= thr).any() else 0
    shift = int(sh[n1, m1])
    cue = cue_similarity(stems[i], stems[j], span) if (length and shift == 0 and i != j) else 0.0
    f = int(round(P["fps"]))
    return i, j, length / P["fps"], shift, cue, pool(S, f).astype(np.float16)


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
def plot_tracks(score, rows, path, title, label, same=None):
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
    if same is not None:
        for i, j in zip(*np.nonzero(np.triu(same, 1))):
            for a, b in ((i, j), (j, i)):
                ax.text(b, a, "≡", ha="center", va="center", fontsize=9, color="#1f2933")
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
    ax.set_title("Soundtrack self-similarity v3 (centred chroma, 7 s phrases, key- and "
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
    cue = np.zeros((n, n), np.float32)
    blocks = {}
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        for k, (i, j, sec, sh, cu, blk) in enumerate(ex.map(score_pair, jobs, chunksize=4), 1):
            score[i, j] = score[j, i] = sec
            cue[i, j] = cue[j, i] = cu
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
    same = cue >= P["cue_r"]
    np.savez_compressed(OUT / "tracks.npz", score=score, shift=shift, cue=cue, same_cue=same,
                        threshold=thr)
    np.savez_compressed(OUT / "overview.npz", S=O, bounds=bounds, fps=P["fps"] / int(round(P["fps"])), threshold=thr)

    plot_tracks(score, rows, OUT / "figures" / "tracks.png",
                "Track × track v3: longest shared passage (key- and tempo-invariant; "
                "≡ = same recorded cue)", "longest shared passage (s)", same)
    plot_overview(O.astype(np.float32), bounds, rows, thr, OUT / "figures" / "overview.png")
    for i, j, _ in VALIDATION:
        S, _ = pair_block(stems, i - 1, j - 1)
        plot_pair(S, rows[i - 1], rows[j - 1], thr, OUT / "figures" / f"pair_{i:02d}_{j:02d}.png")

    print("validation (rank of the expected partner in its row, 1 = best of 29):")
    for i, j, theme in VALIDATION:
        r = score[i - 1].copy()
        r[i - 1] = -np.inf
        rank = int((r > r[j - 1]).sum()) + 1
        print(f"  {theme:10s} {i:2d} ↔ {j:2d}  v3 rank {rank:2d}  (v2 {V2_RANKS[(i, j)]:2d}, "
              f"v1 {V1_RANKS[(i, j)]:2d})  longest {score[i - 1, j - 1]:5.1f} s  "
              f"shift {shift[i - 1, j - 1]}  cue r {cue[i - 1, j - 1]:.2f}")
    print("top 12 pairs:")
    iu = sorted(((score[i, j], i, j) for i in range(n) for j in range(i + 1, n)), reverse=True)
    for v, i, j in iu[:12]:
        print(f"  {v:5.1f} s  {rows[i]['n']:>2}. {rows[i]['title'][:28]:28s} ↔ "
              f"{rows[j]['n']:>2}. {rows[j]['title'][:30]:30s} shift {shift[i, j]:2d}  cue r {cue[i, j]:.2f}")
    print(f"done in {time.time() - t0:.0f} s -> {OUT}")


def VALIDATION_PAIRS():
    return [(i, j) for i, j, _ in VALIDATION]


if __name__ == "__main__":
    main()

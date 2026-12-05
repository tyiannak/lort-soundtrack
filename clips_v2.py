#!/usr/bin/env python3
"""Export listening clips for the strongest matches found by ssm.py (v2).

For each of the top-K track pairs (by longest shared passage) the matching passage is
located by backtracking the longest path, and three files are written:
  NN_a.wav      the passage in track A
  NN_b.wav      the matching passage in track B
  NN_ab.wav     A, 1 s of silence, then B (to hear them back to back)
plus index.md with timings, key shift, and a same-recording check: the peak normalised
cross-correlation of the two waveforms (≥ 0.8 almost surely means the very same
recording reused, not a recurring theme).

Usage: .venv/bin/python clips.py [--top 10] [--max-s 25]
"""
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import correlate

from extract_features import DATA
from ssm_v2 import OUT, P, pair_block
from ssm_v1 import load_tracks

TRACKS = DATA / "lotr_tracks"
NOTE = ["0", "+1", "+2", "+3", "+4", "+5", "±6", "−5", "−4", "−3", "−2", "−1"]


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


def read(path, t0, t1):
    info = sf.info(path)
    a, b = int(max(0, t0) * info.samplerate), int(min(t1, info.duration) * info.samplerate)
    y, sr = sf.read(path, start=a, stop=b, dtype="float32")
    return y, sr


def same_recording(ya, yb, sr, max_lag_s=1.0):
    """Peak normalised cross-correlation of two mono waveforms, at 4 kHz, within ±max_lag."""
    from scipy.signal import resample_poly
    a = resample_poly(ya.mean(axis=1) if ya.ndim > 1 else ya, 1, sr // 4000)
    b = resample_poly(yb.mean(axis=1) if yb.ndim > 1 else yb, 1, sr // 4000)
    n = min(len(a), len(b))
    a, b = a[:n] - a[:n].mean(), b[:n] - b[:n].mean()
    c = correlate(a, b, mode="full", method="fft")
    mid, lag = n - 1, int(max_lag_s * 4000)
    c = c[mid - lag:mid + lag + 1]
    return float(np.abs(c).max() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--max-s", type=float, default=25.0, help="cap on clip length")
    ap.add_argument("--pad-s", type=float, default=1.0)
    a = ap.parse_args()
    out = OUT / "clips"
    out.mkdir(parents=True, exist_ok=True)
    rows, stems = load_tracks()
    z = np.load(OUT / "tracks.npz")
    score, thr = z["score"], float(z["threshold"])
    n = len(stems)
    pairs = sorted(((score[i, j], i, j) for i in range(n) for j in range(i + 1, n)), reverse=True)

    lines = ["# Listening clips: strongest shared passages (ssm v2)", "",
             "Each `NN_ab.wav` plays track A's passage, 1 s of silence, then track B's.", "",
             "| # | A | B | matched | A at | B at | key shift | waveform corr. | verdict |",
             "|---|---|---|---|---|---|---|---|---|"]
    for k, (sec, i, j) in enumerate(pairs[:a.top], 1):
        S, sh = pair_block(stems, i, j)
        n0, m0, n1, m1 = longest_path_span(S >= thr)
        f = P["fps"]
        ta0, ta1 = n0 / f, (n1 + 1) / f
        tb0, tb1 = m0 / f, (m1 + 1) / f
        dur = min(ta1 - ta0, a.max_s)
        ratio = (tb1 - tb0) / max(ta1 - ta0, 1e-9)
        ya, sr = read(TRACKS / f"{stems[i]}.wav", ta0 - a.pad_s, ta0 + dur + a.pad_s)
        yb, _ = read(TRACKS / f"{stems[j]}.wav", tb0 - a.pad_s, tb0 + dur * ratio + a.pad_s)
        sf.write(out / f"{k:02d}_a.wav", ya, sr)
        sf.write(out / f"{k:02d}_b.wav", yb, sr)
        gap = np.zeros((sr,) + ya.shape[1:], np.float32)
        sf.write(out / f"{k:02d}_ab.wav", np.concatenate([ya, gap, yb]), sr)
        corr = same_recording(ya, yb, sr)
        verdict = "same recording?" if corr >= 0.8 else ("partly same?" if corr >= 0.5 else "different")
        mmss = lambda t: f"{int(t // 60)}:{t % 60:04.1f}"
        lines.append(f"| {k:02d} | {rows[i]['n']}. {rows[i]['title']} | {rows[j]['n']}. {rows[j]['title']} "
                     f"| {sec:.1f} s | {mmss(ta0)}–{mmss(ta1)} | {mmss(tb0)}–{mmss(tb1)} "
                     f"| {NOTE[int(sh[n1, m1])]} | {corr:.2f} | {verdict} |")
        print(lines[-1])
    lines += ["", f"Threshold {thr:.3f} (99th percentile); clips capped at {a.max_s:g} s, "
              f"{a.pad_s:g} s padding each side. Key shift = semitones B is rotated to match A."]
    (out / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()

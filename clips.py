#!/usr/bin/env python3
"""Export listening clips for the strongest matches found by ssm.py (v3).

For each of the top-K track pairs (by longest shared passage) the matching passage is
located by backtracking the longest path, and three files are written:
  NN_a.wav      the passage in track A
  NN_b.wav      the matching passage in track B
  NN_ab.wav     A, 1 s of silence, then B (to hear them back to back)
plus index.md with timings, key shift, and the same-cue score from ssm.py (correlation of
the CQT spectrograms along the match; at or above P["cue_r"] = the same recorded music).

Usage: .venv/bin/python clips.py [--top 10] [--max-s 25]
"""
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf

from extract_features import DATA
from ssm import OUT, P, longest_path_span, pair_block
from ssm_v1 import load_tracks

TRACKS = DATA / "lotr_tracks"
NOTE = ["0", "+1", "+2", "+3", "+4", "+5", "±6", "−5", "−4", "−3", "−2", "−1"]


def read(path, t0, t1):
    info = sf.info(path)
    a, b = int(max(0, t0) * info.samplerate), int(min(t1, info.duration) * info.samplerate)
    y, sr = sf.read(path, start=a, stop=b, dtype="float32")
    return y, sr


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
    score, thr, cue = z["score"], float(z["threshold"]), z["cue"]
    n = len(stems)
    pairs = sorted(((score[i, j], i, j) for i in range(n) for j in range(i + 1, n)), reverse=True)

    lines = ["# Listening clips: strongest shared passages (ssm v3)", "",
             "Each `NN_ab.wav` plays track A's passage, 1 s of silence, then track B's.", "",
             "| # | A | B | matched | A at | B at | key shift | same-cue r | verdict |",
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
        corr = float(cue[i, j])
        verdict = "same cue" if corr >= P["cue_r"] else "theme recurrence?"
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

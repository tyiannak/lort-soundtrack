#!/usr/bin/env python3
"""Export the v3 self-similarity results as data for the web page (web/).

Writes into web/data/:
  heatmap.png   overview SSM above the threshold, as an alpha mask (ink applied in the page)
  data.json     tracks (offsets in overview pixels and seconds), 30x30 scores/shifts/same-cue,
                and match segments: every elongated run of above-threshold similarity
                (connected component of the binary pair matrix) at least `min_s` long.

Coordinates: one overview pixel = 5 analysis frames = 5 / 5.38 s ≈ 0.93 s. Each segment
stores track-local times in seconds (for tooltips and audio) and its end points in overview
pixels (for drawing).

Usage: .venv/bin/python export_web.py [--jobs 6] [--min-s 4] [--context-only]
"""
import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from context_export import load as load_context, load_youtube
from ssm import OUT, P, pair_block
from ssm_v1 import load_tracks

WEB = Path(__file__).resolve().parent / "web" / "data"
POOL = int(round(P["fps"]))          # analysis frames per overview pixel


def segments(args):
    stems, i, j, thr, min_s, cue_r = args
    S, sh = pair_block(stems, i, j)
    B = S >= thr
    lab, n = ndimage.label(B, structure=np.ones((3, 3)))
    out = []
    if not n:
        return i, j, out
    for k, sl in enumerate(ndimage.find_objects(lab), 1):
        n0, n1 = sl[0].start, sl[0].stop - 1
        m0, m1 = sl[1].start, sl[1].stop - 1
        la, lb = (n1 - n0 + 1) / P["fps"], (m1 - m0 + 1) / P["fps"]
        if min(la, lb) < min_s or not (0.45 <= lb / la <= 2.2):
            continue
        mask = lab[sl] == k
        sim = float(S[sl][mask].mean())
        shift = int(np.bincount(sh[sl][mask].astype(np.int64) % 12, minlength=12).argmax())
        out.append(dict(a0=round(n0 / P["fps"], 2), a1=round((n1 + 1) / P["fps"], 2),
                        b0=round(m0 / P["fps"], 2), b1=round((m1 + 1) / P["fps"], 2),
                        sim=round(sim, 3), shift=shift))
    return i, j, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--min-s", type=float, default=4.0)
    ap.add_argument("--context-only", action="store_true",
                    help="only refresh the film context and YouTube links in an existing data.json")
    a = ap.parse_args()
    WEB.mkdir(parents=True, exist_ok=True)
    if a.context_only:
        data = json.loads((WEB / "data.json").read_text())
        data["context"] = load_context()
        data["youtube"] = load_youtube()
        (WEB / "data.json").write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False))
        print(f"context: {len(data['context']['tracks'])} tracks, "
              f"{len(data['context']['explanations'])} explanations -> {WEB / 'data.json'}")
        return
    rows, stems = load_tracks()
    n = len(stems)
    tz = np.load(OUT / "tracks.npz")
    oz = np.load(OUT / "overview.npz")
    thr = float(tz["threshold"])
    bounds = oz["bounds"].tolist()

    # heatmap mask: intensity above threshold -> alpha
    O = oz["S"].astype(np.float32)
    D = np.clip((O - thr) / (O.max() - thr + 1e-9), 0, 1) ** 0.6
    f = math.ceil(D.shape[0] / 3072)          # max-pool so the image stays browser-friendly
    N = D.shape[0]
    D = np.pad(D, (0, (-N) % f)).reshape(-1, f, (N + (-N) % f) // f, f).max(axis=(1, 3))
    Image.fromarray((D * 255).astype(np.uint8), mode="L").save(WEB / "heatmap.png", optimize=True)

    jobs = [(stems, i, j, thr, a.min_s, P["cue_r"]) for i in range(n) for j in range(i, n)]
    segs = []
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        for i, j, out in ex.map(segments, jobs, chunksize=4):
            same = bool(tz["same_cue"][i, j])
            for s in out:
                s.update(i=i, j=j, len=round(min(s["a1"] - s["a0"], s["b1"] - s["b0"]), 1),
                         same_cue=same and s["shift"] == 0)
                segs.append(s)
    segs.sort(key=lambda s: -s["len"])
    for k, s in enumerate(segs):
        s["id"] = k

    px_per_s = P["fps"] / POOL
    tracks = [dict(n=int(r["n"]), film=r["film"], title=r["title"], stem=stems[k],
                   px0=bounds[k], px1=bounds[k + 1], dur=round((bounds[k + 1] - bounds[k]) / px_per_s, 1),
                   video_start=float(r["start_s"]))
              for k, r in enumerate(rows)]
    data = dict(
        meta=dict(px_per_s=px_per_s, heatmap_scale=f, threshold=round(thr, 4), size=int(O.shape[0]),
                  min_s=a.min_s, version="v3",
                  method="centred chroma_cqt, 7 s phrases, 12 key shifts × 5 tempo slopes, "
                         "static windows excluded, above the 99th percentile"),
        tracks=tracks,
        score=np.round(tz["score"], 1).tolist(),
        shift=tz["shift"].astype(int).tolist(),
        same_cue=tz["same_cue"].astype(bool).tolist(),
        segments=segs,
        context=load_context(),
        youtube=load_youtube(),
    )
    (WEB / "data.json").write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False))
    sz = (WEB / "data.json").stat().st_size / 1e6
    print(f"{len(segs)} segments (≥ {a.min_s:g} s), data.json {sz:.1f} MB, "
          f"heatmap {O.shape[0]}² px -> {WEB}")


if __name__ == "__main__":
    main()

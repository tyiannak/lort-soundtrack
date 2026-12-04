#!/usr/bin/env python3
"""Extract melodic/harmonic features per track and cache them as .npz files.

Features (all frame-synchronous, same hop):
  chroma_cqt   (12, T)  pitch-class energy from the CQT, L2-normalised per frame
  chroma_cens  (12, T)  smoothed, quantised chroma: robust to dynamics/timbre
  tonnetz      (6, T)   tonal centroid (harmonic relations: fifths, thirds)
  cqt_db       (84, T)  log-magnitude CQT, C1..B7 (pitch salience; melody contour)
  rms          (T,)     frame energy, for masking near-silent frames later
  onset        (T,)     onset strength envelope
  beats        (B,)     beat frame indices (for beat-synchronous features later)
  tempo        ()       global tempo estimate (BPM)

Caching: one <stem>.npz per track in --out, plus params.json. A track is skipped
when its .npz exists and was built with the same parameters, unless --force.

Usage:
  .venv/bin/python extract_features.py [--tracks DIR] [--out DIR] [--jobs N] [--force]
"""
import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import librosa
import numpy as np

DATA = Path.home() / "ResearchData"
PARAMS = {
    "sr": 22050,
    "hop_length": 2048,          # ~92.9 ms per frame (~10.8 fps)
    "bins_per_octave": 36,       # 3 bins per semitone for the CQT
    "n_octaves": 7,
    "fmin_note": "C1",
    "cens_win": 41,              # CENS smoothing window (frames, ~3.8 s)
    "version": 1,
}


def params_hash(p):
    return hashlib.sha1(json.dumps(p, sort_keys=True).encode()).hexdigest()[:10]


def extract(path, p):
    y, sr = librosa.load(path, sr=p["sr"], mono=True)
    hop = p["hop_length"]
    fmin = librosa.note_to_hz(p["fmin_note"])
    n_bins = p["bins_per_octave"] * p["n_octaves"]

    C = np.abs(librosa.cqt(y, sr=sr, hop_length=hop, fmin=fmin, n_bins=n_bins,
                           bins_per_octave=p["bins_per_octave"]))
    chroma_cqt = librosa.feature.chroma_cqt(C=C, sr=sr, hop_length=hop,
                                            bins_per_octave=p["bins_per_octave"], n_chroma=12)
    chroma_cens = librosa.feature.chroma_cens(C=C, sr=sr, hop_length=hop,
                                              bins_per_octave=p["bins_per_octave"], n_chroma=12,
                                              win_len_smooth=p["cens_win"])
    tonnetz = librosa.feature.tonnetz(chroma=chroma_cqt, sr=sr)
    # semitone-resolution log CQT (average the 3 bins of each semitone)
    C_semi = C.reshape(n_bins // 3, 3, -1).mean(axis=1)
    cqt_db = librosa.amplitude_to_db(C_semi, ref=np.max)
    rms = librosa.feature.rms(y=y, hop_length=hop)[0]
    onset = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    tempo, beats = librosa.beat.beat_track(onset_envelope=onset, sr=sr, hop_length=hop)

    T = min(chroma_cqt.shape[1], chroma_cens.shape[1], tonnetz.shape[1],
            cqt_db.shape[1], rms.shape[0], onset.shape[0])
    return {
        "chroma_cqt": chroma_cqt[:, :T].astype(np.float32),
        "chroma_cens": chroma_cens[:, :T].astype(np.float32),
        "tonnetz": tonnetz[:, :T].astype(np.float32),
        "cqt_db": cqt_db[:, :T].astype(np.float32),
        "rms": rms[:T].astype(np.float32),
        "onset": onset[:T].astype(np.float32),
        "beats": beats[beats < T].astype(np.int32),
        "tempo": np.float32(np.atleast_1d(tempo)[0]),
        "duration_s": np.float32(len(y) / sr),
        "frame_rate": np.float32(sr / hop),
        "params_hash": np.array(params_hash(p)),
    }


def is_cached(npz, p):
    if not npz.exists():
        return False
    try:
        with np.load(npz) as z:
            return str(z["params_hash"]) == params_hash(p)
    except Exception:
        return False


def work(args):
    wav, out, p, force = args
    npz = out / (wav.stem + ".npz")
    if not force and is_cached(npz, p):
        return wav.stem, "cached", 0.0
    t0 = time.time()
    feats = extract(wav, p)
    tmp = npz.with_name(npz.stem + ".tmp.npz")   # atomic write
    np.savez_compressed(tmp, **feats)
    tmp.replace(npz)
    return wav.stem, f"{feats['chroma_cqt'].shape[1]} frames", time.time() - t0


def load_features(stem, out=DATA / "lotr_features"):
    """Helper for later scripts: dict of arrays for one track."""
    with np.load(Path(out) / f"{stem}.npz") as z:
        return {k: z[k] for k in z.files}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", type=Path, default=DATA / "lotr_tracks")
    ap.add_argument("--out", type=Path, default=DATA / "lotr_features")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "params.json").write_text(json.dumps({**PARAMS, "hash": params_hash(PARAMS)}, indent=2))
    wavs = sorted(a.tracks.glob("*.wav"))
    jobs = [(w, a.out, PARAMS, a.force) for w in wavs]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        for stem, msg, dt in ex.map(work, jobs):
            print(f"{stem:45s} {msg:>14s}  {dt:5.1f} s", flush=True)
    print(f"{len(wavs)} tracks in {time.time() - t0:.0f} s -> {a.out}")


if __name__ == "__main__":
    main()

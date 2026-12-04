# lort-soundtrack

Visualizing how melodic material (leitmotifs) recurs across the Lord of the Rings soundtrack,
and later relating those recurrences to what happens on screen.

## Data (not in the repo)
- `~/ResearchData/lotr_tracks/`: 30 WAV tracks (48 kHz stereo) + `tracklist.csv` (n, film, title, start_s, end_s)
- `~/ResearchData/lotr_features/`: cached features, one `.npz` per track + `params.json`

## Setup
```bash
/opt/homebrew/bin/python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
```
Python 3.11: with 3.14 numba segfaults inside `librosa.beat.beat_track`.

## 1. Feature extraction (cached)
```bash
.venv/bin/python extract_features.py [--jobs 6] [--force]
```
22.05 kHz mono, hop 2048 (~10.8 frames/s). Per track: `chroma_cqt`, `chroma_cens`, `tonnetz`,
`cqt_db` (84 semitones C1–B7), `rms`, `onset`, `beats`, `tempo`. A track is recomputed only if its
parameters changed (hash stored in each `.npz`). Load with `extract_features.load_features(stem)`.

## Next
Self-similarity: transposition-invariant chroma SSM with path enhancement, track × track overview.

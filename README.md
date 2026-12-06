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

## 2. Self-similarity (`ssm.py`, v3)
```bash
.venv/bin/python ssm.py --jobs 6          # ~90 s, all 465 track pairs
.venv/bin/python ssm.py --pair 14 18      # one cross-similarity figure
.venv/bin/python clips.py --top 10        # listening clips for the strongest pairs
```
Log-compressed chroma_cqt, centred per frame and per track, at 5.38 frames/s. Similarity of two
moments = max over 12 key shifts and 5 tempo slopes of the 7 s diagonal average of frame cosines;
static windows (held chords) excluded; other keys must beat the threshold by 0.05. Pair score =
longest continuous shared passage above the 99th percentile. A pair whose matched passages have
CQT-spectrogram correlation ≥ 0.6 is marked as the *same cue* (same recorded music).
Outputs in `~/ResearchData/lotr_ssm/v3/`: `tracks.npz`, `overview.npz`, `figures/`, `clips/`.

`ssm_v1.py` (CENS, mostly key/texture) and `ssm_v2.py`/`clips_v2.py` (no static filter, no
same-cue check) are kept for comparison.

## 3. Web page (`web/`, D3 + canvas)
```bash
.venv/bin/python export_web.py      # -> web/data/data.json (match segments) + heatmap.png
python3 serve.py                     # http://127.0.0.1:8780/ (HTTP Range, so audio can seek)
```
Zoomable self-similarity map: heatmap underneath, every returning passage (≥ 4 s) as a line,
coloured by same key / another key / same recorded cue; filters, per-film zoom, a 30×30 track
grid (click to zoom), a list of the longest passages, and a detail panel. `web/audio` is a local
symlink to `~/ResearchData/lotr_tracks` (git-ignored): the play buttons appear only when it exists,
so a published copy has no audio.

## 4. Film context (`context/`, `context_export.py`)
Scenes and leitmotifs per track from published sources, no audio: mainly Doug Adams' annotated
scores for the Complete Recordings, plus album reviews and track lists (`context/*_notes.md`
lists sources and uncertainties). `fotr.json`, `ttt.json`, `rotk.json` hold, per track, the
identified release, time segments (scene in our own words, film position, motifs) and notes on the
motif heard in each strongly matched range. In-track times are mostly estimates (±10–20 s).
`explanations.json` holds hand-written explanations for the strongest cross-track passages.
```bash
.venv/bin/python export_web.py --context-only   # refresh data.json without recomputing matches
```
The detail panel shows the scene and motifs of both moments and why the melody returns
(hand-written explanation, else the shared motif family, else "no documented shared theme").
Tracklist caveat: track 12 "The Caverns of Isengard" is a Fellowship cue and track 17
"Eowyn's Dream" a Return of the King cue, both filed under The Two Towers.

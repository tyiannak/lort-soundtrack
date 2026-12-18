# lort-soundtrack

Visualizing how melodic material (leitmotifs) recurs across the Lord of the Rings soundtrack,
and later relating those recurrences to what happens on screen.

[![The track-by-track similarity map of the web page](assets/screenshot.png)](https://tyiannak.github.io/lort-soundtrack/)

*The self-similarity map: each row and column is a track in film order; blue = the same melody in
the same key, orange = in another key, grey = the same recorded cue.
[Open the live page](https://tyiannak.github.io/lort-soundtrack/).*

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
python3 serve.py                     # http://localhost:8780/ (HTTP Range, so audio can seek)
```
Zoomable self-similarity map: heatmap underneath, every returning passage (≥ 4 s) as a line,
coloured by same key / another key / same recorded cue; filters, per-film zoom, a 30×30 track
grid (click to zoom), a list of the longest passages, and a detail panel. `web/audio` is a local
symlink to `~/ResearchData/lotr_tracks` (git-ignored), never published.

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

## 5. Audio: local files or the official YouTube uploads

The same play buttons have two sources, switched in the toolbar or by URL:

| URL | Plays | Where it works |
|---|---|---|
| `?audio=local` | our WAV tracks in `web/audio` | only on this machine |
| `?audio=youtube` | the official YouTube upload of each track, in YouTube's embedded player, from the passage start to its end | anywhere; the only mode of a public copy |

Without `?audio=` the page uses the local files when they are there, otherwise YouTube.

Which sources a copy may use is fixed when it is built, not chosen by the visitor: the
`<meta name="audio-sources">` tag in `web/index.html` reads `local youtube`. The online copy
comes from

```bash
.venv/bin/python build_public.py     # -> public/ (git-ignored): index.html + data/, no audio
```

which sets the tag to `youtube`. That copy has no audio switch, ignores `?audio=local`, and never
looks for the WAV files. Deploy the contents of `public/`.

`context/youtube.json` maps the 30 tracks to their official videos, checked 2026-12-06 (all embeddable):
- 28 tracks are on "Howard Shore – Topic", provided to YouTube by Reprise or Rhino/Warner Records.
- "Into the West" is on "Annie Lennox – Topic".
- "May It Be" is the lyric video on Enya's official channel. It is a different edit (3:34 against our 4:12), so its times do not line up.

The page says explicitly that the audio comes from these official uploads, lists the 30 videos, credits the rightsholders and hosts no audio. It uses the privacy-enhanced `youtube-nocookie.com` player.

- **Offsets.** Fourteen soundtrack-album uploads are 3–6 s longer than our copies, and it is not known whether the extra time is at the start or the end. Open `?audio=youtube&calibrate` to get ±0.5 s nudges per track. Line each track up by ear, press "Copy offsets", and write the values into `offset_s` in `context/youtube.json`. Then run `export_web.py --context-only`.
- **Host name.** YouTube refuses these label videos (error 150) on pages opened by IP address, such as `http://127.0.0.1:8780` or a server reached by raw IP. Use `localhost` locally, and a real domain for a public copy.

## 6. Article (`web/article.html`)

A long-form page that explains the method and walks through six passage pairs, each with the
official YouTube audio, a zoom of the similarity map, and the story connection.

- `article_figs.py` writes the PNG figures to `web/article/`: notes-over-time, the track x track
  matrix, and one zoom per example. It needs the cached features. The examples are the segment ids in `EXAMPLES`.
- `article_src/build_article.py` writes `web/article.html` from `article.tpl.html` (the text),
  `svgs.py` (the two concept diagrams) and `web/data/data.json`.
- `build_public.py` copies the article and its figures into `public/`. Each example links into the map with `./#seg=<id>`.

#!/usr/bin/env python3
"""Film context for the web page: scenes and leitmotifs per track, from published sources.

Reads context/{fotr,ttt,rotk}.json (desk research: Doug Adams' annotated scores, album
reviews, track lists; see context/*_notes.md) and context/explanations.json (hand-written
explanations for the strongest passages). Returns one dict that export_web.py stores as
`context` in web/data/data.json.

Motif names in the research files are free text ("The Shire (Hymn setting, 'In Dreams')").
`family()` maps them onto a small set of motif families, so the page can say which theme two
matched moments share.
"""
import json
import re
from pathlib import Path

CTX = Path(__file__).resolve().parent / "context"
FILES = ["fotr.json", "ttt.json", "rotk.json"]

# order matters: first match wins
FAMILIES = [
    ("Grey Havens / Into the West", r"grey havens|into the west"),
    ("The Shire", r"shire|hobbit|in dreams"),
    ("The Fellowship", r"fellowship"),
    ("Seduction of the Ring", r"seduction"),
    ("History of the Ring", r"history of the ring|history/"),
    ("Evil of the Ring", r"evil of the ring|sauron|evil/|evil times"),
    ("Ringwraiths", r"ringwraith|nazg|witch-king|wraith"),
    ("Isengard", r"isengard|five beat|uruk"),
    ("Mordor", r"mordor|skip beat|descending third|morgul|mount doom"),
    ("Nature's Reclamation (Ents)", r"nature's reclamation|ent\b|ents\b"),
    ("Rohan", r"rohan|edoras|rohirrim|eorl"),
    ("Gondor", r"gondor|weakness and redemption|minas tirith|king's|coronation"),
    ("Lothlórien", r"lothl|galadriel"),
    ("Rivendell", r"rivendell"),
    ("Arwen / Evenstar", r"arwen|evenstar|an[íi]ron"),
    ("Mines of Moria", r"moria|balrog|dwarv|dark places"),
    ("Gollum", r"gollum|sméagol|smeagol"),
    ("Shelob", r"shelob"),
    ("Gandalf", r"gandalf"),
]


def family(name):
    low = name.lower()
    for fam, rx in FAMILIES:
        if re.search(rx, low):
            return fam
    return None


def families(names):
    out = []
    for n in names:
        f = family(n)
        if f and f not in out:
            out.append(f)
    return out


def load():
    tracks = {}
    for fn in FILES:
        p = CTX / fn
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        for t in d["tracks"]:
            segs = [dict(t0=s["t0"], t1=s["t1"], timing=s.get("timing", "estimated"),
                         scene=s.get("scene", ""), where=s.get("film_position", ""),
                         motifs=s.get("motifs", []), fam=families(s.get("motifs", [])),
                         src=s.get("sources", []))
                    for s in t.get("segments", [])]
            notes = [dict(t0=p_["t0"], t1=p_["t1"], motif=p_.get("motif", ""),
                          note=p_.get("note", ""), conf=p_.get("confidence", "low"),
                          fam=families([p_.get("motif", "")]))
                     for p_ in t.get("passage_notes", [])]
            tracks[str(t["n"])] = dict(release=t.get("release_guess", ""),
                                       release_conf=t.get("release_confidence", ""),
                                       film_actual=t.get("film_actual", ""),
                                       segments=segs, notes=notes)
    ex = CTX / "explanations.json"
    explanations = json.loads(ex.read_text())["explanations"] if ex.exists() else []
    names = {m for t in tracks.values() for s in t["segments"] for m in s["motifs"]}
    names |= {n["motif"] for t in tracks.values() for n in t["notes"]}
    motif_family = {m: family(m) for m in sorted(names) if family(m)}
    return dict(tracks=tracks, explanations=explanations, motif_family=motif_family,
                sources_note="Scenes and motifs from published sources (mainly Doug Adams' "
                             "annotated scores); in-track times are mostly estimates (±10–20 s).")


def load_youtube():
    """Official YouTube uploads per track (context/youtube.json), for the page's YouTube audio mode."""
    p = CTX / "youtube.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    return dict(checked=d.get("checked", ""),
                tracks={str(t["n"]): dict(id=t["video_id"], channel=t["channel"],
                                          provided_by=t.get("provided_by", ""), release=t["release"],
                                          offset=t.get("offset_s", 0.0), note=t.get("note", ""))
                        for t in d["tracks"]})


if __name__ == "__main__":
    c = load()
    print(len(c["tracks"]), "tracks with context,", len(c["explanations"]), "explanations")
    unk = sorted({m for t in c["tracks"].values() for s in t["segments"] for m in s["motifs"]
                  if family(m) is None})
    print("motifs without a family:", "; ".join(unk))

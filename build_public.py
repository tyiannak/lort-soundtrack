#!/usr/bin/env python3
"""Build the online copy of the page into public/: YouTube audio only.

Copies web/index.html and web/data/ and fixes the page's audio sources at "youtube", so the
online copy never offers or probes for local files. web/audio (the WAV tracks) is never copied.

Usage: .venv/bin/python build_public.py [--out public]
Deploy the contents of public/ on a host reached by name, not by IP address: YouTube refuses
to embed these label videos (error 150) on pages opened by IP.
"""
import argparse
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="public")
    out = ROOT / ap.parse_args().out
    if out.exists():
        shutil.rmtree(out)
    (out / "data").mkdir(parents=True)
    html = (WEB / "index.html").read_text()
    html, n = re.subn(r'<meta name="audio-sources" content="[^"]*">',
                      '<meta name="audio-sources" content="youtube">', html)
    assert n == 1, "audio-sources meta tag not found in web/index.html"
    (out / "index.html").write_text(html)
    for f in (WEB / "data").iterdir():
        if f.is_file():
            shutil.copy2(f, out / "data" / f.name)
    files = sorted(p.relative_to(out) for p in out.rglob("*") if p.is_file())
    assert not any(p.suffix in {".wav", ".mp3", ".flac"} for p in files), "audio in the public build"
    print(f"{len(files)} files -> {out}: " + ", ".join(map(str, files)))


if __name__ == "__main__":
    main()

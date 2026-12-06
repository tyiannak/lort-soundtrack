#!/usr/bin/env python3
"""Serve web/ locally with HTTP Range support (needed to seek inside the audio tracks).

Usage: python3 serve.py [port]   ->  http://localhost:8780/  (use localhost, not 127.0.0.1: YouTube refuses these embeds on IP hosts)
web/audio is a symlink to ~/ResearchData/lotr_tracks and is never published.

The page has two audio modes (switch in the toolbar, or by URL):
  ?audio=local     the WAV tracks in web/audio (only here)
  ?audio=youtube   the official YouTube uploads (the only mode a public copy has)
  &calibrate       ±0.5 s nudges to line YouTube up with our copies
"""
import os
import re
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "web"


class RangeHandler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(ROOT), **kw)

    def send_head(self):
        rng = self.headers.get("Range")
        path = self.translate_path(self.path)
        if not rng or not os.path.isfile(path):
            return super().send_head()
        m = re.match(r"bytes=(\d*)-(\d*)", rng)
        size = os.path.getsize(path)
        start = int(m.group(1)) if m and m.group(1) else 0
        end = int(m.group(2)) if m and m.group(2) else size - 1
        end = min(end, size - 1)
        if start > end:
            self.send_error(416)
            return None
        f = open(path, "rb")
        f.seek(start)
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(path))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        self._remaining = end - start + 1
        return f

    def copyfile(self, src, dst):
        left = getattr(self, "_remaining", None)
        if left is None:
            return super().copyfile(src, dst)
        while left > 0:
            chunk = src.read(min(64 * 1024, left))
            if not chunk:
                break
            dst.write(chunk)
            left -= len(chunk)
        self._remaining = None

    def end_headers(self):
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8780
    print(f"local audio:   http://localhost:{port}/?audio=local")
    print(f"YouTube audio: http://localhost:{port}/?audio=youtube   (+ &calibrate to tune offsets)")
    ThreadingHTTPServer(("127.0.0.1", port), RangeHandler).serve_forever()

"""Writes web/article.html from article.tpl.html (text), svgs.py (Figs 1 and 3) and web/data/data.json.
The PNG figures come from ../article_figs.py. Usage: python article_src/build_article.py"""
import json
from pathlib import Path
from svgs import fig1, fig3
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
D = json.load(open(f"{ROOT}/web/data/data.json"))
T = {t["n"]: t for t in D["tracks"]}
SEG = {s["id"]: s for s in D["segments"]}
idx = {k: t for k, t in enumerate(D["tracks"])}
def mmss(x): return f"{int(x//60)}:{int(x%60):02d}"
NAMES = {10: "The Breaking of the Fellowship", 28: "The Return of the King", 20: "Forth Eorlingas",
         15: "The King of the Golden Hall", 18: "Théoden King", 1: "Prologue: One Ring to Rule Them All",
         21: "Minas Morgul", 29: "The Journey to the Grey Havens", 30: "Into the West",
         4: "A Knife in the Dark", 12: "The Caverns of Isengard"}
FILM = {10: "Fellowship", 28: "Return of the King", 20: "Two Towers", 15: "Two Towers", 18: "Two Towers",
        1: "Fellowship", 21: "Return of the King", 29: "Return of the King", 30: "Return of the King",
        4: "Fellowship", 12: "Fellowship"}
EX = [
 ("shire", 49, "The Shire hymn: from a boat on the river to the coronation",
  """The cleanest case on the map: one unbroken line, twenty seconds long. The short parallel lines are the hymn’s own phrases matching each other.""",
  """This is the return from the opening of the article. The Shire theme stands for home and for the hobbits’
  plain loyalty to each other: in the boat it belongs to two of them, at the coronation to everyone. Shore keeps the
  tune the same, in key and in pace, and changes only its size, so that the ending sounds like the earlier promise
  being kept."""),
 ("fellowship", 68, "The Fellowship theme: from a broken company to the charge at Helm’s Deep",
  """A single line with no key change. The short lines at its corners show that the theme opens and closes with the same phrase.""",
  """The Fellowship theme belongs to the company of nine: it grows as they set out from Rivendell and is heard for
  the last time in the first film as it closes, after the company has broken apart at Amon Hen. In <em>The Two
  Towers</em> the same melody returns in heroic brass at dawn over Helm’s Deep, as Gandalf appears on the ridge with
  Éomer’s riders and charges down the slope. Aragorn, Legolas and Gimli are fighting inside the fortress and Gandalf
  comes from outside: members of the broken fellowship win a battle together again, and the music says that the
  alliance is not over. Our reading of the theme in this cue is likely but not certain; some sources hear Gandalf’s
  theme in the same passage."""),
 ("rohan", 88, "The Rohan theme: from a kingdom in decline to its king restored",
  """The same key, but two different recordings. The extra lines to the left are the theme’s phrases repeating within “Théoden King”.""",
  """When Aragorn, Legolas, Gimli and Gandalf first reach Edoras, the Rohan theme is a thin line on a solo Hardanger
  fiddle, while Éowyn stands alone on the steps of the Golden Hall in the wind. The kingdom is failing: its king sits
  under Saruman’s spell and his son has just died. Later, freed from the spell, Théoden takes up his sword, and the
  theme is heard complete for the first time, the fiddle growing into full brass. The map finds the same melody in
  both places: Shore introduces Rohan with the tune it will need for its recovery, and saves the full statement for
  the moment the recovery happens."""),
 ("evil", 27, "The music of Sauron: from the forging of the Ring to the gates of Minas Morgul",
  """A wide band rather than a thin line, and taller than it is wide: the later passage goes through the same material about twice as fast (23 s against 44 s), and slow brass harmony matches over many alignments at once.""",
  """In the prologue of the first film Sauron forges the Ring in Mount Doom, darkness spreads and
  the armies of Mordor gather; this is where Shore introduces the music of the Ring’s evil and the brass figures of Mordor.
  In <em>The Return of the King</em> the same writing returns when Minas Morgul erupts, a green beam shoots into the
  sky, and the Witch-king rises on his winged beast to lead an army against Gondor. Doug Adams describes the Morgul
  statement as the Evil of the Ring in its classic setting. What the prologue told as ancient history is now happening:
  the music connects the war of the past to the one that is starting."""),
 ("greyhavens", 132, "The Grey Havens and “Into the West”: one farewell, told twice",
  """Orange, because the song sits two semitones away from the orchestral theme. The parallel lines are the refrain repeating inside the song.""",
  """In the last scene of the trilogy Frodo leaves Middle-earth with the elves. He smiles back from the ship, the ship
  sails into the West, and Sam, Merry and Pippin turn away; the cellos play the Grey Havens theme. Over the end credits
  Annie Lennox sings “Into the West”, and Adams identifies the song as the vocal form of the same theme. The film ends
  twice with the same farewell: first without words, at the moment of parting, then sung, once the story is over and
  the audience is left with it."""),
 ("isengard", 6, "Isengard: the same recording on two albums",
  """Grey: not only the notes but the sound itself is identical, so this is the same recording on two albums. Nothing differs, which makes matches like this the longest on the map.""",
  """This pair is not a return within the story but a trace of how the music was released. The album version of
  “A Knife in the Dark” ends with Shore’s first music for Isengard: Gandalf held at Orthanc while Saruman’s pits are
  dug, built on a five-beat pattern of metal percussion. In the finished film this music sits in a different cue, and
  the Complete Recordings release it there as “The Caverns of Isengard”. Finding it lets the method tell apart two
  things a listener could confuse: a theme that comes back, and a recording that was reused."""),
]
out = []
for k, (key, sid, title, see, story) in enumerate(EX, 1):
    s = SEG[sid]; ta = idx[s["i"]]["n"]; tb = idx[s["j"]]["n"]
    kind = "same recording" if s["same_cue"] else ("same key" if s["shift"] == 0 else f"another key ({s['shift']} semitones)")
    out.append(f'''<section class="example" id="ex-{key}">
<h3>{k}. {title}</h3>
<p class="pairline">{NAMES[ta]} ({FILM[ta]}) {mmss(s["a0"])}–{mmss(s["a1"])} ↔ {NAMES[tb]} ({FILM[tb]}) {mmss(s["b0"])}–{mmss(s["b1"])} · {kind} · {s["len"]:.0f} s</p>
<div class="listen">
  <button class="btn" data-listen="{ta}:{s["a0"]}:{s["a1"]}">▶ {NAMES[ta]}, {mmss(s["a0"])}</button>
  <button class="btn" data-listen="{tb}:{s["b0"]}:{s["b1"]}">▶ {NAMES[tb]}, {mmss(s["b0"])}</button>
</div>
<div class="player"></div>
<p class="label">In the story</p>
<p>{" ".join(story.split())}</p>
<div class="ex-grid">
  <div><img src="article/zoom_{key}.png" alt="Similarity map around the two passages: {NAMES[ta]} against {NAMES[tb]}" loading="lazy">
    <p class="cap">Dashed box: the matched passages. Rows: {NAMES[ta]}; columns: {NAMES[tb]}.</p></div>
  <div><p class="label">What the map shows</p><p class="mapnote">{" ".join(see.split())}</p>
    <p class="maplink"><a href="./#seg={sid}">See it on the interactive map →</a></p></div>
</div>
</section>''')
tpl = open(HERE / "article.tpl.html").read()
html = tpl.replace("{FIG1}", fig1()).replace("{FIG3}", fig3()).replace("{EXAMPLES}", "\n".join(out))
open(f"{ROOT}/web/article.html", "w").write(html)
print("written", len(html))

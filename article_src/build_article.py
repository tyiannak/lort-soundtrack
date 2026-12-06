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
  """One clean line at 45°, twenty seconds long: the same melody at the same speed and in the same key from
  one end of the box to the other. The shorter parallel lines above and below it are the hymn’s own phrases
  repeating, each matching another phrase of the other passage.""",
  """At the end of <em>The Fellowship of the Ring</em>, Sam wades into the river after Frodo, almost drowns, and
  is pulled into the boat; the two go on alone, and the Shire theme plays in its quiet, hymn-like form. In the
  last film the same melody returns in full orchestra at Aragorn’s coronation, when the four hobbits bow and the
  new king tells them they bow to no one, and all of Gondor kneels to them instead. Shore gives one tune to the
  moment the friendship of Frodo and Sam is sealed and to the moment the whole world honours it. What was a private
  promise between two hobbits in a boat comes back as a public anthem."""),
 ("fellowship", 68, "The Fellowship theme: from a broken company to the charge at Helm’s Deep",
  """Again a single line at 45°, eighteen seconds long, with no key change. The two shorter lines at the corners
  of the box are the opening and closing phrases of the theme meeting each other, a sign that the theme is built
  from a phrase that repeats.""",
  """The Fellowship theme belongs to the company of nine: it grows as they set out from Rivendell and is heard for
  the last time in the first film as it closes, after the company has broken apart at Amon Hen. In <em>The Two
  Towers</em> the same melody returns in heroic brass at dawn over Helm’s Deep, as Gandalf appears on the ridge with
  Éomer’s riders and charges down the slope. Aragorn, Legolas and Gimli are fighting inside the fortress and Gandalf
  comes from outside: members of the broken fellowship win a battle together again, and the music says that the
  alliance is not over. Our reading of the theme in this cue is likely but not certain; some sources hear Gandalf’s
  theme in the same passage."""),
 ("rohan", 88, "The Rohan theme: from a kingdom in decline to its king restored",
  """One line at 45°, sixteen and a half seconds long, in the same key but from two different recordings. To the
  left, further lines at the same angle show the theme’s phrases appearing again a few seconds apart in
  “Théoden King”.""",
  """When Aragorn, Legolas, Gimli and Gandalf first reach Edoras, the Rohan theme is a thin line on a solo Hardanger
  fiddle, while Éowyn stands alone on the steps of the Golden Hall in the wind. The kingdom is failing: its king sits
  under Saruman’s spell and his son has just died. Later, freed from the spell, Théoden takes up his sword, and the
  theme is heard complete for the first time, the fiddle growing into full brass. The map finds the same melody in
  both places: Shore introduces Rohan with the tune it will need for its recovery, and saves the full statement for
  the moment the recovery happens."""),
 ("evil", 27, "The music of Sauron: from the forging of the Ring to the gates of Minas Morgul",
  """Not a thin line but a wide band, taller than it is wide. The prologue passage lasts 44 seconds and its partner in
  “Minas Morgul” 23, so the later scene moves through the same material about twice as fast. The band is wide because
  this is slow, low brass harmony rather than a crisp tune: many alignments agree, so the match is as much about
  harmony and orchestral colour as about melody.""",
  """In the prologue of the first film Sauron forges the Ring in Mount Doom, darkness spreads and
  the armies of Mordor gather; this is where Shore introduces the music of the Ring’s evil and the brass figures of Mordor.
  In <em>The Return of the King</em> the same writing returns when Minas Morgul erupts, a green beam shoots into the
  sky, and the Witch-king rises on his winged beast to lead an army against Gondor. Doug Adams describes the Morgul
  statement as the Evil of the Ring in its classic setting. What the prologue told as ancient history is now happening:
  the music connects the war of the past to the one that is starting."""),
 ("greyhavens", 132, "The Grey Havens and “Into the West”: one farewell, told twice",
  """An orange line: the same melody, in another key (two semitones apart). Several lines run in parallel because the
  refrain repeats inside the song; the map finds this passage matching both the first and the later refrain of
  “Into the West”.""",
  """In the last scene of the trilogy Frodo leaves Middle-earth with the elves. He smiles back from the ship, the ship
  sails into the West, and Sam, Merry and Pippin turn away; the cellos play the Grey Havens theme. Over the end credits
  Annie Lennox sings “Into the West”, and Adams identifies the song as the vocal form of the same theme. The film ends
  twice with the same farewell: first without words, at the moment of parting, then sung, once the story is over and
  the audience is left with it."""),
 ("isengard", 6, "Isengard: the same recording on two albums",
  """A grey, dark and wide line, the strongest match of its kind on the map. Here not only the notes but the sound
  itself is identical: a check of the full spectrum along the line flags it as the same recording, not a theme that
  returns. Matches like this are the longest in the collection because nothing at all differs.""",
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
<div class="ex-grid">
  <div><img src="article/zoom_{key}.png" alt="Similarity map around the two passages: {NAMES[ta]} against {NAMES[tb]}" loading="lazy">
    <p class="cap">Dashed box: the matched passages. Rows: {NAMES[ta]}; columns: {NAMES[tb]}.</p></div>
  <div><p class="label">What the map shows</p><p class="mapnote">{" ".join(see.split())}</p>
    <p class="maplink"><a href="./#seg={sid}">See it on the interactive map →</a></p></div>
</div>
<p class="label">In the story</p>
<p>{" ".join(story.split())}</p>
</section>''')
tpl = open(HERE / "article.tpl.html").read()
html = tpl.replace("{FIG1}", fig1()).replace("{FIG3}", fig3()).replace("{EXAMPLES}", "\n".join(out))
open(f"{ROOT}/web/article.html", "w").write(html)
print("written", len(html))

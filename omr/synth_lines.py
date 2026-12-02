"""LilyPond-engraved training lines in Camera-PrIMuS layout, so the CRNN trains on two engravers.

Camera-PrIMuS is engraved by one program (Verovio). Real sheet music comes from many. This module
turns omr.synth scores (LilyPond engraving, treble/bass/alto, 2-4 measures) into folders the CRNN
loader already reads:

    <out>/synth<id>-1/synth<id>-1.semantic        PrIMuS semantic tokens (the answer key)
    <out>/synth<id>-1/synth<id>-1.png             clean LilyPond render
    <out>/synth<id>-1/synth<id>-1_distorted.jpg   simulated phone photo (omr.augment.degrade)

    python -m omr.synth_lines --n 500 --seed 7 --out data/synth_lines/Corpus
"""
import argparse
import random
import tempfile
from pathlib import Path

import cv2

from . import augment, synth

PRIMUS_CLEF = {"treble": "clef-G2", "bass": "clef-F4", "alto": "clef-C3"}
MAJOR_KEY = {0: "C", 1: "G", 2: "D", 3: "A", 4: "E", 5: "B", 6: "F#", 7: "C#",
             -1: "F", -2: "Bb", -3: "Eb", -4: "Ab", -5: "Db", -6: "Gb", -7: "Cb"}
PRIMUS_DUR = {"whole": "whole", "half": "half", "quarter": "quarter", "eighth": "eighth", "16th": "sixteenth"}


def semantic_tokens(meta, events, final_barline=True):
    """omr.synth (meta, events) -> list of PrIMuS semantic tokens, with a barline after each measure."""
    out = [PRIMUS_CLEF[meta["clef"]], f"keySignature-{MAJOR_KEY[meta['fifths']]}M",
           f"timeSignature-{meta['beats']}/{meta['beat_type']}"]
    qlen = meta["beats"] * 4.0 / meta["beat_type"]
    filled = 0.0
    for i, e in enumerate(events):
        d = PRIMUS_DUR[e["dur"]]
        out.append(f"rest-{d}" if e["type"] == "rest" else f"note-{e['pitch']}_{d}")
        filled += synth.DURS[e["dur"]]
        if abs(filled - qlen) < 1e-9:
            filled = 0.0
            if i < len(events) - 1 or final_barline:
                out.append("barline")
    return out


def make_sample(sid, out_root, rng, final_barline=True):
    """Render one line and write its PrIMuS-style folder. Returns the folder path."""
    name = f"synth{sid:09d}-1"
    folder = Path(out_root) / name
    if (folder / f"{name}.semantic").exists():          # resumable: the answer key is written last
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    clef = rng.choice(list(synth.CLEFS))
    events, meta = synth.make_score(sid, measures=rng.randint(2, 4), clef=clef)
    with tempfile.TemporaryDirectory() as tmp:
        ly = synth.to_lilypond(events, meta).replace('version "2.24.4"', 'version "2.24.0"')  # Debian ships 2.24.x
        png = synth.render_png(ly, Path(tmp) / "line", dpi=rng.choice([100, 150, 200]))
        img = cv2.imread(str(png), cv2.IMREAD_GRAYSCALE)
    cv2.imwrite(str(folder / f"{name}.png"), img)
    photo, _ = augment.degrade(img, seed=sid, level=rng.choice(["mild", "mild", "medium"]))
    cv2.imwrite(str(folder / f"{name}_distorted.jpg"), photo)
    (folder / f"{name}.semantic").write_text("\t".join(semantic_tokens(meta, events, final_barline)) + "\n",
                                             encoding="utf-8")
    return folder


def build(n, seed, out_root, final_barline=True, checkpoint=None, every=25):
    """Render n lines. Each line's choices come from its own seeded RNG, so a restarted build skips the
    lines already on disk and produces exactly what an uninterrupted build would have.
    checkpoint(): called every `every` lines (Modal commits its Volume so preemption loses little)."""
    Path(out_root).mkdir(parents=True, exist_ok=True)
    folders = []
    for i in range(n):
        sid = seed * 1_000_000 + i
        folders.append(make_sample(sid, out_root, random.Random(sid), final_barline))
        if checkpoint and (i + 1) % every == 0:
            checkpoint()
    return folders


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="data/synth_lines/Corpus")
    ap.add_argument("--no-final-barline", action="store_true")
    a = ap.parse_args()
    print(len(build(a.n, a.seed, a.out, not a.no_final_barline)), "lines written to", a.out)

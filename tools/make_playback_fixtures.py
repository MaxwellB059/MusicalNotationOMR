"""Write tests/fixtures/playback/*.musicxml (made by the app's own writer) and *.expected.json
(omr.playback's note list). The browser player (src/lib/playback.ts) is tested against the same files, so
browser playback and the server's MIDI agree note for note.

    python tools/make_playback_fixtures.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from omr import crnn_data as D, playback, tokens  # noqa: E402

OUT = ROOT / "tests" / "fixtures" / "playback"
CASES = {
    "ties_dots_rests": ["clef-G2", "keySignature-DM", "timeSignature-3/4",
                        "n:F#4", "d:quarter", "n:E4", "d:half", "barline",
                        "n:E4", "d:quarter", "tie", "n:E4", "d:quarter", "r", "d:quarter", "barline",
                        "n:Bb3", "d:eighth", "n:C5", "d:quarter.", "n:C#5", "d:sixteenth", "n:D5", "d:sixteenth",
                        "r", "d:eighth", "barline"],
    "bass_cut_time": ["clef-F4", "keySignature-EbM", "timeSignature-C/",
                      "n:Eb2", "d:half", "n:G2", "d:half", "barline", "r", "d:whole", "barline",
                      "n:Ab3", "d:half.", "n:G3", "d:quarter", "barline"],
}


def expected(xml):
    return [[m, q] for m, q in playback.notes_from_musicxml(xml)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    page = (ROOT / "tests" / "fixtures" / "crnn_page" / "page05" / "page05.semantic").read_text(encoding="utf-8")
    cases = dict(CASES, page05=D.tokenize(page))
    for name, toks in cases.items():
        xml = tokens.tokens_to_musicxml(toks)
        (OUT / f"{name}.musicxml").write_text(xml, encoding="utf-8")
        (OUT / f"{name}.expected.json").write_text(json.dumps(expected(xml)), encoding="utf-8")
        print(name, len(expected(xml)), "notes/rests")


if __name__ == "__main__":
    main()

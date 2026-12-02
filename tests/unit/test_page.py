"""Full pages, Level 1 (omr.page): find every staff, read each as a line, join top to bottom."""
import cv2
import numpy as np

from omr import page, score


def _drawn_page(staves=3, w=1200, space=12, gap=110, top=150):
    """White page with `staves` five-line staves and a short note-like blob on each (no LilyPond needed)."""
    h = top + staves * (4 * space + gap) + 100
    img = np.full((h, w, 3), 255, np.uint8)
    for s in range(staves):
        y0 = top + s * (4 * space + gap)
        for i in range(5):
            cv2.line(img, (60, y0 + i * space), (w - 60, y0 + i * space), (0, 0, 0), 2)
        cv2.circle(img, (300 + 40 * s, y0 + 2 * space), space // 2, (0, 0, 0), -1)
    cv2.putText(img, "A Title", (w // 3, 80), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 3)
    return img


def test_find_lines_returns_one_line_shaped_crop_per_staff_top_to_bottom():
    crops, found = page.find_lines(_drawn_page(3))
    assert found == 3 and len(crops) == 3
    for c in crops:
        h, w = c.shape[:2]
        assert w >= page.MIN_LINE_ASPECT * h
        assert 4 * 12 < h <= 4 * 12 + 2 * page.PAD_SPACES * 12 + 4          # staff + ~2.5 spaces each side
    assert [int(np.argmin(c[:, :, 0].mean(axis=0)[200:500])) for c in crops] == sorted(
        int(np.argmin(c[:, :, 0].mean(axis=0)[200:500])) for c in crops)  # blobs move right line by line


def test_crops_never_overlap_the_next_staff():
    crops, _ = page.find_lines(_drawn_page(2, gap=40))                     # staves only ~3 spaces apart
    for c in crops:
        dark_rows = (c[:, :, 0].mean(axis=1) < 128).sum()
        assert dark_rows <= 5 * 3                                           # five lines of one staff, ~2-3 px each


def test_join_lines_keeps_first_header_drops_repeats_and_closes_lines():
    lines = [["clef-G2", "keySignature-DM", "timeSignature-3/4", "n:D4", "d:half.", "barline", "n:E4", "d:half."],
             ["clef-G2", "keySignature-DM", "n:F#4", "d:half.", "barline"],
             ["clef-F4", "keySignature-DM", "r", "d:half."],
             ["clef-G2"]]                                                    # empty line (no notes) is skipped
    toks, flags = page.join_lines(lines)
    assert toks[:3] == ["clef-G2", "keySignature-DM", "timeSignature-3/4"]
    assert toks.count("clef-G2") == 1 and "clef-F4" not in toks
    assert toks.count("barline") == 4 and toks[-1] == "barline"              # missing end-of-line barlines added
    assert any(f.startswith("line 3") and "bass clef" in f and "kept treble clef" in f for f in flags)
    assert not any(";" in f for f in flags)                                  # ';' separates messages in the XML comment
    assert page.human("keySignature-EbM") == "Eb major" and page.human("timeSignature-C/") == "cut time"


def test_read_page_needs_two_lines_and_flags_what_it_did():
    class Reader:
        def tokens(self, img):
            return ["clef-G2", "keySignature-CM", "timeSignature-4/4", "n:C4", "d:whole", "barline"]

    xml = page.read_page(_drawn_page(3), Reader())
    s = score.extract(xml)
    assert [e[1] for e in s["events"]] == [60, 60, 60] and s["time"] == (4, 4)
    assert "3 lines read top to bottom" in xml
    one = _drawn_page(1)
    assert page.read_page(one, Reader()) is None                             # one staff -> the line path


def test_scorer_aligns_before_comparing_pitches():
    """One missed note used to make every later note count as wrong (page pitch 0.25 at 91/92 notes read)."""
    truth = {"events": [("note", 60 + i, 1.0) for i in range(20)], "clef": "TrebleClef", "fifths": 0, "time": (4, 4)}
    pred = dict(truth, events=truth["events"][:3] + truth["events"][4:])
    s = score.score(pred, truth)
    assert s["pitch_acc"] == 19 / 20 and s["duration_acc"] == 19 / 20
    wrong = dict(truth, events=[("note", 61, 1.0)] + truth["events"][1:])     # a misread note still counts once
    assert score.score(wrong, truth)["pitch_acc"] == 19 / 20


def test_bent_photo_page_finds_every_staff():
    """A perspective-warped photo-like page: full-width detection found 1 of its 3 staves (lines not quite
    horizontal or parallel). Locating staves in the middle strip and straightening each band finds all 3."""
    from pathlib import Path
    from omr import preprocess as P, staff as S
    f = Path(__file__).resolve().parents[1] / "fixtures" / "crnn_page" / "practice2" / "practice2_photo.jpg"
    img = cv2.imread(str(f))
    gray, _ = page.straighten(P.to_gray(img))
    assert len(S.detect_staves(P.binarize(gray))) < 3                      # the old full-width way misses some
    crops, found = page.find_lines(img)
    assert found == 3 and len(crops) == 3
    for c in crops:
        assert c.shape[1] >= page.MIN_LINE_ASPECT * c.shape[0]

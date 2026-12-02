"""Full pages, Level 1 (PLAN.md S10): one melody per staff, staves read top to bottom.

    page image -> straighten -> find every staff (omr.staff) -> crop each like a training line
               -> CRNN reads each line -> join into one score -> MusicXML

The CRNN was trained on single lines (Camera-PrIMuS + LilyPond), so each staff is cropped to look like one:
about 2 staff-spaces of paper above and below the staff (measured median on PrIMuS: 2.1) and little at the
sides. Not handled yet (Level 2+): staves played together (piano, scores), chords, real phone photos of pages.
"""
import cv2
import numpy as np

from . import preprocess as P, staff as S, tokens as T

PAD_SPACES = 2.5          # paper kept above/below each staff, in staff spaces (capped at the gap to the next staff)
SIDE_SPACES = 0.5         # paper kept left/right of the staff lines
MIN_LINE_ASPECT = 3.0     # same rule as omr.recognize: narrower crops are not lines the CRNN can read
HEADER = ("clef-", "keySignature-", "timeSignature-")


def straighten(gray, max_deg=10.0):
    angle = P.estimate_skew(P.binarize(gray), max_deg=max_deg)
    if abs(angle) >= 0.2:
        gray = P.rotate_keep(gray, angle, fill=int(np.median(gray)))
    return gray, angle


STRIP = (0.3, 0.7)        # staves are located in the middle of the page width, see find_staves


def find_staves(gray):
    """Staves located in the middle strip of the page. On a photo the page bends, so staff lines are not quite
    horizontal or parallel; across the full width they smear over several rows and whole staves were missed
    (1 of 3 found on a perspective-warped practice page). Across 40% of the width they stay sharp: all staves
    found on 36/36 test pages. y positions are valid for the full page; x extents are not (see _line_crop)."""
    w = gray.shape[1]
    return S.detect_staves(P.binarize(gray[:, int(w * STRIP[0]):int(w * STRIP[1])]))


def _line_crop(gray, st, y_lo, y_hi):
    """Crop one staff like a training line: straighten its own band first (a bent photo needs a different
    angle per staff), then re-find the staff at full width for exact extents."""
    h, w = gray.shape
    tilt = 0.03 * w                                   # up to ~1.7 degrees of residual tilt across the page
    b0, b1 = max(int(max(st.top - PAD_SPACES * st.space - tilt, y_lo)), 0), min(int(min(st.bottom + PAD_SPACES * st.space + tilt, y_hi)), h)
    band = gray[b0:b1]
    angle = P.estimate_skew(P.binarize(band), max_deg=4.0) if band.size else 0.0
    if abs(angle) >= 0.1:
        band = P.rotate_keep(band, angle, fill=int(np.median(band)))
    found = S.detect_staves(P.binarize(band))
    centre = (st.top + st.bottom) / 2 - b0 + (band.shape[0] - (b1 - b0)) / 2
    if found:
        st = min(found, key=lambda s: abs((s.top + s.bottom) / 2 - centre))
        x0, x1 = st.x0 - SIDE_SPACES * st.space, st.x1 + SIDE_SPACES * st.space
    else:                                             # keep the strip's rows, full width
        st = S.Staff(lines=[v - b0 for v in st.lines], space=st.space, thickness=st.thickness)
        x0, x1 = 0, band.shape[1]
    pad = PAD_SPACES * st.space
    bh, bw = band.shape
    y0, y1 = max(int(st.top - pad), 0), min(int(np.ceil(st.bottom + pad)), bh)
    return band[y0:y1, max(int(x0), 0):min(int(np.ceil(x1)), bw)]


def find_lines(img_bgr):
    """(list of BGR crops, one per staff, top to bottom; staves found). Crops that aren't line-shaped are dropped."""
    gray, _ = straighten(P.to_gray(img_bgr))
    staves = find_staves(gray)
    crops = []
    for i, st in enumerate(staves):
        y_lo = (staves[i - 1].bottom + st.top) / 2 if i > 0 else 0               # never reach into a neighbour
        y_hi = (st.bottom + staves[i + 1].top) / 2 if i + 1 < len(staves) else gray.shape[0]
        crop = _line_crop(gray, st, y_lo, y_hi)
        if crop.size and crop.shape[1] >= MIN_LINE_ASPECT * crop.shape[0]:
            crops.append(cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR))
    return crops, len(staves)


CLEF_NAME = {"G2": "treble", "F4": "bass", "C3": "alto", "C4": "tenor", "C1": "soprano", "G1": "French violin",
             "C2": "mezzo-soprano", "C5": "baritone", "F3": "baritone"}


def human(tok):
    """Header token -> words a musician reads in the review list ('clef-F4' -> 'bass clef')."""
    if tok.startswith("clef-"):
        return f"{CLEF_NAME.get(tok[5:], tok[5:])} clef"
    if tok.startswith("keySignature-"):
        k = tok[13:]
        return f"{k[:-1]} {'major' if k.endswith('M') else 'minor'}"
    t = tok.split("-", 1)[1]
    return {"C": "common time", "C/": "cut time"}.get(t, f"{t} time")


def _kind(tok):
    return next(h for h in HEADER if tok.startswith(h))


def join_lines(lines):
    """Token lists, one per staff -> (one token list, flags).

    The first line's clef/key/time hold for the page. Later lines repeat clef and key (engravers reprint them),
    so a repeat is dropped; a disagreement keeps the first value and is flagged for review, never guessed.
    Every line ends at a barline on a real page, so one is added if the reader missed it (otherwise the
    next line's notes would be merged into the last measure)."""
    out, flags, cur = [], [], {}
    for n, toks in enumerate(lines, 1):
        j = 0
        while j < len(toks) and toks[j].startswith(HEADER):
            k, v = _kind(toks[j]), toks[j]
            if k not in cur:
                cur[k] = v
                out.append(v)
            elif cur[k] != v:
                flags.append(f"line {n} seemed to show {human(v)}, kept {human(cur[k])} from the first line")
            j += 1
        body = [t for t in toks[j:] if not t.startswith(HEADER)]
        if len(body) < len(toks) - j:
            flags.append(f"line {n} seemed to change clef, key or time mid-line, ignored")
        if not any(t.startswith("n:") or t == "r" for t in body):
            continue
        out += body
        if out[-1] != "barline":
            out.append("barline")
    return out, flags


def read_page(img_bgr, reader, min_lines=2):
    """MusicXML for a page with at least `min_lines` readable staves, else None (caller falls back)."""
    crops, found = find_lines(img_bgr)
    if len(crops) < min_lines:
        return None
    toks, flags = join_lines([reader.tokens(c) for c in crops])
    if not any(t.startswith("n:") or t == "r" for t in toks):
        return None
    if found != len(crops):
        flags.append(f"{found - len(crops)} of {found} staves were too short to read and were skipped")
    return T.tokens_to_musicxml(toks, extra_flags=[f"page: {len(crops)} lines read top to bottom"] + flags)

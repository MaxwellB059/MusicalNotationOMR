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


def find_lines(img_bgr):
    """(list of BGR crops, one per staff, top to bottom; staves found). Crops that aren't line-shaped are dropped."""
    gray, _ = straighten(P.to_gray(img_bgr))
    staves = S.detect_staves(P.binarize(gray))
    h, w = gray.shape
    crops = []
    for i, st in enumerate(staves):
        pad = PAD_SPACES * st.space
        y0, y1 = st.top - pad, st.bottom + pad
        if i > 0:
            y0 = max(y0, (staves[i - 1].bottom + st.top) / 2)
        if i + 1 < len(staves):
            y1 = min(y1, (st.bottom + staves[i + 1].top) / 2)
        x0, x1 = st.x0 - SIDE_SPACES * st.space, st.x1 + SIDE_SPACES * st.space
        y0, y1, x0, x1 = max(int(y0), 0), min(int(np.ceil(y1)), h), max(int(x0), 0), min(int(np.ceil(x1)), w)
        crop = gray[y0:y1, x0:x1]
        if crop.size and crop.shape[1] >= MIN_LINE_ASPECT * crop.shape[0]:
            crops.append(cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR))
    return crops, len(staves)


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
                flags.append(f"line {n}: read {v} but the page started with {cur[k]}; kept {cur[k]}")
            j += 1
        body = [t for t in toks[j:] if not t.startswith(HEADER)]
        if len(body) < len(toks) - j:
            flags.append(f"line {n}: clef/key/time change mid-line ignored")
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

"""recognize(): uses the CRNN when present, falls back to geometry otherwise, never crashes silently."""
import numpy as np
import pytest

from omr import crnn_data as D, recognize as R, score as sc


class FakeReader:
    """Stands in for a trained CRNN: returns fixed tokens, ignores pixels."""

    def tokens(self, img):
        return D.tokenize("clef-F4 keySignature-GM timeSignature-2/4 note-F#3_quarter rest-quarter barline "
                          "note-G3_half")


def test_crnn_path_produces_exact_musicxml(tmp_path):
    xml = R.recognize(np.zeros((60, 400, 3), np.uint8), reader=FakeReader())
    p = tmp_path / "a.musicxml"
    p.write_text(xml)
    t = sc.extract(p)
    assert t["clef"] == "BassClef" and t["fifths"] == 1 and t["time"] == (2, 4)
    assert t["events"] == [("note", 54, 1.0), ("rest", None, 1.0), ("note", 55, 2.0)]


def test_empty_prediction_raises_clear_error():
    class Empty:
        def tokens(self, img):
            return ["clef-G2"]
    with pytest.raises(ValueError):
        R.recognize(np.zeros((60, 400, 3), np.uint8), reader=Empty())


def test_crnn_available_false_when_model_missing(tmp_path):
    assert not R.crnn_available(tmp_path)
    (tmp_path / "vocab.json").write_text("[]")
    assert not R.crnn_available(tmp_path)            # vocab alone is not a model
    (tmp_path / "best.onnx").write_bytes(b"x")
    assert R.crnn_available(tmp_path)


def test_crnn_is_only_used_on_line_shaped_images(monkeypatch):
    """Single-note crops (<= 2.45x wide) skip the CRNN: it invents a clef and a wrong note on them.
    Line-shaped images without a predicted clef are not trusted either."""
    import numpy as np
    from omr import assemble, recognize as R

    class Reader:
        def __init__(self, toks):
            self.toks, self.calls = toks, 0

        def tokens(self, img):
            self.calls += 1
            return self.toks

    called = []
    monkeypatch.setattr(assemble, "recognize_line", lambda img: called.append(1) or {"xml": "<geometry/>"})
    good = ["clef-G2", "timeSignature-4/4", "n:A4", "d:whole", "barline"]
    crop = np.full((316, 522, 3), 255, np.uint8)                  # the real single-note fixture's shape
    r = Reader(good)
    assert R.recognize(crop, reader=r) == "<geometry/>" and r.calls == 0
    line = np.full((64, 600, 3), 255, np.uint8)
    assert R.recognize(line, reader=Reader(["n:B3", "d:whole"])) == "<geometry/>" and len(called) == 2
    assert "<step>A</step>" in R.recognize(line, reader=Reader(good)) and len(called) == 2

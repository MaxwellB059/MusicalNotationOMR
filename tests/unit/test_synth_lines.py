"""LilyPond training lines in Camera-PrIMuS layout (omr.synth_lines) and multi-source CRNN training."""
import random
from pathlib import Path

import pytest

from omr import crnn_data as D, primus, synth, synth_lines
from omr.train_crnn import split_by_source


def _score(seed=3, clef="bass", measures=3):
    return synth.make_score(seed, measures=measures, clef=clef)


def test_semantic_tokens_header_and_one_barline_per_measure():
    events, meta = _score()
    toks = synth_lines.semantic_tokens(meta, events)
    assert toks[0] == "clef-F4" and toks[1].startswith("keySignature-") and toks[2].startswith("timeSignature-")
    assert toks.count("barline") == 3 and toks[-1] == "barline"
    no_final = synth_lines.semantic_tokens(meta, events, final_barline=False)
    assert no_final.count("barline") == 2 and no_final[-1] != "barline"


@pytest.mark.parametrize("seed", range(40))
def test_semantic_tokens_are_trainable_and_score_like_the_answer_key(seed):
    clef = ["treble", "bass", "alto"][seed % 3]
    events, meta = synth.make_score(seed, measures=2 + seed % 3, clef=clef)
    text = "\t".join(synth_lines.semantic_tokens(meta, events))
    assert D.tokenize(text) is not None                         # every token is in the CRNN vocabulary
    parsed = primus.parse_semantic(text)
    assert parsed["fifths"] == meta["fifths"] and parsed["time"] == (meta["beats"], meta["beat_type"])
    assert parsed["clef"] == {"treble": "TrebleClef", "bass": "BassClef", "alto": "AltoClef"}[clef]
    want = [("rest", None, synth.DURS[e["dur"]]) if e["type"] == "rest" else
            ("note", primus.midi(e["pitch"]), synth.DURS[e["dur"]]) for e in events]
    assert parsed["events"] == want


def test_split_by_source_separates_synth_from_primus():
    items = [("synth000000001-1", [], None, None), ("000051650-1_1_1", [], None, None)]
    real, syn = split_by_source(items)
    assert [i[0] for i in real] == ["000051650-1_1_1"] and [i[0] for i in syn] == ["synth000000001-1"]
    assert D.piece_id("synth000000001-1") == "synth000000001"      # each synth line is its own piece


@pytest.mark.skipif(not Path(synth.LILYPOND).exists(), reason="needs LilyPond")
def test_make_sample_writes_primus_layout_the_loader_reads(tmp_path):
    folder = synth_lines.make_sample(5, tmp_path, random.Random(0))
    name = folder.name
    for suffix in (".semantic", ".png", "_distorted.jpg"):
        assert (folder / f"{name}{suffix}").exists(), suffix
    items, dropped = D.list_samples(tmp_path)
    assert len(items) == 1 and dropped == 0 and items[0][2] and items[0][3]
    assert D.load_image(items[0][3]).shape[0] == D.HEIGHT


@pytest.mark.skipif(not Path(synth.LILYPOND).exists(), reason="needs LilyPond")
def test_build_resumes_after_interruption_with_identical_output(tmp_path):
    """A preempted shard restarts: lines on disk are skipped and the rest match an uninterrupted build."""
    full = tmp_path / "full"
    synth_lines.build(3, seed=9, out_root=full)
    part = tmp_path / "part"
    synth_lines.build(1, seed=9, out_root=part)                  # "preempted" after one line
    commits = []
    synth_lines.build(3, seed=9, out_root=part, checkpoint=lambda: commits.append(1), every=2)
    names = sorted(p.name for p in full.iterdir())
    assert names == sorted(p.name for p in part.iterdir()) and len(names) == 3
    for n in names:
        assert (full / n / f"{n}.semantic").read_text() == (part / n / f"{n}.semantic").read_text()
    assert commits == [1]                                        # every=2 over 3 lines -> one checkpoint

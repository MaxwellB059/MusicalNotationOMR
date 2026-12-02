"""Cloud training support: resumable early stopping, variable-width ONNX export, Modal script wiring.

None of these need TensorFlow; the TF paths are exercised by `modal run tools/modal_train.py --smoke`.
"""
import ast
import importlib.util
from pathlib import Path

from omr.train_crnn import Progress

ROOT = Path(__file__).resolve().parents[2]


def test_progress_tracks_best_and_stops_after_patience():
    p = Progress(patience=2)
    assert p.update(5.0) and p.best == 5.0
    assert p.update(4.0) and p.bad == 0
    assert not p.update(4.5) and p.bad == 1 and not p.stopped
    assert not p.update(4.2) and p.stopped and p.done(max_epochs=40)
    assert p.epoch == 4 and p.best == 4.0


def test_progress_survives_restart(tmp_path):
    p = Progress(patience=3)
    for v in (3.0, 2.0, 2.5):
        p.update(v)
    p.save(tmp_path / "progress.json")
    q = Progress.load(tmp_path / "progress.json", patience=3)
    assert (q.epoch, q.best, q.bad, q.stopped) == (3, 2.0, 1, False)
    q.update(2.6)
    q.update(2.7)                       # third epoch without improvement counted across the restart
    assert q.stopped and q.epoch == 5


def test_progress_load_missing_file_starts_fresh(tmp_path):
    p = Progress.load(tmp_path / "nope.json", patience=4)
    assert (p.epoch, p.best, p.bad, p.stopped) == (0, None, 0, False)


def test_progress_done_at_max_epochs_and_missing_val_loss_is_not_improvement():
    p = Progress(patience=10)
    assert not p.update(None) and p.bad == 1
    p.update(1.0)
    assert p.done(max_epochs=2) and not p.stopped


def _load_export_tool():
    spec = importlib.util.spec_from_file_location("export_onnx", ROOT / "tools" / "export_onnx.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_export_parity_shapes_fixed_and_dynamic_width():
    ex = _load_export_tool()
    assert ex.parity_shapes((None, 64, 64, 1), [256]) == [(16, 64, 64, 1)]
    assert ex.parity_shapes((None, 64, None, 1), [256, 512]) == [(4, 64, 256, 1), (4, 64, 512, 1)]


def test_modal_script_ships_what_training_and_eval_import():
    src = (ROOT / "tools" / "modal_train.py").read_text(encoding="utf-8")
    ast.parse(src)                                   # valid Python without importing modal
    for needed in ('"omr"', '"tools"', '"configs"', '"symbols_tree"', '"omr_common.py"'):
        assert needed in src, f"modal image is missing {needed}"
    assert "--resume" in src and "epoch_hook=vol.commit" in src
    for path in ("omr", "tools", "configs", "runs/symbols_tree", "omr_common.py"):
        assert (ROOT / path).exists(), path


def test_train_crnn_accepts_cloud_overrides():
    src = (ROOT / "omr" / "train_crnn.py").read_text(encoding="utf-8")
    assert "--data-root" in src and "--out-dir" in src and "initial_epoch=prog.epoch" in src


def test_modal_steps_are_orchestrated_in_the_cloud_not_on_the_laptop():
    """A local entrypoint's later .remote() calls die with the laptop; the pipeline must be one spawned function."""
    src = (ROOT / "tools" / "modal_train.py").read_text(encoding="utf-8")
    local = src[src.index("@app.local_entrypoint()"):]
    assert "pipeline.spawn(" in local
    assert "train.remote(" not in local and "make_synth" not in local
    cloud = src[src.index("def pipeline("):src.index("def print_report(")]
    assert "train.remote(" in cloud and "make_synth.starmap(" in cloud


def test_synth_only_entrypoint_is_cloud_orchestrated_and_checkpointed():
    src = (ROOT / "tools" / "modal_train.py").read_text(encoding="utf-8")
    entry = src[src.index("def synth_only("):]
    assert "synth_all.spawn(" in entry and "make_synth" not in entry
    shard = src[src.index("def make_synth("):src.index("def synth_all(")]
    assert "checkpoint=vol.commit" in shard and "/tmp/shard" not in shard

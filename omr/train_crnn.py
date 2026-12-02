"""Train + evaluate the real-image CRNN on Camera-PrIMuS. See TRAINING_RUNBOOK.md.

    python -m omr.train_crnn --config configs/crnn.yaml [--smoke] [--resume]

Writes <out_dir>/best.keras (inference model), vocab.json, metrics.json. Split is by PIECE so
different incipits of one piece never straddle train and test.

Resumable (cloud GPUs get preempted): after every epoch it writes last.keras + progress.json
(epochs done, best val loss, epochs without improvement). --resume continues from there with the
same early-stopping state instead of starting the count again.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np

from . import crnn_data as D


class Progress:
    """Early-stopping bookkeeping that survives a restart (no TensorFlow needed, so it is unit-tested)."""

    def __init__(self, patience, epoch=0, best=None, bad=0, stopped=False):
        self.patience, self.epoch, self.best, self.bad, self.stopped = patience, epoch, best, bad, stopped

    def update(self, val_loss):
        """Record one finished epoch. Returns True if this epoch is the new best."""
        self.epoch += 1
        improved = val_loss is not None and (self.best is None or val_loss < self.best)
        if improved:
            self.best, self.bad = float(val_loss), 0
        else:
            self.bad += 1
            self.stopped = self.bad >= self.patience
        return improved

    def done(self, max_epochs):
        return self.stopped or self.epoch >= max_epochs

    def save(self, path):
        json.dump({"epoch": self.epoch, "best": self.best, "bad": self.bad, "stopped": self.stopped},
                  open(path, "w"))

    @classmethod
    def load(cls, path, patience):
        p = Path(path)
        if not p.exists():
            return cls(patience)
        s = json.load(open(p))
        return cls(patience, s["epoch"], s["best"], s["bad"], s["stopped"])


def split_by_source(items):
    """(PrIMuS items, LilyPond synth items); synth folders are named synth<id>-1 by omr.synth_lines."""
    real = [it for it in items if not it[0].startswith("synth")]
    return real, [it for it in items if it[0].startswith("synth")]


def main(argv=None, epoch_hook=None):
    """epoch_hook(): called after each epoch's files are written (Modal uses it to commit its volume)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/crnn.yaml")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--data-root", nargs="+", help="override data_root (one or more corpus folders)")
    ap.add_argument("--out-dir", help="override out_dir from the config")
    a = ap.parse_args(argv)
    import yaml
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    if a.smoke:
        cfg.update(cfg.get("smoke", {}))
    if a.data_root:
        cfg["data_root"] = a.data_root
    if a.out_dir:
        cfg["out_dir"] = a.out_dir
    random.seed(cfg["seed"]); np.random.seed(cfg["seed"])

    from .omr_compat import apply_keras_fix
    apply_keras_fix()
    import tensorflow as tf
    from . import crnn
    tf.random.set_seed(cfg["seed"])
    import cv2
    cv2.setNumThreads(1)       # loader threads each spawning OpenCV threads -> heavy oversubscription
    print("GPUs:", tf.config.list_physical_devices("GPU"), flush=True)

    roots = cfg["data_root"] if isinstance(cfg["data_root"], list) else [cfg["data_root"]]
    items, dropped = [], 0
    for r in roots:
        got, drop = D.list_samples(Path(r).expanduser(), limit=cfg.get("limit"))
        print(f"{r}: {len(got)} usable samples; dropped {drop} with unsupported symbols", flush=True)
        items += got
        dropped += drop
    vocab = D.build_vocab(items)
    max_len = max(len(it[1]) for it in items)
    split = {"train": [], "val": [], "test": []}
    for it in items:
        split[D.split_of(it[0], seed=cfg["seed"])].append(it)
    if a.smoke:                                          # tiny but non-empty val/test
        split["val"] = split["val"] or split["train"][:4]
        split["test"] = split["test"] or split["train"][:4]
    print({k: len(v) for k, v in split.items()}, "vocab", len(vocab), "max tokens", max_len, flush=True)

    out = Path(cfg["out_dir"] + ("_smoke" if a.smoke else ""))
    out.mkdir(parents=True, exist_ok=True)
    best_ckpt, last_ckpt, prog_file = out / "best.keras", out / "last.keras", out / "progress.json"
    if a.resume and (out / "vocab.json").exists() and json.load(open(out / "vocab.json")) != vocab:
        raise SystemExit("vocab.json differs from this data; refusing to resume onto a different vocabulary")
    json.dump(vocab, open(out / "vocab.json", "w"))
    train_m, infer = crnn.build_models(len(vocab), max_len)
    prog = Progress(cfg["patience"])
    if a.resume:
        prog = Progress.load(prog_file, cfg["patience"])
        start = last_ckpt if last_ckpt.exists() else best_ckpt if best_ckpt.exists() else None
        if start:
            infer.load_weights(str(start))               # weights are shared with the training model
        print(f"resuming after epoch {prog.epoch} (best val {prog.best}, {prog.bad} without improvement)",
              flush=True)

    class Save(tf.keras.callbacks.Callback):
        def on_epoch_begin(self, epoch, logs=None):
            self.t0 = __import__("time").time()

        def on_train_batch_end(self, batch, logs=None):
            if batch and batch % 500 == 0:                # throughput -> epoch time -> cost estimate
                rate = batch / (__import__("time").time() - self.t0)
                print(f"  batch {batch}/{len(tr)}: {rate:.1f} batches/s, epoch ~{len(tr) / rate / 60:.0f} min",
                      flush=True)

        def on_epoch_end(self, epoch, logs=None):
            if prog.update((logs or {}).get("val_loss")):
                infer.save(str(best_ckpt))
            infer.save(str(last_ckpt))
            prog.save(prog_file)
            print(f"epoch {prog.epoch}: val_loss {(logs or {}).get('val_loss')} best {prog.best} "
                  f"bad {prog.bad}/{prog.patience}", flush=True)
            if epoch_hook:
                epoch_hook()
            if prog.stopped:
                self.model.stop_training = True

    if not prog.done(cfg["epochs"]):
        cache = None
        if cfg.get("preload"):
            t0 = __import__("time").time()
            cache = D.preload([p for it in split["train"] + split["val"] for p in (it[2], it[3])],
                              workers=cfg.get("preload_workers", 16))
            mb = sum(a.nbytes for a in cache.values()) / 2**20
            print(f"preloaded {len(cache)} images ({mb:.0f} MB) in {__import__('time').time() - t0:.0f}s", flush=True)
        tr = crnn.as_sequence(crnn.Batches(split["train"], vocab, cfg["batch_size"], True, max_len,
                                           cfg["seed"] + prog.epoch, cache=cache))
        va = crnn.as_sequence(crnn.Batches(split["val"], vocab, cfg["batch_size"], False, max_len, cfg["seed"],
                                           cache=cache))
        train_m.fit(tr, validation_data=va, epochs=cfg["epochs"], initial_epoch=prog.epoch, verbose=2,
                    callbacks=[Save()], workers=cfg.get("workers", 1), max_queue_size=cfg.get("queue", 10),
                    use_multiprocessing=False)
    if best_ckpt.exists():
        infer.load_weights(str(best_ckpt))               # evaluate the best epoch, not the last
    else:
        infer.save(str(best_ckpt))
    test_real, test_synth = split_by_source(split["test"])
    metrics = crnn.evaluate(infer, vocab, test_real or test_synth, limit=cfg.get("eval_limit"))
    metrics["test_source"] = "primus" if test_real else "synth"
    if test_real and test_synth:                     # LilyPond lines reported separately, never mixed in
        metrics["synth"] = crnn.evaluate(infer, vocab, test_synth, limit=cfg.get("eval_limit"))
    metrics["train_sources"] = {k: len(v) for k, v in zip(("primus", "synth"), split_by_source(split["train"]))}
    metrics["epochs_run"] = prog.epoch
    metrics["gates"] = {"camera_ter_max": {"threshold": 0.15, "value": metrics["camera"]["ter"],
                                           "pass": metrics["camera"]["ter"] <= 0.15},
                        "camera_seq_acc_min": {"threshold": 0.5, "value": metrics["camera"]["seq_acc"],
                                               "pass": metrics["camera"]["seq_acc"] >= 0.5}}
    json.dump(metrics, open(out / "metrics.json", "w"), indent=2)
    print(json.dumps({k: metrics[k] for k in ("camera", "clean", "fields")}))
    for k, g in metrics["gates"].items():
        print(f"GATE {k}: {g['value']:.3f} ({g['threshold']}) {'PASS' if g['pass'] else 'FAIL'}")
    if epoch_hook:
        epoch_hook()
    return metrics


if __name__ == "__main__":
    main()

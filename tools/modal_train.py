"""Train the CRNN line reader on a Modal cloud GPU (TRAINING_RUNBOOK.md Phases 3-4, without a GPU machine).

One-time setup on your laptop:  pip install modal  &&  python -m modal setup   (browser login)

    modal run tools/modal_train.py --smoke            # minutes, cents: proves every step end to end
    modal run --detach tools/modal_train.py           # real run; all steps run in the cloud, laptop can close
    modal run tools/modal_train.py --synth-shards 0   # Camera-PrIMuS only (ablation baseline)
    modal volume get secundo-crnn runs/crnn runs/     # pull best.onnx, vocab.json, metrics.json, primus_*.json

Training data (both in the same PrIMuS folder layout, mixed by omr.train_crnn):
  * Camera-PrIMuS: 87,678 real incipits, Verovio engraving, clean + camera-distorted copy of each.
  * LilyPond lines (omr.synth_lines): a second engraver, treble/bass/alto, clean + simulated photo.
    Generated in parallel CPU shards into the Volume once; re-runs reuse them.
Test metrics are reported on PrIMuS test pieces only, so numbers stay comparable with the literature.

Steps in the cloud:
  1. fetch_data (CPU): Camera-PrIMuS (2.4 GB) downloaded once into the Volume `secundo-crnn`.
  2. primus_barline_rate (CPU): informational. PrIMuS keys end with a barline only when the image does
     (~55%); our LilyPond lines always draw a final bar, so their keys always end with one.
  3. make_synth (CPU, parallel): LilyPond shards -> /vol/data/synth[_smoke]/shard_XXX.tgz.
  4. train (GPU): unpack to local disk, `omr.train_crnn --resume` with per-epoch checkpoints in the
     Volume (preemption-safe), ONNX export with parity check, tools/eval_primus.py for CRNN and geometry.
Costs are per second (L4 ~ $0.80/h + CPU). Containers stop when their function returns.
"""
import subprocess
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
REPO = "/root/repo"
VOL_PATH = "/vol"
ARCHIVE = f"{VOL_PATH}/data/CameraPrIMuS.tgz"
URL = "https://grfia.dlsi.ua.es/primus/packages/CameraPrIMuS.tgz"
LOCAL_DATA = "/tmp/primus"
LOCAL_SYNTH = "/tmp/synth"
GPU = "L4"
IGNORE = ["**/__pycache__/**", "**/*.pyc"]

app = modal.App("secundo-crnn")
vol = modal.Volume.from_name("secundo-crnn", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")   # TF 2.15 supports 3.9-3.11; Modal images start at 3.11
    .apt_install("curl")
    # Pinned so pip doesn't backtrack: TF 2.15 needs numpy<2 and protobuf<4, newer onnx/opencv need numpy 2.
    .pip_install("tensorflow[and-cuda]==2.15.1", "numpy==1.26.4", "protobuf==3.20.3",
                 "opencv-python-headless==4.10.0.84", "pyyaml==6.0.2", "music21==9.9.2",
                 "tf2onnx==1.16.1", "onnx==1.15.0", "onnxruntime==1.18.1",
                 "scikit-learn==1.7.2", "joblib==1.4.2")
    .apt_install("lilypond")                          # synthetic lines (omr.synth renders with LilyPond)
    .add_local_dir(ROOT / "omr", f"{REPO}/omr", ignore=IGNORE)
    .add_local_dir(ROOT / "tools", f"{REPO}/tools", ignore=IGNORE)
    .add_local_dir(ROOT / "configs", f"{REPO}/configs", ignore=IGNORE)
    .add_local_dir(ROOT / "runs" / "symbols_tree", f"{REPO}/runs/symbols_tree", ignore=IGNORE)
    .add_local_file(ROOT / "omr_common.py", f"{REPO}/omr_common.py")
)


def sh(cmd, check=True, cwd=REPO, env=None, tail=4000):
    """Run a command, return (exit code, last part of combined output)."""
    print("$", " ".join(cmd), flush=True)
    t = time.time()
    r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    out = (r.stdout + r.stderr)[-tail:]
    print(out, f"\n[{time.time() - t:.0f}s, exit {r.returncode}]", flush=True)
    if check and r.returncode:
        raise RuntimeError(f"{cmd[0]} failed: {out[-1500:]}")
    return r.returncode, out


def synth_dir(smoke):
    return f"{VOL_PATH}/data/synth" + ("_smoke" if smoke else "")


@app.function(image=image, volumes={VOL_PATH: vol}, timeout=3 * 3600)
def fetch_data():
    """Download the dataset into the Volume once; later calls are a no-op."""
    path = Path(ARCHIVE)
    if path.exists() and path.stat().st_size > 2_000_000_000:
        print("archive already in volume:", path.stat().st_size, "bytes")
        return path.stat().st_size
    path.parent.mkdir(parents=True, exist_ok=True)
    sh(["curl", "-L", "--fail", "--retry", "5", "-o", str(path) + ".part", URL], cwd="/")
    Path(str(path) + ".part").rename(path)
    vol.commit()
    print("downloaded", path.stat().st_size, "bytes")
    return path.stat().st_size


def unpack(smoke=False):
    """Extract PrIMuS and any synth shards to local disk (once per container). Returns corpus dirs."""
    corpus = next(Path(LOCAL_DATA).glob("**/Corpus"), None) if Path(LOCAL_DATA).exists() else None
    if corpus is None:
        Path(LOCAL_DATA).mkdir(parents=True, exist_ok=True)
        sh(["tar", "-xzf", ARCHIVE, "-C", LOCAL_DATA], cwd="/")
        corpus = next(Path(LOCAL_DATA).glob("**/Corpus"))
    roots = [str(corpus)]
    shards = sorted(Path(synth_dir(smoke)).glob("shard_*.tgz"))
    if shards:
        Path(LOCAL_SYNTH).mkdir(parents=True, exist_ok=True)
        for s in shards:
            sh(["tar", "-xzf", str(s), "-C", LOCAL_SYNTH], cwd="/", tail=300)
        roots.append(f"{LOCAL_SYNTH}/Corpus")
    for r in roots:
        print("corpus:", r, sum(1 for _ in Path(r).iterdir()), "samples", flush=True)
    return roots


@app.function(image=image, volumes={VOL_PATH: vol}, cpu=4, memory=8192, timeout=3600)
def primus_barline_rate(n: int = 3000):
    """Fraction of PrIMuS answer keys whose last token is a barline (synth lines copy the convention)."""
    import random
    corpus = Path(unpack()[0])
    dirs = sorted(corpus.iterdir())
    random.Random(0).shuffle(dirs)
    ends = []
    for d in dirs[:n]:
        sem = next(d.glob("*.semantic"), None)
        if sem:
            ends.append(sem.read_text(encoding="utf-8").split()[-1] == "barline")
    rate = sum(ends) / max(len(ends), 1)
    print(f"PrIMuS: {rate:.1%} of {len(ends)} answer keys end with a barline")
    return rate


@app.function(image=image, volumes={VOL_PATH: vol}, cpu=2, memory=4096, timeout=3 * 3600,
              retries=modal.Retries(max_retries=2))
def make_synth(shard: int, n: int, smoke: bool, final_barline: bool):
    """Render one shard of LilyPond lines and store it as a tarball in the Volume (skipped if present).
    Lines are written straight into the Volume and committed every 25, so a preempted shard resumes
    where it stopped instead of starting over (preemptions reset 500-line shards for hours on 2026-12-01)."""
    import sys
    sys.path.insert(0, REPO)
    out = Path(synth_dir(smoke)) / f"shard_{shard:03d}.tgz"
    if out.exists():
        return f"{out.name}: already there"
    from omr import synth_lines
    work = Path(synth_dir(smoke) + "_work") / f"shard{shard:03d}"
    folders = synth_lines.build(n, seed=100 + shard, out_root=work / "Corpus", final_barline=final_barline,
                                checkpoint=vol.commit)
    out.parent.mkdir(parents=True, exist_ok=True)
    sh(["tar", "-czf", str(out) + ".part", "-C", str(work), "Corpus"], cwd="/", tail=300)
    Path(str(out) + ".part").rename(out)
    vol.commit()
    return f"{out.name}: {len(folders)} lines"


@app.function(image=image, volumes={VOL_PATH: vol}, cpu=8, memory=16384, timeout=3 * 3600)
def evaluate(n: int = 500, split: str = "test", geometry: bool = True):
    """CPU-only app-path benchmark on held-out TEST pieces (CRNN vs geometry); results into runs/crnn."""
    import os
    import sys
    sys.path.insert(0, REPO)
    os.chdir(REPO)
    corpus = unpack()[0]
    out = f"{VOL_PATH}/runs/crnn"
    env = dict(os.environ, OMR_CRNN_DIR=out, CUDA_VISIBLE_DEVICES="-1")
    report = {}
    suffix = "" if split == "test" else f"_{split}"          # test results keep their names; others never overwrite them
    runs = (("crnn", []), ("geometry", ["--pipeline", "geometry"])) if geometry else (("crnn", []),)
    for name, extra in runs:
        code, txt = sh([sys.executable, "tools/eval_primus.py", "--root", corpus, "--n", str(n), "--split", split,
                        "--out", f"{out}/primus_{name}{suffix}.json"] + extra, check=False, env=env, tail=2500)
        report[name] = txt[-1500:] if code == 0 else f"FAILED: {txt[-800:]}"
    vol.commit()
    return report


@app.local_entrypoint()
def eval_only(n: int = 500, split: str = "test", geometry: bool = True):
    """modal run tools/modal_train.py::eval_only  -> re-score the trained CRNN on held-out test pieces."""
    for k, v in evaluate.remote(n=n, split=split, geometry=geometry).items():
        print(f"\n--- {k} ---\n{v}")


@app.function(image=image, volumes={VOL_PATH: vol}, timeout=24 * 3600)
def synth_all(synth_shards: int = 40, synth_per_shard: int = 500, smoke: bool = False):
    """Generate every missing shard (cloud-orchestrated, safe to close the laptop). Lets shards finish
    while a training run that already loaded its data keeps going; the next run picks them up."""
    done = [msg for msg in make_synth.starmap([(k, synth_per_shard, smoke, True) for k in range(synth_shards)])]
    for msg in done:
        print(" ", msg, flush=True)
    return done


@app.function(image=image, gpu=GPU, cpu=8, memory=32768, volumes={VOL_PATH: vol},   # 32 GB: preloaded images + TF
              timeout=20 * 3600, retries=modal.Retries(max_retries=2, initial_delay=10.0))
def train(smoke: bool = False, use_synth: bool = True):
    import os
    import sys
    os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"   # set before TF loads
    sys.path.insert(0, REPO)
    os.chdir(REPO)
    vol.reload()                                       # see shards written by make_synth containers
    roots = unpack(smoke)
    if not use_synth:
        roots = roots[:1]
    out = f"{VOL_PATH}/runs/crnn" + ("_smoke" if smoke else "")

    from omr import train_crnn
    args = (["--config", "configs/crnn.yaml", "--data-root", *roots, "--out-dir", f"{VOL_PATH}/runs/crnn",
             "--resume"] + (["--smoke"] if smoke else []))
    metrics = train_crnn.main(args, epoch_hook=vol.commit)

    report = {"metrics": metrics, "roots": roots}
    cpu = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")    # export/eval run on CPU; training still holds the GPU
    code, txt = sh([sys.executable, "tools/export_onnx.py", "--model", f"{out}/best.keras",
                    "--out", f"{out}/best.onnx", "--tol", "1e-3"], check=False, env=cpu)
    report["onnx"] = "parity OK" if code == 0 else f"FAILED (app falls back to best.keras): {txt[-600:]}"
    vol.commit()

    n = "10" if smoke else "200"
    env = dict(cpu, OMR_CRNN_DIR=out)
    for name, extra in (("crnn", []), ("geometry", ["--pipeline", "geometry"])):
        code, txt = sh([sys.executable, "tools/eval_primus.py", "--root", roots[0], "--n", n,
                        "--out", f"{out}/primus_{name}.json"] + extra, check=False, env=env, tail=2500)
        report[f"eval_{name}"] = txt[-1200:] if code == 0 else f"FAILED: {txt[-600:]}"
    vol.commit()
    return report


@app.function(image=image, volumes={VOL_PATH: vol}, timeout=24 * 3600)
def pipeline(smoke: bool = False, synth_shards: int = 40, synth_per_shard: int = 500):
    """All steps, run in the cloud. The laptop only starts this, so closing it can't stop training
    (with --detach, functions keep running, but a local entrypoint's later .remote() calls never happen)."""
    print("dataset bytes:", fetch_data.remote(), flush=True)
    if synth_shards:
        print(f"PrIMuS keys ending in a barline: {primus_barline_rate.remote():.1%} "
              "(synth keys always do: the LilyPond render always draws the final bar)", flush=True)
        for msg in make_synth.starmap([(k, synth_per_shard, smoke, True) for k in range(synth_shards)]):
            print(" ", msg, flush=True)
    report = train.remote(smoke=smoke, use_synth=synth_shards > 0)
    vol.reload()
    Path(f"{VOL_PATH}/runs/report{'_smoke' if smoke else ''}.json").write_text(
        __import__("json").dumps(report, indent=1, default=str))
    vol.commit()
    return report


def print_report(report, smoke):
    m = report["metrics"]
    print("\n=== REPORT ===")
    print("data:", report["roots"], "train sources:", m.get("train_sources"), "epochs run:", m.get("epochs_run"))
    print(f"test set ({m.get('test_source')}) camera:", m["camera"], "\nclean:", m["clean"], "\nfields:", m["fields"])
    if "synth" in m:
        print("synth test (LilyPond):", m["synth"])
    for k, g in m["gates"].items():
        print(f"GATE {k}: {g['value']:.3f} ({g['threshold']}) {'PASS' if g['pass'] else 'FAIL'}")
    print("ONNX:", report["onnx"])
    for k in ("eval_crnn", "eval_geometry"):
        print(f"\n--- {k} ---\n{report[k]}")
    print("\nPull results: modal volume get secundo-crnn runs/crnn" + ("_smoke" if smoke else "") + " runs/")


@app.local_entrypoint()
def main(smoke: bool = False, download_only: bool = False, synth_shards: int = -1, synth_per_shard: int = 500):
    if download_only:
        print("dataset bytes:", fetch_data.remote())
        return
    if synth_shards < 0:
        synth_shards = 2 if smoke else 40              # full run: 40 x 500 = 20k LilyPond lines (~19% of data)
    if smoke:
        synth_per_shard = min(synth_per_shard, 10)
    call = pipeline.spawn(smoke=smoke, synth_shards=synth_shards, synth_per_shard=synth_per_shard)
    print("pipeline started in the cloud:", call.object_id,
          "\n(safe to close this terminal when run with --detach; the report is also saved to runs/report.json)",
          flush=True)
    print_report(call.get(), smoke)


@app.local_entrypoint()
def synth_only(synth_shards: int = 40, synth_per_shard: int = 500):
    """modal run --detach tools/modal_train.py::synth_only  -> finish the LilyPond shards only."""
    call = synth_all.spawn(synth_shards=synth_shards, synth_per_shard=synth_per_shard)
    print("synth generation started in the cloud:", call.object_id, flush=True)
    for msg in call.get():
        print(" ", msg)

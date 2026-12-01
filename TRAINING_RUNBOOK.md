# TRAINING_RUNBOOK: instructions for a Claude Code agent on the GPU machine

You are training Secundo's models on a teammate's GPU machine. The human set this machine up and will
check in remotely. Work through the phases in order, autonomously. Stop and ask only for the items in
"Stop and ask". Report results in the format in section 7.

**What matters most:** Phase 3 (the CRNN line reader). It is the model that reads whole lines from real
photos and scans; the app uses it automatically once `runs/crnn/best.onnx` + `vocab.json` exist. Everything
else is secondary. Do Phase 3 fully before starting Phase 5.

Read `PLAN.md` for context (sections S4, S6, and "Real images"). Do not change application code
(`omr_server.py`, `omr/api.py`, `src/`) unless a training script is broken; if you fix one, add a test.

## Cloud alternative: Modal (no GPU machine needed)
Phases 3-4 (CRNN train, ONNX export, PrIMuS eval) also run on a Modal cloud GPU, driven from any laptop:
```bash
pip install modal && python -m modal setup          # one-time browser login; token stays in ~/.modal.toml
modal run tools/modal_train.py --smoke              # minutes, cents: download + 1-epoch train + export + eval
modal run --detach tools/modal_train.py             # real run on an L4 (~$0.80/h + CPU); survives laptop sleep
modal volume get secundo-crnn runs/crnn runs/       # best.onnx, best.keras, vocab.json, metrics.json, primus_*.json
```
The dataset is downloaded once into the Modal Volume `secundo-crnn`; checkpoints are written there
after every epoch and the run always resumes, so a preempted or re-launched run continues. Watch spend
at modal.com (Settings -> Usage); the Starter plan includes monthly free credits. Then do Phase 6 locally.

## 0. Repo
```bash
git fetch origin && git checkout main && git pull --ff-only
git checkout -b train/$(date +%Y-%m-%d)      # all your commits go here, never to main
```

## 1. Machine checks (stop and ask if any fails)
```bash
nvidia-smi                        # a GPU must be listed
python3 --version                 # 3.10 or 3.11
df -h .                           # need >= 30 GB free
```
TensorFlow 2.15 has **no native Windows GPU support**. On Windows use WSL2 (Ubuntu) and run everything
inside it; otherwise training silently runs on the CPU.

## 2. Environment
```bash
python3 -m venv ~/venvs/secundo-tf && source ~/venvs/secundo-tf/bin/activate
pip install "tensorflow[and-cuda]==2.15.*" -r requirements-dev.txt tf2onnx onnxruntime pyyaml
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"   # must be non-empty
sudo apt-get install -y lilypond   # only needed for Phase 5 (symbol data); `lilypond --version`
python run_tests.py --fast         # must end SUMMARY: unit=PASS before any GPU time is spent
```

## 3. CRNN line reader (priority)
Data: Camera-PrIMuS, 87,678 real incipits, each with a clean image and a camera-distorted photo, ~2.4 GB.
Academic dataset; licence not stated on its site: fine for coursework, flag before any public release.
```bash
mkdir -p ~/datasets/camera_primus && cd ~/datasets
curl -L -O https://grfia.dlsi.ua.es/primus/packages/CameraPrIMuS.tgz
tar -xzf CameraPrIMuS.tgz -C camera_primus && ls camera_primus/Corpus | wc -l    # ~87k folders
cd -   # back to the repo
python -m omr.train_crnn --config configs/crnn.yaml --smoke     # ~1-2 min; must finish and write runs/crnn_smoke
python -m omr.train_crnn --config configs/crnn.yaml             # real run (hours); --resume if interrupted
```
If `data_root` differs, edit `configs/crnn.yaml` (commit the change). The split is by piece (no piece in
both train and test); do not change it.

Outputs in `runs/crnn/`: `best.keras`, `vocab.json`, `metrics.json` (token error rate and whole-line
accuracy on camera and clean images; clef/key/time accuracy). The trainer prints two GATE lines:
- camera token error rate <= 0.15
- camera whole-line accuracy >= 0.50

Missed by more than 5 points: retune once (try epochs 60, batch_size 32, or lower learning rate), rerun,
then report either way. Do not loop on tuning.

## 4. Export, evaluate, wire in
```bash
python tools/export_onnx.py --model runs/crnn/best.keras --out runs/crnn/best.onnx   # checks parity
python tools/eval_primus.py --n 200 --out benchmarks/primus_crnn.json                # app path (auto = CRNN)
python tools/eval_primus.py --n 200 --pipeline geometry --out benchmarks/primus_geometry.json
python run_tests.py                                                                   # full suite must pass
```
`tools/export_onnx.py` was written for the symbol CNN and has **never been run on the CRNN** (variable
width input). If it fails, fix it (dynamic width axis; opset 13+), keep the parity check, add a test.
If ONNX cannot be made to work in 1 hour, ship `best.keras` instead (the app loads either) and say so.

Then check the app actually uses it:
```bash
python -c "from omr import recognize as R; print(R.crnn_available())"   # True
```

## 5. Secondary models (only after Phase 4 is committed)
**Symbol CNN** (improves the geometry fallback):
```bash
python -m omr.symbols --pages 2500 --seed 1 --out data/symbols.npz   # ~1 h, LilyPond
python -m omr.train_symbols --config configs/symbols.yaml            # gates: >=98% per class, >=95% perturbed, junk-reject >=95%
```
**Marks detector (YOLO)**: not built yet (`omr/train_marks.py`, DeepScoresV2 conversion are missing).
Do not build it on this machine unless the human asks; report that it is pending.

## 6. Commit back
Commit to `train/<date>` and push it; open a PR to `main` titled `Trained models <date>`:
- `runs/crnn/vocab.json`, `metrics.json`, `best.onnx` (if < 100 MB; else upload to the team Google Drive
  and put the link in `runs/README.md`), plus `best.keras` if < 50 MB
- `benchmarks/primus_crnn.json`, `benchmarks/primus_geometry.json`
- any config or script fixes, with tests
Never commit datasets, `.env`, credentials, or anything under `~/datasets`. Never push to `main`.

## 7. Report (paste into the PR description and tell the human)
```
GPU: <name>, epochs run: <n>, wall time: <h>
CRNN camera: token error <x>, line accuracy <y>  (gates 0.15 / 0.50: PASS/FAIL)
CRNN clean:  token error <x>, line accuracy <y>
App-path eval (200 incipits): note F1 camera <a> / clean <b>   vs geometry <c> / <d>
ONNX: exported + parity OK | fell back to .keras (reason)
Skipped / failed: ...
```

## Stop and ask
No GPU visible to TensorFlow; disk < 30 GB; a download > 20 GB or any paid service; any step needing
credentials (Atlas, GitHub admin, Drive); a gate missed by > 5 points after one retune; test suite
failing on `main` before you changed anything.

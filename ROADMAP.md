# ROADMAP: where the project is right now (READ THIS FIRST)

Last updated: 2026-12-01 by Elijah's Claude Code agent. **If you change the project's state, update this
file in the same commit.** Details and gate definitions live in `PLAN.md`; training steps in
`TRAINING_RUNBOOK.md`; tests via `python run_tests.py`.

## Goal
Secundo: photo or scan of printed sheet music -> MusicXML that opens in MuseScore. Target is **whole
lines** (clef, key, time, notes, rests, ties, barlines read in context), not single notes. Chords out;
beams basic; no self-taken training photos (online datasets only).

## Architecture (one pipeline, one app: do not start a parallel one)
```
React/Vite frontend (src/)  --POST /api/omr-->  FastAPI (omr/api.py, entry omr_server.py)
                                                  -> omr_server.recognize(img):
   1. trained CRNN line reader   omr/recognize.py, runs/crnn/best.onnx|best.keras   (NOT TRAINED YET)
   2. geometry line pipeline     omr/assemble.py (staff -> symbols -> pitch rules -> MusicXML)  (works on clean renders)
   3. single-note CNN            single_note_cnn.py, runs/seven_notes  (fallback for cropped single notes)
Optional MongoDB Atlas logging  omr/db.py (stateless if MONGODB_URI unset)
```
Models in the legacy path (`omr_common.py`, `single_note_cnn.py`) are Max/Anagha's original work and still serve
as the last-resort fallback. New work goes in `omr/`.

## Status (2026-12-01)
| Area | State |
|---|---|
| Code on `main` | All team branches merged, including Max's `11-30-Maxwell` (val set restructured to pitch/duration folders). Anagha's branches merged earlier. |
| Tests | `python run_tests.py` -> unit 101 pass, system 6 pass, frontend build pass. CI (`ci.yml`) runs unit+system+Docker build. |
| Geometry line pipeline | F1 ~0.57 on generated clean lines; **F1 0.27 on clean real images, 0.09 on camera images**. Not good enough for photos. |
| CRNN (real-image reader) | Code + smoke training done. **Real training not run**; needs GPU machine (`TRAINING_RUNBOOK.md`). This is the critical path to reading real photos. |
| Frontend hosting | GitHub Pages via `.github/workflows/pages.yml` -> https://maxwellb059.github.io/MusicalNotationOMR/ . Workflow is gated off until a repo admin sets Settings -> Pages -> Source = GitHub Actions AND repo variable PAGES_ENABLED=true (Elijah is not an admin; ask Max). Build already passes. |
| Backend hosting | **LIVE on Railway** (project `secundo`, service `api`, built from this repo's Dockerfile on `main`): https://api-production-62d7b97c.up.railway.app . `/health` -> ok, db connected. Verified 2026-12-01: single note reads A4, a generated 10-note line reads 10/10, CORS allows https://maxwellb059.github.io, job records land in Atlas. Variables `MONGODB_URI`, `ALLOWED_ORIGINS` are set in Railway (never in the repo). **Auto-deploy on push did not trigger**: after merging to `main`, re-connect the source (or redeploy from the Railway dashboard) to ship. Set Actions variable `VITE_API_URL` to the URL above when Pages is enabled. |
| Atlas | Project `secundo` + free cluster `secundo` exist (AWS us-east-1). DB user `secundo-api` and Network Access (0.0.0.0/0) are set up; connection string lives in local `.env` and Railway variables only. Verify with `python run_tests.py --live`. Password was shared in chat once: rotate it. |
| Marks (hairpins/dynamics/ties/accents) | Classical hairpin/tie detectors only. YOLO + DeepScoresV2 not started. |
| Not started | Multi-staff pages and phone photos (S10), hardening (S12), header reader as separate stage (CRNN covers it). |

## Next steps, in order
1. **Human:** Atlas DB user + Network Access + `MONGODB_URI` in `.env`; enable GitHub Pages (Actions source); decide backend host (Railway after upgrade/cleanup, or other) and set `VITE_API_URL`.
2. **GPU agent:** follow `TRAINING_RUNBOOK.md` Phase 3-4: train CRNN, export ONNX, evaluate, open PR `train/<date>` with models + metrics. After merge the app reads real lines with no code change.
3. Re-run `tools/eval_primus.py`, update the numbers in the table above.
4. Marks detector (YOLO) and page mode, only after 2.

## Rules for any agent working here
- Branch from `main`, work on a named branch, open a PR; do not push to `main` directly and do not rewrite shared history.
- Never commit credentials, `.env`, datasets, or `data/` dumps. CI greps for Mongo URIs.
- Run `python run_tests.py` before every PR; keep it green. Add a test with every behaviour change.
- Do not train models on a laptop without a GPU (it silently runs on CPU). Training is for the GPU machine.
- Do not touch another teammate's uncommitted files (`index.html`, `A2_*`, `diagrams/`, `PROPOSAL_*`).
- Update this file's Status table when you finish something, and say what you left unfinished.

## Known inconsistencies / traps
- Old `Secundo-v-1.0` repo (myworld-anuk) is a separate copy of the frontend; this repo is the source of truth.
- `omr_common.py` should eventually move into `omr/`; compat re-export needed first.
- Windows: Dropbox locks files (render LilyPond in a temp dir; keep venvs outside the repo), TensorFlow 2.15 is CPU-only, shell heredocs mangle backslashes.
- A file named `Icon` (macOS/Dropbox) can block `git checkout` on Windows; it is not tracked.
- AGPL tools (homr, Audiveris) are benchmarks only, run as external programs, never imported.

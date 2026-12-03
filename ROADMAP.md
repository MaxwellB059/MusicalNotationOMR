# ROADMAP: where the project is right now (READ THIS FIRST)

Last updated: 2026-12-02 by Elijah's Claude Code agent. **If you change the project's state, update this
file in the same commit.** Details and gate definitions live in `PLAN.md`; training steps in
`TRAINING_RUNBOOK.md`; tests via `python run_tests.py`.

## Goal
Secundo: photo or scan of printed sheet music -> MusicXML that opens in MuseScore. Target is **whole
lines** (clef, key, time, notes, rests, ties, barlines read in context), not single notes. Chords out;
beams basic; no self-taken training photos (online datasets only).

## Architecture (one pipeline, one app: do not start a parallel one)
```
React/Vite frontend (src/, served by the same app) --POST /api/omr-->  FastAPI (omr/api.py, entry omr_server.py)
                                                  -> omr_server.recognize(img):
   1. trained CRNN line reader   omr/recognize.py, runs/crnn/best.onnx (TRAINED; line-shaped images only, w >= 3h)
   2. geometry line pipeline     omr/assemble.py (staff -> symbols -> pitch rules -> MusicXML)  (works on clean renders)
   3. single-note CNN            single_note_cnn.py, runs/seven_notes  (fallback for cropped single notes)
Optional MongoDB Atlas logging  omr/db.py (stateless if MONGODB_URI unset)
```
Models in the legacy path (`omr_common.py`, `single_note_cnn.py`) are Max/Anagha's original work and still serve
as the last-resort fallback. New work goes in `omr/`.

## Status (2026-12-02)
| Area | State |
|---|---|
| Code on `main` | All team branches merged, including Max's `11-30-Maxwell` (val set restructured to pitch/duration folders). Anagha's branches merged earlier. |
| Tests | `python run_tests.py` -> unit 163 pass, system 13 pass (3 live checks opt-in), frontend `npm test` + build pass (2026-12-02, with TF installed; without TF the server tests skip). CI (`ci.yml`) runs unit+system+Docker build. |
| Geometry line pipeline | Now the fallback behind the CRNN. F1 ~0.57 on generated clean lines; F1 0.36 clean / 0.20 camera on 500 PrIMuS test lines. |
| CRNN (real-image reader) | **TRAINED and serving** (PR `train/crnn-model`). Modal L4 run 2026-12-01/02, app `ap-e3wkFj5e2raRJwIAdCOaNJ`: 47,833 PrIMuS + 9,451 LilyPond training lines, 30 epochs (early stop, patience 6), best val loss 0.467 at epoch 24. **Gates pass**: camera TER 0.006 (<= 0.15), camera line accuracy 0.868 (>= 0.50). Through the app path on 500 held-out test pieces (`benchmarks/primus_crnn.md`): note F1 0.996 clean / 0.987 camera, pitch 0.983 camera, exact line 0.97 / 0.90 (full validation split, 2,734 lines: F1 0.994 / 0.990, exact 0.963 / 0.901); geometry pipeline on the same lines: F1 0.36 / 0.20. Committed: `runs/crnn/best.onnx` (served via onnxruntime, parity 1.7e-5 vs Keras), `best.keras`, `vocab.json`, `metrics.json`. Fixed with it: C1/G1/other clefs were written as treble (every note at the wrong pitch on 27% of PrIMuS lines), and the scorer counted 'no key signature' as unknown instead of C major. Router (`omr/recognize.py`): CRNN only for images >= 3x wider than tall (single-note crops are <= 2.45x; on them it invented clefs) and only if it read a clef; otherwise geometry -> single-note. **Caveats**: 39% of PrIMuS (grace notes, tuplets, fermatas, multirests...) is outside the vocabulary and excluded from test; 'camera' is simulated distortion, not real phone photos; single staff line only. Cost: ~$27.7 of Modal usage, all covered by credits ($0 billed). Re-score: `modal run tools/modal_train.py::eval_only`. |
| Frontend hosting | **Served by Railway with the API, one URL** (decision 2026-12-02: GitHub Pages not needed). The Dockerfile builds the React app (`VITE_SAME_ORIGIN=1`, calls `/api/omr` on its own origin) and FastAPI serves it at `/` (`omr/api.py:mount_frontend`, env `OMR_STATIC_DIR`); API routes keep priority. Pages workflow is off (repo variable `PAGES_ENABLED=false`). **Uploads: PNG or JPEG** (2026-12-02; `src/lib/uploads.ts`). The server always decoded both; only the site blocked JPEG. OpenCV applies a phone photo's EXIF rotation tag (tested). HEIC is not accepted (iPhone browsers convert to JPEG on upload). page5_photo-like.jpg reads 97.8% the same as page5_clean.png. |
| Backend hosting | **LIVE on Railway** (project `secundo`, service `api`, built from this repo's Dockerfile on `main`): https://secundo.up.railway.app . `/health` -> ok, db connected. Verified 2026-12-01: single note reads A4, a generated 10-note line reads 10/10, CORS allows https://maxwellb059.github.io, job records land in Atlas. Variables `MONGODB_URI`, `ALLOWED_ORIGINS` are set in Railway (never in the repo). Auto-deploy had stopped because the service still pointed at the repo's old name (`MaxwellB059/...`); reconnected to `MusicalNotationOMR/MusicalNotationOMR` `main` on 2026-12-02 and redeployed: production serves the CRNN (verified with an unseen camera line, all fields correct). Set Actions variable `VITE_API_URL` to the URL above when Pages is enabled. |
| Atlas | Project `secundo` + free cluster `secundo` exist (AWS us-east-1). DB user `secundo-api` and Network Access (0.0.0.0/0) are set up; connection string lives in local `.env` and Railway variables only. Verify with `python run_tests.py --live`. Password was shared in chat once: rotate it. |
| Marks (hairpins/dynamics/ties/accents) | Classical hairpin/tie detectors only. YOLO + DeepScoresV2 not started. |
| Full pages, Level 1 | **Done and live 2026-12-02** at https://secundo.up.railway.app (`omr/page.py`): any upload with 2+ staves is straightened, staves are located in the middle 40% of the width (bent photos smear lines across the full width) and each staff band is straightened on its own, cropped like a training line (2.5 staff spaces above/below, capped at the gap to the next staff), read by the CRNN and joined top to bottom (first line's clef/key/time hold; repeats dropped, disagreements flagged in needs-review; a barline closes each line). On 12 unseen LilyPond pages (title, 3-5 lines, bar numbers): note F1 0.965 clean / 0.969 photo-like, pitch 0.969 / 0.972, duration 0.990, clef/key/time 100%. One melody per staff only: piano / multi-part scores (staves played together) and chords are Level 2; real phone photos of pages are Level 3. |
| Score view and playback (site) | **Live 2026-12-02.** After Convert the site draws the result as sheet music (`src/components/ScorePreview.tsx`, OpenSheetMusicDisplay, BSD-3, lazy chunk) under the upload, lists needs-review notes in plain words, and keeps the raw XML behind a toggle. **Play** (`src/components/ScorePlayer.tsx`) plays it on a sampled piano (Tone.js, MIT; 22 Salamander Grand samples, CC-BY 3.0, self-hosted in `public/samples/piano`, ~1.5 MB, fetched on first Play) with a tempo slider and an orange cursor following the notes. A **Sound** picker adds a violin (15 samples G3-C7 from nbrosowsky/tonejs-instruments, CC-BY 3.0, `public/samples/violin`, ~4.7 MB, fetched only when chosen); notes below G3 play at written pitch (stretched) with a note on screen, never transposed, so what you hear matches the drawn score; **Phones** (2026-12-02, reported: no sound on phone, fine on computer): iPhone Safari only starts audio inside the tap, so Tone.js is preloaded when the score appears and `unlockAudio` (`src/lib/audioUnlock.ts`) resumes it before the first await in Play; on iOS 17+ `navigator.audioSession.type='playback'` stops the silent switch muting it, older iPhones get a one-line hint. Not verifiable from the dev machine: confirm on a real phone; ties sound once, rests are silent. `src/lib/playback.ts` reads the MusicXML and is tested (`npm test`, Vitest) against `tests/fixtures/playback`, whose expected notes come from `omr/playback.py` (`tools/make_playback_fixtures.py`), so browser playback and server MIDI agree note for note. It plays exactly what was read: a misread note sounds wrong. Gotcha: Tailwind's `img {height:auto}` squashes OSMD's cursor; `sizeCursor` re-applies its height. Notes, cursor moves and the end are scheduled on Tone's Transport so **Stop** cancels what is queued (fixed 2026-12-02: scheduling on the raw audio clock let the music play on after Stop). **Beams**: the reader outputs none (PrIMuS semantic tokens do not encode them), so OSMD's `autoBeam` groups notes by beat on screen; the MusicXML file has no `<beam>` elements (MuseScore beams by time signature on import). |
| Scorer | **Changed 2026-12-02**: pitch/duration/rest accuracy now compare ALIGNED events (`score.aligned_pairs`), not position i with position i; one missed note no longer marks every later note wrong. Benchmarks committed before this (`benchmarks/results.md`, `primus_*.json`) used the old rule, so their pitch/duration numbers are lower bounds. |
| Not started | Piano/multi-part pages and chords (S10 Level 2), real phone photos of pages (Level 3), hardening (S12), header reader as separate stage (CRNN covers it). |

## Next steps, in order
1. **Human:** Atlas DB user + Network Access + `MONGODB_URI` in `.env`; enable GitHub Pages (Actions source); decide backend host (Railway after upgrade/cleanup, or other) and set `VITE_API_URL`.
2. **CRNN next:** test on real phone photos (none in the datasets yet; collect a few from teammates' own sheet music, not for training); widen the vocabulary (grace notes, tuplets, 32nds were dropped: 39% of PrIMuS) and retrain; ablation `--synth-shards 0`. Railway: redeploy `main` after merge so production serves the CRNN.
3. Multi-staff pages: split a page into lines, run the CRNN per line (S10).
4. Marks detector (YOLO) and page mode, only after 2.

## Rules for any agent working here
- Branch from `main`, work on a named branch, open a PR; do not push to `main` directly and do not rewrite shared history.
- Never commit credentials, `.env`, datasets, or `data/` dumps. CI greps for Mongo URIs.
- Run `python run_tests.py` before every PR; keep it green. Add a test with every behaviour change.
- Do not train models on a laptop without a GPU (it silently runs on CPU). Training is for the GPU machine.
- Do not touch another teammate's uncommitted files (`index.html`, `A2_*`, `diagrams/`, `PROPOSAL_*`).
- Update this file's Status table when you finish something, and say what you left unfinished.

## Known inconsistencies / traps
- `omr/score.py` pitch_acc/duration_acc compare by position, so one inserted/dropped note zeroes the rest of the line (likely why homr shows 0.535 pitch in `benchmarks/results.md` vs 1.00 in A2). Fix before presenting ours-vs-homr numbers.
- Local `main` may be stale and track a file `Icon
` that breaks checkout on Windows; branch from `origin/main`.
- Old `Secundo-v-1.0` repo (myworld-anuk) is a separate copy of the frontend; this repo is the source of truth.
- `omr_common.py` should eventually move into `omr/`; compat re-export needed first.
- Windows: Dropbox locks files (render LilyPond in a temp dir; keep venvs outside the repo), TensorFlow 2.15 is CPU-only, shell heredocs mangle backslashes.
- A file named `Icon` (macOS/Dropbox) can block `git checkout` on Windows; it is not tracked.
- AGPL tools (homr, Audiveris) are benchmarks only, run as external programs, never imported.

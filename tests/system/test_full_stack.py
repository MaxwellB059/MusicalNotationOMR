"""Full-stack checks: the real server app (real models) end to end, plus optional live checks.

Run through ./run_tests.py. Live checks skip unless their env var is set:
  MONGODB_URI   -> Atlas: connect, write/read/delete a probe document in `secundo`
  API_URL       -> a running backend: /health and one real upload
  SITE_URL      -> the deployed frontend (GitHub Pages) serves the app
"""
import os
import re
import shutil
import urllib.request
from pathlib import Path

import cv2
import pytest

ROOT = Path(__file__).resolve().parents[2]
SINGLE_NOTE = sorted((ROOT / "data" / "single_note" / "val" / "A4").rglob("*.png"))
HAVE_LILY = bool(os.environ.get("LILYPOND_BIN") or shutil.which("lilypond")
                 or (Path.home() / "tools" / "lilypond-2.24.4" / "bin" / "lilypond.exe").exists())


def pitches(xml):
    return re.findall(r"<step>(\w)</step>(?:\s*<alter>-?\d</alter>)?\s*<octave>(\d)</octave>", xml)


@pytest.fixture(scope="module")
def client():
    pytest.importorskip("tensorflow")
    from fastapi.testclient import TestClient
    import omr_server
    return TestClient(omr_server.app)


def post(client, path_or_bytes, name="x.png"):
    data = path_or_bytes if isinstance(path_or_bytes, bytes) else Path(path_or_bytes).read_bytes()
    return client.post("/api/omr", files={"file": (name, data, "image/png")})


# ---------- backend, real models, in-process ----------

def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


@pytest.mark.skipif(not SINGLE_NOTE, reason="no single-note fixture")
def test_single_note_still_works(client):
    """Backward compatibility: a cropped single note falls back to the single-note model."""
    r = post(client, SINGLE_NOTE[0])
    assert r.status_code == 200
    assert pitches(r.text) == [("A", "4")]


@pytest.mark.skipif(not HAVE_LILY, reason="needs LilyPond to render a test line")
def test_whole_line_is_read(client, tmp_path):
    """The goal path: a rendered line goes through the line reader (clef/key/time context + every symbol)."""
    from omr import synth, score as sc
    stem = synth.generate(1, seed=77, out_dir=tmp_path)[0]
    r = post(client, tmp_path / (stem + ".png"))
    assert r.status_code == 200
    pred = tmp_path / "pred.musicxml"
    pred.write_text(r.text)
    s = sc.score_files(pred, tmp_path / (stem + ".musicxml"))
    assert s["note_f1"] >= 0.5, s           # floor, not the G7 target; catches a broken line path


CRNN_LINES = sorted((ROOT / "tests" / "fixtures" / "crnn_line").glob("*/*.semantic"))


def test_trained_crnn_is_installed_and_used():
    """The app must actually load the trained line reader (runs/crnn), not silently fall back."""
    from omr import recognize as R
    assert R.crnn_available(), "runs/crnn/best.onnx + vocab.json missing: the app would use the geometry fallback"


@pytest.mark.parametrize("sem", CRNN_LINES, ids=lambda p: p.parent.name)
@pytest.mark.parametrize("kind", ["clean", "camera"])
def test_server_reads_unseen_lines_with_the_crnn(client, sem, kind):
    """End to end through the real server: an upload of a line the model never trained on (LilyPond seed 999;
    training used seeds 100-139) comes back as MusicXML with the right clef/key/time and notes."""
    from omr import primus, score as sc
    img = sem.with_suffix(".png") if kind == "clean" else sem.with_name(sem.stem + "_distorted.jpg")
    r = post(client, img, name=img.name)
    assert r.status_code == 200, r.text[:300]
    s = sc.score(sc.extract(r.text), primus.parse_semantic(sem.read_text(encoding="utf-8")))
    assert s["clef_ok"] == 1.0 and s["key_ok"] == 1.0 and s["time_ok"] == 1.0, s
    assert s["note_f1"] >= (0.9 if kind == "clean" else 0.8), s


PAGES = sorted((ROOT / "tests" / "fixtures" / "crnn_page").glob("*/*.semantic"))


@pytest.mark.parametrize("sem", PAGES, ids=lambda p: p.parent.name)
@pytest.mark.parametrize("kind", ["clean", "photo"])
def test_server_reads_a_full_page(client, sem, kind):
    """A whole LilyPond page (title, 3-5 lines, bar numbers, clef/key reprinted per line) the model never saw."""
    from omr import primus, score as sc
    img = sem.with_suffix(".png") if kind == "clean" else sem.with_name(sem.stem + "_photo.jpg")
    r = post(client, img, name=img.name)
    assert r.status_code == 200, r.text[:300]
    s = sc.score(sc.extract(r.text), primus.parse_semantic(sem.read_text(encoding="utf-8")))
    assert s["clef_ok"] == 1.0 and s["key_ok"] == 1.0 and s["time_ok"] == 1.0, s
    floor = 0.9 if kind == "clean" else 0.85        # practice2 photo is perspective-warped: 0.88 (all staves found)
    assert s["note_f1"] >= floor and s["pitch_acc"] >= floor, s


def test_bad_upload_is_400(client):
    assert post(client, b"not an image").status_code == 400


def test_returns_valid_musicxml(client):
    if not SINGLE_NOTE:
        pytest.skip("no fixture")
    music21 = pytest.importorskip("music21")
    r = post(client, SINGLE_NOTE[0])
    assert music21.converter.parseData(r.text) is not None


# ---------- frontend ----------

def test_frontend_points_at_configurable_api():
    src = (ROOT / "src" / "pages" / "Index.tsx").read_text(encoding="utf-8")
    assert "import.meta.env.VITE_API_URL ||" in src      # empty var must fall back, not call /api/omr
    assert 'VITE_SAME_ORIGIN ? ""' in src                  # Railway image: site and API on one origin
    assert "/MusicalNotationOMR/" in (ROOT / "vite.config.ts").read_text(encoding="utf-8")


def test_frontend_draws_the_returned_score():
    """The result is shown as sheet music (OSMD), review notes are listed, and OSMD loads lazily."""
    import json
    assert "opensheetmusicdisplay" in json.loads((ROOT / "package.json").read_text(encoding="utf-8"))["dependencies"]
    comp = (ROOT / "src" / "components" / "ScorePreview.tsx").read_text(encoding="utf-8")
    assert 'await import("opensheetmusicdisplay")' in comp and "needs-review" in comp
    page = (ROOT / "src" / "pages" / "Index.tsx").read_text(encoding="utf-8")
    assert "<ScorePreview xml={musicXml} />" in page and "reviewNotes(musicXml)" in page


def test_frontend_plays_the_score_with_self_hosted_samples():
    """Playback uses Tone.js with piano and violin samples served by our own site (no third-party CDN at runtime)."""
    player = (ROOT / "src" / "components" / "ScorePlayer.tsx").read_text(encoding="utf-8")
    assert 'import("tone")' in player and "import.meta.env.BASE_URL}samples/${name}/" in player
    import re
    for inst, count in (("piano", 22), ("violin", 15)):
        block = player[player.index(f"  {inst}: {{"):]
        names = re.findall(r'"([A-G]s?\d)"', block[block.index("samples:"):block.index("],")])
        assert len(names) == count, inst
        assert all((ROOT / "public" / "samples" / inst / f"{n}.mp3").exists() for n in names), inst
        assert (ROOT / "public" / "samples" / inst / "CREDITS.txt").exists(), inst
    # each Stop releases every instrument that was loaded, not just the piano
    assert "loaded.forEach((sampler) => sampler.releaseAll())" in player
    # phones: audio must be unlocked inside the tap, i.e. before the first await in play()
    play = player[player.index("const play = async () => {"):]
    assert play.index("unlockAudio(") < play.index("await ")
    assert "COPY public ./public" in (ROOT / "Dockerfile").read_text(encoding="utf-8")
    # Tailwind's img { height: auto } squashes the OSMD cursor to 1px unless its height attribute is re-applied
    assert 'getAttribute("height")' in player and "sizeCursor(osmd)" in player
    # Stop must cancel queued notes: everything is scheduled on the Transport, and stop() cancels it
    stop = player[player.index("const stop = () => {"):player.index("useEffect(")]
    assert "transport.cancel(0)" in stop and "transport.stop()" in stop
    assert "triggerAttackRelease" in player and "transport.schedule(" in player
    # beams are drawn by OSMD (the reader outputs none)
    assert "autoBeam: true" in (ROOT / "src" / "components" / "ScorePreview.tsx").read_text(encoding="utf-8")


# ---------- live (opt-in) ----------

@pytest.mark.skipif(not os.environ.get("MONGODB_URI"), reason="MONGODB_URI not set")
def test_atlas_roundtrip():
    from omr import db as dbmod
    db = dbmod.get_db()
    assert db is not None, "could not connect to Atlas (check URI, user, and Network Access list)"
    jid = dbmod.create_job(db, "run_tests_probe.png", 1)
    dbmod.save_result(db, jid, "<probe/>")
    assert dbmod.get_job(db, jid)["status"] == "done"
    db.jobs.delete_one({"id": jid})
    db.results.delete_many({"job_id": jid})


@pytest.mark.skipif(not os.environ.get("API_URL"), reason="API_URL not set")
def test_live_api():
    base = os.environ["API_URL"].rstrip("/")
    with urllib.request.urlopen(base + "/health", timeout=30) as r:
        assert r.status == 200


@pytest.mark.skipif(not os.environ.get("SITE_URL"), reason="SITE_URL not set")
def test_live_site():
    with urllib.request.urlopen(os.environ["SITE_URL"], timeout=30) as r:
        assert r.status == 200 and b"<div id=\"root\">" in r.read()

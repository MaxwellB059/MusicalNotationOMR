// @vitest-environment jsdom
// The browser player must play exactly what the server's omr/playback.py says (tests/fixtures/playback,
// regenerate with `python tools/make_playback_fixtures.py`).
import { readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { lowestNote, parseMusicXml, schedule, sounds, stepStarts } from "./playback";

const DIR = join(__dirname, "..", "..", "tests", "fixtures", "playback");
const cases = readdirSync(DIR).filter((f) => f.endsWith(".musicxml"));

describe("parseMusicXml matches omr/playback.py", () => {
  it("has fixtures", () => expect(cases.length).toBeGreaterThanOrEqual(3));
  for (const f of cases) {
    it(f, () => {
      const steps = parseMusicXml(readFileSync(join(DIR, f), "utf-8"));
      const want = JSON.parse(readFileSync(join(DIR, f.replace(".musicxml", ".expected.json")), "utf-8"));
      expect(steps.map((s) => [s.midi, s.beats])).toEqual(want);
    });
  }
});

describe("sounds", () => {
  const steps = parseMusicXml(readFileSync(join(DIR, "ties_dots_rests.musicxml"), "utf-8"));

  it("merges a tie into one longer note and keeps rests silent", () => {
    const s = sounds(steps);
    // E4 quarter tied to E4 quarter (beats 3-5) plays once for 2 beats; two rests make no sound
    expect(s.find((x) => x.startBeats === 3)).toEqual({ midi: 64, startBeats: 3, beats: 2 });
    expect(s.some((x) => x.startBeats === 4)).toBe(false);
    expect(s.length).toBe(steps.filter((x) => x.midi !== null).length - 1);
  });

  it("does not merge repeated untied notes", () => {
    const s = sounds(steps);
    expect(s.filter((x) => x.midi === 64).map((x) => x.startBeats)).toEqual([1, 3]);
  });

  it("step starts add up to the piece length", () => {
    const starts = stepStarts(steps);
    expect(starts[0]).toBe(0);
    expect(starts[starts.length - 1] + steps[steps.length - 1].beats).toBe(3 * 3);
  });

  it("rejects text that is not MusicXML", () => {
    expect(() => parseMusicXml("<score-partwise><measure>")).toThrow();
  });
});

describe("schedule", () => {
  const steps = parseMusicXml(readFileSync(join(DIR, "ties_dots_rests.musicxml"), "utf-8"));

  it("turns beats into seconds at the chosen tempo", () => {
    const at120 = schedule(steps, 120); // half a second per beat
    expect(at120.end).toBe(9 * 0.5);
    expect(at120.notes[0]).toEqual({ midi: 66, at: 0, seconds: 0.5 });
    expect(schedule(steps, 60).end).toBe(9);
  });

  it("moves the cursor once per note or rest after the first", () => {
    const plan = schedule(steps, 100);
    expect(plan.cursorMoves.length).toBe(steps.length - 1);
    expect([...plan.cursorMoves].sort((a, b) => a - b)).toEqual(plan.cursorMoves);
    expect(plan.cursorMoves.at(-1)!).toBeLessThan(plan.end);
  });

  it("handles an empty score", () => {
    expect(schedule([], 100)).toEqual({ notes: [], cursorMoves: [], end: 0 });
  });
});

describe("lowestNote", () => {
  it("finds the lowest pitch, ignoring rests", () => {
    const steps = parseMusicXml(readFileSync(join(DIR, "ties_dots_rests.musicxml"), "utf-8"));
    expect(lowestNote(steps)).toBe(58); // Bb3
  });
  it("is below the violin's G3 for the bass-clef fixture", () => {
    const steps = parseMusicXml(readFileSync(join(DIR, "bass_cut_time.musicxml"), "utf-8"));
    expect(lowestNote(steps)!).toBeLessThan(55);
  });
  it("is null when there are only rests", () => {
    expect(lowestNote([{ midi: null, beats: 1, tieStart: false, tieStop: false }])).toBeNull();
  });
});

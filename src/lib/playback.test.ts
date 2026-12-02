// @vitest-environment jsdom
// The browser player must play exactly what the server's omr/playback.py says (tests/fixtures/playback,
// regenerate with `python tools/make_playback_fixtures.py`).
import { readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { parseMusicXml, sounds, stepStarts } from "./playback";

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

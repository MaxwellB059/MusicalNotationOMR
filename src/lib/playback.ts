// MusicXML -> what to play. Mirrors omr/playback.py (the server's MIDI): tests/fixtures/playback holds files from the
// app's own writer with playback.py's note list, and src/lib/playback.test.ts checks this parser against them.

export interface Step {
  midi: number | null; // null = rest
  beats: number; // quarter notes
  tieStart: boolean;
  tieStop: boolean;
}

export interface Sound {
  midi: number;
  startBeats: number;
  beats: number; // tied notes are merged into one sound
}

const STEP_SEMITONE: Record<string, number> = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 };

const text = (el: Element | null | undefined, tag: string): string | null =>
  el?.getElementsByTagName(tag)[0]?.textContent?.trim() ?? null;

/** Every <note> in score order: one step per note or rest (the same order the OSMD cursor visits them). */
export function parseMusicXml(xml: string): Step[] {
  const doc = new DOMParser().parseFromString(xml, "application/xml");
  if (doc.getElementsByTagName("parsererror").length) throw new Error("not valid MusicXML");
  const steps: Step[] = [];
  let divisions = 1;
  for (const measure of Array.from(doc.getElementsByTagName("measure"))) {
    for (const el of Array.from(measure.children)) {
      if (el.tagName === "attributes") {
        const d = text(el, "divisions");
        if (d) divisions = Number(d);
        continue;
      }
      if (el.tagName !== "note" || el.getElementsByTagName("grace").length) continue;
      const beats = Number(text(el, "duration") ?? 0) / divisions;
      const ties = Array.from(el.getElementsByTagName("tie")).map((t) => t.getAttribute("type"));
      let midi: number | null = null;
      if (!el.getElementsByTagName("rest").length) {
        const pitch = el.getElementsByTagName("pitch")[0];
        const step = text(pitch, "step") ?? "C";
        midi = 12 * (Number(text(pitch, "octave") ?? 4) + 1) + STEP_SEMITONE[step] + Number(text(pitch, "alter") ?? 0);
      }
      steps.push({ midi, beats, tieStart: ties.includes("start"), tieStop: ties.includes("stop") });
    }
  }
  return steps;
}

/** Start time (in beats) of every step, for moving the cursor. */
export function stepStarts(steps: Step[]): number[] {
  let t = 0;
  return steps.map((s) => {
    const start = t;
    t += s.beats;
    return start;
  });
}

/** Sounds to play: rests are silent and a tie continues the previous note instead of striking it again. */
export function sounds(steps: Step[]): Sound[] {
  const out: Sound[] = [];
  const starts = stepStarts(steps);
  steps.forEach((s, i) => {
    if (s.midi === null) return;
    const prev = out[out.length - 1];
    const prevEnd = prev ? prev.startBeats + prev.beats : -1;
    if (s.tieStop && prev && prev.midi === s.midi && Math.abs(prevEnd - starts[i]) < 1e-9) {
      prev.beats += s.beats;
    } else {
      out.push({ midi: s.midi, startBeats: starts[i], beats: s.beats });
    }
  });
  return out;
}

export const secondsPerBeat = (bpm: number) => 60 / bpm;

export interface Plan {
  notes: { midi: number; at: number; seconds: number }[]; // when each sound starts and how long it lasts (seconds)
  cursorMoves: number[]; // when the cursor steps to the next note or rest (seconds)
  end: number; // when the last note or rest finishes (seconds)
}

/** Everything the player puts on the Transport, in seconds from Play. */
export function schedule(steps: Step[], bpm: number): Plan {
  const spb = secondsPerBeat(bpm);
  const starts = stepStarts(steps);
  const last = steps.length - 1;
  return {
    notes: sounds(steps).map((s) => ({ midi: s.midi, at: s.startBeats * spb, seconds: s.beats * spb })),
    cursorMoves: starts.slice(1).map((b) => b * spb),
    end: last < 0 ? 0 : (starts[last] + steps[last].beats) * spb,
  };
}

/** Lowest pitch in the score (MIDI number), or null if it has no notes. */
export function lowestNote(steps: Step[]): number | null {
  const pitches = steps.flatMap((s) => (s.midi === null ? [] : [s.midi]));
  return pitches.length ? Math.min(...pitches) : null;
}

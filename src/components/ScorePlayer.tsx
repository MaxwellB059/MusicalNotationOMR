// Plays the recognized score on a sampled piano or violin (Tone.js + samples in public/samples/<instrument>) and moves
// the OSMD cursor note by note, so you hear and see what was read. Tone.js and each instrument load on first use.
import { useEffect, useState } from "react";
import type { OpenSheetMusicDisplay } from "opensheetmusicdisplay";
import { Button } from "@/components/ui/button";
import { lowestNote, parseMusicXml, schedule } from "@/lib/playback";
import { mayBeSilencedBySwitch, unlockAudio } from "@/lib/audioUnlock";

// Sample files per instrument ("s" = sharp); Tone.js pitch-shifts the notes in between.
export const INSTRUMENTS = {
  piano: {
    label: "Piano",
    samples: ["A1", "C2", "Ds2", "Fs2", "A2", "C3", "Ds3", "Fs3", "A3", "C4", "Ds4", "Fs4", "A4", "C5", "Ds5", "Fs5",
      "A5", "C6", "Ds6", "Fs6", "A6", "C7"],
    release: 1,
    lowestMidi: 21, // A0: the whole piano
  },
  violin: {
    label: "Violin",
    samples: ["G3", "A3", "C4", "E4", "G4", "A4", "C5", "E5", "G5", "A5", "C6", "E6", "G6", "A6", "C7"],
    release: 0.4,
    lowestMidi: 55, // G3, the open G string
  },
} as const;
export type Instrument = keyof typeof INSTRUMENTS;

type ToneModule = typeof import("tone");
type Sampler = InstanceType<ToneModule["Sampler"]>;
let tonePromise: Promise<ToneModule> | null = null;
const samplers: Partial<Record<Instrument, Promise<Sampler>>> = {};
const loaded: Sampler[] = [];

let toneModule: ToneModule | null = null; // set once loaded, so Play can resume audio without awaiting (phones)
const loadTone = () =>
  (tonePromise ??= import("tone").then((m) => {
    toneModule = m;
    return m;
  }));

const loadInstrument = (name: Instrument) => {
  samplers[name] ??= (async () => {
    const Tone = await loadTone();
    const { samples, release } = INSTRUMENTS[name];
    const urls = Object.fromEntries(samples.map((n) => [n.replace("s", "#"), `${n}.mp3`]));
    const sampler = await new Promise<Sampler>((resolve, reject) => {
      const s: Sampler = new Tone.Sampler({
        urls,
        baseUrl: `${import.meta.env.BASE_URL}samples/${name}/`,
        release,
        onload: () => resolve(s),
        onerror: reject,
      }).toDestination();
    });
    loaded.push(sampler);
    return sampler;
  })();
  return samplers[name]!;
};

// Tailwind's base styles give every <img> "height: auto", which squashes OSMD's cursor image (1px tall) to a line.
// Copy the height OSMD set as an attribute into an inline style each time the cursor moves.
const sizeCursor = (osmd: OpenSheetMusicDisplay) => {
  const img = osmd.cursor?.cursorElement;
  const h = img?.getAttribute("height"); // img.height would give the squashed size
  if (img && h) img.style.height = `${h}px`;
};

interface ScorePlayerProps {
  xml: string;
  osmd: OpenSheetMusicDisplay | null;
}

export const ScorePlayer = ({ xml, osmd }: ScorePlayerProps) => {
  const [bpm, setBpm] = useState(100);
  const [instrument, setInstrument] = useState<Instrument>("piano");
  const [state, setState] = useState<"idle" | "loading" | "playing">("idle");

  // Everything (notes, cursor moves, the end) goes on Tone's Transport, so Stop can cancel what is still queued.
  // Scheduling straight on the audio clock could not be undone: Stop silenced the cursor but the music played on.
  const stop = () => {
    tonePromise?.then((Tone) => {
      const transport = Tone.getTransport();
      transport.stop();
      transport.cancel(0);
      loaded.forEach((sampler) => sampler.releaseAll());
    });
    osmd?.cursor?.hide();
    setState("idle");
  };

  const lowest = (() => {
    try {
      return lowestNote(parseMusicXml(xml));
    } catch {
      return null;
    }
  })();
  const belowRange = lowest !== null && lowest < INSTRUMENTS[instrument].lowestMidi;

  useEffect(() => stop, [xml]); // a new result stops the old one

  // Load the audio engine as soon as there is a score, so the Play tap can start audio directly (iPhones need that).
  useEffect(() => {
    loadTone().catch(() => undefined);
  }, []);

  const silentSwitchHint =
    typeof navigator !== "undefined" &&
    mayBeSilencedBySwitch(navigator.userAgent, navigator as { audioSession?: unknown }, navigator.maxTouchPoints);

  const play = async () => {
    // First, before any await: still inside the tap, which is the only time iPhones allow audio to start.
    const unlocked = unlockAudio(navigator as { audioSession?: { type: string } }, toneModule);
    let steps;
    try {
      steps = parseMusicXml(xml);
    } catch {
      return;
    }
    setState("loading");
    let Tone: ToneModule, sampler: Sampler;
    try {
      [Tone, sampler] = await Promise.all([loadTone(), loadInstrument(instrument)]);
    } catch (err) {
      console.error("could not load the instrument", err);
      delete samplers[instrument]; // let the next Play try again
      setState("idle");
      return;
    }
    await (unlocked ?? Tone.start()); // engine was still loading at the tap: resume now (fine on desktop/Android)
    const transport = Tone.getTransport();
    transport.stop();
    transport.cancel(0);
    transport.position = 0;
    const draw = Tone.getDraw();
    const plan = schedule(steps, bpm);
    for (const n of plan.notes) {
      transport.schedule((time) => {
        sampler.triggerAttackRelease(Tone.Frequency(n.midi, "midi").toNote(), n.seconds, time);
      }, n.at);
    }
    if (osmd?.cursor) {
      osmd.cursor.reset();
      osmd.cursor.show();
      sizeCursor(osmd);
      for (const at of plan.cursorMoves) {
        transport.schedule((time) => draw.schedule(() => {
          osmd.cursor.next();
          sizeCursor(osmd);
        }, time), at);
      }
    }
    transport.schedule((time) => draw.schedule(stop, time), plan.end + 0.5);
    transport.start("+0.1");
    setState("playing");
  };

  return (
    <div className="flex flex-wrap items-center gap-4" data-testid="score-player">
      <Button onClick={state === "playing" ? stop : play} disabled={state === "loading"} className="min-w-28">
        {state === "playing" ? "■ Stop" : state === "loading" ? `Loading ${INSTRUMENTS[instrument].label.toLowerCase()}…` : "▶ Play"}
      </Button>
      <label className="flex items-center gap-2 text-sm text-slate-600">
        Sound
        <select
          value={instrument}
          disabled={state !== "idle"}
          onChange={(e) => setInstrument(e.target.value as Instrument)}
          className="rounded-md border border-slate-300 bg-white px-2 py-1 text-slate-800"
          aria-label="Instrument"
        >
          {(Object.keys(INSTRUMENTS) as Instrument[]).map((k) => (
            <option key={k} value={k}>
              {INSTRUMENTS[k].label}
            </option>
          ))}
        </select>
      </label>
      <label className="flex items-center gap-2 text-sm text-slate-600">
        Tempo
        <input
          type="range"
          min={40}
          max={200}
          step={5}
          value={bpm}
          disabled={state !== "idle"}
          onChange={(e) => setBpm(Number(e.target.value))}
          aria-label="Tempo in beats per minute"
        />
        <span className="w-16 tabular-nums">{bpm} bpm</span>
      </label>
      {silentSwitchHint && (
        <p className="w-full text-xs text-slate-500">No sound on iPhone? Turn off silent mode (the switch on the side).</p>
      )}
      {belowRange && (
        <p className="w-full text-xs text-slate-500">
          Some notes are below the violin's lowest note (G3) and will sound stretched; piano plays them naturally.
        </p>
      )}
    </div>
  );
};

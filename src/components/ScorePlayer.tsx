// Plays the recognized score with a sampled piano (Tone.js + Salamander samples in public/samples/piano) and moves
// the OSMD cursor note by note, so you hear and see what was read. Tone.js is loaded on first Play.
import { useEffect, useRef, useState } from "react";
import type { OpenSheetMusicDisplay } from "opensheetmusicdisplay";
import { Button } from "@/components/ui/button";
import { parseMusicXml, schedule } from "@/lib/playback";

// One sample every minor third; Tone.js pitch-shifts the notes in between.
const SAMPLES = ["A1", "C2", "Ds2", "Fs2", "A2", "C3", "Ds3", "Fs3", "A3", "C4", "Ds4", "Fs4", "A4", "C5", "Ds5",
  "Fs5", "A5", "C6", "Ds6", "Fs6", "A6", "C7"];

type ToneModule = typeof import("tone");
let tonePromise: Promise<{ Tone: ToneModule; piano: InstanceType<ToneModule["Sampler"]> }> | null = null;

const loadPiano = () => {
  tonePromise ??= (async () => {
    const Tone = await import("tone");
    const urls = Object.fromEntries(SAMPLES.map((n) => [n.replace("s", "#"), `${n}.mp3`]));
    const piano = new Tone.Sampler({ urls, baseUrl: `${import.meta.env.BASE_URL}samples/piano/`, release: 1 }).toDestination();
    await Tone.loaded();
    return { Tone, piano };
  })();
  return tonePromise;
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
  const [state, setState] = useState<"idle" | "loading" | "playing">("idle");
  const timers = useRef<number[]>([]);

  // Everything (notes, cursor moves, the end) goes on Tone's Transport, so Stop can cancel what is still queued.
  // Scheduling straight on the audio clock could not be undone: Stop silenced the cursor but the music played on.
  const stop = () => {
    tonePromise?.then(({ Tone, piano }) => {
      const transport = Tone.getTransport();
      transport.stop();
      transport.cancel(0);
      piano.releaseAll();
    });
    osmd?.cursor?.hide();
    setState("idle");
  };

  useEffect(() => stop, [xml]); // a new result stops the old one

  const play = async () => {
    let steps;
    try {
      steps = parseMusicXml(xml);
    } catch {
      return;
    }
    setState("loading");
    const { Tone, piano } = await loadPiano();
    await Tone.start(); // browsers only allow audio after a click
    const transport = Tone.getTransport();
    transport.stop();
    transport.cancel(0);
    transport.position = 0;
    const draw = Tone.getDraw();
    const plan = schedule(steps, bpm);
    for (const n of plan.notes) {
      transport.schedule((time) => {
        piano.triggerAttackRelease(Tone.Frequency(n.midi, "midi").toNote(), n.seconds, time);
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
        {state === "playing" ? "■ Stop" : state === "loading" ? "Loading piano…" : "▶ Play"}
      </Button>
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
    </div>
  );
};

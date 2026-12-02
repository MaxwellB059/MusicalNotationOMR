// Draws the returned MusicXML as sheet music (OpenSheetMusicDisplay, BSD-3), so the result can be checked
// against the uploaded photo at a glance. OSMD is loaded on first use to keep the initial page light.
import { useEffect, useRef, useState } from "react";
import type { OpenSheetMusicDisplay } from "opensheetmusicdisplay";
import { ScorePlayer } from "@/components/ScorePlayer";

const allNotes = (xml: string): string[] => {
  // The backend writes what it noticed into a <!-- needs-review: a; b; c --> comment.
  const m = xml.match(/<!--\s*needs-review:\s*([\s\S]*?)-->/);
  return m ? m[1].split(";").map((s) => s.trim()).filter(Boolean) : [];
};

// "page: 3 lines read top to bottom" is information, not something to fix.
export const pageInfo = (xml: string): string | null =>
  allNotes(xml).find((n) => n.startsWith("page:"))?.replace(/^page:\s*/, "") ?? null;

export const reviewNotes = (xml: string): string[] => allNotes(xml).filter((n) => !n.startsWith("page:"));

interface ScorePreviewProps {
  xml: string;
}

export const ScorePreview = ({ xml }: ScorePreviewProps) => {
  const host = useRef<HTMLDivElement>(null);
  const [state, setState] = useState<"loading" | "ready" | "error">("loading");
  const [osmd, setOsmd] = useState<OpenSheetMusicDisplay | null>(null);

  useEffect(() => {
    let cancelled = false;
    setState("loading");
    setOsmd(null);
    (async () => {
      try {
        const { OpenSheetMusicDisplay } = await import("opensheetmusicdisplay");
        if (cancelled || !host.current) return;
        host.current.innerHTML = "";
        const osmd = new OpenSheetMusicDisplay(host.current, {
          autoResize: true,
          backend: "svg",
          drawTitle: false,
          drawPartNames: false,
          drawingParameters: "compacttight",
          // The reader outputs no beams (PrIMuS semantic tokens have none), so let OSMD join eighths and
          // shorter notes beat by beat, as engraved music does. Display only: the MusicXML file is unchanged.
          autoBeam: true,
          // the playback cursor: a translucent orange bar over the note being played
          cursorsOptions: [{ type: 0, color: "#f97316", alpha: 0.45, follow: true }],
        });
        await osmd.load(xml);
        if (cancelled) return;
        osmd.render();
        setOsmd(osmd);
        setState("ready");
      } catch (err) {
        console.error("score preview failed", err);
        if (!cancelled) setState("error");
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [xml]);

  return (
    <div data-testid="score-preview">
      {state === "loading" && <p className="text-sm text-slate-500">Drawing the score…</p>}
      {state === "error" && (
        <p className="text-sm text-red-600">
          The score could not be drawn here, but the MusicXML file is still available to download.
        </p>
      )}
      {state === "ready" && (
        <div className="mb-3">
          <ScorePlayer xml={xml} osmd={osmd} />
        </div>
      )}
      <div ref={host} className="relative isolate w-full overflow-x-auto" aria-label="Rendered sheet music" />
    </div>
  );
};

// Phones (iPhone Safari above all) only let a page start audio during the tap itself: anything after an `await`
// no longer counts as the tap, and the audio stays muted. Call this first thing in the Play handler, before any await.

interface AudioSessionLike {
  type: string;
}
interface Startable {
  start: () => Promise<void>;
}

/**
 * - iOS 17+: mark the page's audio as media playback, so the ring/silent switch does not mute it.
 * - Resume the audio engine now, while we are still inside the tap (only possible if it is already loaded).
 * Returns the resume promise, or null if the engine is not loaded yet (the caller resumes it after loading).
 */
export function unlockAudio(nav: { audioSession?: AudioSessionLike }, engine: Startable | null): Promise<void> | null {
  if (nav.audioSession) {
    try {
      nav.audioSession.type = "playback";
    } catch {
      // older engines reject unknown values; the silent switch then applies
    }
  }
  return engine ? engine.start() : null;
}

/** iPhones/iPads without the audio-session API (before iOS 17) stay muted when the silent switch is on. */
export const mayBeSilencedBySwitch = (ua: string, nav: { audioSession?: unknown }, touchPoints = 0): boolean =>
  !nav.audioSession && (/iPhone|iPad|iPod/.test(ua) || (/Macintosh/.test(ua) && touchPoints > 1));

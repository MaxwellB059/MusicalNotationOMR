import { describe, expect, it } from "vitest";
import { mayBeSilencedBySwitch, unlockAudio } from "./audioUnlock";

describe("unlockAudio", () => {
  it("starts the engine synchronously, inside the tap", () => {
    let started = false;
    const engine = { start: () => { started = true; return Promise.resolve(); } };
    const p = unlockAudio({}, engine);
    expect(started).toBe(true); // before any await: this is what iPhones require
    expect(p).toBeInstanceOf(Promise);
  });

  it("asks iOS 17+ to treat the audio as playback so the silent switch does not mute it", () => {
    const nav = { audioSession: { type: "auto" } };
    unlockAudio(nav, null);
    expect(nav.audioSession.type).toBe("playback");
  });

  it("returns null when the engine is not loaded yet and works without the audio-session API", () => {
    expect(unlockAudio({}, null)).toBeNull();
  });

  it("survives an audio session that rejects the value", () => {
    const nav = { audioSession: { set type(_v: string) { throw new Error("nope"); }, get type() { return "auto"; } } };
    expect(() => unlockAudio(nav, null)).not.toThrow();
  });
});

describe("mayBeSilencedBySwitch", () => {
  const iphone = "Mozilla/5.0 (iPhone; CPU iPhone OS 16_6 like Mac OS X) AppleWebKit/605.1.15";
  const ipadDesktopMode = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15";
  const android = "Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 Chrome/131 Mobile Safari/537.36";
  it("warns on older iPhones and iPads only", () => {
    expect(mayBeSilencedBySwitch(iphone, {})).toBe(true);
    expect(mayBeSilencedBySwitch(ipadDesktopMode, {}, 5)).toBe(true);
    expect(mayBeSilencedBySwitch(ipadDesktopMode, {}, 0)).toBe(false); // a real Mac
    expect(mayBeSilencedBySwitch(android, {})).toBe(false);
    expect(mayBeSilencedBySwitch(iphone, { audioSession: {} })).toBe(false); // iOS 17+: handled
  });
});

import { describe, expect, it } from "vitest";
import { ACCEPT, isSupportedImage } from "./uploads";

const f = (name: string, type: string) => ({ name, type });

describe("isSupportedImage", () => {
  it("accepts PNG and JPEG (any spelling of the type)", () => {
    expect(isSupportedImage(f("page.png", "image/png"))).toBe(true);
    expect(isSupportedImage(f("IMG_8679.JPG", "image/jpeg"))).toBe(true);
    expect(isSupportedImage(f("scan.jpeg", "image/jpg"))).toBe(true);
    expect(isSupportedImage(f("old.jpg", "image/pjpeg"))).toBe(true);
  });

  it("falls back to the file name when the browser gives no type", () => {
    expect(isSupportedImage(f("page5_photo-like.jpg", ""))).toBe(true);
    expect(isSupportedImage(f("notes.txt", ""))).toBe(false);
  });

  it("rejects other formats", () => {
    expect(isSupportedImage(f("photo.heic", "image/heic"))).toBe(false);
    expect(isSupportedImage(f("score.pdf", "application/pdf"))).toBe(false);
    expect(isSupportedImage(f("anim.gif", "image/gif"))).toBe(false);
    expect(isSupportedImage(f("sneaky.png", "text/html"))).toBe(false);
  });

  it("the file picker offers the same formats", () => {
    expect(ACCEPT).toContain("image/png");
    expect(ACCEPT).toContain("image/jpeg");
  });
});

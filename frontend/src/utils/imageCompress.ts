/** Client-side Canvas image resizer & JPEG compressor to keep mobile/offline uploads lean (~150-300 KB). */

export async function compressLeafImage(
  file: File,
  maxDimension = 1024,
  quality = 0.85
): Promise<File> {
  // Keep lightweight test blobs or non-DOM/jsdom environments untouched
  if (
    typeof document === "undefined" ||
    typeof Image === "undefined" ||
    (typeof navigator !== "undefined" && /jsdom/i.test(navigator.userAgent))
  ) {
    return file;
  }

  const dataUrl = await new Promise<string>((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => reject(reader.error || new Error("Unable to read image file."));
    reader.readAsDataURL(file);
  });

  const img = await new Promise<HTMLImageElement | null>((resolve) => {
    const timer = globalThis.setTimeout(() => resolve(null), 500);
    const el = new Image();
    el.onload = () => {
      globalThis.clearTimeout(timer);
      resolve(el);
    };
    el.onerror = () => {
      globalThis.clearTimeout(timer);
      resolve(null);
    };
    el.src = dataUrl;
  });

  if (!img || !img.naturalWidth || !img.naturalHeight) {
    return file;
  }

  const maxSide = Math.max(img.naturalWidth, img.naturalHeight);
  // Skip re-encoding if already small JPEG under target dimensions & 250 KB
  if (maxSide <= maxDimension && file.type === "image/jpeg" && file.size <= 250 * 1024) {
    return file;
  }

  const scale = maxSide > maxDimension ? maxDimension / maxSide : 1;
  const targetW = Math.max(64, Math.round(img.naturalWidth * scale));
  const targetH = Math.max(64, Math.round(img.naturalHeight * scale));

  const canvas = document.createElement("canvas");
  canvas.width = targetW;
  canvas.height = targetH;
  const ctx = canvas.getContext("2d");
  if (!ctx) return file;

  ctx.drawImage(img, 0, 0, targetW, targetH);
  const blob = await new Promise<Blob | null>((resolve) =>
    canvas.toBlob(resolve, "image/jpeg", quality)
  );
  if (!blob) return file;

  const baseName = file.name.replace(/\.[^.]+$/, "") || "leaf-scan";
  return new File([blob], `${baseName}.jpg`, {
    type: "image/jpeg",
    lastModified: Date.now(),
  });
}

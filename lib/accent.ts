export type Accent = { name: string; rgb: [number, number, number]; spectrum?: boolean };

export const ACCENTS: Accent[] = [
  { name: "Ice", rgb: [124, 196, 255] },
  { name: "Electric", rgb: [61, 139, 255] },
  { name: "Cyan", rgb: [63, 224, 255] },
  { name: "Lime", rgb: [198, 255, 61] },
  { name: "Orange", rgb: [255, 79, 0] },
  { name: "Spectrum", rgb: [124, 196, 255], spectrum: true },
];

export const rgb = (a: Accent) => a.rgb.join(", ");

/**
 * How things get coloured. In spectrum mode every token owns a hue taken from its
 * angle in the PCA cloud, so neighbouring tokens share colours; otherwise one accent.
 */
export type Palette = {
  spectrum: boolean;
  accent: [number, number, number];
  hues: Float32Array; // per token, degrees
};

const S = 0.95;
const L = 0.62;

export function hslToRgb(h: number, s = S, l = L): [number, number, number] {
  const k = (n: number) => (n + h / 30) % 12;
  const a = s * Math.min(l, 1 - l);
  const f = (n: number) => l - a * Math.max(-1, Math.min(k(n) - 3, 9 - k(n), 1));
  return [Math.round(f(0) * 255), Math.round(f(8) * 255), Math.round(f(4) * 255)];
}

export function hueColor(h: number, alpha = 1): string {
  return `hsla(${h.toFixed(0)}, ${S * 100}%, ${L * 100}%, ${alpha})`;
}

/** Colour of a token (or of the plain accent when not in spectrum mode). */
export function tokenColor(p: Palette, id: number, alpha = 1): string {
  return p.spectrum ? hueColor(p.hues[id], alpha) : `rgba(${p.accent.join(",")},${alpha})`;
}

export function tokenRgb(p: Palette, id: number): [number, number, number] {
  return p.spectrum ? hslToRgb(p.hues[id]) : p.accent;
}

/** Colour by position along a sequence (neurons, unlabelled things). */
export function rampColor(p: Palette, t: number, alpha = 1): string {
  return p.spectrum ? hueColor(t * 330, alpha) : `rgba(${p.accent.join(",")},${alpha})`;
}

export function huesFromPoints(points: Float32Array): Float32Array {
  const n = points.length / 3;
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const deg = (Math.atan2(points[i * 3 + 1], points[i * 3]) * 180) / Math.PI;
    out[i] = (deg + 360) % 360;
  }
  return out;
}

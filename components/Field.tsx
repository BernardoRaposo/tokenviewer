"use client";

import { useEffect, useRef } from "react";
import { show } from "@/lib/text";
import { tokenColor, type Palette } from "@/lib/accent";

type Props = {
  points: Float32Array; // vocab × 3, unit-ish radius
  texts: string[];
  counts: number[]; // token frequency in the training set
  probs: Float32Array | null; // next-token distribution at the selected position
  trail: Float32Array; // positions × 3 — thought point of every position
  trailIndex: number;
  attended: Float32Array; // vocab-sized attention mass from the selected token
  pulse: { id: number; t: number } | null;
  palette: Palette;
};

const LABELS = 7;

export default function Field(props: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const propsRef = useRef(props);
  propsRef.current = props;

  useEffect(() => {
    const canvas = canvasRef.current!;
    const ctx = canvas.getContext("2d")!;
    const mono = getComputedStyle(canvas).getPropertyValue("--font-mono").trim() || "ui-monospace, monospace";
    let w = 0, h = 0, dpr = 1;
    const resize = () => {
      const r = canvas.getBoundingClientRect();
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      w = r.width;
      h = r.height;
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    };
    const ro = new ResizeObserver(resize);
    ro.observe(canvas);
    resize();

    let yaw = 0.7, pitch = -0.32, spin = 0.0011;
    let dragging = false, lastX = 0, lastY = 0;
    let mouse: { x: number; y: number } | null = null;
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (reduced) spin = 0;

    const onDown = (e: PointerEvent) => {
      dragging = true;
      lastX = e.clientX;
      lastY = e.clientY;
      canvas.setPointerCapture(e.pointerId);
    };
    const onMove = (e: PointerEvent) => {
      const r = canvas.getBoundingClientRect();
      mouse = { x: e.clientX - r.left, y: e.clientY - r.top };
      if (!dragging) return;
      yaw += (e.clientX - lastX) * 0.006;
      pitch = Math.max(-1.3, Math.min(1.3, pitch + (e.clientY - lastY) * 0.006));
      lastX = e.clientX;
      lastY = e.clientY;
    };
    const onUp = () => (dragging = false);
    const onLeave = () => (mouse = null);
    canvas.addEventListener("pointerdown", onDown);
    canvas.addEventListener("pointermove", onMove);
    canvas.addEventListener("pointerup", onUp);
    canvas.addEventListener("pointerleave", onLeave);

    let sx = new Float32Array(0), sy = new Float32Array(0), ss = new Float32Array(0), sd = new Float32Array(0);
    let size = new Float32Array(0); // 0 = never seen in training … 1 = most frequent token
    let raf = 0;

    const frame = (now: number) => {
      raf = requestAnimationFrame(frame);
      const { points, texts, counts, probs, trail, trailIndex, attended, pulse, palette } = propsRef.current;
      const col = (id: number, a: number) => tokenColor(palette, id, a);
      const n = points.length / 3;
      if (sx.length !== n) {
        sx = new Float32Array(n);
        sy = new Float32Array(n);
        ss = new Float32Array(n);
        sd = new Float32Array(n);
        const maxLog = Math.log10(Math.max(...counts) + 1);
        size = Float32Array.from(counts, (c) => (c === 0 ? 0 : Math.log10(c + 1) / maxLog));
      }
      if (!dragging) yaw += spin;

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      const cx = w / 2, cy = h / 2;
      const R = Math.min(w, h) * 0.36;
      const ca = Math.cos(yaw), sa = Math.sin(yaw), cb = Math.cos(pitch), sb = Math.sin(pitch);
      const F = 3.2;
      const project = (x: number, y: number, z: number) => {
        const x1 = x * ca + z * sa;
        const z1 = -x * sa + z * ca;
        const y2 = y * cb - z1 * sb;
        const z2 = y * sb + z1 * cb;
        const s = F / (F + z2);
        return [cx + x1 * R * s, cy + y2 * R * s, s, z2] as const;
      };

      // guide rings — three great circles, barely there
      ctx.lineWidth = 1;
      for (let axis = 0; axis < 3; axis++) {
        ctx.beginPath();
        for (let k = 0; k <= 96; k++) {
          const a = (k / 96) * Math.PI * 2;
          const c = Math.cos(a) * 1.08, s = Math.sin(a) * 1.08;
          const [px, py] = axis === 0 ? project(c, s, 0) : axis === 1 ? project(c, 0, s) : project(0, c, s);
          if (k === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.strokeStyle = "rgba(255,255,255,0.045)";
        ctx.stroke();
      }

      for (let i = 0; i < n; i++) {
        const [px, py, s, d] = project(points[i * 3], points[i * 3 + 1], points[i * 3 + 2]);
        sx[i] = px;
        sy[i] = py;
        ss[i] = s;
        sd[i] = d;
      }

      // a wave that travels out from the token that was just produced
      // rAF's timestamp is the frame start, which can precede the moment the token was sampled
      const age = pulse ? Math.max(0, now - pulse.t) / 1000 : Infinity;
      const ox = pulse ? points[pulse.id * 3] : 0, oy = pulse ? points[pulse.id * 3 + 1] : 0, oz = pulse ? points[pulse.id * 3 + 2] : 0;
      const waveR = age * 1.8;
      const waveFade = Math.exp(-age * 1.6);

      // the cloud
      const time = now / 1000;
      for (let i = 0; i < n; i++) {
        const depth = (1 - sd[i]) / 2; // 0 back … 1 front
        const dead = size[i] === 0;
        let a = dead ? 0.05 + 0.08 * depth : 0.14 + 0.34 * depth + 0.06 * Math.sin(time * 1.3 + i * 0.73);
        let r = (dead ? 0.6 : 0.7 + 1.1 * size[i]) * ss[i];
        if (age < 3) {
          const dist = Math.hypot(points[i * 3] - ox, points[i * 3 + 1] - oy, points[i * 3 + 2] - oz);
          const band = Math.exp(-((dist - waveR) ** 2) / 0.012) * waveFade;
          a += band * 0.75;
          r += band * 1.2;
        }
        ctx.fillStyle =
          palette.spectrum && !dead ? col(i, Math.min(1, a * 1.5)) : `rgba(255,255,255,${Math.min(1, a)})`;
        ctx.fillRect(sx[i] - r, sy[i] - r, r * 2, r * 2);
      }

      // thought trail
      const tn = trail.length / 3;
      const tx = new Float32Array(tn), ty = new Float32Array(tn);
      for (let i = 0; i < tn; i++) {
        const [px, py] = project(trail[i * 3], trail[i * 3 + 1], trail[i * 3 + 2]);
        tx[i] = px;
        ty[i] = py;
      }
      for (let i = 1; i < tn; i++) {
        const near = Math.max(0, 1 - Math.abs(trailIndex - i) / 24);
        ctx.strokeStyle = `rgba(255,255,255,${0.07 + 0.35 * near})`;
        ctx.beginPath();
        ctx.moveTo(tx[i - 1], ty[i - 1]);
        ctx.lineTo(tx[i], ty[i]);
        ctx.stroke();
      }
      const hasThought = trailIndex >= 0 && trailIndex < tn;
      const thx = hasThought ? tx[trailIndex] : cx, thy = hasThought ? ty[trailIndex] : cy;

      // attention: white threads from the tokens being read into the thought point
      for (let i = 0; i < n; i++) {
        const wgt = attended[i];
        if (wgt < 0.015) continue;
        ctx.strokeStyle = `rgba(255,255,255,${Math.min(0.55, wgt * 0.9)})`;
        ctx.beginPath();
        ctx.moveTo(sx[i], sy[i]);
        ctx.lineTo(thx, thy);
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(sx[i], sy[i], 1.5 + 6 * Math.sqrt(wgt), 0, Math.PI * 2);
        ctx.strokeStyle = `rgba(255,255,255,${0.25 + 0.6 * wgt})`;
        ctx.stroke();
      }

      // candidates: orange threads from the thought point to what it might say next
      if (probs) {
        const top: number[] = [];
        for (let i = 0; i < n; i++) {
          if (probs[i] < 0.004) continue;
          top.push(i);
        }
        top.sort((a, b) => probs[b] - probs[a]);
        for (const i of top) {
          const p = probs[i];
          ctx.strokeStyle = col(i, Math.min(0.85, 0.08 + p * 1.6));
          ctx.beginPath();
          ctx.moveTo(thx, thy);
          ctx.lineTo(sx[i], sy[i]);
          ctx.stroke();
          const r = 1.6 + 9 * Math.sqrt(p);
          ctx.fillStyle = col(i, Math.min(1, 0.35 + p * 2));
          ctx.beginPath();
          ctx.arc(sx[i], sy[i], r, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.font = `11px ${mono}`;
        ctx.textBaseline = "middle";
        const placed: [number, number, number, number][] = [];
        top.slice(0, LABELS).forEach((i, rank) => {
          const p = probs[i];
          const r = 1.6 + 9 * Math.sqrt(p);
          const label = `${show(texts[i])}  ${(p * 100).toFixed(p < 0.1 ? 1 : 0)}%`;
          const lx = sx[i] + r + 6, ly = sy[i] - 7, lw = ctx.measureText(label).width, lh = 14;
          if (placed.some(([x, y, w2, h2]) => lx < x + w2 && lx + lw > x && ly < y + h2 && ly + lh > y)) return;
          placed.push([lx, ly, lw, lh]);
          ctx.fillStyle = "rgba(0,0,0,0.7)";
          ctx.fillRect(lx - 3, ly, lw + 6, lh);
          ctx.fillStyle = col(i, rank === 0 ? 1 : 0.8);
          ctx.fillText(label, lx, sy[i]);
        });
      }

      // the thought point itself
      if (hasThought) {
        ctx.fillStyle = "#fff";
        ctx.beginPath();
        ctx.arc(thx, thy, 3, 0, Math.PI * 2);
        ctx.fill();
        const breathe = 9 + 2 * Math.sin(time * 3);
        ctx.strokeStyle = "rgba(255,255,255,0.5)";
        ctx.beginPath();
        ctx.arc(thx, thy, breathe, 0, Math.PI * 2);
        ctx.stroke();
        ctx.strokeStyle = "rgba(255,255,255,0.35)";
        ctx.beginPath();
        ctx.moveTo(thx - 18, thy);
        ctx.lineTo(thx - 12, thy);
        ctx.moveTo(thx + 12, thy);
        ctx.lineTo(thx + 18, thy);
        ctx.moveTo(thx, thy - 18);
        ctx.lineTo(thx, thy - 12);
        ctx.moveTo(thx, thy + 12);
        ctx.lineTo(thx, thy + 18);
        ctx.stroke();
      }

      // ring on the token that was just sampled
      if (pulse && age < 1) {
        const px = sx[pulse.id], py = sy[pulse.id];
        ctx.strokeStyle = col(pulse.id, 1 - age);
        ctx.beginPath();
        ctx.arc(px, py, 4 + age * 40, 0, Math.PI * 2);
        ctx.stroke();
      }

      // hover readout
      if (mouse && !dragging) {
        let best = -1, bestD = 100;
        for (let i = 0; i < n; i++) {
          const d = (sx[i] - mouse.x) ** 2 + (sy[i] - mouse.y) ** 2;
          if (d < bestD) {
            bestD = d;
            best = i;
          }
        }
        if (best >= 0) {
          const label = `${show(texts[best])}`;
          const meta = `#${best}${probs ? `  p=${(probs[best] * 100).toFixed(2)}%` : ""}`;
          ctx.font = `12px ${mono}`;
          const wLabel = Math.max(ctx.measureText(label).width, ctx.measureText(meta).width) + 16;
          const bx = Math.min(sx[best] + 10, w - wLabel - 4), by = sy[best] - 40;
          ctx.fillStyle = "rgba(0,0,0,0.85)";
          ctx.fillRect(bx, by, wLabel, 34);
          ctx.strokeStyle = "rgba(255,255,255,0.25)";
          ctx.strokeRect(bx + 0.5, by + 0.5, wLabel - 1, 33);
          ctx.fillStyle = "#fff";
          ctx.fillText(label, bx + 8, by + 11);
          ctx.fillStyle = "rgba(255,255,255,0.5)";
          ctx.font = `10px ${mono}`;
          ctx.fillText(meta, bx + 8, by + 25);
          ctx.strokeStyle = "rgba(255,255,255,0.8)";
          ctx.beginPath();
          ctx.arc(sx[best], sy[best], 4, 0, Math.PI * 2);
          ctx.stroke();
        }
      }
    };
    raf = requestAnimationFrame(frame);

    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      canvas.removeEventListener("pointerdown", onDown);
      canvas.removeEventListener("pointermove", onMove);
      canvas.removeEventListener("pointerup", onUp);
      canvas.removeEventListener("pointerleave", onLeave);
    };
  }, []);

  return <canvas ref={canvasRef} className="field" aria-label="3D projection of the model's 512 vocabulary vectors" />;
}

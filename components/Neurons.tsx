"use client";

import { useEffect, useRef, useState } from "react";
import { rampColor, type Palette } from "@/lib/accent";

type Props = { neurons: Float32Array[] | null; palette: Palette };

const ROW = 12;
const GAP = 6;

/** 4 layers × 512 MLP neurons. Brightness = post-ReLU activation, eased between tokens. */
export default function Neurons({ neurons, palette }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const accentRef = useRef(palette);
  const targetRef = useRef<Float32Array[] | null>(null);
  const shownRef = useRef<Float32Array[] | null>(null);
  const kick = useRef<() => void>(() => {});
  const [active, setActive] = useState<number[]>([]);

  useEffect(() => {
    if (!neurons) return;
    // normalise each layer by its own 99th percentile so every row reads
    targetRef.current = neurons.map((row) => {
      const sorted = Float32Array.from(row).sort();
      const scale = sorted[Math.floor(sorted.length * 0.99)] || 1;
      return row.map((v) => Math.min(1, v / scale));
    });
    setActive(neurons.map((row) => row.reduce((n, v) => n + (v > 0 ? 1 : 0), 0)));
    kick.current();
  }, [neurons]);

  useEffect(() => {
    accentRef.current = palette;
    if (shownRef.current) shownRef.current = shownRef.current.map((r) => r.map((v) => v * 0.98)); // force a redraw
    kick.current();
  }, [palette]);

  useEffect(() => {
    const canvas = canvasRef.current!;
    const ctx = canvas.getContext("2d")!;
    let raf = 0;
    let w = 0, dpr = 1;
    const layers = 4;
    const h = layers * ROW + (layers - 1) * GAP;

    const draw = () => {
      raf = 0;
      const target = targetRef.current;
      if (!target) return;
      if (!shownRef.current) shownRef.current = target.map((r) => new Float32Array(r.length));
      const shown = shownRef.current;
      let moving = false;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      for (let l = 0; l < target.length; l++) {
        const row = target[l];
        const cell = w / row.length;
        const y = l * (ROW + GAP);
        for (let i = 0; i < row.length; i++) {
          const v = shown[l][i] + (row[i] - shown[l][i]) * 0.22;
          if (Math.abs(row[i] - v) > 0.004) moving = true;
          shown[l][i] = v;
          const a = 0.06 + 0.94 * Math.pow(v, 0.8);
          const pal = accentRef.current;
          ctx.fillStyle =
            pal.spectrum || v > 0.9 ? rampColor(pal, i / row.length, a) : `rgba(255,255,255,${a})`;
          ctx.fillRect(i * cell, y, Math.max(1, cell - 0.6), ROW);
        }
      }
      if (moving) raf = requestAnimationFrame(draw);
    };
    kick.current = () => {
      if (!raf) raf = requestAnimationFrame(draw);
    };

    const resize = () => {
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      w = canvas.getBoundingClientRect().width;
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
      canvas.style.height = `${h}px`;
      kick.current();
    };
    const ro = new ResizeObserver(resize);
    ro.observe(canvas);
    resize();
    return () => {
      ro.disconnect();
      cancelAnimationFrame(raf);
    };
  }, []);

  return (
    <div className="neurons panel">
      <div className="panel-head">
        <span className="label">Neurons</span>
        <span className="dim">2,048 MLP units · lit when they fire for this token</span>
      </div>
      <div className="neurons-body">
        <div className="neurons-labels">
          {[0, 1, 2, 3].map((l) => (
            <div key={l} style={{ height: ROW, marginBottom: l < 3 ? GAP : 0 }}>
              <span>L{l}</span>
              <span className="dim">{active[l] ?? "—"}</span>
            </div>
          ))}
        </div>
        <canvas ref={canvasRef} className="neurons-canvas" aria-label="MLP neuron activations" />
      </div>
    </div>
  );
}

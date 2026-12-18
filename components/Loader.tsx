"use client";

import { useEffect, useRef, useState } from "react";

type Props = {
  progress: number; // 0…1 of the weights download
  lines: string[];
  error: string | null;
  ready: boolean; // model loaded and minimum display time elapsed
  onGone: () => void;
};

const COLS = 32;
const ROWS = 6;

// deterministic per-dot delays so server and client render the same markup
const dots = Array.from({ length: COLS * ROWS }, (_, i) => {
  const c = i % COLS;
  const r = Math.floor(i / COLS);
  const delay = c * 0.055 + Math.sin(r * 1.7 + c * 0.35) * 0.18;
  return delay.toFixed(3);
});

/** Boot screen: a neuron-like matrix pulsing in a travelling wave while the weights stream in. */
export default function Loader({ progress, lines, error, ready, onGone }: Props) {
  const [leaving, setLeaving] = useState(false);
  const goneRef = useRef(onGone);
  goneRef.current = onGone;

  useEffect(() => {
    if (!ready) return;
    const t = setTimeout(() => setLeaving(true), 250);
    // fallback when transitions are disabled (prefers-reduced-motion) and transitionend never fires
    const gone = setTimeout(() => goneRef.current(), 1200);
    return () => {
      clearTimeout(t);
      clearTimeout(gone);
    };
  }, [ready]);

  const pct = Math.round((ready ? 1 : progress * 0.92) * 100);
  const last = lines.slice(-3);

  return (
    <div
      className={`loader ${leaving ? "out" : ""}`}
      aria-busy={!ready}
      aria-live="polite"
      onTransitionEnd={(e) => {
        if (leaving && e.target === e.currentTarget) goneRef.current();
      }}
    >
      <div className="loader-inner">
        <div className="loader-head">
          <span className="brand">TOKENVIEWER</span>
          <span className="mono loader-pct">{String(pct).padStart(3, "0")}%</span>
        </div>

        <div className="matrix" aria-hidden="true" style={{ gridTemplateColumns: `repeat(${COLS}, 1fr)` }}>
          {dots.map((d, i) => (
            <span key={i} style={{ animationDelay: `${d}s` }} />
          ))}
        </div>

        <div className="loader-bar">
          <div style={{ transform: `scaleX(${pct / 100})` }} />
        </div>

        <div className="loader-log mono">
          {error ? (
            <div className="signal">error · {error}</div>
          ) : (
            last.map((l, i) => (
              <div key={lines.length - last.length + i} className={i === last.length - 1 ? "" : "dim"}>
                <span className="dim">{String(lines.length - last.length + i).padStart(2, "0")}</span> {l}
              </div>
            ))
          )}
          {ready && !error && (
            <div>
              <span className="dim">{String(lines.length).padStart(2, "0")}</span> ready
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

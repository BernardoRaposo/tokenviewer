"use client";

import { useEffect, useRef, useState } from "react";
import type { Step } from "./Viewer";
import { show } from "@/lib/text";
import { tokenRgb, type Palette } from "@/lib/accent";

type Props = {
  steps: Step[];
  index: number;
  layer: number;
  head: number;
  texts: string[];
  palette: Palette;
  onHead: (layer: number, head: number) => void;
  onSelect: (index: number) => void;
};

/** Paint a causal attention matrix (row = query, col = key) for one head into a canvas. */
function paint(
  canvas: HTMLCanvasElement,
  steps: Step[],
  layer: number,
  head: number,
  index: number,
  palette: Palette,
  hover = -1,
) {
  const n = steps.length;
  const size = canvas.clientWidth;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  if (canvas.width !== Math.round(size * dpr)) {
    canvas.width = Math.round(size * dpr);
    canvas.height = Math.round(size * dpr);
  }
  const ctx = canvas.getContext("2d")!;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (n === 0) return;
  const img = new ImageData(n, n);
  for (let r = 0; r < n; r++) {
    const row = steps[r].attentions[layer][head];
    const sel = r === index;
    for (let c = 0; c <= r; c++) {
      const v = Math.sqrt(row[c]);
      const o = (r * n + c) * 4;
      if (sel) {
        const accent = tokenRgb(palette, steps[c].id);
        img.data[o] = accent[0] + (255 - accent[0]) * v * 0.3;
        img.data[o + 1] = accent[1] + (255 - accent[1]) * v * 0.3;
        img.data[o + 2] = accent[2] + (255 - accent[2]) * v * 0.3;
        img.data[o + 3] = 60 + 195 * v;
      } else {
        img.data[o] = img.data[o + 1] = img.data[o + 2] = 255;
        img.data[o + 3] = 14 + 241 * v * (r === hover ? 1 : 0.85);
      }
    }
  }
  const off = document.createElement("canvas");
  off.width = n;
  off.height = n;
  off.getContext("2d")!.putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(off, 0, 0, canvas.width, canvas.height);
}

function Mini(props: {
  steps: Step[];
  layer: number;
  head: number;
  index: number;
  palette: Palette;
  active: boolean;
  onClick: () => void;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const { steps, layer, head, index, palette } = props;
  useEffect(() => {
    if (ref.current) paint(ref.current, steps, layer, head, index, palette);
  }, [steps, layer, head, index, palette]);
  return (
    <button className={`mini ${props.active ? "on" : ""}`} onClick={props.onClick} aria-label={`Layer ${layer} head ${head}`}>
      <canvas ref={ref} />
      <span>
        L{layer}·H{head}
      </span>
    </button>
  );
}

export default function Attention({ steps, index, layer, head, texts, palette, onHead, onSelect }: Props) {
  const bigRef = useRef<HTMLCanvasElement>(null);
  const [hover, setHover] = useState<{ r: number; c: number } | null>(null);
  const n = steps.length;

  useEffect(() => {
    if (bigRef.current) paint(bigRef.current, steps, layer, head, index, palette, hover?.r ?? -1);
  }, [steps, layer, head, index, palette, hover]);

  const cellAt = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const row = Math.floor(((e.clientY - r.top) / r.height) * n);
    const col = Math.floor(((e.clientX - r.left) / r.width) * n);
    if (row < 0 || row >= n || col < 0 || col >= n) return null;
    return { r: row, c: col };
  };

  const hoverWeight = hover && hover.c <= hover.r ? steps[hover.r]?.attentions[layer][head][hover.c] : null;

  return (
    <div className="panel attention">
      <div className="panel-head">
        <span className="label">Attention</span>
        <span className="dim mono">
          layer {layer} · head {head}
        </span>
      </div>
      <div className="attn-body">
        <div className="heads">
          {[0, 1, 2, 3].map((l) =>
            [0, 1, 2, 3].map((h) => (
              <Mini
                key={`${l}-${h}`}
                steps={steps}
                layer={l}
                head={h}
                index={index}
                palette={palette}
                active={l === layer && h === head}
                onClick={() => onHead(l, h)}
              />
            )),
          )}
        </div>
        <div className="big">
          <canvas
            ref={bigRef}
            onPointerMove={(e) => setHover(cellAt(e))}
            onPointerLeave={() => setHover(null)}
            onClick={(e) => {
              const cell = cellAt(e as unknown as React.PointerEvent<HTMLCanvasElement>);
              if (cell) onSelect(cell.r);
            }}
          />
          <div className="big-read mono">
            {hover && hoverWeight != null ? (
              <>
                <span className="tok-inline">{show(texts[steps[hover.r].id])}</span>
                <span className="dim"> → </span>
                <span className="tok-inline">{show(texts[steps[hover.c].id])}</span>
                <span className="dim"> {(hoverWeight * 100).toFixed(1)}%</span>
              </>
            ) : (
              <span className="dim">row = token reading · column = token it looks at</span>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

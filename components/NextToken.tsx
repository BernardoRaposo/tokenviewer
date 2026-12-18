"use client";

import { useMemo } from "react";
import { show } from "@/lib/text";
import { tokenColor, type Palette } from "@/lib/accent";

type Props = {
  logits: Float32Array | null;
  probs: Float32Array | null;
  texts: string[];
  actual: number | null; // the token that really came next, when inspecting the past
  canForce: boolean;
  onForce: (id: number) => void;
  topK: number;
  palette: Palette;
};

const ROWS = 10;

export default function NextToken({ logits, probs, texts, actual, canForce, onForce, topK, palette }: Props) {
  const { rows, entropy, actualRank } = useMemo(() => {
    if (!logits || !probs) return { rows: [], entropy: 0, actualRank: -1 };
    const order = Array.from(logits, (_, i) => i).sort((a, b) => logits[b] - logits[a]);
    let H = 0;
    for (const p of probs) if (p > 0) H -= p * Math.log2(p);
    return {
      rows: order.slice(0, ROWS).map((id, rank) => ({ id, rank, p: probs[id] })),
      entropy: H,
      actualRank: actual === null ? -1 : order.indexOf(actual),
    };
  }, [logits, probs, actual]);

  return (
    <div className="panel next">
      <div className="panel-head">
        <span className="label">Next token</span>
        <span className="dim mono">
          entropy {entropy.toFixed(2)} bits · top-k {topK === 512 ? "off" : topK}
        </span>
      </div>
      <ol className="bars">
        {rows.map(({ id, rank, p }) => {
          const cut = rank >= topK;
          const isActual = id === actual;
          return (
            <li key={id} className={`${cut ? "cut" : ""} ${isActual ? "actual" : ""}`}>
              <button disabled={!canForce || cut} onClick={() => onForce(id)} title={canForce ? "Force this token next" : undefined}>
                <span className="rank">{String(rank + 1).padStart(2, "0")}</span>
                <span className="tok">{show(texts[id])}</span>
                <span className="track">
                  <span
                    className="fill"
                    style={{
                      transform: `scaleX(${p})`,
                      background: palette.spectrum ? tokenColor(palette, id) : undefined,
                    }}
                  />
                </span>
                <span className="pct">{cut ? "cut" : `${(p * 100).toFixed(1)}%`}</span>
              </button>
            </li>
          );
        })}
      </ol>
      <div className="next-foot dim">
        {actual !== null ? (
          <>
            actually came next: <span className="tok-inline">{show(texts[actual])}</span> · rank {actualRank + 1}
            {probs ? ` · ${(probs[actual] * 100).toFixed(1)}%` : ""}
          </>
        ) : canForce ? (
          <>click a candidate to force it as the next token</>
        ) : (
          <>&nbsp;</>
        )}
      </div>
    </div>
  );
}

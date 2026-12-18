"use client";

import { useEffect, useRef } from "react";
import type { Step } from "./Viewer";
import { show } from "@/lib/text";
import { tokenColor, type Palette } from "@/lib/accent";

type Props = {
  steps: Step[];
  texts: string[];
  index: number;
  live: boolean;
  running: boolean;
  attention: Float32Array | null;
  onSelect: (index: number) => void;
  palette: Palette;
};

export default function Stream({ steps, texts, index, live, running, attention, onSelect, palette }: Props) {
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (live && ref.current) ref.current.scrollTop = ref.current.scrollHeight;
  }, [steps.length, live]);

  const promptCount = steps.filter((s) => s.prompt).length;

  return (
    <div className="stream panel">
      <div className="panel-head">
        <span className="label">Token stream</span>
        <span className="dim">
          <i className="k-prompt" /> prompt {promptCount} <i className="k-gen" /> generated {steps.length - promptCount} ·
          highlight = attention from the selected token · click any token to inspect it
        </span>
      </div>
      <div className="chips" ref={ref}>
        {steps.map((s, i) => {
          const w = attention && i <= index ? attention[i] : 0;
          return (
            <button
              key={i}
              className={`chip ${s.prompt ? "p" : "g"} ${i === index ? "sel" : ""} ${i > index ? "future" : ""}`}
              style={
                {
                  "--w": Math.sqrt(w).toFixed(3),
                  color: palette.spectrum && !s.prompt && i !== index ? tokenColor(palette, s.id) : undefined,
                } as React.CSSProperties
              }
              onClick={() => onSelect(i)}
              title={`t=${i} · id ${s.id}${w ? ` · attention ${(w * 100).toFixed(1)}%` : ""}`}
            >
              {show(texts[s.id])}
            </button>
          );
        })}
        {live && running && <span className="caret" />}
      </div>
    </div>
  );
}

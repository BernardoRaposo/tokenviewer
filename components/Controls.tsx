"use client";

import { presets } from "@/lib/metrics";

export const TOP_K_STEPS = [1, 2, 3, 5, 10, 20, 40, 80, 160, 512];

type Props = {
  prompt: string;
  onPrompt: (v: string) => void;
  temperature: number;
  onTemperature: (v: number) => void;
  topKIndex: number;
  onTopKIndex: (v: number) => void;
  running: boolean;
  onToggle: () => void;
  onStep: () => void;
  onReset: () => void;
  used: number;
  block: number;
};

export default function Controls(p: Props) {
  const full = p.used >= p.block;
  const k = TOP_K_STEPS[p.topKIndex];
  return (
    <div className="controls">
      <div className="prompt-row">
        <label className="prompt">
          <span className="label">Prompt</span>
          <input
            type="text"
            value={p.prompt}
            maxLength={300}
            spellCheck={false}
            onChange={(e) => p.onPrompt(e.target.value)}
            placeholder="Type something Tolkien might write…"
          />
        </label>
        <div className="presets">
          {presets.map((preset) => (
            <button key={preset} className={preset === p.prompt ? "on" : ""} onClick={() => p.onPrompt(preset)}>
              {preset}
            </button>
          ))}
        </div>
      </div>

      <div className="control-row">
        <label className="slider">
          <span className="label">Temperature</span>
          <input
            type="range"
            min={0.1}
            max={2}
            step={0.05}
            value={p.temperature}
            onChange={(e) => p.onTemperature(Number(e.target.value))}
          />
          <span className="mono val">{p.temperature.toFixed(2)}</span>
        </label>
        <label className="slider">
          <span className="label">Top-k</span>
          <input
            type="range"
            min={0}
            max={TOP_K_STEPS.length - 1}
            step={1}
            value={p.topKIndex}
            onChange={(e) => p.onTopKIndex(Number(e.target.value))}
          />
          <span className="mono val">{k === 512 ? "off" : k}</span>
        </label>

        <div className="buttons">
          <button onClick={p.onStep} disabled={full || p.used === 0}>
            Next token <kbd>N</kbd>
          </button>
          <button className="primary" onClick={p.onToggle} disabled={!p.running && (full || p.used === 0)}>
            {p.running ? "Pause" : "Auto-generate"} <kbd>Space</kbd>
          </button>
          <button onClick={p.onReset}>
            Reset <kbd>R</kbd>
          </button>
        </div>

        <div className="ctx">
          <span className="label">Context</span>
          <div className="ctx-bar">
            <div style={{ transform: `scaleX(${p.used / p.block})` }} />
          </div>
          <span className={`mono val ${full ? "signal" : ""}`}>
            {p.used}/{p.block}
          </span>
        </div>
      </div>
    </div>
  );
}

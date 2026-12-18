"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { GPTModel, Tokenizer, distribution, sample, type Manifest, type Session, type StepResult } from "@/lib/model";
import { pca3 } from "@/lib/pca";
import { presets } from "@/lib/metrics";
import { ACCENTS, rgb, huesFromPoints, type Palette } from "@/lib/accent";
import Field from "./Field";
import Neurons from "./Neurons";
import NextToken from "./NextToken";
import Attention from "./Attention";
import Stream from "./Stream";
import Controls, { TOP_K_STEPS } from "./Controls";
import Loader from "./Loader";

export type Step = StepResult & { id: number; prompt: boolean };

type Engine = {
  model: GPTModel;
  tokenizer: Tokenizer;
  points: Float32Array;
  texts: string[];
  counts: number[]; // how often each token occurs in train.bin
  hues: Float32Array; // per-token hue for spectrum mode
};

const TICK_MS = 120;
const AUTOPLAY_TOKENS = 36;

function useEngine() {
  const [engine, setEngine] = useState<Engine | null>(null);
  const [progress, setProgress] = useState(0);
  const [boot, setBoot] = useState<string[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    const say = (line: string) => !cancelled && setBoot((b) => [...b, line]);
    (async () => {
      say("fetch manifest.json");
      const manifest: Manifest = await fetch("/model/manifest.json").then((r) => r.json());
      const total = Object.values(manifest.tensors).reduce((s, t) => s + t.length * 4, 0);
      say(`fetch weights.bin · ${(total / 1e6).toFixed(2)} MB float32`);

      const res = await fetch("/model/weights.bin");
      let bytes: Uint8Array;
      if (res.body) {
        bytes = new Uint8Array(total);
        const reader = res.body.getReader();
        let offset = 0;
        for (;;) {
          const { done, value } = await reader.read();
          if (done) break;
          bytes.set(value.subarray(0, Math.max(0, total - offset)), offset);
          offset += value.length;
          if (!cancelled) setProgress(Math.min(1, offset / total));
        }
      } else {
        bytes = new Uint8Array(await res.arrayBuffer());
      }
      const weights = new Float32Array(bytes.buffer, bytes.byteOffset, total / 4);

      const tokenizer = new Tokenizer(manifest);
      say(`tokenizer · ${manifest.merges.length} BPE merges → ${manifest.vocab.length} tokens`);
      const model = new GPTModel(manifest, weights);
      say(`model · ${manifest.config.n_layer} layers × ${manifest.config.n_head} heads · d${manifest.config.n_embd}`);
      const counts: number[] = await fetch("/model/token_counts.json").then((r) => r.json());
      const seen = counts.map((c) => c > 0);
      const points = pca3(model.tensor("lm_head.weight"), manifest.config.vocab_size, manifest.config.n_embd, seen);
      say(`project ${seen.filter(Boolean).length} trained output vectors → 3D (PCA)`);
      const texts = Array.from({ length: manifest.config.vocab_size }, (_, i) => tokenizer.tokenText(i));
      if (!cancelled) setEngine({ model, tokenizer, points, texts, counts, hues: huesFromPoints(points) });
    })().catch((e) => !cancelled && setError(String(e)));
    return () => {
      cancelled = true;
    };
  }, []);

  return { engine, progress, boot, error };
}

export default function Viewer() {
  const { engine, progress, boot, error } = useEngine();
  const block = engine?.model.config.block_size ?? 128;

  const [prompt, setPrompt] = useState(presets[0]);
  const [resetNonce, setResetNonce] = useState(0);
  const [steps, setSteps] = useState<Step[]>([]);
  const [selected, setSelected] = useState<number | null>(null); // null = follow the newest token
  const [layer, setLayer] = useState(0);
  const [head, setHead] = useState(0);
  const [temperature, setTemperature] = useState(0.8);
  const [topKIndex, setTopKIndex] = useState(6); // 40
  const [running, setRunning] = useState(false);
  const [pulse, setPulse] = useState<{ id: number; t: number } | null>(null);

  const [accentIndex, setAccentIndex] = useState(0);
  const accent = ACCENTS[accentIndex];

  useEffect(() => {
    const saved = ACCENTS.findIndex((a) => a.name === localStorage.getItem("tv-accent"));
    if (saved >= 0) setAccentIndex(saved);
  }, []);
  useEffect(() => {
    document.documentElement.style.setProperty("--signal", `rgb(${rgb(accent)})`);
    document.documentElement.classList.toggle("spectrum", !!accent.spectrum);
    localStorage.setItem("tv-accent", accent.name);
  }, [accent]);

  const hues = engine?.hues;
  const palette: Palette = useMemo(
    () => ({ spectrum: !!accent.spectrum, accent: accent.rgb, hues: hues ?? new Float32Array(0) }),
    [accent, hues],
  );

  const topK = TOP_K_STEPS[topKIndex];
  const sessionRef = useRef<Session | null>(null);
  const stepsRef = useRef<Step[]>([]);
  const paramsRef = useRef({ temperature, topK });
  paramsRef.current = { temperature, topK };
  const stopAtRef = useRef<number>(Infinity);
  const autoplayed = useRef(false);

  // the loader stays up for a beat even on a warm cache, then fades out
  const [minElapsed, setMinElapsed] = useState(false);
  const [loaderGone, setLoaderGone] = useState(false);
  useEffect(() => {
    const t = setTimeout(() => setMinElapsed(true), 1400);
    return () => clearTimeout(t);
  }, []);
  const ready = !!engine && minElapsed;
  useEffect(() => {
    document.documentElement.classList.toggle("loading", !loaderGone);
  }, [loaderGone]);

  // Prefill: run the prompt through the model, token by token (autoplay waits for the loader).
  useEffect(() => {
    if (!engine || !ready) return;
    const timer = setTimeout(() => {
      const { model, tokenizer } = engine;
      const ids = tokenizer.encode(prompt).slice(0, model.config.block_size - 1);
      const session = model.createSession();
      const out: Step[] = ids.map((id) => ({ ...model.step(session, id), id, prompt: true }));
      sessionRef.current = session;
      stepsRef.current = out;
      setSteps(out);
      setSelected(null);
      if (!autoplayed.current && out.length > 0) {
        autoplayed.current = true;
        stopAtRef.current = out.length + AUTOPLAY_TOKENS;
        setRunning(true);
      } else {
        setRunning(false);
      }
    }, 180);
    return () => clearTimeout(timer);
  }, [engine, ready, prompt, resetNonce]);

  const append = useCallback(
    (forced?: number) => {
      const current = stepsRef.current;
      const session = sessionRef.current;
      if (!engine || !session || current.length === 0 || current.length >= block) return false;
      const { temperature, topK } = paramsRef.current;
      const id = forced ?? sample(distribution(current[current.length - 1].logits, temperature, topK));
      const result = engine.model.step(session, id);
      const next = [...current, { ...result, id, prompt: false }];
      stepsRef.current = next;
      setSteps(next);
      setPulse({ id, t: performance.now() });
      return next.length < block;
    },
    [engine, block],
  );

  useEffect(() => {
    if (!running) return;
    const interval = setInterval(() => {
      const more = append();
      if (!more || stepsRef.current.length >= stopAtRef.current) {
        stopAtRef.current = Infinity;
        setRunning(false);
      }
    }, TICK_MS);
    return () => clearInterval(interval);
  }, [running, append]);

  const toggleRun = useCallback(() => {
    if (running) return setRunning(false);
    if (stepsRef.current.length === 0 || stepsRef.current.length >= block) return;
    stopAtRef.current = Infinity;
    setSelected(null);
    setRunning(true);
  }, [running, block]);

  const stepOnce = useCallback(() => {
    setRunning(false);
    setSelected(null);
    append();
  }, [append]);

  const force = useCallback(
    (id: number) => {
      setRunning(false);
      setSelected(null);
      append(id);
    },
    [append],
  );

  const reset = useCallback(() => {
    setRunning(false);
    setResetNonce((n) => n + 1);
  }, []);

  const index = steps.length === 0 ? -1 : Math.min(selected ?? steps.length - 1, steps.length - 1);
  const live = selected === null;
  const current = index >= 0 ? steps[index] : null;

  // keyboard: space run/pause · n next · ←/→ move · esc live · r reset
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement;
      if (target.tagName === "INPUT" && (target as HTMLInputElement).type === "text") return;
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.key === " ") {
        e.preventDefault();
        toggleRun();
      } else if (e.key === "n" || e.key === "N") stepOnce();
      else if (e.key === "Escape") setSelected(null);
      else if (e.key === "r" || e.key === "R") reset();
      else if (e.key === "ArrowLeft" && index > 0) {
        e.preventDefault();
        setRunning(false);
        setSelected(index - 1);
      } else if (e.key === "ArrowRight" && index >= 0) {
        e.preventDefault();
        setSelected(index + 1 >= steps.length ? null : index + 1);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [toggleRun, stepOnce, reset, index, steps.length]);

  const probs = useMemo(
    () => (current ? distribution(current.logits, temperature, topK) : null),
    [current, temperature, topK],
  );

  // the "thought point" of every position: probability-weighted centroid of its next-token candidates
  const trail = useMemo(() => {
    if (!engine) return new Float32Array(0);
    const out = new Float32Array(steps.length * 3);
    steps.forEach((s, i) => {
      const p = distribution(s.logits, temperature, topK);
      let x = 0, y = 0, z = 0;
      for (let id = 0; id < p.length; id++) {
        if (p[id] === 0) continue;
        x += p[id] * engine.points[id * 3];
        y += p[id] * engine.points[id * 3 + 1];
        z += p[id] * engine.points[id * 3 + 2];
      }
      out.set([x, y, z], i * 3);
    });
    return out;
  }, [engine, steps, temperature, topK]);

  const attentionRow = current ? current.attentions[layer][head] : null;

  const attended = useMemo(() => {
    const out = new Float32Array(engine?.texts.length ?? 512);
    if (attentionRow) attentionRow.forEach((w, t) => (out[steps[t].id] += w));
    return out;
  }, [attentionRow, steps, engine]);

  // Loader is always the first child, so it keeps its state while the viewer mounts underneath.
  const loader = loaderGone ? null : (
    <Loader progress={progress} lines={boot} error={error} ready={ready} onGone={() => setLoaderGone(true)} />
  );

  if (!engine) {
    return (
      <>
        {loader}
        <section className="viewer" />
      </>
    );
  }

  const actualNext = index >= 0 && index + 1 < steps.length ? steps[index + 1].id : null;

  return (
    <>
    {loader}
    <section className="viewer">
      <header className="topbar">
        <div className="brand">TOKENVIEWER</div>
        <div className="spec">
          <span>GPT</span>
          <span>936K params</span>
          <span>4 layers</span>
          <span>4 heads</span>
          <span>d128</span>
          <span>ctx 128</span>
          <span>trained on The Lord of the Rings</span>
        </div>
        <div className="accents" role="radiogroup" aria-label="Accent colour">
          {ACCENTS.map((a, i) => (
            <button
              key={a.name}
              role="radio"
              aria-checked={i === accentIndex}
              title={a.name}
              className={i === accentIndex ? "on" : ""}
              style={{ background: a.spectrum ? "conic-gradient(from 0deg, #ff3b3b, #ffd23b, #3bff6a, #3bd8ff, #6a3bff, #ff3bd2, #ff3b3b)" : `rgb(${rgb(a)})` }}
              onClick={() => setAccentIndex(i)}
            />
          ))}
          <span className="mono dim">{accent.name}</span>
        </div>
        <a className="toplink" href="#build">
          How it was built ↓
        </a>
      </header>

      <div className="stage">
        <div className="stage-main">
          <div className="field-wrap">
            <Field
              points={engine.points}
              texts={engine.texts}
              counts={engine.counts}
              probs={probs}
              trail={trail}
              trailIndex={index}
              attended={attended}
              pulse={pulse}
              palette={palette}
            />
            <div className="overlay tl">
              <div className="label">Vocabulary space</div>
              <div className="dim">512 output vectors · PCA → 3D · size = frequency · drag to rotate</div>
            </div>
            <div className="overlay tr">
              <div className="label">
                {running ? <span className="live-dot" /> : null}
                {live ? (running ? "generating" : "live") : "inspecting"}
              </div>
              <div className="mono">
                t = {index} <span className="dim">/ {steps.length}</span>
              </div>
            </div>
            <div className="overlay bl legend">
              <span>
                <i className="k-signal" /> next-token candidates
              </span>
              <span>
                <i className="k-white" /> tokens being attended to
              </span>
              <span>
                <i className="k-trail" /> thought trajectory
              </span>
            </div>
          </div>
          <Neurons neurons={current?.neurons ?? null} palette={palette} />
        </div>

        <aside className="stage-side">
          <NextToken
            logits={current?.logits ?? null}
            probs={probs}
            texts={engine.texts}
            actual={actualNext}
            canForce={live && steps.length < block && steps.length > 0}
            onForce={force}
            topK={topK}
            palette={palette}
          />
          <Attention
            steps={steps}
            index={index}
            layer={layer}
            head={head}
            texts={engine.texts}
            palette={palette}
            onHead={(l, h) => {
              setLayer(l);
              setHead(h);
            }}
            onSelect={(i) => {
              setRunning(false);
              setSelected(i);
            }}
          />
        </aside>
      </div>

      <Stream
        steps={steps}
        texts={engine.texts}
        index={index}
        live={live}
        running={running}
        attention={attentionRow}
        palette={palette}
        onSelect={(i) => {
          setRunning(false);
          setSelected(i === steps.length - 1 ? null : i);
        }}
      />

      <Controls
        prompt={prompt}
        onPrompt={setPrompt}
        temperature={temperature}
        onTemperature={setTemperature}
        topKIndex={topKIndex}
        onTopKIndex={setTopKIndex}
        running={running}
        onToggle={toggleRun}
        onStep={stepOnce}
        onReset={reset}
        used={steps.length}
        block={block}
      />
    </section>
    </>
  );
}

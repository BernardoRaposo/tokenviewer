// Social card, rendered at build time from the real model: the PCA cloud of its 512 output
// vectors, and its actual next-token candidates for PROMPT.
import { ImageResponse } from "next/og";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { GPTModel, Tokenizer, distribution, ranked, type Manifest } from "./model";
import { pca3 } from "./pca";
import { show } from "./text";

export const ogSize = { width: 1200, height: 630 };
export const ogAlt = "TokenViewer: a cloud of 512 token vectors from a tiny GPT, with its next-token candidates highlighted";

const ICE = "#7cc4ff";
// trailing space: BPE chunks end in a space, so the model then predicts a whole word
const PROMPT = "The Ring ";

async function loadCloud() {
  const dir = join(process.cwd(), "public", "model");
  const manifest: Manifest = JSON.parse(await readFile(join(dir, "manifest.json"), "utf8"));
  const buf = await readFile(join(dir, "weights.bin"));
  const weights = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
  const counts: number[] = JSON.parse(await readFile(join(dir, "token_counts.json"), "utf8"));

  const model = new GPTModel(manifest, weights);
  const tokenizer = new Tokenizer(manifest);
  const { vocab_size, n_embd } = manifest.config;
  const points = pca3(model.tensor("lm_head.weight"), vocab_size, n_embd, counts.map((c) => c > 0));

  const session = model.createSession();
  let logits: Float32Array = new Float32Array(vocab_size);
  for (const id of tokenizer.encode(PROMPT)) logits = model.step(session, id).logits;
  const probs = distribution(logits, 0.8, 40);
  const top = ranked(probs, 8);

  let cx = 0, cy = 0, cz = 0;
  probs.forEach((p, i) => {
    cx += p * points[i * 3];
    cy += p * points[i * 3 + 1];
    cz += p * points[i * 3 + 2];
  });

  return { points, counts, top, thought: [cx, cy, cz] as const, tokenizer };
}

export async function renderOg() {
  const { points, counts, top, thought, tokenizer } = await loadCloud();
  const W = 620, H = 630, R = 250;
  const yaw = 0.7, pitch = -0.32, F = 3.2;
  const ca = Math.cos(yaw), sa = Math.sin(yaw), cb = Math.cos(pitch), sb = Math.sin(pitch);
  const project = (x: number, y: number, z: number) => {
    const x1 = x * ca + z * sa;
    const z1 = -x * sa + z * ca;
    const y2 = y * cb - z1 * sb;
    const z2 = y * sb + z1 * cb;
    const s = F / (F + z2);
    return { x: W / 2 + x1 * R * s, y: H / 2 + y2 * R * s, s, d: (1 - z2) / 2 };
  };
  const maxLog = Math.log10(Math.max(...counts) + 1);
  const n = points.length / 3;
  const raw = Array.from({ length: n }, (_, i) => ({
    i,
    ...project(points[i * 3], points[i * 3 + 1], points[i * 3 + 2]),
    f: counts[i] === 0 ? 0 : Math.log10(counts[i] + 1) / maxLog,
  }));
  const rawT = project(...thought);

  // fit the trained tokens' bounding box into the panel
  const seen = raw.filter((p) => p.f > 0);
  const minX = Math.min(...seen.map((p) => p.x)), maxX = Math.max(...seen.map((p) => p.x));
  const minY = Math.min(...seen.map((p) => p.y)), maxY = Math.max(...seen.map((p) => p.y));
  const PAD = 56;
  const k = Math.min((W - PAD * 2) / (maxX - minX), (H - PAD * 2) / (maxY - minY));
  const fit = <T extends { x: number; y: number }>(p: T): T => ({
    ...p,
    x: W / 2 + (p.x - (minX + maxX) / 2) * k,
    y: H / 2 + (p.y - (minY + maxY) / 2) * k,
  });
  const dots = raw.map(fit);
  const t = fit(rawT);

  return new ImageResponse(
    (
      <div style={{ width: "100%", height: "100%", display: "flex", background: "#000", color: "#ededed" }}>
        <div
          style={{
            width: 580,
            display: "flex",
            flexDirection: "column",
            justifyContent: "space-between",
            padding: "64px 0 64px 72px",
          }}
        >
          <div style={{ display: "flex", fontSize: 20, letterSpacing: 6, fontWeight: 600 }}>TOKENVIEWER</div>
          <div style={{ display: "flex", flexDirection: "column" }}>
            <div style={{ fontSize: 68, lineHeight: 1.05, letterSpacing: -2, fontWeight: 500 }}>
              Watch a tiny GPT think.
            </div>
            <div style={{ marginTop: 28, fontSize: 24, lineHeight: 1.45, color: "#8a8a8a" }}>
              A 936K-parameter transformer trained from scratch on The Lord of the Rings, running live in your browser.
            </div>
          </div>
          <div style={{ display: "flex", gap: 22, fontSize: 18, color: "#8a8a8a" }}>
            <span>4 layers</span>
            <span>4 heads</span>
            <span>512 tokens</span>
            <span style={{ color: ICE }}>no server</span>
          </div>
        </div>

        <div style={{ width: W, height: H, display: "flex", position: "relative" }}>
          <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`}>
            {dots.map((p) => {
              const r = (p.f === 0 ? 0.8 : 1 + 1.6 * p.f) * p.s;
              const a = p.f === 0 ? 0.08 : 0.15 + 0.45 * p.d;
              return <circle key={p.i} cx={p.x} cy={p.y} r={r} fill="#fff" opacity={a} />;
            })}
            {top.map(({ id, prob }) => {
              const p = dots[id];
              return (
                <line
                  key={`l${id}`}
                  x1={t.x}
                  y1={t.y}
                  x2={p.x}
                  y2={p.y}
                  stroke={ICE}
                  strokeWidth={1.5}
                  opacity={Math.min(0.9, 0.2 + prob * 2)}
                />
              );
            })}
            {top.map(({ id, prob }) => {
              const p = dots[id];
              return <circle key={`c${id}`} cx={p.x} cy={p.y} r={3 + 14 * Math.sqrt(prob)} fill={ICE} />;
            })}
            <circle cx={t.x} cy={t.y} r={14} fill="none" stroke="#fff" strokeOpacity={0.5} />
            <circle cx={t.x} cy={t.y} r={5} fill="#fff" />
          </svg>
          {top.slice(0, 1).map(({ id, prob }) => {
            const p = dots[id];
            return (
              <div
                key={`t${id}`}
                style={{
                  position: "absolute",
                  left: p.x + 10 + 14 * Math.sqrt(prob),
                  top: p.y - 44,
                  display: "flex",
                  fontSize: 18,
                  color: ICE,
                  background: "rgba(0,0,0,0.7)",
                  padding: "0 4px",
                }}
              >
                {`next: "${show(tokenizer.tokenText(id))}"  ${(prob * 100).toFixed(0)}%`}
              </div>
            );
          })}
        </div>
      </div>
    ),
    ogSize,
  );
}

import { corpus, tokenizer, model, training, hardware, references } from "@/lib/metrics";

const fmt = (n: number) => n.toLocaleString("en-US");

function LossChart() {
  const W = 560, H = 250, L = 36, Rm = 92, T = 26, B = 28;
  const x = (step: number) => L + (step / training.steps) * (W - L - Rm);
  const y = (loss: number) => T + ((6.5 - loss) / (6.5 - 2)) * (H - T - B);
  const path = (key: "train" | "val") =>
    training.log.map((p, i) => `${i ? "L" : "M"}${x(p.step).toFixed(1)},${y(p[key]).toFixed(1)}`).join(" ");
  const last = training.log[training.log.length - 1];
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="loss" role="img" aria-label={`Training and validation loss over ${training.steps} steps`}>
      {[3, 4, 5, 6].map((v) => (
        <g key={v}>
          <line x1={L} x2={W - Rm} y1={y(v)} y2={y(v)} className="grid" />
          <text x={L - 8} y={y(v)} className="tick" textAnchor="end" dominantBaseline="middle">
            {v}
          </text>
        </g>
      ))}
      {training.log
        .filter((p) => p.step % 1000 === 0)
        .map((p) => (
          <text key={p.step} x={x(p.step)} y={H - 8} className="tick" textAnchor="middle">
            {p.step}
          </text>
        ))}
      <line x1={x(training.bestStep)} x2={x(training.bestStep)} y1={T} y2={H - B} className="best" />
      <text x={x(training.bestStep)} y={T - 4} className="tick" textAnchor="middle">
        kept · step {training.bestStep}
      </text>
      <path d={path("train")} className="l-train" />
      <path d={path("val")} className="l-val" />
      {training.log.map((p) => (
        <g key={p.step}>
          <circle cx={x(p.step)} cy={y(p.train)} r={2} className="d-train" />
          <circle cx={x(p.step)} cy={y(p.val)} r={2} className="d-val" />
        </g>
      ))}
      <text x={x(last.step) + 10} y={y(last.val)} className="end end-val" dominantBaseline="middle">
        val {last.val.toFixed(2)}
      </text>
      <text x={x(last.step) + 10} y={y(last.train)} className="end end-train" dominantBaseline="middle">
        train {last.train.toFixed(2)}
      </text>
    </svg>
  );
}

const stages = [
  {
    n: "01",
    title: "Corpus",
    body: "The Lord of the Rings as a single plain-text file. This is everything the model has ever read.",
    metric: `${(corpus.bytes / 1e6).toFixed(2)} MB`,
    sub: `${fmt(corpus.bytes)} bytes of UTF-8`,
  },
  {
    n: "02",
    title: "Tokenizer",
    body: `Byte-level BPE written from scratch in Python. Starting from the 256 raw bytes, it learns ${tokenizer.merges} merges of the most frequent adjacent pairs.`,
    metric: `${tokenizer.vocab} tokens`,
    sub: `${fmt(tokenizer.totalTokens)} tokens · ${(corpus.bytes / tokenizer.totalTokens).toFixed(2)} bytes/token · 90/10 split`,
  },
  {
    n: "03",
    title: "Model",
    body: `A decoder-only transformer in PyTorch: token and position embeddings, ${model.layers} pre-LayerNorm blocks (causal self-attention with ${model.heads} heads, then a ReLU MLP), a final LayerNorm and a linear head over the vocabulary.`,
    metric: `${fmt(model.params)} params`,
    sub: `${model.layers} layers · ${model.heads} heads · d=${model.embd} · context ${model.context}`,
  },
  {
    n: "04",
    title: "Training",
    body: `AdamW (β 0.9 / 0.95, weight decay ${training.weightDecay}), cosine learning rate ${training.lr} after ${training.warmup} warmup steps, dropout ${training.dropout}, gradient clipping at 1.0. Each step sees ${training.batch} sequences of ${training.block} tokens.`,
    metric: `${fmt(training.steps)} steps`,
    sub: `${Math.floor(training.seconds / 3600)} h ${Math.round((training.seconds % 3600) / 60)} min · ${(training.steps * training.batch * training.block / 1e6).toFixed(1)}M tokens seen · ≈${((training.steps * training.batch * training.block) / tokenizer.trainTokens).toFixed(1)} epochs`,
  },
  {
    n: "05",
    title: "Result",
    body: `Validation loss fell from ${training.log[0].val.toFixed(2)} (a uniform guess over 512 tokens is ln 512 ≈ 6.24) to ${training.bestVal.toFixed(2)} at step ${fmt(training.bestStep)}, the checkpoint that runs here. After that, training loss kept falling while validation stalled: the model was starting to memorise. It has learned spelling, punctuation, dialogue and names; it has not learned to make sense.`,
    metric: `${training.bestVal.toFixed(2)} val loss`,
    sub: `perplexity ≈ ${Math.exp(training.bestVal).toFixed(0)} vs 512 at random`,
  },
  {
    n: "06",
    title: "Inference",
    body: "The checkpoint was exported to one float32 blob. The forward pass you're watching is about 200 lines of hand-written TypeScript: matrix–vector products, LayerNorm, softmax and a KV cache. There are no ML libraries and no server.",
    metric: `${(model.weightsBytes / 1e6).toFixed(2)} MB`,
    sub: `${model.tensors} tensors · runs in this tab`,
  },
];

export default function Build() {
  return (
    <section id="build" className="build">
      <div className="build-inner">
        <div className="section-head">
          <span className="label">What you&apos;re looking at</span>
        </div>
        <div className="explain">
          <div>
            <h3>Vocabulary space</h3>
            <p>
              Each dot is one of the 512 tokens the model can say, placed by its output vector (PCA of the{" "}
              <code>lm_head</code> weights). Coloured threads point to the candidates for the next token, sized by probability.
              White threads come from the tokens the selected head is attending to. The white crosshair is the
              probability-weighted centre of the candidates. When the model is unsure it drifts toward the middle. The faint
              dust is the {tokenizer.unseen} tokens, mostly raw bytes, that never appear in the training text.
            </p>
          </div>
          <div>
            <h3>Attention</h3>
            <p>
              16 heads, each a causal matrix: row <em>t</em> shows how token <em>t</em> splits its attention over everything
              before it. Pick a head from the 4×4 grid. Its row for the selected token also tints the token stream and draws
              the white threads in the cloud.
            </p>
          </div>
          <div>
            <h3>Neurons</h3>
            <p>
              The 512 hidden units of each layer&apos;s MLP after ReLU, for the selected token. Dark units are silent; the
              brightest (top 1%) glow in the accent colour. Step through tokens with ← → and watch different units fire.
            </p>
          </div>
        </div>

        <div className="section-head">
          <span className="label">How it was built</span>
          <span className="dim">From raw text to a model in your browser. Every number below comes from the actual run.</span>
        </div>
        <ol className="stages">
          {stages.map((s) => (
            <li key={s.n}>
              <span className="mono dim">{s.n}</span>
              <div>
                <h3>{s.title}</h3>
                <p>{s.body}</p>
              </div>
              <div className="metric">
                <span className="mono big-num">{s.metric}</span>
                <span className="dim mono">{s.sub}</span>
              </div>
            </li>
          ))}
        </ol>

        <div className="chart-block">
          <div>
            <h3>Loss</h3>
            <p className="dim">
              Cross-entropy on held-out text, measured every 250 steps. The gap between train and validation is where the
              model starts memorising Tolkien instead of generalising.
            </p>
          </div>
          <LossChart />
        </div>

        <div className="credits">
          <div>
            <div className="section-head">
              <span className="label">Trained on</span>
            </div>
            <dl className="specs">
              {hardware.map((h) => (
                <div key={h.k}>
                  <dt className="mono dim">{h.k}</dt>
                  <dd className="mono">{h.v}</dd>
                </div>
              ))}
            </dl>
          </div>
          <div>
            <div className="section-head">
              <span className="label">References</span>
            </div>
            <ul className="refs">
              {references.map((r) => (
                <li key={r.href}>
                  <a href={r.href} target="_blank" rel="noopener noreferrer">
                    <span>{r.title}</span>
                    <span className="mono dim">{r.note} ↗</span>
                  </a>
                </li>
              ))}
            </ul>
          </div>
        </div>

        <footer className="foot mono dim">
          <span>tokenizer → nanoGPT → tokenviewer</span>
          <span>Built from scratch, from the tokenizer to the inference engine.</span>
          <a className="credit" href="https://bernardoraposo.online" target="_blank" rel="noopener">
            Built by Bernardo 👾
          </a>
        </footer>
      </div>
    </section>
  );
}

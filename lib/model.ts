// TokenViewer inference engine: a hand-written GPT forward pass.
// No ML libraries. Typed arrays, matvecs, and a KV cache.

export type Config = {
  vocab_size: number;
  block_size: number;
  n_embd: number;
  n_head: number;
  n_layer: number;
  [key: string]: number;
};

export type Manifest = {
  config: Config;
  step: number;
  val_loss: number;
  vocab: string[];
  merges: [number, number, number][];
  tensors: Record<string, { shape: number[]; offset: number; length: number }>;
};

export type Session = {
  position: number;
  keys: Float32Array[][][];
  values: Float32Array[][][];
};

export type StepResult = {
  logits: Float32Array;
  /** attentions[layer][head][t] — how much this token looks at position t */
  attentions: Float32Array[][];
  /** neurons[layer][i] — post-ReLU MLP activations (4 * n_embd per layer) */
  neurons: Float32Array[];
};

function base64ToBytes(b64: string): Uint8Array {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes;
}

export class Tokenizer {
  vocab: Uint8Array[];
  merges: Map<number, { newId: number; rank: number }>;
  private decoder = new TextDecoder();

  constructor(manifest: Manifest) {
    this.vocab = manifest.vocab.map(base64ToBytes);
    this.merges = new Map();
    manifest.merges.forEach(([a, b, newId], rank) => {
      this.merges.set(a * 100000 + b, { newId, rank });
    });
  }

  encodeChunk(bytes: Uint8Array): number[] {
    let ids = Array.from(bytes);
    while (ids.length >= 2) {
      let best: { newId: number; rank: number; a: number; b: number } | null = null;
      for (let i = 0; i < ids.length - 1; i++) {
        const m = this.merges.get(ids[i] * 100000 + ids[i + 1]);
        if (m && (best === null || m.rank < best.rank)) best = { ...m, a: ids[i], b: ids[i + 1] };
      }
      if (!best) break;
      const out: number[] = [];
      for (let i = 0; i < ids.length; ) {
        if (i < ids.length - 1 && ids[i] === best.a && ids[i + 1] === best.b) {
          out.push(best.newId);
          i += 2;
        } else {
          out.push(ids[i]);
          i += 1;
        }
      }
      ids = out;
    }
    return ids;
  }

  encode(text: string): number[] {
    const chunks = text.match(/\S+ ?|\s+/g) || [];
    const encoder = new TextEncoder();
    return chunks.flatMap((chunk) => this.encodeChunk(encoder.encode(chunk)));
  }

  decode(ids: number[]): string {
    const total = ids.reduce((sum, id) => sum + this.vocab[id].length, 0);
    const bytes = new Uint8Array(total);
    let offset = 0;
    for (const id of ids) {
      bytes.set(this.vocab[id], offset);
      offset += this.vocab[id].length;
    }
    return this.decoder.decode(bytes);
  }

  tokenText(id: number): string {
    return this.decoder.decode(this.vocab[id]);
  }
}

function matVec(weight: Float32Array, x: Float32Array, outSize: number, inSize: number): Float32Array {
  const out = new Float32Array(outSize);
  for (let j = 0; j < outSize; j++) {
    let sum = 0;
    const row = j * inSize;
    for (let i = 0; i < inSize; i++) sum += weight[row + i] * x[i];
    out[j] = sum;
  }
  return out;
}

function layerNorm(x: Float32Array, weight: Float32Array, bias: Float32Array): Float32Array {
  const n = x.length;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += x[i];
  mean /= n;
  let variance = 0;
  for (let i = 0; i < n; i++) variance += (x[i] - mean) ** 2;
  variance /= n;
  const inv = 1 / Math.sqrt(variance + 1e-5);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = (x[i] - mean) * inv * weight[i] + bias[i];
  return out;
}

function add(a: Float32Array, b: Float32Array): Float32Array {
  const out = new Float32Array(a.length);
  for (let i = 0; i < a.length; i++) out[i] = a[i] + b[i];
  return out;
}

export class GPTModel {
  config: Config;
  tensors: Record<string, Float32Array>;

  constructor(manifest: Manifest, weights: Float32Array) {
    this.config = manifest.config;
    this.tensors = {};
    for (const [name, meta] of Object.entries(manifest.tensors)) {
      this.tensors[name] = weights.subarray(meta.offset, meta.offset + meta.length);
    }
  }

  tensor(name: string): Float32Array {
    return this.tensors[name];
  }

  createSession(): Session {
    const { n_layer, n_head } = this.config;
    return {
      position: 0,
      keys: Array.from({ length: n_layer }, () => Array.from({ length: n_head }, () => [])),
      values: Array.from({ length: n_layer }, () => Array.from({ length: n_head }, () => [])),
    };
  }

  /** Process one token. Returns next-token logits, every head's attention row and MLP activations. */
  step(session: Session, tokenId: number): StepResult {
    const { n_embd, n_head, n_layer, vocab_size, block_size } = this.config;
    const headSize = n_embd / n_head;
    const pos = session.position;
    if (pos >= block_size) throw new Error(`context full (${block_size} tokens)`);

    let x = add(
      this.tensor("token_embedding.weight").subarray(tokenId * n_embd, (tokenId + 1) * n_embd),
      this.tensor("position_embedding.weight").subarray(pos * n_embd, (pos + 1) * n_embd),
    );

    const attentions: Float32Array[][] = [];
    const neurons: Float32Array[] = [];
    for (let layer = 0; layer < n_layer; layer++) {
      const p = `blocks.${layer}`;
      const h = layerNorm(x, this.tensor(`${p}.ln1.weight`), this.tensor(`${p}.ln1.bias`));
      const qkv = matVec(this.tensor(`${p}.attn.c_attn.weight`), h, 3 * n_embd, n_embd);
      const q = qkv.subarray(0, n_embd);
      const k = qkv.subarray(n_embd, 2 * n_embd);
      const v = qkv.subarray(2 * n_embd, 3 * n_embd);

      const layerAttention: Float32Array[] = [];
      const context = new Float32Array(n_embd);
      for (let head = 0; head < n_head; head++) {
        const start = head * headSize;
        session.keys[layer][head].push(k.slice(start, start + headSize));
        session.values[layer][head].push(v.slice(start, start + headSize));

        const keys = session.keys[layer][head];
        const scores = new Float32Array(keys.length);
        let max = -Infinity;
        for (let t = 0; t < keys.length; t++) {
          let dot = 0;
          for (let i = 0; i < headSize; i++) dot += q[start + i] * keys[t][i];
          scores[t] = dot / Math.sqrt(headSize);
          if (scores[t] > max) max = scores[t];
        }
        let sum = 0;
        for (let t = 0; t < scores.length; t++) {
          scores[t] = Math.exp(scores[t] - max);
          sum += scores[t];
        }
        for (let t = 0; t < scores.length; t++) scores[t] /= sum;
        layerAttention.push(scores);

        const values = session.values[layer][head];
        for (let t = 0; t < values.length; t++) {
          for (let i = 0; i < headSize; i++) context[start + i] += scores[t] * values[t][i];
        }
      }
      attentions.push(layerAttention);

      const attnOut = matVec(this.tensor(`${p}.attn.c_proj.weight`), context, n_embd, n_embd);
      x = add(x, attnOut);

      const h2 = layerNorm(x, this.tensor(`${p}.ln2.weight`), this.tensor(`${p}.ln2.bias`));
      const hidden = matVec(this.tensor(`${p}.ffwd.c_fc.weight`), h2, 4 * n_embd, n_embd);
      for (let i = 0; i < hidden.length; i++) hidden[i] = Math.max(0, hidden[i]);
      neurons.push(hidden);
      const ffOut = matVec(this.tensor(`${p}.ffwd.c_proj.weight`), hidden, n_embd, 4 * n_embd);
      x = add(x, ffOut);
    }

    const final = layerNorm(x, this.tensor("ln_f.weight"), this.tensor("ln_f.bias"));
    const logits = matVec(this.tensor("lm_head.weight"), final, vocab_size, n_embd);
    session.position += 1;
    return { logits, attentions, neurons };
  }
}

/** Softmax over logits at a temperature, keeping only the top-k (others get 0). */
export function distribution(logits: Float32Array, temperature: number, k: number): Float32Array {
  const n = logits.length;
  const t = Math.max(temperature, 1e-4);
  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => logits[b] - logits[a]);
  const keep = Math.max(1, Math.min(k, n));
  const max = logits[order[0]] / t;
  const probs = new Float32Array(n);
  let sum = 0;
  for (let r = 0; r < keep; r++) {
    const id = order[r];
    probs[id] = Math.exp(logits[id] / t - max);
    sum += probs[id];
  }
  for (let r = 0; r < keep; r++) probs[order[r]] /= sum;
  return probs;
}

export function sample(probs: Float32Array, rand = Math.random()): number {
  let acc = 0;
  for (let i = 0; i < probs.length; i++) {
    acc += probs[i];
    if (rand < acc) return i;
  }
  let best = 0;
  for (let i = 1; i < probs.length; i++) if (probs[i] > probs[best]) best = i;
  return best;
}

export function ranked(probs: Float32Array, n: number): { id: number; prob: number }[] {
  return Array.from(probs, (prob, id) => ({ id, prob }))
    .sort((a, b) => b.prob - a.prob)
    .slice(0, n);
}

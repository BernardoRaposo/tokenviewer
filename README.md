# TokenViewer

Watch a tiny GPT think. A 936K-parameter transformer, trained from scratch on *The Lord of the Rings*, runs token by token in the browser. It shows its attention, neurons and next-token probabilities live.

Part of a three-project pipeline:

```
../bpe-tokenizer   byte-level BPE (256 merges → 512 tokens), LOTR.txt → train.bin / val.bin
../nanoGPT         4-layer, 4-head, d128 GPT in PyTorch → checkpoint.pt → export_weights.py
./tokenviewer      this app: hand-written TypeScript forward pass + visualisation
```

## References

- *The Lord of the Rings*, J.R.R. Tolkien (HarperCollins ebook, 2010): the training text, [archive.org](https://archive.org/stream/tolkien-j.-the-lord-of-the-rings-harper-collins-ebooks-2010/Tolkien-J.-The-lord-of-the-rings-HarperCollins-ebooks-2010_djvu.txt). It is not included in this repository.
- [Andrej Karpathy on YouTube](https://www.youtube.com/@AndrejKarpathy): building a tokenizer and a GPT from scratch.

Trained on a Windows ARM64 laptop (Snapdragon X Plus, 10 cores, 16 GB RAM). PyTorch ran on the CPU only, with no GPU: 4,000 steps in 1 h 34 min.

## Run

```bash
npm install
npm run dev        # http://localhost:3000
npm run smoke      # sanity-check the inference engine in Node
```

## Deploy

Push to GitHub and import the repo in Vercel. No configuration or environment variables are needed. The page is fully static and inference runs client-side.

## Updating the model

After retraining in `../nanoGPT`:

```bash
cd ../nanoGPT
.venv/Scripts/python export_weights.py --checkpoint checkpoint.pt --out-dir ../tokenviewer/public/model
```

`public/model/token_counts.json` holds the frequency of each token in `train.bin`. It controls dot size, and it keeps unseen tokens out of the PCA fit. Regenerate it if the tokenizer changes. If the training run changes, update the numbers in `lib/metrics.ts`.

## Layout

| Path | What |
| --- | --- |
| `lib/model.ts` | Tokenizer + GPT forward pass with KV cache, sampling (temperature, top-k) |
| `lib/pca.ts` | 3D PCA of the `lm_head` vectors for the vocabulary cloud |
| `lib/metrics.ts` | Real numbers from the training run |
| `components/Field.tsx` | The 3D vocabulary-space canvas |
| `components/Attention.tsx` | 4×4 head selector + causal attention map |
| `components/Neurons.tsx` | 4 × 512 MLP activation raster |
| `components/NextToken.tsx` | Top-10 next-token distribution |

Keyboard: `Space` run/pause · `N` next token · `←/→` step through tokens · `Esc` back to live · `R` reset.

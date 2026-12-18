// Real numbers from the pipeline: LOTR.txt → bpe-tokenizer → nanoGPT/train_gpt.py → export_weights.py.

export const corpus = {
  name: "LOTR.txt",
  bytes: 3_197_142,
};

export const tokenizer = {
  merges: 256,
  vocab: 512,
  trainTokens: 1_395_341, // train.bin = 2,790,682 bytes of uint16
  valTokens: 155_038, // val.bin = 310,076 bytes of uint16
  unseen: 187, // tokens with zero occurrences in train.bin (public/model/token_counts.json)
  get totalTokens() {
    return this.trainTokens + this.valTokens;
  },
};

export const model = {
  params: 936_192,
  layers: 4,
  heads: 4,
  embd: 128,
  context: 128,
  mlp: 512,
  weightsBytes: 3_744_768,
  tensors: 37,
};

export const training = {
  steps: 4000,
  batch: 64,
  block: 128,
  lr: "1e-3 → 1e-4",
  warmup: 100,
  weightDecay: 0.1,
  dropout: 0.1,
  seconds: 5618,
  bestStep: 2750, // checkpoint.pt keeps the best val; that's what the browser runs
  bestVal: 3.2349,
  // nanoGPT/training_log.csv
  log: [
    { step: 0, train: 6.2557, val: 6.2615 },
    { step: 250, train: 3.4316, val: 4.2609 },
    { step: 500, train: 2.9651, val: 3.6829 },
    { step: 750, train: 2.7333, val: 3.5021 },
    { step: 1000, train: 2.6039, val: 3.5006 },
    { step: 1250, train: 2.5384, val: 3.483 },
    { step: 1500, train: 2.4585, val: 3.4494 },
    { step: 1750, train: 2.4503, val: 3.3774 },
    { step: 2000, train: 2.3783, val: 3.3211 },
    { step: 2250, train: 2.3629, val: 3.3324 },
    { step: 2500, train: 2.3414, val: 3.3105 },
    { step: 2750, train: 2.3019, val: 3.2349 },
    { step: 3000, train: 2.2657, val: 3.2658 },
    { step: 3250, train: 2.2614, val: 3.2607 },
    { step: 3500, train: 2.2518, val: 3.2916 },
    { step: 3750, train: 2.2269, val: 3.2622 },
    { step: 4000, train: 2.2159, val: 3.2454 },
  ],
};

// The machine the whole pipeline ran on. train_gpt.py never moves tensors to a GPU, so training was CPU-only.
export const hardware = [
  { k: "CPU", v: "Snapdragon X Plus X1P64100 · 10 cores @ 3.4 GHz" },
  { k: "Memory", v: "16 GB" },
  { k: "Architecture", v: "ARM64 · Windows laptop" },
  { k: "Accelerator", v: "none: PyTorch on CPU" },
];

export const references = [
  {
    title: "The Lord of the Rings — J.R.R. Tolkien (HarperCollins ebook, 2010)",
    note: "Training text",
    href: "https://archive.org/stream/tolkien-j.-the-lord-of-the-rings-harper-collins-ebooks-2010/Tolkien-J.-The-lord-of-the-rings-HarperCollins-ebooks-2010_djvu.txt",
  },
  {
    title: "Andrej Karpathy on YouTube",
    note: "Tokenizer and GPT from scratch",
    href: "https://www.youtube.com/@AndrejKarpathy",
  },
];

export const presets = [
  "Frodo looked at Sam and ",
  "Gandalf said ",
  "The Ring ",
  "In the morning the hobbits ",
  "Aragorn drew his sword ",
  "The road goes ever on ",
];

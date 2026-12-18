// Run: npm run smoke — sanity-checks the engine against the exported weights.
import { readFileSync } from "node:fs";
import { Tokenizer, GPTModel, distribution, ranked, type Manifest } from "../lib/model.ts";
import { pca3 } from "../lib/pca.ts";

const manifest: Manifest = JSON.parse(readFileSync("public/model/manifest.json", "utf8"));
const buffer = readFileSync("public/model/weights.bin");
const weights = new Float32Array(buffer.buffer, buffer.byteOffset, buffer.byteLength / 4);

const tokenizer = new Tokenizer(manifest);
const model = new GPTModel(manifest, weights);

const prompt = "Frodo looked at Sam and";
const ids = tokenizer.encode(prompt);
console.log("tokens:", ids.map((id) => JSON.stringify(tokenizer.tokenText(id))).join(" "));
console.log("roundtrip:", tokenizer.decode(ids) === prompt);

const session = model.createSession();
let result;
const start = performance.now();
for (const id of ids) result = model.step(session, id);
console.log("forward:", Math.round(performance.now() - start), "ms");

for (const { id, prob } of ranked(distribution(result!.logits, 1, 512), 5)) {
  console.log(`${(prob * 100).toFixed(1)}%`, JSON.stringify(tokenizer.tokenText(id)));
}
console.log("neurons active L0:", result!.neurons[0].filter((v) => v > 0).length, "/", result!.neurons[0].length);

const t = performance.now();
const pts = pca3(model.tensor("lm_head.weight"), 512, 128);
console.log("pca:", Math.round(performance.now() - t), "ms", Array.from(pts.slice(0, 3), (v) => v.toFixed(2)));

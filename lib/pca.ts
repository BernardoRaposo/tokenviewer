// Project rows of a (rows × dim) matrix onto its top-3 principal components.
// Power iteration with deflation on the dim × dim covariance — fast for 512 × 128.
// The basis is fitted only on rows where `fit[r]` is true (tokens seen in training),
// then every axis is whitened so the cloud fills a sphere instead of a sliver.

export function pca3(matrix: Float32Array, rows: number, dim: number, fit?: boolean[]): Float32Array {
  const use = (r: number) => !fit || fit[r];
  let count = 0;
  const mean = new Float64Array(dim);
  for (let r = 0; r < rows; r++) {
    if (!use(r)) continue;
    count++;
    for (let d = 0; d < dim; d++) mean[d] += matrix[r * dim + d];
  }
  for (let d = 0; d < dim; d++) mean[d] /= count;

  const cov = new Float64Array(dim * dim);
  const row = new Float64Array(dim);
  for (let r = 0; r < rows; r++) {
    if (!use(r)) continue;
    for (let d = 0; d < dim; d++) row[d] = matrix[r * dim + d] - mean[d];
    for (let i = 0; i < dim; i++) {
      const ri = row[i];
      for (let j = i; j < dim; j++) cov[i * dim + j] += ri * row[j];
    }
  }
  for (let i = 0; i < dim; i++) for (let j = 0; j < i; j++) cov[i * dim + j] = cov[j * dim + i];

  const components: Float64Array[] = [];
  for (let c = 0; c < 3; c++) {
    let v = new Float64Array(dim).map((_, i) => Math.sin(i * 12.9898 + c * 78.233));
    let lambda = 0;
    for (let iter = 0; iter < 200; iter++) {
      const next = new Float64Array(dim);
      for (let i = 0; i < dim; i++) {
        let s = 0;
        for (let j = 0; j < dim; j++) s += cov[i * dim + j] * v[j];
        next[i] = s;
      }
      const norm = Math.hypot(...next);
      for (let i = 0; i < dim; i++) next[i] /= norm;
      v = next;
      lambda = norm;
    }
    components.push(v);
    for (let i = 0; i < dim; i++) for (let j = 0; j < dim; j++) cov[i * dim + j] -= lambda * v[i] * v[j];
  }

  const out = new Float32Array(rows * 3);
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < 3; c++) {
      let s = 0;
      for (let d = 0; d < dim; d++) s += (matrix[r * dim + d] - mean[d]) * components[c][d];
      out[r * 3 + c] = s;
    }
  }

  // whiten: unit variance per axis (measured on fitted rows)
  for (let c = 0; c < 3; c++) {
    let ss = 0;
    for (let r = 0; r < rows; r++) if (use(r)) ss += out[r * 3 + c] ** 2;
    const std = Math.sqrt(ss / count) || 1;
    for (let r = 0; r < rows; r++) out[r * 3 + c] /= std;
  }

  // scale so the 95th-percentile radius of fitted rows is 1; clamp the rest just outside
  const radius = (r: number) => Math.hypot(out[r * 3], out[r * 3 + 1], out[r * 3 + 2]);
  const radii = [];
  for (let r = 0; r < rows; r++) if (use(r)) radii.push(radius(r));
  radii.sort((a, b) => a - b);
  const scale = radii[Math.floor(radii.length * 0.95)] || 1;
  for (let r = 0; r < rows; r++) {
    const rad = radius(r) / scale;
    const k = rad > 1.25 ? 1.25 / rad : 1;
    for (let c = 0; c < 3; c++) out[r * 3 + c] = (out[r * 3 + c] / scale) * k;
  }
  return out;
}

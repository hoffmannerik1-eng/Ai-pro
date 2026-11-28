import fs from "node:fs";

const DATA_PATH = "training-data.json";
const MODEL_PATH = "model.json";
const REPORT_PATH = "training-report.json";
const baseData = JSON.parse(fs.readFileSync(DATA_PATH, "utf8"));
if (!Array.isArray(baseData) || baseData.length < 2) throw new Error("Zu wenige Trainingsbeispiele.");

const INPUT = 384, HIDDEN = 256;
const LIVE_CONFIG_URL = "https://raw.githubusercontent.com/hoffmannerik1-eng/Ai-pro/main/training-config.json";
const PARAMS = { epochs: 10, learningRate: 0.012, l2: 0.0002, validationRatio: 0.2, generatedVariants: 0 };
async function refreshLiveConfig() {
  try {
    const response = await fetch(LIVE_CONFIG_URL + "?t=" + Date.now(), { cache: "no-store" });
    if (!response.ok) return;
    const cfg = await response.json();
    const ranges = { epochs:[3,40], learningRate:[0.0001,0.05], l2:[0,0.02], validationRatio:[0.1,0.3], generatedVariants:[0,0] };
    for (const [key,[min,max]] of Object.entries(ranges)) {
      if (Number.isFinite(Number(cfg[key]))) PARAMS[key] = Math.max(min,Math.min(max,Number(cfg[key])));
    }
  } catch { /* use safe defaults offline */ }
}
let seed = Number(process.env.GITHUB_RUN_NUMBER || 20261128) + 20261128;
function random() { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 4294967296; }
function shuffle(items) {
  const a = items.slice();
  for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }
  return a;
}
await refreshLiveConfig();
const labels = [...new Set(baseData.map(x => x.intent))];
const tokens = s => (String(s).toLowerCase().normalize("NFKD").replace(/[\u0300-\u036f]/g, "").match(/[a-z0-9äöüß]+/g) || []).filter(w => w.length > 1);
function hash(w) { let h = 2166136261; for (let i = 0; i < w.length; i++) h = Math.imul(h ^ w.charCodeAt(i), 16777619); return (h >>> 0) % INPUT; }
function vec(s) {
  const x = Array(INPUT).fill(0), ws = tokens(s), scale = 1 / Math.sqrt(ws.length || 1);
  for (let i = 0; i < ws.length; i++) {
    x[hash(ws[i])] += scale;
    if (i + 1 < ws.length) {
      const pair = ws[i] + "_" + ws[i + 1];
      let p = 5381;
      for (let j = 0; j < pair.length; j++) p = Math.imul(p, 33) ^ pair.charCodeAt(j);
      x[(p >>> 0) % INPUT] += 0.35 * scale;
    }
  }
  return x;
}
function matrix(r, c, scale = 0.06) { return Array.from({ length: r }, () => Array.from({ length: c }, () => (random() * 2 - 1) * scale)); }
let model = null;
try { model = JSON.parse(fs.readFileSync(MODEL_PATH, "utf8")); } catch {}
const compatible = model && model.input === INPUT && model.hidden === HIDDEN && Array.isArray(model.labels) &&
  model.labels.length === labels.length && labels.every((x, i) => model.labels[i] === x) &&
  model.w1?.length === HIDDEN && model.w2?.length === labels.length;
if (!compatible) model = { version: 2, input: INPUT, hidden: HIDDEN, labels, w1: matrix(HIDDEN, INPUT), b1: Array(HIDDEN).fill(0), w2: matrix(labels.length, HIDDEN), b2: Array(labels.length).fill(0), trained: 0 };
function forward(x) {
  const h = model.w1.map((row, i) => Math.tanh(row.reduce((sum, w, j) => sum + w * x[j], model.b1[i])));
  const z = model.w2.map((row, i) => row.reduce((sum, w, j) => sum + w * h[j], model.b2[i]));
  const mx = Math.max(...z), ex = z.map(v => Math.exp(Math.max(-30, v - mx))), total = ex.reduce((a, b) => a + b, 0);
  return { h, p: ex.map(v => v / total) };
}
function train(item) {
  const x = vec(item.text), target = labels.indexOf(item.intent), { h, p } = forward(x);
  const d = p.map((v, i) => v - (i === target ? 1 : 0)), dh = Array(HIDDEN).fill(0);
  for (let j = 0; j < HIDDEN; j++) { let back = 0; for (let k = 0; k < d.length; k++) back += d[k] * model.w2[k][j]; dh[j] = back * (1 - h[j] * h[j]); }
  for (let k = 0; k < d.length; k++) { for (let j = 0; j < HIDDEN; j++) model.w2[k][j] -= PARAMS.learningRate * (d[k] * h[j] + PARAMS.l2 * model.w2[k][j]); model.b2[k] -= PARAMS.learningRate * d[k]; }
  for (let j = 0; j < HIDDEN; j++) { for (let k = 0; k < INPUT; k++) model.w1[j][k] -= PARAMS.learningRate * (dh[j] * x[k] + PARAMS.l2 * model.w1[j][k]); model.b1[j] -= PARAMS.learningRate * dh[j]; }
  model.trained++;
}
function evaluate(items) {
  let correct = 0;
  for (const item of items) { const p = forward(vec(item.text)).p; if (labels[p.indexOf(Math.max(...p))] === item.intent) correct++; }
  return items.length ? correct / items.length : 0;
}

// Keep every paraphrase of one original question in the same split.
// This prevents near-duplicate leakage between training and validation.
const stableHash = s => { let h = 2166136261; for (const c of String(s)) h = Math.imul(h ^ c.charCodeAt(0), 16777619); return h >>> 0; };
const validation = [], trainSet = [];
for (const intent of labels) {
  const groupMap = new Map();
  for (const item of baseData.filter(x => x.intent === intent)) {
    const root = item.parentText || item.text;
    if (!groupMap.has(root)) groupMap.set(root, []);
    groupMap.get(root).push(item);
  }
  // Keep the full 100k corpus, but train on a small, balanced sample per
  // original question so repetitive wording wrappers cannot dominate learning.
  const groups = [...groupMap.entries()].map(([root, items]) => {
    const originals = items.filter(item => !item.generated);
    const variants = items.filter(item => item.generated)
      .sort((a, b) => stableHash(a.text) - stableHash(b.text) || a.text.localeCompare(b.text))
      .slice(0, 4);
    return [root, [...originals, ...variants]];
  });
  const heldRoots = new Set(groups.filter(([root]) => stableHash(root) % 100 < Math.round(PARAMS.validationRatio * 100)).map(([root]) => root));
  if (!heldRoots.size && groups.length > 1) heldRoots.add(groups[groups.length - 1][0]);
  if (heldRoots.size === groups.length && groups.length > 1) heldRoots.delete(groups[0][0]);
  for (const [root, items] of groups) (heldRoots.has(root) ? validation : trainSet).push(...items);
}
if (!trainSet.length || !validation.length) throw new Error("Trainings-/Validierungsaufteilung ist leer.");

const before = evaluate(validation);
for (let epoch = 0; epoch < PARAMS.epochs; epoch++) {
  if (epoch % 3 === 0) await refreshLiveConfig();
  for (const item of shuffle(trainSet)) train(item);
}
const after = evaluate(validation);
model.version = 2; model.trainedAt = new Date().toISOString(); model.lastRunExamples = trainSet.length; model.lastRunEpochs = PARAMS.epochs;
fs.writeFileSync(MODEL_PATH, JSON.stringify(model));
const report = {
  trainedAt: model.trainedAt, liveParameters: { ...PARAMS }, totalExamples: baseData.length,
  originalExamples: baseData.filter(x => !x.generated).length, generatedExamples: baseData.filter(x => x.generated).length,
  sampledGeneratedExamples: [...trainSet, ...validation].filter(x => x.generated).length,
  trainingExamples: trainSet.length, validationExamples: validation.length,
  validationAccuracyBefore: Number(before.toFixed(3)), validationAccuracyAfter: Number(after.toFixed(3)),
  totalTrainingSteps: model.trained, parameterCount: INPUT * HIDDEN + HIDDEN + labels.length * HIDDEN + labels.length,
  model: "AI PRO incremental neural intent classifier v2",
  validationMethod: "Grouped by original question; paraphrases of the same question never cross train/validation split.",
  note: "Generated examples are wording variants of existing questions, not new factual knowledge."
};
fs.writeFileSync(REPORT_PATH, JSON.stringify(report, null, 2) + "\n");
console.log(JSON.stringify(report, null, 2));

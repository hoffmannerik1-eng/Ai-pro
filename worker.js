/* AI PRO — browser-only learning worker
 * Runs as a Web Worker on GitHub Pages. No Cloudflare, server, or external AI API.
 * The main page can communicate with postMessage({type, ...}).
 */
"use strict";

const DB_NAME = "ai-pro-brain";
const DB_VERSION = 2;
const STORE = "state";

// Tuned, conservative defaults. Training is intentionally bounded so it stays responsive.
const DEFAULTS = {
  inputSize: 384,
  hiddenSize: 256,
  learningRate: 0.025,
  minLearningRate: 0.002,
  momentum: 0.82,
  l2: 0.00015,
  gradientClip: 2.5,
  epochs: 24,
  maxEpochsPerCycle: 12,
  patience: 4,
  validationRatio: 0.2,
  confidenceThreshold: 0.42,
  maxExamplesPerCycle: 160,
  maxAnswerLength: 900,
  maxKnowledgeEntries: 2000, autoIntervalMs: 6000, autoWeight: 0.7, userWeight: 1.35, seedWeight: 1,
  knowledgeMatchThreshold: 0.22, autoGenerate: 0, shuffleTraining: 1
};

const SEED = [
  ["greeting", ["hallo", "hi", "hey", "guten morgen", "guten tag", "servus"], ["Hallo! Ich bin AI PRO. Was möchtest du wissen?"]],
  ["identity", ["wer bist du", "was bist du", "wie heißt du", "was ist dein name"], ["Ich bin AI PRO, ein eigenes experimentelles KI-System mit einem kleinen neuronalen Netz."]],
  ["capabilities", ["was kannst du", "was kannst du machen", "welche funktionen hast du"], ["Ich kann gelernte Themen erkennen, gespeichertes Wissen durchsuchen und aus Korrekturen neue Beispiele lernen."]],
  ["robot", ["was ist ein roboter", "erkläre roboter", "wie funktioniert ein roboter"], ["Ein Roboter ist eine programmierbare Maschine, die Sensoren und Aktoren nutzen kann, um Aufgaben auszuführen."]],
  ["ai", ["was ist künstliche intelligenz", "erkläre ki", "was bedeutet künstliche intelligenz"], ["Künstliche Intelligenz bezeichnet Computersysteme, die Aufgaben lösen, für die normalerweise menschliche Fähigkeiten nötig sind."]],
  ["github", ["was ist github", "wofür braucht man github", "was kann github"], ["GitHub ist eine Plattform, auf der Code gespeichert, gemeinsam entwickelt und automatisiert getestet werden kann."]],
  ["neural", ["was ist ein neuronales netz", "wie funktioniert ein neuronales netz", "erkläre neuronale netze"], ["Ein neuronales Netz ist ein lernbares mathematisches Modell aus verbundenen Einheiten."]],
  ["learning", ["wie lernst du", "wie trainierst du", "wie wirst du besser"], ["Mein kleines Netz wird mit Beispielen trainiert. Zusätzlich kann ich Wissen speichern und aus Korrekturen lernen."]],
  ["thanks", ["danke", "vielen dank", "dankeschön"], ["Gern! Deine Rückmeldung hilft mir beim Lernen."]],
  ["bye", ["tschüss", "auf wiedersehen", "bis später"], ["Bis bald! Dein lokales Gedächtnis bleibt in diesem Browser gespeichert."]]
];

let state = null;
let busy = false;
let autoLoopStarted = false;

function emit(type, data = {}) {
  self.postMessage({ type, ...data });
}


function updateParameters(input = {}) {
  const ranges = {
    learningRate:[0.0001,0.2], minLearningRate:[0.00001,0.05],
    momentum:[0,0.99], l2:[0,0.02], gradientClip:[0.1,10],
    maxEpochsPerCycle:[1,60], patience:[1,20],
    validationRatio:[0.05,0.5], confidenceThreshold:[0.1,0.95],
    maxExamplesPerCycle:[2,1000], maxAnswerLength:[100,4000], maxKnowledgeEntries:[10,10000], autoIntervalMs:[1000,120000], autoWeight:[0.1,2], userWeight:[0.1,3], seedWeight:[0.1,3], knowledgeMatchThreshold:[0.05,0.9], autoGenerate:[0,1], shuffleTraining:[0,1], dropout:[0,0.5], temperature:[0.1,3], batchLimit:[1,1000], saveEveryCycles:[1,100], autoTest:[0,1], testLimit:[1,500], memoryDecay:[0,1], duplicateThreshold:[0.1,1], variantLimit:[1,100], answerConfidence:[0.1,0.95], noveltyWeight:[0,3], feedbackWeight:[0,3], replayRatio:[0,1], maxTrainingTimeMs:[100,30000], sampleWindow:[10,5000], retryLimit:[0,10], checkpointLimit:[1,20], logLevel:[0,3], autoOptimize:[0,1], optimizeInterval:[1,100], warmupCycles:[0,100], cooldownCycles:[0,100], targetAccuracy:[0.1,1], minExamplesPerLabel:[1,100], maxExamplesPerLabel:[10,1000], tokenBoost:[0,3], phraseBoost:[0,3], fuzzyMatch:[0,1], normalization:[0,1], cacheSize:[0,10000], parallelChunks:[1,16], compactMemory:[0,1], safetyFilter:[0,1]
  };
  for (const [key,range] of Object.entries(ranges)) {
    if (!(key in input)) continue;
    const value=Number(input[key]);
    if (!Number.isFinite(value)) continue;
    const bounded=Math.max(range[0],Math.min(range[1],value));
    DEFAULTS[key]=["maxEpochsPerCycle","patience","maxExamplesPerCycle","maxAnswerLength","maxKnowledgeEntries","autoIntervalMs","autoGenerate","shuffleTraining","batchLimit","saveEveryCycles","autoTest","testLimit","variantLimit","retryLimit","checkpointLimit","logLevel","autoOptimize","optimizeInterval","warmupCycles","cooldownCycles","minExamplesPerLabel","maxExamplesPerLabel","fuzzyMatch","normalization","parallelChunks","compactMemory","safetyFilter"].includes(key)?Math.round(bounded):bounded;
  }
  if (DEFAULTS.minLearningRate>DEFAULTS.learningRate) DEFAULTS.minLearningRate=DEFAULTS.learningRate;
  return {...DEFAULTS,architectureLocked:true,note:"Input- und Hidden-Größe benötigen einen Modell-Neuaufbau."};
}

function tokenize(text) {
  return String(text || "").toLowerCase()
    .normalize("NFKD").replace(/[\u0300-\u036f]/g, "")
    .replace(/[^a-z0-9äöüß ]/gi, " ")
    .split(/\s+/).filter(w => w.length > 1);
}

function vectorize(text, size = DEFAULTS.inputSize) {
  const v = new Float32Array(size);
  const words = tokenize(text);
  for (let i = 0; i < words.length; i++) {
    const w = words[i];
    let h = 2166136261;
    for (let j = 0; j < w.length; j++) {
      h ^= w.charCodeAt(j);
      h = Math.imul(h, 16777619);
    }
    const idx = (h >>> 0) % size;
    v[idx] += 1 / Math.sqrt(words.length || 1);
    if (i + 1 < words.length) {
      const pair = w + "_" + words[i + 1];
      let p = 5381;
      for (let j = 0; j < pair.length; j++) p = Math.imul(p, 33) ^ pair.charCodeAt(j);
      v[(p >>> 0) % size] += 0.35 / Math.sqrt(words.length || 1);
    }
  }
  return v;
}

function freshState() {
  const labels = [...new Set(SEED.map(x => x[0]))];
  const net = {
    inputSize: DEFAULTS.inputSize,
    hiddenSize: DEFAULTS.hiddenSize,
    labels,
    w1: Array.from({ length: DEFAULTS.hiddenSize }, () => Array(DEFAULTS.inputSize).fill(0).map(() => (Math.random() - .5) * .035)),
    b1: Array(DEFAULTS.hiddenSize).fill(0),
    w2: Array.from({ length: labels.length }, () => Array(DEFAULTS.hiddenSize).fill(0).map(() => (Math.random() - .5) * .035)),
    b2: Array(labels.length).fill(0),
    v1: Array.from({ length: DEFAULTS.hiddenSize }, () => Array(DEFAULTS.inputSize).fill(0)),
    vb1: Array(DEFAULTS.hiddenSize).fill(0),
    v2: Array.from({ length: labels.length }, () => Array(DEFAULTS.hiddenSize).fill(0)),
    vb2: Array(labels.length).fill(0)
  };
  const examples = [];
  for (const [label, prompts, answers] of SEED) {
    for (const prompt of prompts) examples.push({ input: prompt, label, answer: answers[0], source: "seed", weight: 1 });
  }
  return {
    version: 2, net, examples, knowledge: [], cycles: 0, trainingSteps: 0,
    tests: { passed: 0, total: 0, accuracy: 0 }, updatedAt: Date.now()
  };
}

function openDB() {
  return new Promise((resolve, reject) => {
    if (!self.indexedDB) return reject(new Error("IndexedDB wird in diesem Browser nicht unterstützt."));
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      if (!req.result.objectStoreNames.contains(STORE)) req.result.createObjectStore(STORE);
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error || new Error("Lokaler Speicher konnte nicht geöffnet werden."));
  });
}


async function importGitHubModel() {
  try {
    const response = await fetch("./model.json?updated=" + Date.now());
    if (!response.ok) return false;
    const model = await response.json();
    if (model.input !== DEFAULTS.inputSize || model.hidden !== DEFAULTS.hiddenSize ||
        !Array.isArray(model.labels) || model.labels.length !== SEED.length ||
        !SEED.every((entry, i) => entry[0] === model.labels[i]) ||
        !Array.isArray(model.w1) || model.w1.length !== DEFAULTS.hiddenSize ||
        !Array.isArray(model.w2) || model.w2.length !== model.labels.length) return false;
    if (state.githubModelTrainedAt && state.githubModelTrainedAt === model.trainedAt) return false;
    state.net = {
      inputSize: model.input, hiddenSize: model.hidden, labels: model.labels,
      w1: model.w1, b1: model.b1, w2: model.w2, b2: model.b2,
      v1: Array.from({length: model.hidden}, () => Array(model.input).fill(0)),
      vb1: Array(model.hidden).fill(0),
      v2: Array.from({length: model.labels.length}, () => Array(model.hidden).fill(0)),
      vb2: Array(model.labels.length).fill(0)
    };
    state.githubModelTrainedAt = model.trainedAt || null;
    return true;
  } catch { return false; }
}

async function loadState() {
  const db = await openDB();
  const value = await new Promise((resolve, reject) => {
    const tx = db.transaction(STORE, "readonly");
    const req = tx.objectStore(STORE).get("brain");
    req.onsuccess = () => resolve(req.result || null);
    req.onerror = () => reject(req.error);
  });
  db.close();
  state = value && value.version === 2 ? value : freshState();
  let migrated = false;
  if (state.net && state.net.hiddenSize !== DEFAULTS.hiddenSize) {
    migrated = true;
    const old = state; state = freshState(); state.examples = old.examples || state.examples; state.knowledge = old.knowledge || []; state.cycles = old.cycles || 0; state.trainingSteps = old.trainingSteps || 0; state.tests = old.tests || state.tests;
  }
  if (value && value.parameters) Object.assign(DEFAULTS, value.parameters);
  // Architecture is versioned with the GitHub trainer; old browser settings must not downgrade it.
  DEFAULTS.inputSize = 384;
  DEFAULTS.hiddenSize = 256;
  if (!value || value.version !== 2 || migrated) {
    if (value && Array.isArray(value.knowledge)) state.knowledge = value.knowledge;
    if (value && Array.isArray(value.examples)) {
      const known = new Set(state.examples.map(e => e.input.toLowerCase()));
      for (const ex of value.examples) if (ex.source === "user" && !known.has(String(ex.input).toLowerCase())) state.examples.push(ex);
    }
    await importGitHubModel();
    await saveState();
  }
  return state;
}

async function saveState() {
  const db = await openDB();
  await new Promise((resolve, reject) => {
    const tx = db.transaction(STORE, "readwrite");
    tx.objectStore(STORE).put(state, "brain");
    tx.oncomplete = resolve;
    tx.onerror = () => reject(tx.error);
    tx.onabort = () => reject(tx.error || new Error("Speichern abgebrochen."));
  });
  db.close();
}

function softmax(logits) {
  const max = Math.max(...logits);
  const exps = logits.map(x => Math.exp(Math.max(-30, x - max)));
  const sum = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map(x => x / sum);
}

function forward(input, net = state.net) {
  const hidden = new Float32Array(net.hiddenSize);
  for (let h = 0; h < net.hiddenSize; h++) {
    let z = net.b1[h];
    const row = net.w1[h];
    for (let i = 0; i < net.inputSize; i++) z += row[i] * input[i];
    hidden[h] = Math.tanh(z);
  }
  const logits = net.labels.map((_, o) => {
    let z = net.b2[o];
    for (let h = 0; h < net.hiddenSize; h++) z += net.w2[o][h] * hidden[h];
    return z;
  });
  return { hidden, probs: softmax(logits) };
}

function ensureLabel(label) {
  const net = state.net;
  if (net.labels.includes(label)) return;
  net.labels.push(label);
  net.w2.push(Array(net.hiddenSize).fill(0).map(() => (Math.random() - .5) * .02));
  net.b2.push(0);
  net.v2.push(Array(net.hiddenSize).fill(0));
  net.vb2.push(0);
}

function trainExample(example, lr) {
  ensureLabel(example.label);
  const net = state.net;
  const x = vectorize(example.input, net.inputSize);
  const { hidden, probs } = forward(x, net);
  const target = net.labels.indexOf(example.label);
  const sourceWeight = example.source === 'user' ? DEFAULTS.userWeight : example.source === 'auto' ? DEFAULTS.autoWeight : DEFAULTS.seedWeight;
  const weight = Math.max(.25, Math.min(3, Number(example.weight) || sourceWeight));
  const deltaOut = probs.map((p, i) => (p - (i === target ? 1 : 0)) * weight);
  const deltaHidden = Array(net.hiddenSize).fill(0);
  for (let h = 0; h < net.hiddenSize; h++) {
    let back = 0;
    for (let o = 0; o < net.labels.length; o++) back += net.w2[o][h] * deltaOut[o];
    deltaHidden[h] = back * (1 - hidden[h] * hidden[h]);
  }

  let norm2 = 0;
  for (const d of deltaOut) norm2 += d * d;
  for (const d of deltaHidden) norm2 += d * d;
  const scale = norm2 > DEFAULTS.gradientClip ** 2 ? DEFAULTS.gradientClip / Math.sqrt(norm2) : 1;

  for (let o = 0; o < net.labels.length; o++) {
    for (let h = 0; h < net.hiddenSize; h++) {
      const grad = deltaOut[o] * hidden[h] * scale + DEFAULTS.l2 * net.w2[o][h];
      net.v2[o][h] = DEFAULTS.momentum * net.v2[o][h] - lr * grad;
      net.w2[o][h] += net.v2[o][h];
    }
    net.vb2[o] = DEFAULTS.momentum * net.vb2[o] - lr * deltaOut[o] * scale;
    net.b2[o] += net.vb2[o];
  }
  for (let h = 0; h < net.hiddenSize; h++) {
    for (let i = 0; i < net.inputSize; i++) {
      const grad = deltaHidden[h] * x[i] * scale + DEFAULTS.l2 * net.w1[h][i];
      net.v1[h][i] = DEFAULTS.momentum * net.v1[h][i] - lr * grad;
      net.w1[h][i] += net.v1[h][i];
    }
    net.vb1[h] = DEFAULTS.momentum * net.vb1[h] - lr * deltaHidden[h] * scale;
    net.b1[h] += net.vb1[h];
  }
}

function predict(input) {
  const { probs } = forward(vectorize(input));
  let best = 0;
  for (let i = 1; i < probs.length; i++) if (probs[i] > probs[best]) best = i;
  return { label: state.net.labels[best], confidence: probs[best] };
}

const MATCH_STOPWORDS = new Set([
  "aber","als","also","am","an","auf","aus","bei","bin","bis","bitte","das","dass","dein","deine","dem","den","der","des","die","dies","diese","du","ein","eine","einer","eines","er","es","für","hat","haben","ich","im","in","ist","kann","kannst","mit","nach","nicht","oder","sein","sind","so","und","von","was","wer","wie","wir","wo","warum","wieso","zu","zum","zur"
]);
function matchTokens(value) {
  const all = tokenize(value);
  const useful = all.filter(word => !MATCH_STOPWORDS.has(word) && word.length > 2);
  return useful.length ? useful : all;
}
function similarity(a, b) {
  const left = matchTokens(a), right = matchTokens(b);
  const A = new Set(left), B = new Set(right);
  if (!A.size || !B.size) return 0;
  let common = 0;
  for (const word of A) if (B.has(word)) common++;
  const queryCoverage = common / A.size;
  const memoryCoverage = common / B.size;
  const jaccard = common / (A.size + B.size - common);
  const phrase = String(b).toLowerCase().includes(String(a).toLowerCase().trim()) ||
    String(a).toLowerCase().includes(String(b).toLowerCase().trim()) ? 1 : 0;
  let bigramMatches = 0;
  const rightPairs = new Set();
  for (let i = 0; i + 1 < right.length; i++) rightPairs.add(right[i] + " " + right[i + 1]);
  let leftPairs = 0;
  for (let i = 0; i + 1 < left.length; i++) {
    leftPairs++;
    if (rightPairs.has(left[i] + " " + left[i + 1])) bigramMatches++;
  }
  const bigram = leftPairs ? bigramMatches / leftPairs : 0;
  return Math.min(1, queryCoverage * 0.52 + memoryCoverage * 0.18 + jaccard * 0.18 + bigram * 0.07 + phrase * 0.05);
}

function findKnowledge(question) {
  let best = null, score = 0;
  for (const item of state.knowledge) {
    const s = similarity(question, item.question);
    if (s > score) { score = s; best = item; }
  }
  const threshold = Math.max(0.34, DEFAULTS.knowledgeMatchThreshold);
  return score >= threshold ? { ...best, match: score } : null;
}

function answer(question) {
  const q = String(question || "").trim();
  if (!q) return { answer: "Schreib mir eine Frage.", confidence: 0, source: "system" };
  const known = findKnowledge(q);
  if (known) return { answer: known.answer, confidence: known.match, source: "memory", sourceUrl: known.sourceUrl || "" };

  const guess = predict(q);
  const samples = state.examples.filter(e => e.label === guess.label);
  const exact = samples.map(e => ({ e, s: similarity(q, e.input) })).sort((a,b) => b.s-a.s)[0];
  if (guess.confidence >= DEFAULTS.confidenceThreshold && exact && exact.s >= 0.18) {
    return { answer: exact.e.answer || "Das weiß ich noch nicht genau. Kannst du es mir beibringen?", confidence: guess.confidence, source: "learned-pattern" };
  }
  return { answer: "Das weiß ich noch nicht sicher. Du kannst mir die Antwort beibringen, damit ich sie mir lokal merke.", confidence: guess.confidence, source: "unknown" };
}

function shuffled(items) {
  const a = items.slice();
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

async function trainCycle() {
  if (busy) throw new Error("Ein Lernzyklus läuft bereits.");
  busy = true;
  try {
    const examples = (DEFAULTS.shuffleTraining ? shuffled(state.examples) : state.examples.slice()).slice(0, Math.min(DEFAULTS.maxExamplesPerCycle, DEFAULTS.batchLimit));
    if (examples.length < 2) return { trained: 0, accuracy: 0 };
    const split = Math.max(1, Math.floor(examples.length * (1 - DEFAULTS.validationRatio)));
    const train = examples.slice(0, split);
    const valid = examples.slice(split);
    let bestLoss = Infinity, stale = 0, bestWeights = null, usedEpochs = 0;
    let lr = DEFAULTS.learningRate;

    for (let epoch = 0; epoch < DEFAULTS.maxEpochsPerCycle; epoch++) {
      for (const ex of shuffled(train)) trainExample(ex, lr);
      usedEpochs++;
      let loss = 0, correct = 0;
      for (const ex of (valid.length ? valid : train)) {
        const p = forward(vectorize(ex.input));
        const idx = state.net.labels.indexOf(ex.label);
        loss -= Math.log(Math.max(1e-8, p.probs[idx]));
        if (state.net.labels[p.probs.indexOf(Math.max(...p.probs))] === ex.label) correct++;
      }
      loss /= (valid.length || train.length);
      if (loss < bestLoss - 0.0005) {
        bestLoss = loss; stale = 0;
        bestWeights = {
          w1: state.net.w1.map(r => r.slice()), b1: state.net.b1.slice(),
          w2: state.net.w2.map(r => r.slice()), b2: state.net.b2.slice()
        };
      } else {
        stale++;
        lr = Math.max(DEFAULTS.minLearningRate, lr * 0.72);
      }
      emit("progress", { epoch: epoch + 1, epochs: DEFAULTS.maxEpochsPerCycle, loss: Number(loss.toFixed(4)), accuracy: Number((correct / (valid.length || train.length)).toFixed(3)) });
      if (stale >= DEFAULTS.patience) break;
    }
    if (bestWeights) Object.assign(state.net, bestWeights);
    state.trainingSteps += train.length * usedEpochs;
    state.cycles++;
    state.tests = DEFAULTS.autoTest ? runTests() : state.tests;
    state.updatedAt = Date.now();
    await saveState();
    return { trained: train.length, epochs: usedEpochs, accuracy: state.tests.accuracy, loss: Number(bestLoss.toFixed(4)) };
  } finally { busy = false; }
}

function runTests() {
  const checks = state.examples.filter(e => e.source === "seed" || e.source === "user").slice(0, 100);
  if (!checks.length) return { passed: 0, total: 0, accuracy: 0 };
  let passed = 0;
  for (const ex of checks) if (predict(ex.input).label === ex.label) passed++;
  return { passed, total: checks.length, accuracy: Number((passed / checks.length).toFixed(3)) };
}

async function teach(question, answerText, sourceUrl = "") {
  const q = String(question || "").trim().slice(0, 300);
  const a = String(answerText || "").trim().slice(0, DEFAULTS.maxAnswerLength);
  const url = String(sourceUrl || "").trim().slice(0, 1000);
  if (q.length < 2 || a.length < 1) throw new Error("Bitte gib eine Frage und eine Antwort ein.");
  // Facts belong in retrieval memory, not in the intent classifier's output labels.
  // Otherwise every taught question creates a new neural class and corrupts the shared model shape.
  state.knowledge = state.knowledge.filter(k => similarity(k.question, q) < 0.8);
  state.knowledge.push({ question: q, answer: a, sourceUrl: url, createdAt: Date.now() });
  if (state.knowledge.length > DEFAULTS.maxKnowledgeEntries) state.knowledge.splice(0, state.knowledge.length - DEFAULTS.maxKnowledgeEntries);
  state.updatedAt = Date.now();
  await saveState();
  return { learned: true, knowledgeCount: state.knowledge.length };
}

function hash(s) {
  let h = 2166136261;
  for (const c of String(s)) h = Math.imul(h ^ c.charCodeAt(0), 16777619);
  return h | 0;
}

async function handle(message) {
  if (!state) await loadState();
  const { type } = message || {};
  switch (type) {
    case "init":
    case "status":
      if (type === "init" && await importGitHubModel()) await saveState();
      startAutoLoop();
      return { ready: true, name: "AI PRO", mode: "local-browser", cloudflare: false, autoIntervalMs: 6000, parameterCount: state.net.w1.length * state.net.w1[0].length + state.net.b1.length + state.net.w2.length * state.net.w2[0].length + state.net.b2.length, knowledgeCount: state.knowledge.length, examples: state.examples.length, cycles: state.cycles, trainingSteps: state.trainingSteps, tests: state.tests, parameters: { ...DEFAULTS, architectureLocked: true }, updatedAt: state.updatedAt };
    case "parameters": {
      const updated = updateParameters(message.parameters || {});
      state.parameters = { ...DEFAULTS };
      await saveState();
      return updated;
    }
    case "chat":
      return answer(message.text);
    case "teach": {
      const result = await teach(message.question, message.answer, message.sourceUrl);
      return { ...result, message: "Gelernt und lokal gespeichert." };
    }
    case "learn": {
      const result = await trainCycle();
      return { ...result, message: "Lernzyklus abgeschlossen." };
    }
    case "test":
      state.tests = runTests();
      await saveState();
      return state.tests;
    case "ask":
      return { question: state.knowledge.length ? "Was möchtest du als Nächstes wissen?" : "Was soll ich als Erstes lernen?" };
    case "reset": {
      const defaults = { inputSize:384, hiddenSize:256, learningRate:0.025, minLearningRate:0.002, momentum:0.82, l2:0.00015, gradientClip:2.5, epochs:24, maxEpochsPerCycle:12, patience:4, validationRatio:0.2, confidenceThreshold:0.42, maxExamplesPerCycle:160, maxAnswerLength:900, maxKnowledgeEntries:2000, autoIntervalMs:6000, autoWeight:0.7, userWeight:1.35, seedWeight:1, knowledgeMatchThreshold:0.22, autoGenerate:0, shuffleTraining:1 };
      Object.assign(DEFAULTS, defaults);
      state = freshState();
      await saveState();
      return { reset: true, message: "Lokales Gedächtnis und Parameter wurden zurückgesetzt.", parameters: {...DEFAULTS} };
    }
    default:
      throw new Error("Unbekannter Befehl: " + String(type));
  }
}


const AUTO_TEMPLATES = [
  q => "Kannst du mir erklären: " + q,
  q => "Ich möchte wissen: " + q,
  q => "Erzähl mir bitte etwas über diese Frage: " + q,
  q => "Was sollte ich zu diesem Thema wissen: " + q,
  q => "Bitte beantworte mir Folgendes: " + q,
  q => "Eine andere Formulierung: " + q
];

function addAutomaticVariation() {
  const pool = state.examples.filter(e => e.source === "seed" || e.source === "user" || e.source === "auto");
  if (!pool.length) return null;
  const base = pool[Math.floor(Math.random() * pool.length)];
  const template = AUTO_TEMPLATES[Math.floor(Math.random() * AUTO_TEMPLATES.length)];
  const question = template(base.input).slice(0, 300);
  if (state.examples.some(e => e.input.toLowerCase() === question.toLowerCase())) return null;
  if (!DEFAULTS.autoGenerate) return null;
  const item = { input: question, label: base.label, answer: base.answer, source: "auto", weight: DEFAULTS.autoWeight };
  state.examples.push(item);
  if (state.examples.length > 2500) state.examples.splice(0, state.examples.length - 2500);
  return item;
}

function startAutoLoop() {
  if (autoLoopStarted) return;
  autoLoopStarted = true;
  const tick = async () => {
    try {
      const generated = addAutomaticVariation();
      if (generated) {
        await saveState();
        const result = await trainCycle();
        emit("auto-cycle", {
          question: generated.input, answer: generated.answer,
          cycles: state.cycles, examples: state.examples.length, knowledgeCount: state.knowledge.length,
          trainingSteps: state.trainingSteps, parameterCount: state.net.w1.length * state.net.w1[0].length + state.net.b1.length + state.net.w2.length * state.net.w2[0].length + state.net.b2.length, accuracy: state.tests.accuracy, result
        });
      }
    } catch (error) {
      emit("auto-error", { error: error && error.message ? error.message : "Automatisches Lernen fehlgeschlagen" });
    } finally {
      setTimeout(tick, DEFAULTS.autoIntervalMs);
    }
  };
  setTimeout(tick, 6000);
}

self.onmessage = async event => {
  const id = event.data && event.data.id;
  try {
    const result = await handle(event.data || {});
    emit("result", { id, result });
  } catch (error) {
    emit("error", { id, error: error && error.message ? error.message : "Unbekannter Fehler" });
  }
};

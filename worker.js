/**
 * AI PRO — own experimental learning engine
 * Cloudflare Worker + D1. No external LLM/API is used.
 *
 * The small neural network learns to classify messages into intents.
 * Responses are composed from the selected intent and stored knowledge.
 * This is a learning prototype, not a general-purpose language model.
 */

const SEED = [
  ["hallo guten tag hi hey", "greeting", "Hallo! Ich bin AI PRO. Was möchtest du herausfinden?"],
  ["wer bist du wie heißt du", "identity", "Ich bin AI PRO – ein eigenes experimentelles KI-Lernsystem."],
  ["was kannst du", "capabilities", "Ich kann einfache Fragen erkennen, gespeichertes Wissen nutzen und aus bewerteten Beispielen lernen."],
  ["was ist ein roboter", "robot", "Ein Roboter ist eine programmierbare Maschine, die Sensoren und Aktoren nutzen kann, um Aufgaben auszuführen."],
  ["was ist künstliche intelligenz", "ai", "Künstliche Intelligenz bezeichnet Computersysteme, die Aufgaben lösen, für die normalerweise menschliche Fähigkeiten nötig sind."],
  ["was ist ein worker cloudflare", "worker", "Ein Cloudflare Worker ist JavaScript-Code, der auf Cloudflares Edge-Netzwerk ausgeführt werden kann."],
  ["was ist gedächtnis memory", "memory", "Mein Gedächtnis speichert bestätigte Wissenseinträge und Lernbeispiele in einer D1-Datenbank."],
  ["danke vielen dank", "thanks", "Gern! Deine Rückmeldung hilft mir, besser zu werden."],
  ["tschüss auf wiedersehen bye", "bye", "Bis bald! Ich lerne im Hintergrund weiter, sobald mein nächster Lernzyklus startet."],
  ["wie lernst du", "learning", "Ich übe mit Beispielen, trainiere mein kleines neuronales Netz und prüfe es mit Testfragen. Deine Bewertungen können Beispiele verbessern."]
];

const QUESTIONS = [
  { q: "Was ist ein Roboter?", a: "Eine programmierbare Maschine, die Aufgaben ausführen kann.", tags: "roboter technik" },
  { q: "Was macht ein Cloudflare Worker?", a: "Er führt serverlosen JavaScript-Code auf Cloudflares Netzwerk aus.", tags: "worker cloudflare server" },
  { q: "Was bedeutet künstliche Intelligenz?", a: "Computer lösen Aufgaben, die normalerweise menschliche Fähigkeiten erfordern.", tags: "ki intelligenz" },
  { q: "Wozu dient ein Datenspeicher?", a: "Er bewahrt Informationen auf, damit sie später wieder genutzt werden können.", tags: "speicher daten gedächtnis" },
  { q: "Was ist ein Sensor?", a: "Ein Sensor erfasst Eigenschaften oder Veränderungen seiner Umgebung.", tags: "sensor technik" }
];

const json = (data, status = 200) => new Response(JSON.stringify(data), {
  status,
  headers: { "content-type": "application/json; charset=utf-8", "access-control-allow-origin": "*", "access-control-allow-methods": "GET,POST,OPTIONS", "access-control-allow-headers": "content-type" }
});
const now = () => new Date().toISOString();
const clamp = (n, lo, hi) => Math.max(lo, Math.min(hi, n));
const tokenize = (s) => (String(s || "").toLowerCase().normalize("NFKD").replace(/[\u0300-\u036f]/g, "").match(/[a-z0-9äöüß]+/g) || []).filter(w => w.length > 1);

function hashWord(word) {
  let h = 2166136261;
  for (let i = 0; i < word.length; i++) h = Math.imul(h ^ word.charCodeAt(i), 16777619);
  return (h >>> 0) % 256;
}
function vectorize(text) {
  const v = new Array(256).fill(0);
  for (const word of tokenize(text)) v[hashWord(word)] += 1;
  const norm = Math.sqrt(v.reduce((s, x) => s + x * x, 0)) || 1;
  return v.map(x => x / norm);
}
function randMatrix(rows, cols, scale = 0.08) {
  return Array.from({ length: rows }, () => Array.from({ length: cols }, () => (Math.random() * 2 - 1) * scale));
}
function freshModel(labels) {
  return { version: 1, input: 256, hidden: 32, labels, w1: randMatrix(32, 256), b1: new Array(32).fill(0), w2: randMatrix(labels.length, 32), b2: new Array(labels.length).fill(0), trained: 0 };
}
function forward(model, input) {
  const hidden = model.w1.map((row, i) => Math.tanh(row.reduce((s, w, j) => s + w * input[j], model.b1[i])));
  const logits = model.w2.map((row, i) => row.reduce((s, w, j) => s + w * hidden[j], model.b2[i]));
  const max = Math.max(...logits);
  const exps = logits.map(x => Math.exp(x - max));
  const sum = exps.reduce((a, b) => a + b, 0) || 1;
  return { hidden, probs: exps.map(x => x / sum) };
}
function trainOne(model, text, label, rate = 0.035) {
  const target = model.labels.indexOf(label);
  if (target < 0) return;
  const x = vectorize(text), { hidden, probs } = forward(model, x);
  const delta2 = probs.map((p, i) => p - (i === target ? 1 : 0));
  const delta1 = model.b1.map((_, j) => {
    let d = 0;
    for (let i = 0; i < model.labels.length; i++) d += delta2[i] * model.w2[i][j];
    return d * (1 - hidden[j] * hidden[j]);
  });
  for (let i = 0; i < model.labels.length; i++) {
    for (let j = 0; j < 32; j++) model.w2[i][j] -= rate * delta2[i] * hidden[j];
    model.b2[i] -= rate * delta2[i];
  }
  for (let j = 0; j < 32; j++) {
    for (let k = 0; k < 256; k++) model.w1[j][k] -= rate * delta1[j] * x[k];
    model.b1[j] -= rate * delta1[j];
  }
  model.trained++;
}
function predict(model, text) {
  const { probs } = forward(model, vectorize(text));
  const index = probs.indexOf(Math.max(...probs));
  return { label: model.labels[index], confidence: probs[index] };
}
async function ensureModel(db) {
  const row = await db.prepare("SELECT value FROM settings WHERE key='model'").first();
  if (row?.value) {
    try { return JSON.parse(row.value); } catch {}
  }
  const labels = [...new Set(SEED.map(x => x[1]))];
  const model = freshModel(labels);
  for (let epoch = 0; epoch < 45; epoch++) {
    for (const [phrase, label] of SEED) trainOne(model, phrase, label, 0.025);
  }
  await db.prepare("INSERT OR REPLACE INTO settings(key,value) VALUES('model',?)").bind(JSON.stringify(model)).run();
  return model;
}
async function remember(db, question, answer, source = "system") {
  const id = crypto.randomUUID();
  await db.prepare("INSERT INTO knowledge(id,question,answer,source,created_at) VALUES(?,?,?,?,?)")
    .bind(id, question.slice(0, 500), answer.slice(0, 2000), source, now()).run();
}
async function answerFor(db, text, model) {
  const prediction = predict(model, text);
  if (prediction.confidence >= 0.30) {
    const seed = SEED.find(x => x[1] === prediction.label);
    if (seed) return { answer: seed[2], intent: prediction.label, confidence: prediction.confidence };
  }
  const words = tokenize(text).slice(0, 8);
  if (words.length) {
    const rows = await db.prepare("SELECT question,answer FROM knowledge ORDER BY created_at DESC LIMIT 100").all();
    const ranked = (rows.results || []).map(r => {
      const known = new Set(tokenize(r.question + " " + r.answer));
      return { ...r, score: words.filter(w => known.has(w)).length / Math.max(1, words.length) };
    }).sort((a,b) => b.score - a.score);
    if (ranked[0]?.score >= 0.25) return { answer: ranked[0].answer, intent: "memory", confidence: ranked[0].score };
  }
  return { answer: "Das weiß ich noch nicht sicher. Du kannst mir die richtige Antwort erklären oder eine Bewertung geben. Ich speichere bestätigtes Wissen und kann es später wiederverwenden.", intent: "unknown", confidence: prediction.confidence };
}
async function ensureSeed(db) {
  const row = await db.prepare("SELECT COUNT(*) AS n FROM knowledge").first();
  if (!row || row.n === 0) {
    for (const [q, , a] of SEED) await remember(db, q, a, "starter");
  }
}
async function logEvent(db, type, detail) {
  await db.prepare("INSERT INTO events(type,detail,created_at) VALUES(?,?,?)").bind(type, detail.slice(0, 1000), now()).run();
}
async function status(db) {
  const [knowledge, feedback, cycles, model] = await Promise.all([
    db.prepare("SELECT COUNT(*) AS n FROM knowledge").first(),
    db.prepare("SELECT COUNT(*) AS n FROM feedback").first(),
    db.prepare("SELECT COUNT(*) AS n FROM cycles").first(),
    ensureModel(db)
  ]);
  const last = await db.prepare("SELECT finished_at FROM cycles ORDER BY id DESC LIMIT 1").first();
  return { name: "AI PRO", online: true, knowledge: knowledge?.n || 0, feedback: feedback?.n || 0, cycles: cycles?.n || 0, trained: model.trained, lastCycle: last?.finished_at || null, model: "AI PRO Neural Core v1" };
}

async function learningCycle(env, reason = "scheduled") {
  const db = env.DB;
  await ensureSeed(db);
  const model = await ensureModel(db);
  const rows = await db.prepare("SELECT message,intent FROM examples ORDER BY created_at DESC LIMIT 500").all();
  let trainedNow = 0;
  for (const row of (rows.results || []).reverse()) {
    trainOne(model, row.message, row.intent);
    trainedNow++;
  }
  // Self-generated QA: verify stored facts against their own saved answers.
  let passed = 0;
  for (const item of QUESTIONS) {
    const words = new Set(tokenize(item.q + " " + item.tags));
    const known = (await db.prepare("SELECT question,answer FROM knowledge ORDER BY created_at DESC LIMIT 100").all()).results || [];
    const match = known.map(k => ({ k, score: [...words].filter(w => (tokenize(k.question + " " + k.answer)).includes(w)).length }))
      .sort((a,b) => b.score - a.score)[0];
    if (match?.score >= 1) passed++;
    else await remember(db, item.q, item.a, "self-study");
  }
  // Keep the model compact and durable.
  await db.prepare("INSERT OR REPLACE INTO settings(key,value) VALUES('model',?)").bind(JSON.stringify(model)).run();
  const result = { trainedExamples: trainedNow, selfTestsPassed: passed, selfTests: QUESTIONS.length, reason };
  await db.prepare("INSERT INTO cycles(reason,result,finished_at) VALUES(?,?,?)").bind(reason, JSON.stringify(result), now()).run();
  await logEvent(db, "learning-cycle", JSON.stringify(result));
  return result;
}

export default {
  async fetch(request, env) {
    if (request.method === "OPTIONS") return new Response(null, { headers: { "access-control-allow-origin": "*", "access-control-allow-methods": "GET,POST,OPTIONS", "access-control-allow-headers": "content-type" } });
    try {
      if (!env.DB) return json({ error: "D1-Datenbank fehlt. Bitte schema.sql ausführen und DB-Binding einrichten." }, 503);
      const url = new URL(request.url);
      await ensureSeed(env.DB);
      if (url.pathname === "/api/status" && request.method === "GET") return json(await status(env.DB));
      if (url.pathname === "/api/chat" && request.method === "POST") {
        const body = await request.json();
        const message = String(body.message || "").trim().slice(0, 2000);
        if (!message) return json({ error: "Bitte gib eine Nachricht ein." }, 400);
        const model = await ensureModel(env.DB);
        const result = await answerFor(env.DB, message, model);
        await env.DB.prepare("INSERT INTO conversations(message,response,intent,confidence,created_at) VALUES(?,?,?,?,?)")
          .bind(message, result.answer, result.intent, result.confidence, now()).run();
        return json({ ...result, timestamp: now() });
      }
      if (url.pathname === "/api/feedback" && request.method === "POST") {
        const body = await request.json();
        const message = String(body.message || "").trim().slice(0, 1000);
        const correction = String(body.correction || "").trim().slice(0, 2000);
        const rating = Number(body.rating);
        if (!message || (!correction && ![1, -1].includes(rating))) return json({ error: "Feedback ist unvollständig." }, 400);
        const id = crypto.randomUUID();
        await env.DB.prepare("INSERT INTO feedback(id,message,correction,rating,created_at) VALUES(?,?,?,?,?)")
          .bind(id, message, correction, Number.isFinite(rating) ? clamp(rating, -1, 1) : 0, now()).run();
        if (correction) {
          const label = String(body.intent || "unknown");
          const model = await ensureModel(env.DB);
          if (model.labels.includes(label)) {
            await env.DB.prepare("INSERT INTO examples(message,intent,created_at) VALUES(?,?,?)").bind(message, label, now()).run();
          }
          await remember(env.DB, message, correction, "user-correction");
        }
        await logEvent(env.DB, "feedback", correction ? "Korrektur gespeichert" : "Bewertung gespeichert");
        return json({ ok: true, message: "Feedback gespeichert. Danke!" });
      }
      if (url.pathname === "/api/question" && request.method === "GET") {
        const question = QUESTIONS[Math.floor(Math.random() * QUESTIONS.length)];
        return json({ question: question.q, topic: question.tags });
      }
      if (url.pathname === "/api/teach" && request.method === "POST") {
        const body = await request.json();
        const question = String(body.question || "").trim().slice(0, 500);
        const answer = String(body.answer || "").trim().slice(0, 2000);
        if (!question || !answer) return json({ error: "Frage und Antwort werden benötigt." }, 400);
        await remember(env.DB, question, answer, "user-teaching");
        await logEvent(env.DB, "new-knowledge", "Neues Wissen vom Nutzer gespeichert");
        return json({ ok: true, message: "Danke! Ich habe deine Erklärung in meinem Gedächtnis gespeichert." });
      }
      if (url.pathname === "/api/learn" && request.method === "POST") {
        const result = await learningCycle(env, "manual");
        return json({ ok: true, result });
      }
      if (url.pathname === "/api/history" && request.method === "GET") {
        const rows = await env.DB.prepare("SELECT type,detail,created_at FROM events ORDER BY id DESC LIMIT 12").all();
        return json({ events: rows.results || [] });
      }
      return json({ error: "Route nicht gefunden." }, 404);
    } catch (error) {
      return json({ error: "AI PRO Fehler", detail: String(error?.message || error) }, 500);
    }
  },
  async scheduled(controller, env, ctx) {
    ctx.waitUntil(learningCycle(env, "cron").catch(async e => {
      await logEvent(env.DB, "error", String(e?.message || e));
    }));
  }
};

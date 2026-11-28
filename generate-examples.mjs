import fs from "node:fs";

const PATH = "training-data.json";
const LIMIT = 5000;
const PER_LABEL = 10;
const rows = JSON.parse(fs.readFileSync(PATH, "utf8"));
if (!Array.isArray(rows)) throw new Error("training-data.json muss ein Array sein.");

const wrappers = [
  q => "Kannst du mir dazu eine Antwort geben: " + q,
  q => "Ich habe eine Frage. " + q,
  q => "Bitte hilf mir bei diesem Thema: " + q,
  q => "Ich möchte mehr darüber erfahren: " + q,
  q => "Erkläre mir das bitte: " + q,
  q => "Was bedeutet das genau? " + q,
  q => "Ich lerne gerade und frage: " + q,
  q => "Kannst du die folgende Frage beantworten: " + q,
  q => "Ich brauche eine verständliche Erklärung für: " + q,
  q => "Erzähl mir bitte etwas zu diesem Thema: " + q
];
const normalize = s => String(s).toLowerCase().normalize("NFKD").replace(/[\u0300-\u036f]/g, "").replace(/[^a-z0-9äöüß]+/g, " ").trim();
const known = new Set(rows.map(x => normalize(x.text)));
const labels = [...new Set(rows.map(x => x.intent))];
let added = 0;
for (const label of labels) {
  const bases = rows.filter(x => x.intent === label && !x.generated);
  let made = 0;
  for (let offset = 0; made < PER_LABEL && offset < bases.length * wrappers.length * 3; offset++) {
    const base = bases[(offset * 7 + Math.floor(Date.now() / 1000)) % bases.length];
    const wrapper = wrappers[(offset + Math.floor(Date.now() / 60000)) % wrappers.length];
    const candidate = wrapper(base.text);
    const key = normalize(candidate);
    if (known.has(key) || candidate.length > 260) continue;
    known.add(key);
    rows.push({ text: candidate, intent: label, generated: true });
    made++;
    added++;
    if (rows.length >= LIMIT) break;
  }
  if (rows.length >= LIMIT) break;
}
fs.writeFileSync(PATH, JSON.stringify(rows, null, 2) + "\n");
console.log(JSON.stringify({ added, total: rows.length, labels, limit: LIMIT }));

import fs from "node:fs";

const PATH = "training-data.json";
const MAX_TOTAL = 6000;
const MAX_GENERATED_PER_LABEL = 500;
const PER_LABEL_PER_CYCLE = 50;
const rows = JSON.parse(fs.readFileSync(PATH, "utf8"));
if (!Array.isArray(rows)) throw new Error("training-data.json muss ein Array sein.");

const prefixes = [
  q => q,
  q => "Bitte beantworte: " + q,
  q => "Ich frage mich: " + q,
  q => "Kannst du mir sagen: " + q,
  q => "Erkläre bitte: " + q,
  q => "Meine Frage lautet: " + q,
  q => "Ich möchte wissen: " + q,
  q => "Hilf mir bei dieser Frage: " + q,
  q => "Was kannst du mir dazu sagen: " + q,
  q => "Gib mir eine Antwort auf: " + q,
  q => "Ich brauche Hilfe bei: " + q,
  q => "Kannst du das beantworten: " + q
];
const suffixes = [
  q => q,
  q => q + " Bitte einfach erklären.",
  q => q + " Ich hätte gern eine kurze Antwort.",
  q => q + " Kannst du das verständlich erklären?",
  q => q + " Was ist die Antwort?",
  q => q + " Bitte auf Deutsch.",
  q => q + " Erkläre es Schritt für Schritt.",
  q => q + " Ich möchte es genauer verstehen."
];
const normalize = s => String(s).toLowerCase().normalize("NFKD")
  .replace(/[\u0300-\u036f]/g, "").replace(/[^a-z0-9äöüß]+/g, " ").trim();
const known = new Set(rows.map(x => normalize(x.text)));
const labels = [...new Set(rows.filter(x => !x.generated).map(x => x.intent))];
let added = 0;
const byLabel = {};
for (const label of labels) {
  const bases = rows.filter(x => x.intent === label && !x.generated);
  const generatedCount = rows.filter(x => x.intent === label && x.generated).length;
  let made = 0;
  let cursor = generatedCount;
  const maxForLabel = Math.min(MAX_GENERATED_PER_LABEL - generatedCount, PER_LABEL_PER_CYCLE);
  const searchSpace = bases.length * prefixes.length * suffixes.length;
  while (made < maxForLabel && rows.length < MAX_TOTAL && cursor < searchSpace) {
    const baseIndex = cursor % bases.length;
    const variantIndex = Math.floor(cursor / bases.length);
    const prefix = prefixes[variantIndex % prefixes.length];
    const suffix = suffixes[Math.floor(variantIndex / prefixes.length) % suffixes.length];
    const base = bases[baseIndex];
    const candidate = suffix(prefix(base.text));
    cursor++;
    const key = normalize(candidate);
    if (!key || known.has(key) || candidate.length > 300) continue;
    known.add(key);
    rows.push({ text: candidate, intent: label, generated: true, parentText: base.text });
    made++;
    added++;
  }
  byLabel[label] = { original: bases.length, generated: generatedCount + made, added: made };
}
fs.writeFileSync(PATH, JSON.stringify(rows, null, 2) + "\n");
const report = { added, total: rows.length, byLabel, maxTotal: MAX_TOTAL };
fs.writeFileSync("generation-report.json", JSON.stringify(report, null, 2) + "\n");
console.log(JSON.stringify(report, null, 2));

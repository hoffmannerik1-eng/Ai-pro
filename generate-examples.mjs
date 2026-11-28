import fs from "node:fs";

const PATH = "training-data.json";
const MAX_TOTAL = 101000;
const MAX_GENERATED_PER_LABEL = 10000;
const PER_LABEL_PER_CYCLE = 10000;
const rows = JSON.parse(fs.readFileSync(PATH, "utf8"));
if (!Array.isArray(rows)) throw new Error("training-data.json muss ein Array sein.");

const prefixes = [
  q => q,
  q => "Bitte beantworte diese Frage: " + q,
  q => "Kannst du mir erklären: " + q,
  q => "Ich möchte gerne wissen: " + q,
  q => "Meine Frage ist: " + q,
  q => "Erkläre mir bitte: " + q,
  q => "Was bedeutet eigentlich: " + q,
  q => "Kannst du kurz sagen: " + q,
  q => "Ich brauche eine Erklärung zu: " + q,
  q => "Ich suche Informationen über: " + q,
  q => "Bitte hilf mir mit dieser Frage: " + q,
  q => "Was weißt du über: " + q,
  q => "Kannst du mir helfen bei: " + q,
  q => "Ich würde gerne verstehen: " + q,
  q => "Bitte gib mir Auskunft zu: " + q,
  q => "Erzähl mir etwas über: " + q,
  q => "Wie würdest du erklären: " + q,
  q => "Kannst du die Frage beantworten: " + q,
  q => "Ich habe eine Frage zu: " + q,
  q => "Bitte erkläre verständlich: " + q,
  q => "Ich will mehr erfahren über: " + q,
  q => "Was kannst du dazu sagen: " + q,
  q => "Kannst du das genauer erklären: " + q,
  q => "Ich möchte eine Antwort auf: " + q,
  q => "Bitte unterstütze mich bei: " + q,
  q => "Ich frage nach: " + q,
  q => "Kannst du mir zeigen: " + q,
  q => "Erkläre kurz das Thema: " + q,
  q => "Ich benötige Hilfe bei: " + q,
  q => "Bitte gib eine verständliche Erklärung zu: " + q,
  q => "Meine Frage dazu lautet: " + q,
  q => "Ich möchte eine einfache Erklärung für: " + q
];
const suffixes = [
  q => q,
  q => q + " Bitte einfach erklären.",
  q => q + " Bitte kurz beantworten.",
  q => q + " Kannst du das verständlich erklären?",
  q => q + " Was ist wichtig dazu?",
  q => q + " Bitte auf Deutsch antworten.",
  q => q + " Erkläre es Schritt für Schritt.",
  q => q + " Ich möchte es besser verstehen.",
  q => q + " Gib mir eine klare Antwort.",
  q => q + " Bitte ohne komplizierte Fachwörter.",
  q => q + " Kannst du ein Beispiel nennen?",
  q => q + " Bitte mit einer kurzen Erklärung.",
  q => q + " Was sollte ich darüber wissen?",
  q => q + " Bitte möglichst genau antworten.",
  q => q + " Kannst du es einfach formulieren?",
  q => q + " Ich hätte gern eine verständliche Antwort.",
  q => q + " Bitte erläutere die wichtigsten Punkte.",
  q => q + " Was bedeutet das genau?",
  q => q + " Bitte erkläre den Zusammenhang.",
  q => q + " Ich suche eine hilfreiche Antwort.",
  q => q + " Kannst du die Grundlagen erklären?",
  q => q + " Bitte beantworte das verständlich.",
  q => q + " Nenne mir die wichtigsten Informationen.",
  q => q + " Ich möchte mehr darüber lernen.",
  q => q + " Bitte beschreibe es genauer.",
  q => q + " Was ist die einfache Erklärung?",
  q => q + " Kannst du die Frage ausführlich beantworten?",
  q => q + " Bitte in einfachen Worten.",
  q => q + " Hilf mir, das Thema zu verstehen.",
  q => q + " Ich brauche eine sachliche Antwort.",
  q => q + " Bitte gib mir einen Überblick.",
  q => q + " Kannst du das zusammenfassen?"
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
  if (generatedCount + made < MAX_GENERATED_PER_LABEL) {
    throw new Error(`Could only create ${generatedCount + made} unique variants for ${label}; expected ${MAX_GENERATED_PER_LABEL}.`);
  }
  byLabel[label] = { original: bases.length, generated: generatedCount + made, added: made };
}
fs.writeFileSync(PATH, JSON.stringify(rows, null, 2) + "\n");
if (rows.length !== MAX_TOTAL) throw new Error(`Expected exactly ${MAX_TOTAL} unique examples, got ${rows.length}.`);
const report = { added, total: rows.length, byLabel, maxTotal: MAX_TOTAL, unique: known.size, note: "Generated rows are unique wording variants of existing examples, not new factual knowledge." };
fs.writeFileSync("generation-report.json", JSON.stringify(report, null, 2) + "\n");
console.log(JSON.stringify(report, null, 2));

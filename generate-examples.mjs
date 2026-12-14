import fs from "node:fs";

const PATH = "training-data.json";
const REPORT_PATH = "generation-report.json";
const TARGET_PER_LABEL = 10000;
const TARGET_TOTAL = 101000;

const rows = JSON.parse(fs.readFileSync(PATH, "utf8"));
if (!Array.isArray(rows)) throw new Error("training-data.json muss ein Array sein.");

// Always rebuild from the 1,000 hand-written seed questions.
// This prevents old synthetic variants from being multiplied again.
const originals = rows.filter(row => row && typeof row.text === "string" && row.intent && !row.generated);
const labels = [...new Set(originals.map(row => row.intent))];
if (labels.length !== 10) throw new Error("Expected 10 intent categories, found " + labels.length);
for (const label of labels) {
  const count = originals.filter(row => row.intent === label).length;
  if (count < 50) throw new Error("Not enough hand-written seed questions for " + label + ": " + count);
}

const prefixes = [
  q => q,
  q => "Bitte beantworte mir: " + q,
  q => "Kannst du mir erklären, " + q,
  q => "Ich möchte gerne wissen: " + q,
  q => "Meine Frage lautet: " + q,
  q => "Erkläre bitte: " + q,
  q => "Ich frage mich: " + q,
  q => "Kannst du kurz sagen: " + q,
  q => "Ich suche Informationen zu: " + q,
  q => "Bitte hilf mir bei der Frage: " + q,
  q => "Was weißt du über: " + q,
  q => "Kannst du mir dabei helfen: " + q,
  q => "Ich würde gerne verstehen: " + q,
  q => "Bitte gib mir Auskunft über: " + q,
  q => "Erzähl mir etwas zu: " + q,
  q => "Wie würdest du das erklären: " + q,
  q => "Ich habe eine Frage zu folgendem Thema: " + q,
  q => "Bitte erkläre verständlich: " + q,
  q => "Ich will mehr erfahren über: " + q,
  q => "Was kannst du dazu sagen: " + q,
  q => "Kannst du das genauer beschreiben: " + q,
  q => "Ich brauche eine Antwort auf: " + q,
  q => "Bitte unterstütze mich bei folgender Frage: " + q,
  q => "Kannst du mir zeigen: " + q,
  q => "Erkläre mir das Thema: " + q,
  q => "Ich benötige Hilfe bei: " + q,
  q => "Meine Frage dazu ist: " + q,
  q => "Ich möchte eine einfache Erklärung für: " + q,
  q => "Sag mir bitte: " + q,
  q => "Kannst du mir mehr erzählen über: " + q,
  q => "Hilf mir zu verstehen: " + q,
  q => "Ich möchte dazu etwas wissen: " + q
];

const suffixes = [
  q => q,
  q => q + " Bitte einfach erklären.",
  q => q + " Bitte kurz beantworten.",
  q => q + " Kannst du das verständlich erklären?",
  q => q + " Was ist dabei wichtig?",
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
  q => q + " Erläutere die wichtigsten Punkte.",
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

const normalize = value => String(value).toLowerCase().normalize("NFKD")
  .replace(/[\u0300-\u036f]/g, "")
  .replace(/[^a-z0-9äöüß]+/g, " ").trim();

const known = new Set();
for (const row of originals) {
  const key = normalize(row.text);
  if (!key || known.has(key)) throw new Error("Duplicate or empty original example: " + row.text);
  known.add(key);
}

const output = originals.map(row => ({ text: row.text, intent: row.intent }));
const report = { added: 0, total: 0, byLabel: {}, targetPerLabel: TARGET_PER_LABEL,
  note: "100000 synthetic paraphrases are generated from 1000 hand-written seed questions. They improve wording coverage but do not add new facts or topics." };

for (const label of labels) {
  const bases = originals.filter(row => row.intent === label);
  const target = TARGET_PER_LABEL;
  let added = 0;
  let cursor = 0;
  const maxAttempts = bases.length * prefixes.length * suffixes.length;
  while (added < target && cursor < maxAttempts) {
    // Interleave base questions and wrapper combinations so each seed gets
    // broad wording coverage before any one seed dominates.
    const baseIndex = cursor % bases.length;
    const variantIndex = Math.floor(cursor / bases.length);
    const prefixIndex = variantIndex % prefixes.length;
    const suffixIndex = Math.floor(variantIndex / prefixes.length) % suffixes.length;
    const base = bases[baseIndex];
    const candidate = suffixes[suffixIndex](prefixes[prefixIndex](base.text))
      .replace(/\s+/g, " ").trim();
    cursor++;
    const key = normalize(candidate);
    if (!key || known.has(key) || candidate.length > 300) continue;
    known.add(key);
    output.push({ text: candidate, intent: label, generated: true, parentText: base.text });
    added++;
  }
  if (added !== target) {
    throw new Error("Could only generate " + added + " unique variants for " + label + "; expected " + target);
  }
  report.added += added;
  report.byLabel[label] = { original: bases.length, generated: added, total: bases.length + added };
}

if (output.length !== TARGET_TOTAL || known.size !== TARGET_TOTAL) {
  throw new Error("Expected exactly " + TARGET_TOTAL + " unique examples; got " + output.length);
}
report.total = output.length;
report.unique = known.size;
fs.writeFileSync(PATH, JSON.stringify(output, null, 2) + "\n");
fs.writeFileSync(REPORT_PATH, JSON.stringify(report, null, 2) + "\n");
console.log(JSON.stringify(report, null, 2));

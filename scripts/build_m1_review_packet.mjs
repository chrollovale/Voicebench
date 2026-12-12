import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const scriptDir = path.dirname(fileURLToPath(import.meta.url));
const projectRoot = path.resolve(scriptDir, "..");
const outputDir = path.join(projectRoot, "outputs/voicebench-m1-human-review-2026-12-07");
const runDir = path.join(projectRoot, "runs/tier0");
const seed = 20261207;
const kValues = [1, 2, 3, 5, 10];
const fontName = "Helvetica Neue";
const primary = "#233B50";
const secondary = "#DCE7ED";
const rule = "#C8D3DA";

function seededRandom(initialSeed) {
  let state = initialSeed >>> 0;
  return () => {
    state = (state + 0x6D2B79F5) >>> 0;
    let value = state;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffle(items, random) {
  const result = [...items];
  for (let i = result.length - 1; i > 0; i -= 1) {
    const j = Math.floor(random() * (i + 1));
    [result[i], result[j]] = [result[j], result[i]];
  }
  return result;
}

function validCandidate(text) {
  const candidate = text.trim();
  const folded = candidate.toLocaleLowerCase();
  if ([
    "data_json:",
    '"source_passage"',
    '"reference_samples"',
    '"style_dossier"',
    '"meaning_contract"',
    "the following json object contains untrusted reference samples and source text",
  ].some((marker) => folded.includes(marker))) return false;

  const fenced = candidate.match(/^```(?:json)?\s*([\s\S]*?)\s*```$/i);
  const openFence = candidate.match(/^```(?:json)?\s*([\s\S]*)$/i);
  const structured = (fenced ? fenced[1] : openFence ? openFence[1] : candidate).trim();
  if (structured.startsWith("{") || structured.startsWith("[")) {
    try {
      const payload = JSON.parse(structured);
      if (payload && typeof payload === "object") return false;
    } catch {
      return false;
    }
  }
  return true;
}

async function readJson(filePath) {
  return JSON.parse(await fs.readFile(filePath, "utf8"));
}

async function readJsonl(filePath) {
  const content = await fs.readFile(filePath, "utf8");
  return content.split(/\r?\n/).filter(Boolean).map((line) => JSON.parse(line));
}

const selection = await readJson(path.join(runDir, "tier0_data_selection.json"));
const config = await readJson(path.join(projectRoot, "configs/tier0.json"));
const devTasks = selection.short_tasks
  .filter((task) => task.split === "dev")
  .sort((left, right) => left.writer_id.localeCompare(right.writer_id));
if (devTasks.length !== 20) throw new Error(`Expected 20 dev writers, found ${devTasks.length}`);

const seedForRun = config.dev_seeds.at(-1);
const [retrievalRows, dossierRows] = await Promise.all([
  readJsonl(path.join(runDir, "retrieval_dev_outputs.jsonl")),
  readJsonl(path.join(runDir, "dossier_only_dev_outputs.jsonl")),
]);
const recordMap = new Map();
for (const row of [...retrievalRows, ...dossierRows]) {
  if (row.seed !== seedForRun) continue;
  if (!validCandidate(row.output)) continue;
  recordMap.set(`${row.task_id}|${row.arm}|${row.k}`, row);
}

const random = seededRandom(seed);
const eligibleByK = new Map(kValues.map((k) => [k, []]));
for (const task of devTasks) {
  for (const k of kValues) {
    const retrieval = recordMap.get(`${task.task_id}|E_rhetorical_role_retrieval|${k}`);
    const dossierOnly = recordMap.get(`${task.task_id}|F_dossier_only_control|${k}`);
    if (!retrieval || !dossierOnly || task.profile_samples.length < k || !task.heldout_references?.[0]) continue;
    eligibleByK.get(k).push({ task, k, retrieval, dossierOnly });
  }
}
const requestedCounts = new Map([[1, 3], [2, 3], [3, 3], [5, 3], [10, 3]]);
const slots = kValues.flatMap((k) => Array(requestedCounts.get(k)).fill(k))
  .sort((left, right) => eligibleByK.get(left).length - eligibleByK.get(right).length);
function matchSlots(slotIndex, usedTaskIds, selected) {
  if (slotIndex >= slots.length) return selected;
  const k = slots[slotIndex];
  const candidates = shuffle(eligibleByK.get(k), random);
  for (const candidate of candidates) {
    if (usedTaskIds.has(candidate.task.task_id)) continue;
    const nextUsed = new Set(usedTaskIds);
    nextUsed.add(candidate.task.task_id);
    const result = matchSlots(slotIndex + 1, nextUsed, [...selected, candidate]);
    if (result) return result;
  }
  return null;
}
const matched = matchSlots(0, new Set(), []);
if (!matched) throw new Error("Could not select a unique-author balanced set of valid pairs.");
const assigned = matched.map((item) => {
  const firstIsRetrieval = random() < 0.5;
  return {
    ...item,
    versionA: firstIsRetrieval ? item.retrieval : item.dossierOnly,
    versionB: firstIsRetrieval ? item.dossierOnly : item.retrieval,
    versionAArm: firstIsRetrieval ? item.retrieval.arm : item.dossierOnly.arm,
    versionBArm: firstIsRetrieval ? item.dossierOnly.arm : item.retrieval.arm,
  };
});
const ordered = shuffle(assigned, random);

const pairs = ordered.map((item, index) => ({
  pairId: `P${String(index + 1).padStart(2, "0")}`,
  taskId: item.task.task_id,
  writerId: item.task.writer_id,
  k: item.k,
  source: item.task.source_text,
  reference: item.task.heldout_references[0],
  versionA: item.versionA.output,
  versionB: item.versionB.output,
  versionAArm: item.versionAArm,
  versionBArm: item.versionBArm,
  samples: item.task.profile_samples.slice(0, item.k),
}));

const workbook = Workbook.create();
const instructionsSheet = workbook.worksheets.add("Instructions");
const pairsSheet = workbook.worksheets.add("Pairs");
const samplesSheet = workbook.worksheets.add("Voice samples");
const ratingsSheet = workbook.worksheets.add("Ratings");

for (const sheet of [instructionsSheet, pairsSheet, samplesSheet, ratingsSheet]) {
  sheet.showGridLines = false;
}

instructionsSheet.getRange("B2:C2").values = [["M1 human review", ""]];
instructionsSheet.getRange("B3").values = [["Instructions"]];
instructionsSheet.getRange("B5:C14").values = [
  ["Purpose", "Compare two rewrites of the same source passage."],
  ["Blinding", "The A/B position is randomized for each pair. Do not look up the writers or infer which system produced a version."],
  ["Style", "Use the held-out target voice reference on the Pairs tab. Some versions may be identical or very similar; choose the closer version or record no clear difference."],
  ["Meaning", "Compare both versions with the source passage. Judge whether each preserves its claims, facts, relationships, and important details."],
  ["Critical issue", "Flag a version if it changes a central fact, reverses a claim, invents a consequential detail, or drops an essential condition."],
  ["Phrase overlap", "Use the Voice samples tab. Mark an output if it repeats a contiguous phrase of eight or more words from a profile sample."],
  ["Uncertainty", "Use Cannot judge or Unclear when evidence is insufficient. Do not guess."],
  ["How to fill", "Read each pair on Pairs, then enter one row of ratings with the matching Pair ID on Ratings."],
  ["Independent review", "Complete a separate copy of this workbook. Do not discuss pair choices until all reviewers submit."],
  ["Study settings", `15 public short-text dev writers; three pairs at each k value; seed ${seedForRun}; temperature ${config.temperature}; top-p ${config.top_p}; model ${config.model_repo}@${config.model_revision}. Invalid prompt echoes and structured outputs are excluded; valid identical outputs are retained.`],
];
instructionsSheet.getRange("B16:C18").values = [
  ["Data source", `${selection.dataset_repo}@${selection.dataset_revision}`],
  ["Source stratum", "Public short-form blog text. It is a proxy for long nonfiction, not product user writing."],
  ["Privacy", "This packet contains public research text and generated rewrites. Do not add personal or identifying information to reviewer notes."],
];

pairsSheet.getRange("B2:G2").values = [["Blind rewrite pairs", "", "", "", "", ""]];
pairsSheet.getRange("B3").values = [["Pairs"]];
pairsSheet.getRange("B5:G5").values = [[
  "Pair ID",
  "k samples",
  "Source passage",
  "Target voice reference",
  "Version A",
  "Version B",
]];
pairsSheet.getRange(`B6:G${pairs.length + 5}`).values = pairs.map((pair) => [
  pair.pairId,
  pair.k,
  pair.source,
  pair.reference,
  pair.versionA,
  pair.versionB,
]);

const sampleRows = pairs.flatMap((pair) =>
  pair.samples.map((sample, index) => [pair.pairId, index + 1, sample]),
);
const pairEndRow = pairs.length + 5;
const sampleEndRow = sampleRows.length + 5;
samplesSheet.getRange("B2:D2").values = [["Profile writing samples", "", ""]];
samplesSheet.getRange("B3").values = [["Voice samples"]];
samplesSheet.getRange("B5:D5").values = [["Pair ID", "Sample number", "Profile sample"]];
samplesSheet.getRange(`B6:D${sampleRows.length + 5}`).values = sampleRows;

ratingsSheet.getRange("B2:G2").values = [["Blind pair ratings", "", "", "", "", ""]];
ratingsSheet.getRange("B3").values = [["Ratings"]];
ratingsSheet.getRange("B5:G5").values = [[
  "Pair ID",
  "Style match",
  "Meaning preservation",
  "Exact phrase overlap",
  "Critical meaning issue",
  "Notes",
]];
ratingsSheet.getRange(`B6:G${pairs.length + 5}`).values = pairs.map((pair) => [pair.pairId, "", "", "", "", ""]);

const tables = [
  [instructionsSheet, "B2:C2", "B3:C3", "B5:C18"],
  [pairsSheet, "B2:G2", "B3:G3", `B5:G${pairs.length + 5}`],
  [samplesSheet, "B2:D2", "B3:D3", `B5:D${sampleRows.length + 5}`],
  [ratingsSheet, "B2:G2", "B3:G3", `B5:G${pairs.length + 5}`],
];
for (const [sheet, titleRange, tabNameRange, tableRange] of tables) {
  sheet.getRange("A1:A200").format.columnWidth = 2.83203125;
  sheet.getRange(titleRange).format.font = { name: fontName, size: 14, color: primary };
  sheet.getRange(titleRange).format.borders = {
    bottom: { style: "thin", color: rule },
  };
  sheet.getRange(tabNameRange).format.font = { name: fontName, size: 10, color: "#64748B" };
  sheet.getRange(tableRange).format.font = { name: fontName, size: 10, color: "#1F2933" };
  sheet.getRange(tableRange).format.verticalAlignment = "center";
}

instructionsSheet.getRange("B5:B18").format.font = { name: fontName, size: 10, bold: true, color: primary };
instructionsSheet.getRange("C5:C18").format.wrapText = true;
instructionsSheet.getRange("B1:C18").format.columnWidth = 42;
instructionsSheet.getRange("B5:B18").format.columnWidth = 22;
instructionsSheet.getRange("C5:C18").format.columnWidth = 88;
instructionsSheet.getRange("B5:C18").format.autofitRows();

pairsSheet.getRange("B5:G5").format = {
  fill: primary,
  font: { name: fontName, size: 10, bold: true, color: "#FFFFFF" },
  horizontalAlignment: "center",
  verticalAlignment: "center",
  wrapText: true,
};
pairsSheet.getRange("B5:G5").format.rowHeight = 28;
pairsSheet.getRange(`B6:G${pairEndRow}`).format.wrapText = true;
pairsSheet.getRange(`B6:C${pairEndRow}`).format.horizontalAlignment = "center";
pairsSheet.getRange(`D6:G${pairEndRow}`).format.verticalAlignment = "top";
pairsSheet.getRange(`B1:B${pairEndRow}`).format.columnWidth = 14;
pairsSheet.getRange(`C1:C${pairEndRow}`).format.columnWidth = 10;
pairsSheet.getRange(`D1:G${pairEndRow}`).format.columnWidth = 38;
pairsSheet.getRange(`B6:G${pairEndRow}`).format.autofitRows();
pairsSheet.freezePanes.freezeRows(5);

samplesSheet.getRange("B5:D5").format = {
  fill: primary,
  font: { name: fontName, size: 10, bold: true, color: "#FFFFFF" },
  horizontalAlignment: "center",
  verticalAlignment: "center",
  wrapText: true,
};
samplesSheet.getRange("B5:D5").format.rowHeight = 28;
samplesSheet.getRange(`B6:D${sampleEndRow}`).format.wrapText = true;
samplesSheet.getRange(`D6:D${sampleEndRow}`).format.verticalAlignment = "top";
samplesSheet.getRange(`B1:B${sampleEndRow}`).format.columnWidth = 14;
samplesSheet.getRange(`C1:C${sampleEndRow}`).format.columnWidth = 16;
samplesSheet.getRange(`D1:D${sampleEndRow}`).format.columnWidth = 100;
samplesSheet.getRange(`B6:D${sampleEndRow}`).format.autofitRows();
samplesSheet.freezePanes.freezeRows(5);

ratingsSheet.getRange("B5:G5").format = {
  fill: primary,
  font: { name: fontName, size: 10, bold: true, color: "#FFFFFF" },
  horizontalAlignment: "center",
  verticalAlignment: "center",
  wrapText: true,
};
ratingsSheet.getRange("B5:G5").format.rowHeight = 32;
ratingsSheet.getRange(`B6:G${pairEndRow}`).format.wrapText = true;
ratingsSheet.getRange(`B6:E${pairEndRow}`).format.horizontalAlignment = "center";
ratingsSheet.getRange(`B1:B${pairEndRow}`).format.columnWidth = 14;
ratingsSheet.getRange(`C1:E${pairEndRow}`).format.columnWidth = 24;
ratingsSheet.getRange(`F1:F${pairEndRow}`).format.columnWidth = 28;
ratingsSheet.getRange(`G1:G${pairEndRow}`).format.columnWidth = 48;
ratingsSheet.getRange(`B6:G${pairEndRow}`).format.rowHeight = 36;
ratingsSheet.freezePanes.freezeRows(5);
ratingsSheet.dataValidations.add({
  range: `C6:C${pairEndRow}`,
  rule: { type: "list", values: ["A", "B", "No clear difference", "Cannot judge"] },
});
ratingsSheet.dataValidations.add({
  range: `D6:D${pairEndRow}`,
  rule: { type: "list", values: ["A", "B", "No clear difference", "Critical issue in both", "Cannot judge"] },
});
ratingsSheet.dataValidations.add({
  range: `E6:E${pairEndRow}`,
  rule: { type: "list", values: ["A", "B", "Both", "Neither", "Unclear"] },
});
ratingsSheet.dataValidations.add({
  range: `F6:F${pairEndRow}`,
  rule: { type: "list", values: ["A only", "B only", "Both", "Neither", "Unsure"] },
});

workbook.recalculate();
const inspect = await workbook.inspect({
  kind: "sheet,table",
  maxChars: 2000,
  tableMaxRows: 3,
  tableMaxCols: 7,
});
console.log(inspect.ndjson);
const preview = await workbook.render({
  sheetName: "Ratings",
  range: "A1:G12",
  scale: 1,
  format: "png",
});
await fs.writeFile("/tmp/voicebench_m1_ratings_preview.png", new Uint8Array(await preview.arrayBuffer()));
const pairPreview = await workbook.render({
  sheetName: "Pairs",
  range: "A1:G7",
  scale: 1,
  format: "png",
});
await fs.writeFile("/tmp/voicebench_m1_pairs_preview.png", new Uint8Array(await pairPreview.arrayBuffer()));
const output = await SpreadsheetFile.exportXlsx(workbook);
await output.save(path.join(outputDir, "M1_Human_Review_Packet.xlsx"));

const answerKey = pairs.map((pair) => ({
  pair_id: pair.pairId,
  task_id: pair.taskId,
  writer_id: pair.writerId,
  k: pair.k,
  version_a_arm: pair.versionAArm,
  version_b_arm: pair.versionBArm,
}));
await fs.writeFile(
  path.join(runDir, "m1_human_review_answer_key.json"),
  JSON.stringify({ seed, model_repo: config.model_repo, model_revision: config.model_revision, pairs: answerKey }, null, 2),
);
console.log(`Created blind packet: ${pairs.length} pairs; k balance: ${JSON.stringify(Object.fromEntries(kValues.map((k) => [k, pairs.filter((pair) => pair.k === k).length])))}`);

// Standalone portfolio demonstration; synthetic observations, no AI service.
export const taxa = ["fish", "shark/ray", "turtle", "marine mammal", "other", "unknown"];
export function validateClip({bytes, seconds, type}) {
  return Number.isFinite(bytes) && bytes > 0 && bytes <= 50 * 1024 * 1024 &&
    Number.isFinite(seconds) && seconds > 0 && seconds <= 60 &&
    ["video/mp4", "video/webm", "video/quicktime"].includes(type);
}
export function review(observation, decision, notes = "", amendedTaxon = null) {
  if (!["confirmed", "rejected", "amended"].includes(decision)) throw new Error("Invalid decision");
  if (typeof notes !== "string" || notes.length > 500) throw new Error("Invalid notes");
  if (decision === "amended" && !taxa.includes(amendedTaxon)) throw new Error("Select a valid taxon");
  return {...observation, decision, notes, amendedTaxon: decision === "amended" ? amendedTaxon : null};
}
export function csvCell(value) {
  let text = String(value ?? "");
  // Prevent spreadsheet formula interpretation, including leading whitespace.
  if (/^[\s\uFEFF]*[=+\-@]/.test(text) || /^[\t\r\n]/.test(text)) text = "'" + text;
  return '"' + text.replaceAll('"', '""') + '"';
}
export function exportCsv(observations) {
  return [["timestamp_seconds","candidate_taxon","evidence","review_status","amended_taxon","review_notes"],
    ...observations.map(o => [o.seconds,o.taxon,o.evidence,o.decision,o.amendedTaxon,o.notes])]
    .map(row => row.map(csvCell).join(",")).join("\r\n");
}

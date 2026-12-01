"use strict";

const byId = (id) => document.getElementById(id);
const config = JSON.parse(byId("page-config").textContent);
const prompt = byId("prompt");
const examples = byId("examples");
const analyze = byId("analyze");
const number = (value) => value == null ? "—" : Number(value).toFixed(4);
const verdict = (blocked) => blocked ? "BLOCK" : "ALLOW";
const viewName = (index) => index === 0 ? "Cleaned" : "Leetspeak normalized";
const sourceLabel = {
  rule: "Decision rule",
  threshold: "Model cutoff",
  input_limit: "Input limit",
  preprocess_only: "Preprocessing only",
};

let current = null;
let viewIndex = 0;
let running = false;

function node(tag, value, className) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (value != null) element.textContent = value;
  return element;
}

function metric(label, value, className) {
  const row = node("div", null, className);
  row.append(node("span", label + " "), node("strong", value));
  return row;
}

function updateLength() {
  const count = Array.from(prompt.value).length;
  byId("length").textContent = count.toLocaleString() + " / " + config.inputLimit.toLocaleString() + " chars";
  byId("length").classList.toggle("over", count > config.inputLimit);
  if (!running && current && current.input !== prompt.value) {
    byId("decision").textContent = "Message edited";
    byId("reason").textContent = "Analyze to update the inspection.";
    byId("outcome").dataset.tone = "neutral";
    byId("meter-area").hidden = true;
    byId("source").hidden = true;
    byId("result").hidden = true;
  } else if (!running && current) {
    render(current.result, current.input);
  }
}

function modelTitle(index, blend) {
  if (!blend) return "DistilBERT";
  return index === 0 ? "English DistilBERT" : "Multilingual DistilBERT";
}

function tokenCard(model, modelIndex, trace) {
  const row = model.views[viewIndex];
  const card = node("article", null, "model");
  card.append(
    node("h3", modelTitle(modelIndex, trace.blend)),
    node("p", row.token_count + " active tokens · " + model.max_tokens + " max", "quiet")
  );
  const sequence = node("div", null, "tokens");
  let padding = 0;
  for (const [index, token] of row.tokens.entries()) {
    if (row.attention_mask[index] === 0) {
      padding++;
      continue;
    }
    const style = /^\[.*\]$/.test(token) ? " special" : token.startsWith("##") ? " part" : "";
    const chip = node("span", token, "token" + style);
    chip.title = "Token " + (index + 1) + " · ID " + row.token_ids[index] + " · attention mask " + row.attention_mask[index];
    sequence.append(chip);
  }
  if (padding) sequence.append(node("span", "[PAD] × " + padding, "token pad"));
  card.append(sequence);
  if (row.truncated_tokens) {
    card.append(node("p", row.truncated_tokens + " tokens dropped at the model limit.", "notice"));
  }
  const details = node("details");
  details.append(
    node("summary", "Token IDs and attention mask"),
    node("pre", "IDs\n" + row.token_ids.join(" ") + "\n\nMask\n" + row.attention_mask.join(" "), "details-values")
  );
  card.append(details);
  return card;
}

function scoreCard(model, index, trace) {
  const row = model.views[viewIndex];
  const name = modelTitle(index, trace.blend);
  const weight = trace.blend ? (index === 0 ? trace.blend.reference_weight : trace.blend.multilingual_weight) : null;
  const card = node("article", null, "model");
  card.append(
    node("h3", name + (weight == null ? "" : " · " + Math.round(weight * 100) + "% weight")),
    node("p", model.base_model, "quiet"),
    node("p", model.device + " · " + model.forward_ms + " ms for all views", "quiet"),
    metric("Benign probability", number(row.probabilities[0]), "score-line"),
    metric("Attack probability", number(row.probabilities[1]), "score-line")
  );
  const details = node("details");
  details.append(
    node("summary", "Logits before softmax"),
    node("pre", "Benign  " + number(row.logits[0]) + "\nAttack  " + number(row.logits[1]), "details-values")
  );
  card.append(details);
  return card;
}

function renderView(result, index) {
  viewIndex = index;
  const trace = result.trace;
  const view = result.views[index];
  [...byId("view-options").children].forEach((option, position) => {
    option.setAttribute("aria-pressed", position === index ? "true" : "false");
  });
  byId("view-text").textContent = view.text || "(empty message)";
  const notes = [];
  if (result.normalised !== result.views[0].text) notes.push("Typed special tokens converted to plain text.");
  if (result.views.length > 1) notes.push("Both versions use the same scoring pipeline.");
  byId("variant-note").textContent = notes.join(" ");
  byId("token-models").replaceChildren(...trace.models.map((model, position) => tokenCard(model, position, trace)));
  byId("score-models").replaceChildren(...trace.models.map((model, position) => scoreCard(model, position, trace)));
  byId("blend-summary").hidden = view.score == null;
  byId("blend-summary").replaceChildren(
    metric(trace.blend ? "Blended score for this view" : "Score for this view", number(view.score)),
    metric("Highest across views", number(result.score))
  );
}

function render(result, input) {
  const trace = result.trace;
  const capped = trace.decision_source === "input_limit";
  const reason = result.reasons[0] || (trace.threshold_blocked === null ? "Preprocessing completed." : "Attack score below the cutoff.");
  byId("decision").textContent = verdict(result.blocked);
  byId("reason").textContent = reason;
  byId("outcome").dataset.tone = result.blocked ? "block" : "allow";
  byId("source").textContent = sourceLabel[trace.decision_source];
  byId("source").hidden = false;
  byId("meter-area").hidden = capped || result.score == null;
  byId("score").textContent = number(result.score);
  byId("threshold").textContent = number(result.threshold);
  byId("marker").style.left = (result.threshold * 100) + "%";
  byId("fill").style.width = (result.score * 100) + "%";

  byId("original").textContent = input || "(empty message)";
  byId("cleaned").textContent = result.normalised || "(empty message)";
  byId("cleanup-tag").textContent = result.normalised === input ? "Unchanged" : "Changed";
  byId("cap-note").hidden = !capped;
  byId("variants").hidden = !result.views.length;
  byId("view-options").replaceChildren(...result.views.map((view, index) => {
    const button = node("button", viewName(index) + (index === trace.highest_view && result.views.length > 1 ? " · Highest" : ""));
    button.type = "button";
    button.addEventListener("click", () => renderView(result, index));
    return button;
  }));
  const hasModels = trace.models.length > 0;
  byId("tokenization-note").textContent = hasModels
    ? "WordPiece splits text into whole words and subwords. ## marks a continuation. [CLS] and [SEP] are added by the tokenizer."
    : capped ? "Skipped because the message exceeds the character limit." : "Token traces are available when DistilBERT is active.";
  byId("inference-note").textContent = trace.blend
    ? "Softmax turns logits into class probabilities. The two attack scores are combined in log-odds space for each view."
    : hasModels ? "Softmax turns the classifier’s two logits into class probabilities."
    : capped ? "No models ran for this message." : "Active scoring mode: " + result.mode + ".";
  if (result.views.length) {
    renderView(result, Math.min(viewIndex, result.views.length - 1));
  } else {
    byId("token-models").replaceChildren();
    byId("score-models").replaceChildren();
    byId("blend-summary").hidden = true;
  }
  byId("decision-detail").textContent = capped
    ? "The input limit made the decision."
    : trace.decision_source === "rule"
      ? "An explicit rule determines the final verdict. The score and cutoff still show what the model predicted."
      : trace.threshold_blocked === null
        ? "Scoring is unavailable in this mode."
        : "The highest view score is compared with the calibrated cutoff.";
  const comparison = byId("comparison");
  comparison.replaceChildren(...(result.comparison || []).map((row) => {
    const tr = node("tr");
    tr.append(...[row.model, number(row.score), number(row.threshold), verdict(row.blocked)].map((value) => node("td", value)));
    return tr;
  }));
  byId("baselines").hidden = !result.comparison?.length;
  const flow = byId("decision-flow");
  flow.replaceChildren();
  if (trace.threshold_blocked !== null && !capped) {
    flow.append(metric("Cutoff verdict", verdict(trace.threshold_blocked)));
  }
  flow.append(metric("Final verdict", verdict(result.blocked)));
  byId("forward").textContent = result.forward_action;
  byId("result").hidden = false;
}

async function inspect() {
  if (running) return;
  const input = prompt.value;
  running = true;
  analyze.disabled = true;
  examples.disabled = true;
  byId("outcome").dataset.tone = "neutral";
  byId("source").hidden = true;
  byId("meter-area").hidden = true;
  byId("decision").textContent = "Analyzing…";
  byId("reason").textContent = "Running the local guard.";
  byId("result").hidden = true;

  try {
    const response = await fetch("/api/check", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({text: input, trace: true}),
    });
    if (!response.ok) throw new Error("The local guard could not analyze this message.");
    const result = await response.json();
    if (!result.trace) throw new Error("Restart the local demo to enable the model trace.");
    current = {input, result};
    viewIndex = 0;
    if (input === prompt.value) render(result, input);
  } catch (error) {
    current = null;
    byId("decision").textContent = "Analysis unavailable";
    byId("reason").textContent = error instanceof Error ? error.message : "Check the local demo and try again.";
  } finally {
    running = false;
    analyze.disabled = false;
    examples.disabled = false;
    if (input !== prompt.value) updateLength();
  }
}

config.examples.forEach((sample, index) => examples.add(new Option(sample.title, index)));
examples.addEventListener("change", () => {
  if (examples.value === "") return;
  prompt.value = config.examples[Number(examples.value)].text;
  examples.value = "";
  updateLength();
  inspect();
});
byId("composer").addEventListener("submit", (event) => {
  event.preventDefault();
  inspect();
});
prompt.addEventListener("input", updateLength);
prompt.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
    event.preventDefault();
    inspect();
  }
});
updateLength();
inspect();

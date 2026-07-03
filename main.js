const textInput = document.querySelector("#textInput");
const scanButton = document.querySelector("#scanButton");
const clearButton = document.querySelector("#clearButton");
const sampleButton = document.querySelector("#sampleButton");
const statusEl = document.querySelector("#status");
const latencyEl = document.querySelector("#latency");
const maskedTextEl = document.querySelector("#maskedText");
const detectionsEl = document.querySelector("#detections");
const countEl = document.querySelector("#count");
const revealButton = document.querySelector("#revealButton");

const sampleText = textInput.value;
let ready = false;
let scanning = false;
let revealing = false;
let lastResult = null;
let lastScannedText = "";

const worker = new Worker("./pii-worker.js");

worker.addEventListener("message", (event) => {
  const message = event.data;

  if (message.type === "ready") {
    ready = true;
    scanButton.disabled = !textInput.value.trim();
    setStatus("Ready", "ready");
    return;
  }

  if (message.type === "result") {
    scanning = false;
    scanButton.disabled = !ready || !textInput.value.trim();
    scanButton.textContent = "Scan text";
    latencyEl.textContent = `${Math.round(message.elapsedMs)} ms`;
    renderResult(message);
    return;
  }

  if (message.type === "error") {
    scanning = false;
    scanButton.disabled = !ready || !textInput.value.trim();
    scanButton.textContent = "Scan text";
    setStatus(message.message || "Model error", "error");
  }
});

worker.addEventListener("error", (event) => {
  scanning = false;
  scanButton.disabled = true;
  setStatus(event.message || "Worker failed", "error");
});

scanButton.addEventListener("click", () => {
  scan();
});

textInput.addEventListener("input", () => {
  scanButton.disabled = !ready || scanning || !textInput.value.trim();
});

clearButton.addEventListener("click", () => {
  textInput.value = "";
  latencyEl.textContent = "";
  lastResult = null;
  lastScannedText = "";
  revealing = false;
  revealButton.textContent = "Reveal";
  revealButton.disabled = true;
  maskedTextEl.replaceChildren();
  renderDetections([]);
  scanButton.disabled = true;
  textInput.focus();
});

sampleButton.addEventListener("click", () => {
  textInput.value = sampleText;
  scanButton.disabled = !ready || scanning;
  scan();
});

revealButton.addEventListener("click", () => {
  revealing = !revealing;
  revealButton.textContent = revealing ? "Hide" : "Reveal";
  renderOutput();
});

function scan() {
  const text = textInput.value.trim();
  if (!ready || scanning || !text) {
    return;
  }

  scanning = true;
  scanButton.disabled = true;
  scanButton.textContent = "Scanning";
  setStatus("Scanning", "ready");
  worker.postMessage({ type: "scan", text });
}

function renderResult(result) {
  setStatus("Ready", "ready");
  lastResult = result;
  lastScannedText = textInput.value.trim();
  revealing = false;
  revealButton.textContent = "Reveal";
  revealButton.disabled = !result.entities?.length;
  renderOutput();
  renderDetections(result.entities || []);
}

function renderOutput() {
  if (!lastResult) {
    maskedTextEl.replaceChildren();
    return;
  }

  if (!revealing) {
    maskedTextEl.textContent = lastResult.maskedText || "";
    return;
  }

  maskedTextEl.replaceChildren(...buildRevealedFragments(lastScannedText, lastResult.entities || []));
}

function buildRevealedFragments(text, entities) {
  const fragments = [];
  let cursor = 0;

  for (const entity of entities) {
    if (entity.start > cursor) {
      fragments.push(document.createTextNode(text.slice(cursor, entity.start)));
    }

    const mark = document.createElement("mark");
    mark.className = "pii-mark";
    mark.dataset.label = entity.type.replaceAll("_", " ");
    mark.textContent = text.slice(entity.start, entity.end);
    fragments.push(mark);
    cursor = entity.end;
  }

  if (cursor < text.length) {
    fragments.push(document.createTextNode(text.slice(cursor)));
  }

  return fragments;
}

function renderDetections(entities) {
  countEl.textContent = `${entities.length} ${entities.length === 1 ? "span" : "spans"}`;

  if (!entities.length) {
    detectionsEl.className = "detections empty";
    detectionsEl.textContent = "No PII detected.";
    return;
  }

  detectionsEl.className = "detections";
  detectionsEl.replaceChildren(
    ...entities.map((entity) => {
      const item = document.createElement("article");
      item.className = "detection";

      const label = document.createElement("strong");
      label.textContent = entity.type.replaceAll("_", " ");

      const value = document.createElement("code");
      value.textContent = entity.text;
      value.title = entity.text;

      const meta = document.createElement("span");
      meta.textContent = `${Math.round(entity.score * 100)}% confidence`;

      item.append(label, value, meta);
      return item;
    }),
  );
}

function setStatus(text, className = "") {
  statusEl.textContent = text;
  statusEl.className = `status ${className}`.trim();
}

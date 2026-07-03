importScripts("https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.min.js");

const MODEL_BASE = "https://huggingface.co/nationaldesignstudio/rampart/resolve/main";
const MODEL_URL = `${MODEL_BASE}/onnx/model_q4.onnx`;
const VOCAB_URL = `${MODEL_BASE}/vocab.txt`;
const CONFIG_URL = `${MODEL_BASE}/config.json`;
const MAX_WORDPIECES = 510;

let sessionPromise;

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";

self.addEventListener("message", async (event) => {
  const message = event.data;

  if (message.type !== "scan") {
    return;
  }

  try {
    const model = await getModel();
    const started = performance.now();
    const result = await scanText(model, message.text);
    self.postMessage({
      type: "result",
      elapsedMs: performance.now() - started,
      ...result,
    });
  } catch (error) {
    self.postMessage({
      type: "error",
      message: error instanceof Error ? error.message : String(error),
    });
  }
});

getModel()
  .then(() => {
    self.postMessage({ type: "ready" });
  })
  .catch((error) => {
    self.postMessage({
      type: "error",
      message: error instanceof Error ? error.message : String(error),
    });
  });

function getModel() {
  if (!sessionPromise) {
    sessionPromise = loadModel();
  }
  return sessionPromise;
}

async function loadModel() {
  const [vocabText, config, modelBytes] = await Promise.all([
    fetchText(VOCAB_URL),
    fetchJson(CONFIG_URL),
    fetchBytes(MODEL_URL),
  ]);

  const vocab = new Map(
    vocabText
      .trim()
      .split(/\r?\n/)
      .map((token, index) => [token, index]),
  );

  const session = await ort.InferenceSession.create(modelBytes, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  });

  return {
    config,
    id2label: config.id2label,
    session,
    vocab,
  };
}

async function scanText(model, text) {
  const encoded = tokenize(text, model.vocab);

  if (encoded.wordPieces.length === 0) {
    return { entities: [], maskedText: text };
  }

  const inputIds = [2, ...encoded.wordPieces.map((piece) => BigInt(piece.id)), 3];
  const attentionMask = inputIds.map(() => 1n);
  const tokenTypeIds = inputIds.map(() => 0n);
  const dims = [1, inputIds.length];

  const feeds = {
    input_ids: new ort.Tensor("int64", BigInt64Array.from(inputIds.map(BigInt)), dims),
    attention_mask: new ort.Tensor("int64", BigInt64Array.from(attentionMask), dims),
    token_type_ids: new ort.Tensor("int64", BigInt64Array.from(tokenTypeIds), dims),
  };

  const output = await model.session.run(feeds);
  const logitsTensor = output[model.session.outputNames[0]];
  const entities = collectEntities(text, encoded.wordPieces, logitsTensor, model.id2label);

  return {
    entities,
    maskedText: redact(text, entities),
  };
}

function tokenize(text, vocab) {
  const wordPieces = [];
  const basicTokens = basicTokenize(text);

  for (const token of basicTokens) {
    const pieces = wordPieceTokenize(token.normalized, vocab);

    if (pieces.length === 1 && pieces[0] === "[UNK]") {
      wordPieces.push({
        token: "[UNK]",
        id: vocab.get("[UNK]") ?? 1,
        start: token.start,
        end: token.end,
      });
    } else {
      const normalizedLength = Math.max(token.normalized.length, 1);
      let consumed = 0;

      for (const piece of pieces) {
        const cleanPiece = piece.startsWith("##") ? piece.slice(2) : piece;
        const pieceStart = token.start + Math.floor((consumed / normalizedLength) * (token.end - token.start));
        consumed += cleanPiece.length;
        const pieceEnd = token.start + Math.ceil((consumed / normalizedLength) * (token.end - token.start));

        wordPieces.push({
          token: piece,
          id: vocab.get(piece),
          start: pieceStart,
          end: Math.max(pieceEnd, pieceStart + 1),
        });
      }
    }

    if (wordPieces.length >= MAX_WORDPIECES) {
      break;
    }
  }

  return { wordPieces: wordPieces.slice(0, MAX_WORDPIECES) };
}

function basicTokenize(text) {
  const tokens = [];
  let current = "";
  let currentStart = 0;

  const flush = (end) => {
    if (!current) {
      return;
    }

    const normalized = stripAccents(current.toLowerCase());
    tokens.push({
      raw: current,
      normalized,
      start: currentStart,
      end,
    });
    current = "";
  };

  for (let index = 0; index < text.length; index += 1) {
    const char = text[index];

    if (/\s/.test(char)) {
      flush(index);
      continue;
    }

    if (isPunctuation(char)) {
      flush(index);
      tokens.push({
        raw: char,
        normalized: char,
        start: index,
        end: index + 1,
      });
      continue;
    }

    if (!current) {
      currentStart = index;
    }
    current += char;
  }

  flush(text.length);
  return tokens;
}

function wordPieceTokenize(token, vocab) {
  if (vocab.has(token)) {
    return [token];
  }

  const pieces = [];
  let start = 0;

  while (start < token.length) {
    let end = token.length;
    let current = null;

    while (start < end) {
      const substring = token.slice(start, end);
      const candidate = start === 0 ? substring : `##${substring}`;

      if (vocab.has(candidate)) {
        current = candidate;
        break;
      }
      end -= 1;
    }

    if (current === null) {
      return ["[UNK]"];
    }

    pieces.push(current);
    start = end;
  }

  return pieces;
}

function collectEntities(text, wordPieces, logitsTensor, id2label) {
  const logits = logitsTensor.data;
  const dims = logitsTensor.dims;
  const labelCount = dims[dims.length - 1];
  const tokenPredictions = [];

  for (let pieceIndex = 0; pieceIndex < wordPieces.length; pieceIndex += 1) {
    const logitsOffset = (pieceIndex + 1) * labelCount;
    let bestLabelId = 0;
    let bestLogit = -Infinity;

    for (let labelId = 0; labelId < labelCount; labelId += 1) {
      const value = logits[logitsOffset + labelId];
      if (value > bestLogit) {
        bestLogit = value;
        bestLabelId = labelId;
      }
    }

    const label = id2label[String(bestLabelId)] || "O";
    if (label === "O") {
      tokenPredictions.push({ label, score: 1, ...wordPieces[pieceIndex] });
      continue;
    }

    tokenPredictions.push({
      label,
      score: softmaxScore(logits, logitsOffset, labelCount, bestLabelId),
      ...wordPieces[pieceIndex],
    });
  }

  const entities = [];

  for (const token of tokenPredictions) {
    if (token.label === "O") {
      continue;
    }

    const type = token.label.replace(/^[BI]-/, "");
    const previous = entities[entities.length - 1];

    const shouldJoin =
      previous &&
      previous.type === type &&
      (token.token.startsWith("##") ||
        token.start <= previous.end ||
        (!hasWhitespaceBetween(text, previous.end, token.start) && token.start <= previous.end + 1) ||
        !token.label.startsWith("B-"));

    if (shouldJoin) {
      previous.end = Math.max(previous.end, token.end);
      previous.scoreSum += token.score;
      previous.parts += 1;
      previous.score = previous.scoreSum / previous.parts;
    } else {
      entities.push({
        type,
        start: token.start,
        end: token.end,
        score: token.score,
        scoreSum: token.score,
        parts: 1,
      });
    }
  }

  return expandEntityBounds(text, entities)
    .map((entity) => ({
      type: entity.type,
      start: entity.start,
      end: entity.end,
      text: text.slice(entity.start, entity.end),
      score: entity.score,
    }))
    .filter((entity) => entity.text.trim().length > 0);
}

function expandEntityBounds(text, entities) {
  return entities.map((entity) => {
    if (entity.type === "EMAIL") {
      return expandByPattern(text, entity, /[A-Za-z0-9._%+\-@]/);
    }

    if (entity.type === "URL") {
      return expandByPattern(text, entity, /[A-Za-z0-9:/?#[\]@!$&'()*+,;=._%\-]/);
    }

    return entity;
  });
}

function expandByPattern(text, entity, pattern) {
  let start = entity.start;
  let end = entity.end;

  while (start > 0 && pattern.test(text[start - 1])) {
    start -= 1;
  }

  while (end < text.length && pattern.test(text[end])) {
    end += 1;
  }

  return { ...entity, start, end };
}

function hasWhitespaceBetween(text, start, end) {
  return /\s/.test(text.slice(start, end));
}

function softmaxScore(logits, offset, labelCount, selectedLabelId) {
  let max = -Infinity;
  for (let index = 0; index < labelCount; index += 1) {
    max = Math.max(max, logits[offset + index]);
  }

  let sum = 0;
  for (let index = 0; index < labelCount; index += 1) {
    sum += Math.exp(logits[offset + index] - max);
  }

  return Math.exp(logits[offset + selectedLabelId] - max) / sum;
}

function redact(text, entities) {
  let redacted = text;

  for (const entity of [...entities].sort((a, b) => b.start - a.start)) {
    redacted = `${redacted.slice(0, entity.start)}[${entity.type}]${redacted.slice(entity.end)}`;
  }

  return redacted;
}

function stripAccents(value) {
  return value.normalize("NFD").replace(/[\u0300-\u036f]/g, "");
}

function isPunctuation(char) {
  return /[!"#$%&'()*+,\-./:;<=>?@[\\\]^_`{|}~]/.test(char);
}

async function fetchText(url) {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Failed to fetch ${url}: ${response.status}`);
  }
  return response.text();
}

async function fetchJson(url) {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Failed to fetch ${url}: ${response.status}`);
  }
  return response.json();
}

async function fetchBytes(url) {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Failed to fetch ${url}: ${response.status}`);
  }
  return new Uint8Array(await response.arrayBuffer());
}

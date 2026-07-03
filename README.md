# Rampart PII Web Demo

A simple browser demo for running the
[`nationaldesignstudio/rampart`](https://huggingface.co/nationaldesignstudio/rampart)
PII token-classification model with ONNX Runtime Web.

The app keeps inference in a Web Worker so the page stays responsive while the
model loads and scans text. It fetches the Rampart ONNX model, tokenizer
vocabulary, and model config directly from Hugging Face, then shows both a
redacted view and a reveal view for detected spans.

Try it here:

https://ldenoue.github.io/rampart-pii-web-demo/

## Suggested Repo Name

Best fit: `rampart-pii-web-demo`

Other good options:

- `rampart-onnx-worker-demo`
- `client-side-pii-redactor`
- `rampart-browser-redaction`
- `onnx-pii-scanner`

## Model Source

This demo uses Rampart from National Design Studio:

https://huggingface.co/nationaldesignstudio/rampart

Rampart is published on Hugging Face as a token-classification model for
detecting personally identifiable information in text. The model card describes
it as an on-device PII redaction model intended for client-side use before text
leaves the user's device.

This demo uses these hosted assets:

- `onnx/model_q4.onnx` for ONNX inference
- `vocab.txt` for BERT WordPiece tokenization
- `config.json` for the PII label map

The model card lists the artifact as a 14.7 MB quantized ONNX model and marks
the release license as CC BY 4.0. Check the Hugging Face model card for the
latest license, intended-use notes, evaluation details, and limitations.

## What It Does

- Loads ONNX Runtime Web from a CDN.
- Starts a Web Worker for model loading and inference.
- Downloads Rampart model assets from Hugging Face.
- Tokenizes text with a small in-worker BERT WordPiece tokenizer.
- Runs token classification in the browser.
- Merges BIO token labels into readable PII spans.
- Shows a redacted output such as `[EMAIL]` or `[PHONE]`.
- Lets you toggle `Reveal` to inspect the original detected values.

## Run Locally

From this directory:

```sh
python3 -m http.server 8765
```

Open:

```text
http://127.0.0.1:8765/
```

The first scan may take a moment because the worker has to download the ONNX
model, vocabulary, config, and ONNX Runtime Web WASM files.

## Files

- `index.html` - static page structure
- `styles.css` - page styling
- `main.js` - UI state, worker messages, redaction/reveal rendering
- `pii-worker.js` - tokenizer, model loading, ONNX inference, span merging

## Notes

The reveal feature is not magic de-redaction. It works because the browser still
has the original input text and the detected entity offsets in memory. If you
only store or transmit the redacted string, you cannot reconstruct the original
values unless you also store a mapping.

This demo uses the ONNX model directly. Rampart's complete production system may
include additional deterministic recognizers and policy logic beyond the
model-only path shown here.

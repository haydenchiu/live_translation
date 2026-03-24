# Live translation (SeamlessM4T v2)

Turn-based **speech-to-speech translation** in the browser: hold to record, release to translate. The backend loads Meta **SeamlessM4T v2** (`facebook/seamless-m4t-v2-large`) via Hugging Face `transformers` and exposes:

- `GET /` – web UI (`static/index.html`)
- `GET /languages` – JSON lists of supported source / target (vocoder) language codes
- `WebSocket /ws/translate` – JSON `{ "src_lang", "tgt_lang" }` then binary **16 kHz mono int16 PCM**; server replies with JSON `{ "ok", "text", "audio" (base64 WAV), "sample_rate" }`

## Requirements

- Python 3.11+
- Enough disk and RAM for the **large** checkpoint (multiple GB); a **GPU** is strongly recommended. On Apple Silicon, **MPS** is used when available; otherwise **CPU** (slow).

## Setup

Create a virtual environment and install dependencies (PyTorch is platform-specific; if `pip install torch` fails for your machine, follow [pytorch.org](https://pytorch.org) for the correct wheel):

```bash
cd nfb
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .
```

The model downloads automatically on first server start from the Hugging Face Hub (you may need a token for rate limits: `huggingface-cli login`).

## Run

```bash
source .venv/bin/activate
python main.py
```

Or:

```bash
uvicorn main:app --host 0.0.0.0 --port 8765
```

Open **http://127.0.0.1:8765/** in a browser, allow microphone access, choose languages, then **hold** the record button while speaking and **release** to send audio for translation.

## Notes

- **`sentencepiece`** and **`protobuf`** are required so Hugging Face can load SeamlessM4T’s `tokenizer.model` (SentencePiece extraction). Without them, `AutoProcessor.from_pretrained` falls back to `tiktoken` and fails. They are listed in `pyproject.toml`; after pulling changes run `uv sync` or `pip install -e .` again.
- **Output audio** is encoded as WAV at **24 kHz** (typical for this vocoder). If playback sounds wrong, verify `OUTPUT_SAMPLE_RATE` in `main.py` against your `transformers` / model version.
- **Target languages** are restricted to those with speech synthesis in the model (`vocoder_lang_code_to_id`).
- Only **one** translation runs at a time per server (GPU lock) to reduce OOM errors.

## Project layout

- `main.py` – FastAPI app, model loading, WebSocket handler
- `static/` – `index.html`, `app.js`, `style.css`

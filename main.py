"""
FastAPI backend: SeamlessM4T v2 speech-to-speech translation over WebSocket.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import wave
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from transformers import AutoProcessor, SeamlessM4Tv2ForSpeechToSpeech

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_ID = "facebook/seamless-m4t-v2-large"
# HiFi-GAN output rate for SeamlessM4T v2 (vocoder); input is 16 kHz per model config.
OUTPUT_SAMPLE_RATE = 24_000

processor: AutoProcessor | None = None
model: SeamlessM4Tv2ForSpeechToSpeech | None = None
device: torch.device | None = None
infer_lock = asyncio.Lock()

# Optional display labels for common Seamless language codes (FLORES-200 style).
LANG_LABELS: dict[str, str] = {
    "afr": "Afrikaans",
    "amh": "Amharic",
    "arb": "Arabic",
    "ben": "Bengali",
    "cat": "Catalan",
    "ces": "Czech",
    "cmn": "Chinese (Mandarin)",
    "cym": "Welsh",
    "dan": "Danish",
    "deu": "German",
    "eng": "English",
    "est": "Estonian",
    "fin": "Finnish",
    "fra": "French",
    "gle": "Irish",
    "heb": "Hebrew",
    "hin": "Hindi",
    "hrv": "Croatian",
    "hun": "Hungarian",
    "ind": "Indonesian",
    "ita": "Italian",
    "jpn": "Japanese",
    "kor": "Korean",
    "mlt": "Maltese",
    "nld": "Dutch",
    "pes": "Persian",
    "pol": "Polish",
    "por": "Portuguese",
    "ron": "Romanian",
    "rus": "Russian",
    "slk": "Slovak",
    "slv": "Slovenian",
    "spa": "Spanish",
    "swh": "Swahili",
    "swe": "Swedish",
    "tam": "Tamil",
    "tel": "Telugu",
    "tgl": "Tagalog",
    "tha": "Thai",
    "tur": "Turkish",
    "ukr": "Ukrainian",
    "urd": "Urdu",
    "vie": "Vietnamese",
    "zsm": "Malay",
}


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def pcm_i16_to_float32(pcm: bytes) -> np.ndarray:
    if len(pcm) < 2 or len(pcm) % 2 != 0:
        raise ValueError("Invalid PCM payload (expected 16-bit mono).")
    samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    return np.ascontiguousarray(samples)


def waveform_to_wav_base64(
    waveform: torch.Tensor,
    length: int,
    sample_rate: int,
) -> str:
    """Encode float waveform [samples] as mono 16-bit PCM WAV, base64."""
    x = waveform[:length].detach().cpu().float().numpy()
    x = np.clip(x, -1.0, 1.0)
    pcm = (x * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return base64.b64encode(buf.getvalue()).decode("ascii")


def translate_speech(
    pcm_bytes: bytes,
    src_lang: str,
    tgt_lang: str,
) -> tuple[str, str]:
    """Run S2ST; returns (translated_text, base64_wav)."""
    assert processor is not None and model is not None and device is not None

    audio_np = pcm_i16_to_float32(pcm_bytes)
    if audio_np.size < 800:  # ~50 ms at 16 kHz
        raise ValueError("Audio too short; hold the button longer.")

    src_lang = src_lang.replace("__", "")
    tgt_lang = tgt_lang.replace("__", "")

    inputs = processor(
        audio=audio_np,
        src_lang=src_lang,
        sampling_rate=16_000,
        return_tensors="pt",
    )
    # Move tensors to device (BatchFeature supports .to in recent transformers).
    if hasattr(inputs, "to"):
        inputs = inputs.to(device)
    else:
        inputs = {
            k: v.to(device) if hasattr(v, "to") else v
            for k, v in inputs.items()
        }

    gen_kwargs: dict = {
        "input_features": inputs["input_features"],
        "tgt_lang": tgt_lang,
        "speaker_id": 0,
        "return_intermediate_token_ids": True,
    }
    if "attention_mask" in inputs and inputs["attention_mask"] is not None:
        gen_kwargs["attention_mask"] = inputs["attention_mask"]

    with torch.inference_mode():
        outputs = model.generate(**gen_kwargs)

    sequences = outputs.sequences
    translated_text = ""
    if sequences is not None:
        translated_text = processor.decode(
            sequences[0].tolist(),
            skip_special_tokens=True,
        )

    waveform = outputs.waveform
    lengths = outputs.waveform_lengths
    if waveform is None or lengths is None:
        raise RuntimeError("Model did not return audio.")

    # Batch size 1: vocoder returns lengths squeezed to a scalar (0-dim); do not use lengths[0].
    wlen = int(lengths.item()) if lengths.dim() == 0 else int(lengths[0].item())
    wav = waveform if waveform.dim() == 1 else waveform[0]
    wlen = min(wlen, wav.shape[-1])
    audio_b64 = waveform_to_wav_base64(wav, wlen, OUTPUT_SAMPLE_RATE)
    return translated_text, audio_b64


@asynccontextmanager
async def lifespan(app: FastAPI):
    global processor, model, device
    device = pick_device()
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    logger.info("Loading SeamlessM4T v2 on %s (dtype=%s)...", device, dtype)
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = SeamlessM4Tv2ForSpeechToSpeech.from_pretrained(MODEL_ID, torch_dtype=dtype)
    model.to(device)
    model.eval()
    logger.info("Model ready.")
    yield
    processor = None
    model = None
    device = None


app = FastAPI(title="Live Translation (SeamlessM4T v2)", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
if STATIC_DIR.is_dir():
    app.mount("/assets", StaticFiles(directory=STATIC_DIR), name="assets")


@app.get("/languages")
def get_languages():
    if model is None:
        return {"error": "model not loaded"}
    gen = model.generation_config
    src_codes = sorted(gen.text_decoder_lang_to_code_id.keys())
    tgt_codes = sorted(gen.vocoder_lang_code_to_id.keys())

    def labeled(codes: list[str]):
        return [
            {
                "code": c,
                "label": LANG_LABELS.get(c, c),
            }
            for c in codes
        ]

    return {
        "source_languages": labeled(src_codes),
        "target_languages": labeled(tgt_codes),
        "note": "Target languages are limited to those supported by the speech vocoder.",
    }


@app.get("/")
def serve_index():
    index = STATIC_DIR / "index.html"
    if not index.is_file():
        raise HTTPException(status_code=404, detail="Frontend not found (static/index.html).")
    return FileResponse(index)


@app.websocket("/ws/translate")
async def websocket_translate(ws: WebSocket):
    await ws.accept()
    if model is None or processor is None:
        await ws.send_json({"ok": False, "error": "Model not loaded yet."})
        await ws.close(code=1011)
        return

    gen = model.generation_config
    vocoder_langs = gen.vocoder_lang_code_to_id
    text_langs = gen.text_decoder_lang_to_code_id

    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if "text" not in msg:
                await ws.send_json(
                    {"ok": False, "error": "Expected a JSON text message with src_lang and tgt_lang."},
                )
                continue
            try:
                meta = json.loads(msg["text"])
            except json.JSONDecodeError:
                await ws.send_json({"ok": False, "error": "Invalid JSON."})
                continue

            src_lang = meta.get("src_lang", "").strip()
            tgt_lang = meta.get("tgt_lang", "").strip()
            if not src_lang or not tgt_lang:
                await ws.send_json({"ok": False, "error": "Missing src_lang or tgt_lang."})
                continue
            if src_lang not in text_langs:
                await ws.send_json(
                    {"ok": False, "error": f"Unsupported source language: {src_lang!r}"},
                )
                continue
            if tgt_lang not in vocoder_langs:
                await ws.send_json(
                    {"ok": False, "error": f"Unsupported target speech language: {tgt_lang!r}"},
                )
                continue

            audio_msg = await ws.receive()
            if audio_msg.get("type") == "websocket.disconnect":
                break
            if "bytes" not in audio_msg:
                await ws.send_json({"ok": False, "error": "Expected binary PCM after JSON metadata."})
                continue

            pcm = audio_msg["bytes"]
            try:
                async with infer_lock:
                    # Run CPU/GPU work in thread pool to not block the event loop
                    text_translated, audio_b64 = await asyncio.to_thread(
                        translate_speech,
                        pcm,
                        src_lang,
                        tgt_lang,
                    )
            except ValueError as e:
                await ws.send_json({"ok": False, "error": str(e)})
                continue
            except Exception as e:
                logger.exception("Translation failed")
                await ws.send_json({"ok": False, "error": f"Translation failed: {e!s}"})
                continue

            await ws.send_json(
                {
                    "ok": True,
                    "text": text_translated,
                    "audio": audio_b64,
                    "sample_rate": OUTPUT_SAMPLE_RATE,
                }
            )
    except WebSocketDisconnect:
        pass


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8765, reload=False)

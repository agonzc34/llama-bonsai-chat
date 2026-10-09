"""Minimal OpenAI-compatible text-to-speech server in front of Piper.

Open WebUI calls POST /v1/audio/speech with {model, input, voice, response_format}
and plays whatever audio comes back. Voices map to a Piper voice, which is how
Spanish and English are selected: pick the voice in Open WebUI's settings.

    alloy -> English, en_US-lessac-medium     echo -> Spanish, es_ES-davefx-medium
    en    -> same as alloy                    es   -> same as echo
"""

import io
import os
import subprocess
import threading
import wave

from fastapi import FastAPI
from fastapi.responses import Response
from pydantic import BaseModel

VOICES = {
    "alloy": "en_US-lessac-medium",
    "en": "en_US-lessac-medium",
    "echo": "es_ES-davefx-medium",
    "es": "es_ES-davefx-medium",
}
DEFAULT_VOICE = "alloy"
VOICE_DIR = os.environ.get("PIPER_VOICES_DIR", "/opt/piper-voices")

FORMATS = {
    "mp3": ("audio/mpeg", ["-codec:a", "libmp3lame", "-qscale:a", "4"]),
    "opus": ("audio/ogg", ["-codec:a", "libopus"]),
    "aac": ("audio/aac", ["-codec:a", "aac"]),
    "flac": ("audio/flac", ["-codec:a", "flac"]),
}

_voices = {}
_lock = threading.Lock()
app = FastAPI(title="piper-tts")


def voice_path(name):
    """Locate <name>.onnx whatever layout the voice downloader used."""
    direct = os.path.join(VOICE_DIR, f"{name}.onnx")
    if os.path.exists(direct):
        return direct
    for root, _, files in os.walk(VOICE_DIR):
        if f"{name}.onnx" in files:
            return os.path.join(root, f"{name}.onnx")
    raise FileNotFoundError(f"{name}.onnx not found under {VOICE_DIR}")


def get_voice(name):
    """Load a Piper voice once, on first use."""
    with _lock:
        if name not in _voices:
            from piper import PiperVoice

            _voices[name] = PiperVoice.load(voice_path(name))
        return _voices[name]


def to_wav(voice, text, speed):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        if speed and speed > 0:
            from piper import SynthesisConfig

            voice.synthesize_wav(text, wav_file, syn_config=SynthesisConfig(length_scale=1.0 / speed))
        else:
            voice.synthesize_wav(text, wav_file)
    return buf.getvalue()


def convert(wav_bytes, fmt):
    codec, args = FORMATS[fmt]
    p = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-f", fmt, *args, "pipe:1"],
        input=wav_bytes,
        stdout=subprocess.PIPE,
        check=True,
    )
    return p.stdout


class SpeechRequest(BaseModel):
    model: str | None = None
    input: str
    voice: str | None = None
    response_format: str | None = "mp3"
    speed: float | None = None


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/v1/models")
def list_models():
    return {"object": "list", "data": [{"id": "tts-1", "object": "model", "owned_by": "piper"}]}


@app.post("/v1/audio/speech")
def speech(req: SpeechRequest):
    text = (req.input or "").strip()
    if not text:
        return Response(status_code=400, content=b"empty input")

    name = VOICES.get((req.voice or DEFAULT_VOICE).lower(), VOICES[DEFAULT_VOICE])
    wav = to_wav(get_voice(name), text, req.speed)

    fmt = (req.response_format or "mp3").lower()
    if fmt in FORMATS:
        return Response(convert(wav, fmt), media_type=FORMATS[fmt][0])
    return Response(wav, media_type="audio/wav")

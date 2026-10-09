# Piper (OHF-Voice/piper1-gpl) behind an OpenAI-compatible /v1/audio/speech
# endpoint, for Open WebUI.
#
# Piper is an ONNX/VITS engine built for small CPUs, and the piper-tts wheel
# embeds espeak-ng, so this image is far lighter than the Coqui one and needs no
# torch. Voices are downloaded at build time: the build fails loudly if the
# voice host is unreachable, and the container needs no network at run time.

FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIPER_VOICES_DIR=/opt/piper-voices

RUN pip install --no-cache-dir piper-tts fastapi uvicorn

# One medium voice per language: English (US) and Spanish (Spain). Voice list:
# https://huggingface.co/rhasspy/piper-voices
RUN for v in en_US-lessac-medium es_ES-davefx-medium; do \
        python3 -m piper.download_voices --data-dir "${PIPER_VOICES_DIR}" "$v"; \
    done

WORKDIR /app
COPY app.py .

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]

"""
app/stt.py — Sarvam saaras:v3-realtime WebSocket STT client.

Connection parameters are locked:
  model=saaras:v3-realtime
  stream_type=fast         ← single biggest latency knob per project brief
  language_code=ta-IN      ← avoids auto-detect overhead

The client:
1. Opens a WebSocket to Sarvam.
2. Sends the entire audio as a series of base64-encoded audio_input frames.
3. Sends a session_end event so Sarvam VAD can flush.
4. Collects transcript events until the connection closes or a final event arrives.
5. Returns (transcript, latency_ms).
"""
from __future__ import annotations

import asyncio
import base64
import json
import time
from typing import Optional

import websockets
from websockets.exceptions import ConnectionClosedOK, WebSocketException

from app.config import settings

# Audio chunk size to send per frame (bytes).
# 4096 bytes ≈ 128 ms of 16kHz 16-bit mono PCM — keeps frames small to
# avoid message-size issues and allows VAD to start quickly.
_CHUNK_BYTES = 4096


async def transcribe_audio(audio_bytes: bytes) -> tuple[str, float]:
    """Send audio to Sarvam realtime STT and return (transcript, ms_elapsed).

    Args:
        audio_bytes: Raw audio bytes (WAV or PCM 16 kHz 16-bit mono preferred).

    Returns:
        (transcript, ms_elapsed) — transcript is empty string on failure.

    Raises:
        RuntimeError: If SARVAM_API_KEY is not configured.
    """
    if not settings.sarvam_api_key:
        raise RuntimeError(
            "SARVAM_API_KEY is not set. Copy .env.example → .env and fill the key."
        )

    extra_headers = {"Api-Subscription-Key": settings.sarvam_api_key}

    transcript_parts: list[str] = []
    t0 = time.perf_counter()

    try:
        async with websockets.connect(
            settings.sarvam_ws_url,
            additional_headers=extra_headers,
            open_timeout=10,
            close_timeout=5,
        ) as ws:
            # ── Send audio in chunks ───────────────────────────────────────────
            offset = 0
            while offset < len(audio_bytes):
                chunk = audio_bytes[offset : offset + _CHUNK_BYTES]
                offset += _CHUNK_BYTES
                payload = json.dumps(
                    {
                        "event": "audio_input",
                        "audio": base64.b64encode(chunk).decode("utf-8"),
                    }
                )
                await ws.send(payload)

            # ── Signal end of audio so Sarvam can flush VAD ───────────────────
            await ws.send(json.dumps({"event": "session_end"}))

            # ── Collect transcript events ──────────────────────────────────────
            async for raw_msg in ws:
                try:
                    msg = json.loads(raw_msg)
                except json.JSONDecodeError:
                    continue

                event_type = msg.get("event") or msg.get("type", "")

                # Sarvam realtime emits both interim and final transcripts.
                # We only accumulate final transcripts to avoid double-counting.
                if event_type in ("transcript", "final_transcript"):
                    text: str = (
                        msg.get("transcript")
                        or msg.get("text")
                        or msg.get("alternatives", [{}])[0].get("transcript", "")
                    )
                    if text:
                        transcript_parts.append(text.strip())

                # Some implementations send a dedicated "end" event.
                if event_type in ("session_ended", "end"):
                    break

    except ConnectionClosedOK:
        # Normal close — not an error.
        pass
    except WebSocketException as exc:
        # Log but don't crash — caller handles empty transcript.
        import logging
        logging.getLogger(__name__).warning("Sarvam WS error: %s", exc)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    transcript = " ".join(transcript_parts).strip()
    return transcript, elapsed_ms


async def transcribe_audio_with_retry(
    audio_bytes: bytes,
    max_attempts: int = 2,
) -> tuple[str, float]:
    """Thin retry wrapper around transcribe_audio.

    One retry is usually enough to handle transient WS connection errors.
    Total latency is accumulated across attempts.
    """
    total_ms = 0.0
    last_transcript = ""
    for attempt in range(1, max_attempts + 1):
        transcript, ms = await transcribe_audio(audio_bytes)
        total_ms += ms
        if transcript:
            return transcript, total_ms
        if attempt < max_attempts:
            await asyncio.sleep(0.1)  # brief backoff
    return last_transcript, total_ms

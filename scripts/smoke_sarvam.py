"""
scripts/smoke_sarvam.py — Day 1: Real latency from Sarvam saaras:v3-realtime.

Opens a WebSocket to Sarvam's realtime STT endpoint, streams a short synthetic
WAV (a few seconds of 440 Hz tone at 16 kHz, 16-bit mono), and times from first
audio chunk sent → first partial transcript received.

If you have a real Tamil WAV, pass it with --wav path/to/file.wav.

Usage:
  python scripts/smoke_sarvam.py
  python scripts/smoke_sarvam.py --wav sample_tamil.wav

Requires SARVAM_API_KEY in .env or environment.
"""
import argparse
import asyncio
import base64
import json
import math
import os
import struct
import time

import websockets
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("SARVAM_API_KEY", "")
if not API_KEY:
    raise SystemExit("SARVAM_API_KEY not set. Copy .env.example → .env and fill it.")

WS_URL = (
    "wss://api.sarvam.ai/speech-to-text-realtime/ws"
    "?model=saaras:v3-realtime"
    "&stream_type=fast"
    "&language_code=ta-IN"
)
CHUNK_BYTES = 4096  # ~128 ms of 16kHz 16-bit mono per frame


# ── Synthetic WAV generator ─────────────────────────────────────────────────

def _make_tone_wav(freq_hz: float = 440.0, duration_s: float = 3.0, sample_rate: int = 16000) -> bytes:
    """Generate a minimal valid WAV: mono, 16-bit PCM, 16 kHz, *duration_s* seconds."""
    n_samples = int(sample_rate * duration_s)
    pcm = b""
    for i in range(n_samples):
        sample = int(16000 * math.sin(2 * math.pi * freq_hz * i / sample_rate))
        pcm += struct.pack("<h", max(-32768, min(32767, sample)))

    data_size = len(pcm)
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + data_size,
        b"WAVE",
        b"fmt ",
        16,       # chunk size
        1,        # PCM format
        1,        # mono
        sample_rate,
        sample_rate * 2,  # byte rate
        2,        # block align
        16,       # bits per sample
        b"data",
        data_size,
    )
    return header + pcm


# ── Main ─────────────────────────────────────────────────────────────────────

async def run(wav_bytes: bytes) -> None:
    extra_headers = {"Api-Subscription-Key": API_KEY}

    print(f"\n{'─'*56}")
    print(f"  Sarvam smoke test — saaras:v3-realtime (stream_type=fast)")
    print(f"  Audio size: {len(wav_bytes):,} bytes")
    print(f"{'─'*56}")

    t_connect_start = time.perf_counter()
    async with websockets.connect(WS_URL, additional_headers=extra_headers, open_timeout=10) as ws:
        t_connected = time.perf_counter()
        ms_connect = (t_connected - t_connect_start) * 1000

        # ── Stream audio in chunks
        t_first_chunk_sent: float | None = None
        offset = 0
        while offset < len(wav_bytes):
            chunk = wav_bytes[offset: offset + CHUNK_BYTES]
            offset += CHUNK_BYTES
            payload = json.dumps({
                "event": "audio_input",
                "audio": base64.b64encode(chunk).decode(),
            })
            await ws.send(payload)
            if t_first_chunk_sent is None:
                t_first_chunk_sent = time.perf_counter()

        await ws.send(json.dumps({"event": "session_end"}))
        t_all_sent = time.perf_counter()
        ms_send = (t_all_sent - t_first_chunk_sent) * 1000 if t_first_chunk_sent else 0

        # ── Wait for first partial/final transcript
        t_first_transcript: float | None = None
        transcript = ""
        async for raw in ws:
            msg = json.loads(raw)
            event = msg.get("event") or msg.get("type", "")
            text = (
                msg.get("transcript")
                or msg.get("text")
                or (msg.get("alternatives") or [{}])[0].get("transcript", "")
            )
            if text and t_first_transcript is None:
                t_first_transcript = time.perf_counter()
                transcript = text
            if event in ("session_ended", "end") or (t_first_transcript and event in ("transcript", "final_transcript")):
                break

    ms_to_first = (
        (t_first_transcript - t_first_chunk_sent) * 1000
        if t_first_transcript and t_first_chunk_sent
        else None
    )

    print(f"  WS connect time       : {ms_connect:>8.1f} ms")
    print(f"  Audio send duration   : {ms_send:>8.1f} ms  ({len(wav_bytes)//CHUNK_BYTES + 1} frames)")
    if ms_to_first is not None:
        print(f"  First chunk → first Δ : {ms_to_first:>8.1f} ms  ← KEY LATENCY NUMBER")
    else:
        print(f"  First chunk → first Δ : {'no transcript received':>20}")
    print(f"  Transcript preview    : {repr(transcript[:80])}")
    print(f"{'─'*56}\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wav", help="Path to a WAV file (16 kHz 16-bit mono preferred)")
    args = parser.parse_args()

    if args.wav:
        with open(args.wav, "rb") as f:
            wav_bytes = f.read()
        print(f"Using WAV file: {args.wav}")
    else:
        print("No --wav provided — generating 3 s synthetic tone at 440 Hz …")
        wav_bytes = _make_tone_wav()

    asyncio.run(run(wav_bytes))


if __name__ == "__main__":
    main()

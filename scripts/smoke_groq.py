"""
scripts/smoke_groq.py — Day 1: Real latency numbers from Groq gpt-oss-20b.

Runs 10 back-to-back completions with a short fixed prompt and prints:
  • Time-to-first-token (TTFT) per run
  • Time-to-full-completion per run
  • Min / Median / Max for both across 10 runs

Usage:
  python scripts/smoke_groq.py

Requires GROQ_API_KEY in .env or environment.
"""
import os
import statistics
import time

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

API_KEY = os.getenv("GROQ_API_KEY", "")
if not API_KEY:
    raise SystemExit("GROQ_API_KEY not set. Copy .env.example → .env and fill it.")

MODEL = "openai/gpt-oss-20b"
PROMPT = "In one sentence, what is the capital of Tamil Nadu?"
N_RUNS = 10

client = Groq(api_key=API_KEY)

ttft_results: list[float] = []
full_results: list[float] = []

print(f"\n{'─'*58}")
print(f"  Groq smoke test — {MODEL}")
print(f"  Prompt: \"{PROMPT}\"")
print(f"  Runs: {N_RUNS}")
print(f"{'─'*58}")
print(f"  {'Run':>4}  {'TTFT (ms)':>10}  {'Full (ms)':>10}  {'Answer':}")
print(f"{'─'*58}")

for i in range(1, N_RUNS + 1):
    t_start = time.perf_counter()
    first_token_time: float | None = None
    answer_parts: list[str] = []

    stream = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": PROMPT}],
        reasoning_effort="low",
        temperature=0.0,
        max_tokens=64,
        stream=True,
    )

    for chunk in stream:
        if first_token_time is None:
            first_token_time = (time.perf_counter() - t_start) * 1000.0
        delta = chunk.choices[0].delta.content or ""
        answer_parts.append(delta)

    full_time = (time.perf_counter() - t_start) * 1000.0
    answer = "".join(answer_parts).strip()

    ttft = first_token_time or full_time
    ttft_results.append(ttft)
    full_results.append(full_time)

    # Truncate answer for display
    short_answer = (answer[:45] + "…") if len(answer) > 48 else answer
    print(f"  {i:>4}  {ttft:>10.1f}  {full_time:>10.1f}  {short_answer}")

print(f"{'─'*58}")
print(f"  {'Min':>4}  {min(ttft_results):>10.1f}  {min(full_results):>10.1f}")
print(f"  {'Med':>4}  {statistics.median(ttft_results):>10.1f}  {statistics.median(full_results):>10.1f}")
print(f"  {'Max':>4}  {max(ttft_results):>10.1f}  {max(full_results):>10.1f}")
print(f"{'─'*58}")
print(f"  Units: ms   |  TTFT = time-to-first-token  |  Full = total completion")
print()

# Voice RAG — coding agent guide (HH Goa 2026, Task 2)

Save the **context brief** as `CLAUDE.md` (Claude Code), `.cursor/rules/project.md` (Cursor), or `.windsurfrules` (Windsurf) so it loads automatically — or just paste it as your agent's first message in a fresh session. Then work through the day prompts in order, one per session. Review the output before starting the next one; don't chain them blind.

## Why sequenced prompts, not one big one

- **One task per prompt.** Agents lose track of interfaces between files when asked to build several modules at once. Each prompt below is scoped to what one day's box covers.
- **State the constraint, not just the goal.** "Build a RAG system" invites the agent to reach for the most impressive pattern it knows — a full agent loop, a heavyweight framework. Say explicitly what's out of bounds.
- **Give it current specifics, don't let it guess.** Sarvam, Groq, and LangGraph all move fast enough that an agent's training data can be confidently wrong about model IDs and endpoint shapes. Everything below is checked as of today (Aug 16, 2026) — paste it in verbatim rather than letting the agent recall its own version.
- **Ask for a test in the same prompt as the code**, not after — you want to know something works before you're two prompts past it.
- **Tell it to flag real judgment calls** instead of silently picking — anywhere there's a genuine choice (embedding model, NLI vs overlap), ask it to state what it picked and why.

One live catch worth knowing before you start: Groq deprecated `llama-3.1-8b-instant` (shutdown dated to mid-August 2026), which is the model most agents will reach for by default from training memory. Use `openai/gpt-oss-20b` instead — it's Groq's own recommended replacement, same speed class. It's already substituted below.

---

## Context brief — paste this first

```
PROJECT: Voice-enabled RAG system for HH Goa 2026 Open Trials Task 2.

DATASET: ai4bharat/MSMARCO-XI on Hugging Face — MS MARCO translated into 14
Indic languages. We're using the Tamil ("ta") split only. Fields: query,
Answer, query_id, query_type, passages.is_selected, passages.Translated_passages,
passages.English_passages, Eng_Query, Eng_Answer. is_selected marks which
candidate passages are actually relevant to each query — use it as ground
truth for retrieval evaluation, don't invent your own labels.

SCOPE: Take a subset of a few thousand to tens of thousands of rows. Do not
attempt to load or index the full 11.5M-row dataset.

ARCHITECTURE (do not deviate without discussing first):
- STT: Sarvam AI, model saaras:v3-realtime, wss://api.sarvam.ai/speech-to-text-realtime/ws,
  with stream_type=fast explicitly set (the default is "balanced" and is
  measurably slower — this is the single biggest STT latency knob).
- Embedding: intfloat/multilingual-e5-large (or the -instruct variant) —
  strong Tamil coverage, light enough to run on CPU at our data size.
- Vector DB: Qdrant, self-hosted/local for dev.
- Generation: Groq, model id openai/gpt-oss-20b. Do NOT use
  llama-3.1-8b-instant — it's deprecated/shut down as of August 2026 and
  will error.
- Orchestration: LangGraph, one linear graph. No checkpointing or persisted
  state (this is a single request/response pass, not a multi-turn
  conversation). No agentic tool-calling loop anywhere in the request path.
- Serving: FastAPI, one POST endpoint — audio in, JSON out, with a
  milliseconds-per-stage breakdown in the response.

GUARDRAILS (both required, both non-generative — neither one is allowed to
make a second LLM call):
1. Relevance gate, before generation: if the top retrieval score is below a
   threshold, refuse instead of generating.
2. Groundedness gate, after generation: check the answer against the
   retrieved passages (small NLI/cross-encoder model or n-gram overlap, not
   another LLM call) and refuse if it isn't grounded.

LATENCY: target is under 200ms for retrieval through final output. Whether
STT counts toward that is ambiguous in the brief, so instrument every stage
separately regardless, and report P50/P70/P100 across many test queries —
not a single best-case run.

DO NOT:
- Add a ReAct-style multi-step agent loop anywhere in the request path
- Add text-to-speech to the timed critical path
- Call an LLM a second time just to check groundedness
- Try to index the full dataset
```

---

## Day 1 — prove the risky part

```
Before we build the real pipeline, I want two throwaway scripts that give me
real latency numbers from my own network today.

1. scripts/smoke_groq.py — call Groq's chat completions endpoint (OpenAI-
   compatible client, model "openai/gpt-oss-20b") with a short fixed prompt.
   Time from just before the call to the first streamed token, and
   separately to full completion. Run it 10 times back to back and print
   min/median/max for both numbers.

2. scripts/smoke_sarvam.py — open a websocket to Sarvam's realtime STT
   endpoint (wss://api.sarvam.ai/speech-to-text-realtime/ws,
   model=saaras:v3-realtime, stream_type=fast), stream in a short sample WAV
   (generate a few seconds of tone/silence if I don't have a real one yet),
   and time from first audio chunk sent to first partial transcript
   received. Print that number.

Keep both under 50 lines, no framework, minimal error handling — I need real
numbers today, not production code. Print results in a format I can
screenshot.
```

## Day 2 — data and retrieval

```
Now the data and retrieval layer, per the architecture in the context brief.

1. data/prepare_subset.py — loads the Tamil split via
   load_dataset("ai4bharat/MSMARCO-XI", "ta"), takes the first N rows
   (CLI arg --n, default 5000), and saves query, query_id, query_type,
   passages.Translated_passages, and passages.is_selected to
   data/tamil_subset.parquet.

2. src/voice_rag/index.py — reads that parquet. For now, chunk each passage
   with a simple fixed-size splitter with overlap (more strategies come day
   5). Embed with intfloat/multilingual-e5-large. Upsert into a local
   Qdrant collection, storing the source query_id and original is_selected
   flag as payload metadata on each point.

3. src/voice_rag/retriever.py — given a query string, embeds it with the
   same model and returns the top-k passages from Qdrant with scores.

4. tests/test_pipeline.py — run 5 real queries from the subset through the
   retriever, print results and the wall-clock time for embed+search
   combined.

Flag it if multilingual-e5-large needs a task-instruction prefix on queries
vs. passages — I want that handled correctly, not silently skipped.
```

## Day 3 — guardrail gates

```
Build the two guardrail gates as pure functions in src/voice_rag/guardrails/,
completely independent of any LLM call, so they can be unit tested in
isolation before they're wired into anything else.

1. guardrails/relevance.py — a function that takes the retriever's top-k
   scores and a threshold, returns True/False. Docstring should explain the
   score range to expect from Qdrant's default distance metric, so the
   threshold can be calibrated against real data — start with a clearly-a-
   placeholder default and log a warning if it hasn't been tuned yet.

2. guardrails/groundedness.py — a function that takes a generated answer and
   the retrieved passages and returns a groundedness score without calling
   an LLM. Recommend whether n-gram/token overlap or a small NLI model is
   more practical given no guaranteed GPU at demo time, and implement
   whichever you recommend.

3. Standalone tests for both, with hand-written examples: an obviously-
   relevant query, an obviously-off-topic one, an obviously-grounded answer,
   an obviously-fabricated one.
```

## Day 4 — wire the orchestrator

```
Wire everything built so far into one LangGraph graph in
src/voice_rag/graph.py.

Nodes, in this order: transcribe → retrieve → relevance_gate → generate →
groundedness_gate → output. If relevance_gate or groundedness_gate fails,
short-circuit straight to a refusal response — don't call generate() twice,
don't route back through an earlier node. No checkpointer, no persisted
state — this is a single request/response pass.

generate() calls Groq with model openai/gpt-oss-20b, using the retrieved
passages as context, and should stream the response.

Then src/voice_rag/app.py: a FastAPI app with one POST endpoint that accepts
an audio file, runs it through the graph, and returns the answer (or
refusal) plus a milliseconds-per-node breakdown.

Get one real end-to-end request working — mic input to JSON response —
before optimizing anything. It doesn't need to be fast yet, it needs to be
correct.
```

## Day 5 — chunking comparison and timing

```
Two more chunking strategies alongside the fixed-size one from day 2, each
in its own file under chunking/:

1. chunking/semantic.py — sentence or semantic-boundary based splitting.
2. chunking/metadata_aware.py — splits and tags each chunk with query_type
   and language as Qdrant payload metadata.

Then scripts/eval_chunking.py: for each of the three strategies, build a
separate Qdrant collection from the same subset, run every query in the dev
set against it, and compute recall@k against the is_selected labels already
in the data (no new labels needed). Print a comparison table: strategy,
recall@3, recall@5, index build time.

Also confirm graph.py logs per-node timing (add it if day 4 skipped it) — I
need P50/P70/P100 per stage in the final report, not just total latency.
```

## Day 6 — deploy and benchmark

```
1. scripts/bench_latency.py — run at least 50 real queries end to end
   through the running app (not mocked), record total and per-stage latency
   for each, and print P50/P70/P100 for total and for every stage. Write the
   same data to a CSV.

2. A Dockerfile for app.py, plus a short deployment README section for
   [fill in your host — Railway / Render / Fly.io / etc.].

Once deployed, re-run bench_latency.py against the real deployed URL, not
localhost — I want the honest number including real network latency, not
what I'd get testing against my own machine.
```

---

## Day 7

No coding agent needed — team/process video, demo video, social posts with
#RAGInGoa from every member, then submit the form, repo link, and live link
well before 11:59 PM.

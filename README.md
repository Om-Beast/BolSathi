# BolSathi — a real-time, Hinglish-aware voice English tutor

**Live demo:** https://bolsathi-production.up.railway.app (Chrome recommended; allow the mic, or type)

Talk to **Sathi** in English. When you get stuck and switch to Hindi ("phir mujhe *pata nahi*…"), Sathi
understands, keeps the conversation going and shows you how to say it in English. Every sentence also
gets a grammar card (with a one-line explanation in Hinglish) and, optionally, a phoneme-level
pronunciation score.

Built as a production-shaped system: streaming voice pipeline with barge-in, a confidence router that
sends cheap cases to a fine-tuned small model and hard ones to a frontier API, a tool-using planner agent
over learner memory, evals for every model decision, load tests, Docker and CI.

> **Status:** the pipeline, router, agent, pronunciation scorer, UI, tests and load test run today
> (offline mode needs no keys). Live-provider and model-quality numbers below are marked *TBD* until
> they are measured with `evals/` — nothing in this README is estimated.

---

## What happens in one turn

```mermaid
sequenceDiagram
    participant L as Learner (browser)
    participant S as FastAPI WebSocket
    participant V as VAD
    participant STT as Sarvam Saaras (codemix)
    participant LLM as Gemini (streamed)
    participant TTS as Sarvam Bulbul
    participant R as Feedback router
    L->>S: 20 ms PCM frames (16 kHz)
    S->>V: frames
    V-->>S: speech_end (600 ms silence)
    S->>STT: utterance.wav
    STT-->>S: "Yesterday I go to market, phir..."
    S-->>L: transcript + Hindi tokens
    par spoken reply (latency-critical)
        S->>LLM: stream reply
        LLM-->>S: tokens
        S->>TTS: first clause / sentence
        TTS-->>S: PCM
        S-->>L: audio (plays while LLM still writing)
    and written feedback (not on the critical path)
        S->>R: analyze(sentence)
        R->>R: local LoRA SLM, confident? else Gemini
        R-->>S: corrections JSON
        S-->>L: feedback card + stored in learner memory
    end
    L->>S: learner talks over Sathi
    S-->>L: interrupted (reply cancelled end to end, playback flushed)
```

## Features

| Area | What it does | Where |
|---|---|---|
| Voice pipeline | Streaming STT → LLM → TTS over WebSocket, first-clause TTS flush, per-stage latency tracing | `app/voice/session.py` |
| Turn taking | Energy VAD with adaptive noise floor, pre-roll, hysteresis, max-utterance cut; **barge-in** cancels the reply task (LLM stream + pending TTS) | `app/vad.py` |
| Hinglish | Detects Devanagari and romanised Hindi, highlights it, tutor models the English phrase | `app/tutor/hinglish.py` |
| Feedback | Strict JSON contract (Pydantic), corrections with category + Hinglish explanation, Hindi→English phrase swaps | `app/tutor/schemas.py` |
| Cost routing | Local LoRA model (vLLM) first; escalate to Gemini on low log-prob confidence, invalid JSON, timeout or error | `app/tutor/router.py` |
| Agent | Planner reads learner memory through validated, learner-scoped tools; bounded steps; deterministic fallback | `app/learner/` |
| Pronunciation | wav2vec2 phoneme recognition + weighted alignment (v/w, i/ɪ near-misses) → per-word scores | `app/pronunciation/` |
| Fine-tuning | M2/ERRANT GEC corpus → app's JSON format → LoRA on Qwen2.5-1.5B → served by vLLM | `training/` |
| Ops | Docker (non-root, healthcheck), Postgres on Railway, graceful drain, load shedding (1013), GitHub Actions | root |
| Abuse & quota protection | Per-IP limits: 3 live sessions, 20 turns/min, 400 turns/day, 60 API calls/min | `app/ratelimit.py` |
| Product analytics | Anonymous counts and timings only (no text, no audio): turns, corrected sentences, top mistake types, helpful-vote rate at `GET /api/stats` | `app/learner/repo.py` |
| UI | Notebook-style page: mistakes struck in red pen with the fix in blue ink, Hindi underlined in marigold, an ink-drop orb that swells with your voice and ripples when Sathi speaks; mobile-first, reduced-motion aware | `static/` |

## Quick start (offline, no keys, ~1 minute)

```bash
pip install -e ".[dev]"
make run                      # BOLSATHI_PROVIDER_MODE=fake
open http://localhost:8000    # tap the mic, or type a sentence
make test                     # 70 tests
make load-test                # 50 concurrent real-time sessions
```

Offline mode swaps every model for a deterministic simulator with realistic latencies, so the whole
product (VAD, barge-in, routing, agent, UI) works in CI and in a demo without the network.

## Real models

```bash
cp .env.example .env          # add Sarvam + Gemini keys
make dev
# optional: the fine-tuned small model on a GPU box
vllm serve Qwen/Qwen2.5-1.5B-Instruct --enable-lora \
  --lora-modules bolsathi-qwen2.5-1.5b-gec=out/gec-lora --port 8001
export BOLSATHI_LOCAL_SLM_URL=http://<gpu-host>:8001/v1
```

## Deploy (live link)

**AWS EC2 (always on, no cold start):** launch Ubuntu 24.04 on t3.small/t4g.small, open ports 80/443,
point a free DuckDNS name at its IP, then run `deploy/aws/setup.sh`. Docker Compose brings up the API,
Postgres and Caddy (automatic HTTPS, needed for the browser mic, and WebSocket proxying).

**Railway (what the live demo uses):** New project → deploy from GitHub. `railway.json` pins the Dockerfile build, start command and `/health` healthcheck. Add the two keys as service variables.


## Results

Measured in this repo (2-core CPU container, `evals/results/`):

| Measurement | Result |
|---|---|
| Unit + integration tests | 70 passing (VAD, chunker, router, agent guardrails, pronunciation, provider HTTP contracts, WebSocket e2e incl. barge-in) |
| 50 concurrent sessions × 3 turns, simulated providers | 150/150 turns, 0 errors · server voice-to-voice p50 **584 ms** / p95 **635 ms** against a simulated provider budget of ≈580 ms |
| 150 concurrent sessions × 2 turns, simulated providers | 300/300 turns, 0 errors · p50 587 ms / p95 642 ms — orchestration overhead stays flat as load triples |
| Rule-based feedback baseline (40 labelled learner sentences) | 65 % exact-correction accuracy; 0 % on word order → why the LLM path exists |

Live deployment (Railway, Gemini 3.5 Flash-Lite, browser speech; small sample, Dec 2026):

| Measurement | Result |
|---|---|
| Typed turn → first speakable reply (3 turns) | 392–652 ms (LLM first token 315–586 ms) |
| Spoken turn → first speakable reply (1 turn, Gemini STT) | 2.56 s (STT 2.0 s) — Sarvam Saaras STT is the planned fix |
| Grammar card latency | 0.7–2.2 s, off the spoken path |

To measure with real models at scale (fill these in after running):

| Measurement | Command | Result |
|---|---|---|
| STT WER on Indian-accented English (Svarah) — Saaras vs faster-whisper | `evals/stt_wer.py` | TBD |
| Voice-to-voice latency p50/p95, real providers | `evals/load_test.py --url ...` | TBD |
| Router: accuracy / escalation rate / cost per 1k utterances vs threshold | `evals/router_eval.py --primary local --fallback gemini` | TBD |
| Pronunciation score vs expert ratings (speechocean762, Pearson) | `evals/pronunciation_eval.py` | TBD |

## Repository layout

```
app/
  main.py               app factory, lifespan (DB init, provider graph, graceful drain)
  api/ws.py             WebSocket protocol, load shedding
  api/routes.py         learners, weak areas, plan, pronunciation, /health, /metrics
  voice/session.py      the turn state machine (the interesting file)
  vad.py  audio.py  metrics.py  config.py
  providers/            base contracts + Sarvam, Gemini, vLLM, faster-whisper, fakes, registry
  tutor/                prompts, schemas, Hinglish, heuristic rules, router
  learner/              SQLAlchemy models, repo, tools, planner agent
  pronunciation/        phoneme inventory, lexicon, aligner, wav2vec2 recogniser
static/                 browser client (AudioWorklet capture, gapless playback)
training/               M2 -> SFT data, LoRA fine-tune
evals/                  load test, router sweep, STT WER, pronunciation correlation
docs/DESIGN.md          decisions, latency budget, failure modes, what's next
```

Read `docs/DESIGN.md` for the reasoning behind each choice.

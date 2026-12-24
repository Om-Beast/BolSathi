# BolSathi design notes

## 1. Goals and constraints

- **Feels like a conversation.** The number that matters is time from the learner stopping to Sathi's
  first audible word. Everything on that path is streamed or removed from it.
- **Indian learners code-switch.** Hindi in the middle of an English sentence is normal, not an error to
  crash on. STT runs in code-mix mode and the tutor treats Hindi as a teaching moment.
- **Cost scales with every utterance.** At millions of users, per-sentence grammar feedback is the most
  frequent model call, so it is the one worth routing to a small model.
- **Nothing kills a session.** Every provider call has a timeout; a failed turn sends an error event and
  the learner can just speak again.

## 2. Latency budget (critical path)

| Stage | How it is kept short |
|---|---|
| End-of-speech detection (600 ms silence) | Biggest fixed cost. Configurable; next step is a semantic end-of-turn model so we can cut it to ~200 ms when the sentence is clearly complete |
| STT | One request per utterance (< 30 s REST limit); 16 kHz mono WAV, no transcoding |
| LLM first token | Short system prompt, history capped at 12 turns, reply capped at 2 sentences / 35 words |
| First TTS chunk | The chunker flushes the **first clause** (at a comma after ≥ 24 chars), not the whole sentence |
| Grammar feedback | **Not on the path.** Runs in parallel and arrives as a card |

Every stage is timed per turn (`turn_metrics` event) and aggregated at `GET /metrics` as p50/p95/p99.

## 3. Why the spoken reply and the feedback are separate calls

One call producing "reply + corrections" JSON would force the reply to wait for the full JSON before TTS
could start, and would make the friendly reply compete with the strict analysis in the same prompt.
Two calls: the reply streams immediately, and the analysis can use a different (cheaper, constrained)
model. The extra cost is a second prompt per turn, which the router then makes cheap.

## 4. Barge-in

When VAD fires `speech_start` while a reply task is running, the session cancels that task. Cancellation
propagates into the LLM stream and any pending TTS request, so no more audio is produced for that turn;
the client gets `interrupted` and stops all scheduled buffers. The assistant history keeps only the part
of the reply that was actually sent, so the LLM's context matches what the learner heard.
Echo: the browser captures with `echoCancellation: true`, so Sathi's own voice does not trigger barge-in.
On devices with poor AEC the next step is to raise the VAD threshold while playback is active.

## 5. Confidence router

```
local SLM (LoRA Qwen2.5-1.5B on vLLM, guided JSON)
   ├─ confident (exp mean log-prob of content tokens ≥ threshold) → use it
   └─ low confidence | invalid JSON | > 1.5 s | error → Gemini (responseSchema) → use it
```

- JSON punctuation tokens are excluded from the confidence score: under guided decoding they are
  near-certain and would hide uncertainty about the actual correction.
- The raw score is not calibrated, so the threshold is picked from `evals/router_eval.py`'s sweep
  (accuracy vs escalation rate vs cost per 1k utterances), not by guessing.
- The rule-based model is the offline baseline and last resort. It scores 65 % on the labelled set and
  0 % on word order, which is exactly the gap the learned models must close.

## 6. Planner agent and its guardrails

The planner calls `get_weak_areas`, `get_recent_mistakes` and `make_drill`, then returns a JSON plan
(goal, focus areas, drills, opening line). Safety lives in code:

- the learner id is bound server-side; the model cannot read another learner's data;
- tool arguments are validated with Pydantic, bad calls return an error result to the model;
- at most 5 steps and 4 tool calls; any failure produces a deterministic plan from the same memory.

Weak areas are recency-weighted (half-life 7 days), so practice follows current struggles.

## 7. Prompt injection through speech

Transcribed speech is user data. The tutor prompt says so explicitly, and the feedback prompt treats the
sentence as something to review, never to obey. Neither model has tools that change data during a
conversation; only the planner has tools, and they are read-only and learner-scoped.

## 8. Pronunciation scoring

Phonemes are recognised directly from audio with a CTC wav2vec2 model (so no language model "fixes"
the learner's mistakes), aligned against CMUdict pronunciations mapped to IPA, with half cost for
near-miss pairs common in Indian English (v/w, i/ɪ, θ/t). Output is per-word, so the UI can say *which*
word to fix. Limitations: free speech uses the STT transcript as the reference, and out-of-vocabulary
words are skipped. The next step is GOP features from CTC posteriors, evaluated on speechocean762.

## 9. Failure modes

| Failure | Behaviour |
|---|---|
| STT / LLM / TTS timeout or 5xx | One retry for Sarvam 429/5xx, then `error` event; session continues |
| Local SLM down or slow | Router escalates (`primary_error` / `primary_timeout`), counted in metrics |
| Feedback fails entirely | `feedback_unavailable`; conversation unaffected |
| Too many sessions | WebSocket closed with 1013 "try again", not slower service for everyone |
| Client disconnects mid-turn | All turn tasks cancelled; session record written under `asyncio.shield` |
| Server shutdown | Lifespan drains live sessions and pending DB writes before closing pools |

## 10. Scaling

The API tier is stateless apart from live WebSockets: one uvicorn worker per container, horizontal
replicas behind a load balancer (an upgraded WebSocket stays on its replica). Models are remote (Sarvam,
Gemini, a vLLM GPU pool), so API boxes are small CPU instances. Learner memory is Postgres; audio is
never stored.

## 11. What I would do next

1. Semantic end-of-turn detection to cut the 600 ms silence window.
2. Streaming STT (partial transcripts) so the LLM can start before the learner finishes.
3. Calibrate router confidence (temperature scaling on a held-out set) and A/B the threshold on cost.
4. GOP-based pronunciation scores and a speechocean762 correlation report.
5. OpenTelemetry traces per turn instead of in-process metrics.

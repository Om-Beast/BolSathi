"""One live voice conversation.

Turn lifecycle (all asyncio, one event loop, no threads on the hot path):

  mic PCM -> VAD -> [speech_end] -> STT -> transcript event
                                         |-> feedback task (router)  -> feedback card   (parallel)
                                         |-> pronunciation task      -> score card      (parallel)
                                         '-> LLM token stream -> sentence chunker -> TTS -> audio out

Design choices worth knowing:
- The spoken reply never waits for grammar analysis. Feedback is a separate, parallel call.
- TTS starts on the first sentence (or first clause) while the LLM is still generating.
- Barge-in: when the learner starts speaking while Sathi is talking, the reply task is cancelled
  end to end (LLM stream, pending TTS) and the client is told to flush its playback queue.
- Every provider call has a timeout; a failure ends that turn with an error event, never the session.
"""

import asyncio
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine
from typing import Any

from app.audio import duration_ms
from app.config import Settings
from app.learner.repo import LearnerRepo
from app.metrics import Metrics
from app.pronunciation.scorer import score as score_pronunciation
from app.providers.base import ChatTurn, ProviderError
from app.providers.registry import Providers
from app.tutor.hinglish import analyze_code_mix
from app.tutor.prompts import tutor_system_prompt
from app.vad import EnergyVAD, VADEvent

log = logging.getLogger(__name__)

SendJSON = Callable[[dict], Awaitable[None]]
SendBytes = Callable[[bytes], Awaitable[None]]

_SENTENCE_END = re.compile(r"[.!?](\s+)")


def _find_cut(buf: str, first: bool, first_min_chars: int, max_chars: int) -> int | None:
    m = _SENTENCE_END.search(buf)
    if m:
        return m.end()
    if first and len(buf) >= first_min_chars:
        comma = buf.rfind(", ")
        if comma >= 12:  # flush the first clause early: shaves a sentence of LLM time off latency
            return comma + 2
    if len(buf) >= max_chars:
        space = buf.rfind(" ")
        return space + 1 if space > 0 else len(buf)
    return None


async def sentence_chunks(tokens: AsyncIterator[str], first_min_chars: int = 24, max_chars: int = 160
                          ) -> AsyncIterator[str]:
    """Group a token stream into speakable chunks: sentences, plus an early first clause."""
    buf, first = "", True
    async for tok in tokens:
        buf += tok
        while (cut := _find_cut(buf, first, first_min_chars, max_chars)) is not None:
            piece, buf = buf[:cut].strip(), buf[cut:]
            if piece:
                first = False
                yield piece
    if buf.strip():
        yield buf.strip()


def _ms(since: float) -> float:
    return round((time.perf_counter() - since) * 1000, 1)


class VoiceSession:
    def __init__(self, *, send_json: SendJSON, send_bytes: SendBytes, providers: Providers, settings: Settings,
                 metrics: Metrics, repo: LearnerRepo, learner_id: str, level: str,
                 goal: str | None = None, client_ip: str = "unknown", limits=None) -> None:
        self.id = str(uuid.uuid4())
        self._send_json, self._send_bytes = send_json, send_bytes
        self.p, self.s, self.metrics, self.repo = providers, settings, metrics, repo
        self.learner_id, self.level, self.goal = learner_id, level, goal
        self.sr = settings.sample_rate
        self.vad = EnergyVAD(
            sample_rate=self.sr, frame_ms=settings.vad_frame_ms, start_frames=settings.vad_start_frames,
            end_silence_ms=settings.vad_end_silence_ms, threshold=settings.vad_energy_threshold,
            preroll_ms=settings.vad_preroll_ms, max_utterance_s=settings.max_utterance_s,
        )
        self.history: list[ChatTurn] = []
        self.stats = {"turns": 0, "mistakes": 0, "barge_ins": 0}
        self._turn_seq = 0
        self._active: asyncio.Task | None = None
        self._active_turn = 0
        self._background: set[asyncio.Task] = set()
        self._send_lock = asyncio.Lock()
        self._db_session_id: str | None = None
        self.closed = False
        self.client_ip = client_ip
        self.limits = limits

    # ---------------------------------------------------------------- transport
    async def emit(self, payload: dict) -> None:
        if self.closed:
            return
        async with self._send_lock:
            try:
                await self._send_json(payload)
            except Exception:  # noqa: BLE001 - client went away mid-send
                self.closed = True

    async def emit_audio(self, pcm: bytes) -> None:
        if self.closed or not pcm:
            return
        async with self._send_lock:
            try:
                await self._send_bytes(pcm)
            except Exception:  # noqa: BLE001
                self.closed = True

    # ---------------------------------------------------------------- lifecycle
    async def start(self, opening_line: str | None = None) -> None:
        try:
            self._db_session_id = await self.repo.start_session(self.learner_id)
        except Exception:  # noqa: BLE001 - analytics must never block a conversation
            log.exception("could not record session start")
        await self.emit({
            "type": "ready", "session_id": self.id, "learner_id": self.learner_id, "level": self.level,
            "sample_rate": self.sr, "frame_ms": self.s.vad_frame_ms, "mode": self.p.info.get("mode"),
            "pronunciation": self.p.phonemes is not None, "goal": self.goal,
        })
        if opening_line:
            self._turn_seq += 1
            self._active_turn = self._turn_seq
            self._active = asyncio.create_task(self._speak(self._turn_seq, opening_line))

    async def close(self) -> None:
        self.closed = True
        tasks = [t for t in [self._active, *self._background] if t and not t.done()]
        for t in tasks:
            t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        if self._db_session_id:
            try:
                # Shielded: a client hanging up (handler cancelled) must not lose the session record.
                await asyncio.shield(self.repo.track(self.repo.end_session(self._db_session_id, **self.stats)))
            except Exception:  # noqa: BLE001
                log.exception("could not record session end")

    # ---------------------------------------------------------------- input
    async def on_audio(self, chunk: bytes) -> None:
        if len(chunk) > self.s.max_audio_chunk_bytes:
            await self.emit({"type": "error", "code": "chunk_too_large", "message": "send <=64 KB PCM chunks"})
            return
        for out in self.vad.process(chunk):
            if out.event is VADEvent.SPEECH_START:
                await self.emit({"type": "vad", "state": "speech_start"})
                if self.is_responding:
                    await self.interrupt("barge_in")
            else:
                t_end = time.perf_counter()
                await self.emit({"type": "vad", "state": "speech_end", "forced": out.forced})
                if duration_ms(out.utterance or b"", self.sr) < self.s.min_utterance_ms:
                    await self.emit({"type": "ignored", "reason": "too_short"})
                    continue
                self._start_turn(pcm=out.utterance, text=None, t_end=t_end)

    async def on_text(self, text: str) -> None:
        """Typed input (accessibility, noisy rooms, testing). Same pipeline minus STT."""
        text = text.strip()[: self.s.max_text_input_chars]
        if not text:
            return
        if self.is_responding:
            await self.interrupt("new_input")
        self._start_turn(pcm=None, text=text, t_end=time.perf_counter())

    @property
    def is_responding(self) -> bool:
        return self._active is not None and not self._active.done()

    async def interrupt(self, reason: str) -> None:
        task = self._active
        if not task or task.done():
            return
        task.cancel()
        await asyncio.wait({task})
        if reason == "barge_in":
            self.stats["barge_ins"] += 1
        self.metrics.inc(f"interrupt.{reason}")
        await self.emit({"type": "interrupted", "turn_id": self._active_turn, "reason": reason})

    # ---------------------------------------------------------------- turn
    def _start_turn(self, pcm: bytes | None, text: str | None, t_end: float) -> None:
        if self.limits is not None:
            ok, window = self.limits.allow_turn(self.client_ip)
            if not ok:
                self.metrics.inc(f"rate_limited.{window}")
                msg = ("Slow down a little: you can send about 20 sentences a minute. Try again in a moment."
                       if window == "minute" else "You've reached today's practice limit on this network. Come back tomorrow.")
                self._spawn(self.emit({"type": "error", "code": "rate_limited", "message": msg}))
                return
        self._turn_seq += 1
        self._active_turn = self._turn_seq
        self._active = asyncio.create_task(self._run_turn(self._turn_seq, pcm, text, t_end))

    def _spawn(self, coro: Coroutine[Any, Any, None]) -> None:
        task = asyncio.create_task(coro)
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    async def _run_turn(self, turn_id: int, pcm: bytes | None, text: str | None, t_end: float) -> None:
        trace: dict[str, Any] = {"turn_id": turn_id}
        reply_parts: list[str] = []
        try:
            if text is None:
                t0 = time.perf_counter()
                transcript = await asyncio.wait_for(self.p.stt.transcribe(pcm or b"", self.sr), self.s.stt_timeout_s)
                trace["stt_ms"] = _ms(t0)
                self.metrics.observe("stt_ms", trace["stt_ms"])
                text = transcript.text.strip()
                if not text:
                    await self.emit({"type": "no_speech", "turn_id": turn_id})
                    return
                if pcm and self.p.phonemes is not None:
                    self._spawn(self._pronunciation(turn_id, pcm, text))

            mix = analyze_code_mix(text)
            await self.emit({"type": "transcript", "turn_id": turn_id, "text": text, "code_mix": mix.to_dict()})
            self._remember("user", text)
            self.stats["turns"] += 1
            self.metrics.inc("turns")
            self._spawn(self._feedback(turn_id, text))

            system = tutor_system_prompt(self.level, self.goal, mix)
            t_llm = time.perf_counter()
            first_token: list[float] = []

            async def tokens() -> AsyncIterator[str]:
                async for tok in self.p.chat.stream_reply(system, list(self.history)):
                    if not first_token:
                        first_token.append(time.perf_counter())
                    yield tok

            # Producer/consumer: TTS for sentence N runs while the LLM is still writing sentence N+1,
            # and audio is sent strictly in order.
            stream = sentence_chunks(tokens())
            queue: asyncio.Queue[tuple[str, asyncio.Task] | None] = asyncio.Queue()
            pending: list[asyncio.Task] = []

            async def produce() -> None:
                try:
                    while True:
                        try:
                            sentence = await asyncio.wait_for(anext(stream), self.s.llm_timeout_s)
                        except StopAsyncIteration:
                            break
                        reply_parts.append(sentence)
                        await self.emit({"type": "reply_text", "turn_id": turn_id, "text": sentence})
                        task = asyncio.create_task(self._timed_tts(sentence))
                        pending.append(task)
                        await queue.put((sentence, task))
                finally:
                    await queue.put(None)

            async def consume() -> None:
                while (item := await queue.get()) is not None:
                    sentence, task = item
                    try:
                        audio, tts_ms = await asyncio.wait_for(task, self.s.tts_timeout_s)
                    except (TimeoutError, ProviderError) as e:
                        # Degrade, don't fail: the client speaks this sentence itself.
                        log.warning("tts failed, falling back to client speech: %s", e)
                        self.metrics.inc("tts_fallback")
                        audio, tts_ms = b"", 0.0
                    if "voice_to_voice_ms" not in trace:
                        trace["tts_first_ms"] = tts_ms
                        trace["voice_to_voice_ms"] = _ms(t_end)
                        trace["client_tts"] = not audio
                        self.metrics.observe("voice_to_voice_ms", trace["voice_to_voice_ms"])
                    if audio:
                        await self.emit_audio(audio)
                    else:
                        await self.emit({"type": "speak", "turn_id": turn_id, "text": sentence})

            try:
                await asyncio.gather(produce(), consume())
            finally:
                for task in pending:
                    if not task.done():
                        task.cancel()

            if first_token:
                trace["llm_ttft_ms"] = round((first_token[0] - t_llm) * 1000, 1)
                self.metrics.observe("llm_ttft_ms", trace["llm_ttft_ms"])
            trace["turn_ms"] = _ms(t_end)
            self.metrics.observe("turn_ms", trace["turn_ms"])
            self.repo.track(self._safe(self.repo.record_turn(
                self.id, turn_id, "voice" if pcm else "text", trace.get("voice_to_voice_ms"), mix.is_code_mixed)))
            await self.emit({"type": "reply_end", "turn_id": turn_id})
            await self.emit({"type": "turn_metrics", **trace})
        except asyncio.CancelledError:
            self.metrics.inc("turn_cancelled")
            raise
        except (TimeoutError, ProviderError) as e:
            self.metrics.inc("turn_error")
            log.warning("turn %s failed: %s", turn_id, e)
            await self.emit({"type": "error", "turn_id": turn_id, "code": "provider_unavailable",
                             "message": "Sathi could not answer this time. Please say it again."})
        except Exception:  # noqa: BLE001 - never let one turn kill the session
            self.metrics.inc("turn_error")
            log.exception("turn %s crashed", turn_id)
            await self.emit({"type": "error", "turn_id": turn_id, "code": "internal", "message": "Something broke."})
        finally:
            if reply_parts:  # keep what was actually said (even if cut off) so the LLM context stays truthful
                self._remember("assistant", " ".join(reply_parts))

    async def _timed_tts(self, text: str) -> tuple[bytes, float]:
        t0 = time.perf_counter()
        audio = await self.p.tts.synthesize(text, self.sr)
        tts_ms = _ms(t0)
        self.metrics.observe("tts_ms", tts_ms)
        return audio, tts_ms

    async def _speak(self, turn_id: int, text: str) -> None:
        try:
            await self.emit({"type": "reply_text", "turn_id": turn_id, "text": text})
            try:
                audio = await asyncio.wait_for(self.p.tts.synthesize(text, self.sr), self.s.tts_timeout_s)
            except (TimeoutError, ProviderError):
                audio = b""
            if audio:
                await self.emit_audio(audio)
            else:
                await self.emit({"type": "speak", "turn_id": turn_id, "text": text})
            await self.emit({"type": "reply_end", "turn_id": turn_id})
            self._remember("assistant", text)
        except (TimeoutError, ProviderError) as e:
            log.warning("opening line failed: %s", e)

    @staticmethod
    async def _safe(coro) -> None:
        try:
            await coro
        except Exception:  # noqa: BLE001 - analytics must never affect the conversation
            log.exception("analytics write failed")

    def _remember(self, role: str, text: str) -> None:
        self.history.append(ChatTurn(role=role, text=text))  # type: ignore[arg-type]
        overflow = len(self.history) - self.s.history_turns
        if overflow > 0:
            del self.history[:overflow]

    # ---------------------------------------------------------------- side channels
    async def _feedback(self, turn_id: int, text: str) -> None:
        try:
            routed = await asyncio.wait_for(self.p.router.analyze(text, self.level), self.s.llm_timeout_s)
        except Exception as e:  # noqa: BLE001
            self.metrics.inc("feedback_error")
            log.warning("feedback failed for turn %s: %s", turn_id, e)
            await self.emit({"type": "feedback_unavailable", "turn_id": turn_id})
            return
        feedback = routed.analysis.feedback
        self.repo.track(self._safe(self.repo.record_feedback_shown(
            self.id, turn_id, len(feedback.corrections), routed.analysis.model)))
        await self.emit({"type": "feedback", "turn_id": turn_id, "text": text,
                         "feedback": feedback.model_dump(mode="json"), "routing": routed.to_event()})
        try:
            # Shielded + tracked: the learner hanging up right after the card must not drop their memory.
            write = self.repo.track(self.repo.log_mistakes(self.learner_id, feedback.corrections))
            self.stats["mistakes"] += await asyncio.shield(write)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            log.exception("could not store mistakes")

    async def _pronunciation(self, turn_id: int, pcm: bytes, reference: str) -> None:
        try:
            t0 = time.perf_counter()
            heard = await self.p.phonemes.recognize(pcm, self.sr)  # type: ignore[union-attr]
            report = score_pronunciation(reference, heard)
            self.metrics.observe("pronunciation_ms", _ms(t0))
            await self.emit({"type": "pronunciation", "turn_id": turn_id, "report": report.to_dict()})
        except Exception:  # noqa: BLE001
            self.metrics.inc("pronunciation_error")
            log.exception("pronunciation scoring failed")

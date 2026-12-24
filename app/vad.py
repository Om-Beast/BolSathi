"""Energy-based voice activity detection with an adaptive noise floor, pre-roll and hysteresis.

Deliberately dependency-free so it runs in CI and on a small CPU box. The interface is narrow
(`process(chunk) -> events`) so Silero VAD can replace it without touching the session code.
"""

from collections import deque
from dataclasses import dataclass
from enum import StrEnum

from app.audio import rms


class VADEvent(StrEnum):
    SPEECH_START = "speech_start"
    SPEECH_END = "speech_end"


@dataclass
class VADOutput:
    event: VADEvent
    utterance: bytes | None = None  # set on SPEECH_END
    forced: bool = False  # True when max utterance length cut the turn


class EnergyVAD:
    def __init__(
        self,
        sample_rate: int = 16_000,
        frame_ms: int = 20,
        start_frames: int = 3,
        end_silence_ms: int = 600,
        threshold: float = 0.012,
        preroll_ms: int = 200,
        max_utterance_s: float = 15.0,
        noise_multiplier: float = 3.0,
    ) -> None:
        self.frame_bytes = int(sample_rate * frame_ms / 1000) * 2
        self.start_frames = start_frames
        self.end_frames = max(1, end_silence_ms // frame_ms)
        self.base_threshold = threshold
        self.noise_floor = threshold / noise_multiplier
        self.noise_multiplier = noise_multiplier
        self.max_frames = int(max_utterance_s * 1000 / frame_ms)
        self._pending = b""
        self._preroll: deque[bytes] = deque(maxlen=max(1, preroll_ms // frame_ms))
        self._voiced_run = 0
        self._silent_run = 0
        self._in_speech = False
        self._utterance: list[bytes] = []

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    @property
    def threshold(self) -> float:
        return max(self.base_threshold, self.noise_floor * self.noise_multiplier)

    def process(self, chunk: bytes) -> list[VADOutput]:
        """Feed any amount of PCM16; returns the events that completed inside it."""
        data = self._pending + chunk
        events: list[VADOutput] = []
        n_full = len(data) // self.frame_bytes * self.frame_bytes
        self._pending = data[n_full:]
        for i in range(0, n_full, self.frame_bytes):
            ev = self._process_frame(data[i : i + self.frame_bytes])
            if ev:
                events.append(ev)
        return events

    def _process_frame(self, frame: bytes) -> VADOutput | None:
        energy = rms(frame)
        voiced = energy >= self.threshold

        if not self._in_speech:
            if not voiced:
                # Track background noise only while nobody is talking.
                self.noise_floor = 0.95 * self.noise_floor + 0.05 * energy
            self._preroll.append(frame)
            self._voiced_run = self._voiced_run + 1 if voiced else 0
            if self._voiced_run >= self.start_frames:
                self._in_speech = True
                self._silent_run = 0
                self._utterance = list(self._preroll)
                self._preroll.clear()
                return VADOutput(VADEvent.SPEECH_START)
            return None

        self._utterance.append(frame)
        self._silent_run = 0 if voiced else self._silent_run + 1
        if self._silent_run >= self.end_frames:
            return self._end(forced=False)
        if len(self._utterance) >= self.max_frames:
            return self._end(forced=True)
        return None

    def _end(self, forced: bool) -> VADOutput:
        # Trim the trailing silence we waited through; ASR does not need it.
        keep = len(self._utterance) - (0 if forced else self._silent_run)
        utterance = b"".join(self._utterance[: max(keep, 1)])
        self._in_speech = False
        self._voiced_run = 0
        self._silent_run = 0
        self._utterance = []
        return VADOutput(VADEvent.SPEECH_END, utterance=utterance, forced=forced)

    def reset(self) -> None:
        self._pending = b""
        self._preroll.clear()
        self._voiced_run = self._silent_run = 0
        self._in_speech = False
        self._utterance = []

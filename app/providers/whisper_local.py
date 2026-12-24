"""Self-hosted STT with faster-whisper (CTranslate2). Optional: pip install '.[whisper]'.

Used as the open-weights baseline in evals/stt_wer.py and as a no-vendor fallback.
"""

import asyncio

from app.audio import pcm16_to_float
from app.providers.base import Transcript


class WhisperSTT:
    name = "faster-whisper"

    def __init__(self, model_size: str = "small", device: str = "cpu", language: str | None = "en") -> None:
        from faster_whisper import WhisperModel  # lazy: heavy optional dependency

        compute = "int8" if device == "cpu" else "float16"
        self._model = WhisperModel(model_size, device=device, compute_type=compute)
        self.language = language
        self.name = f"faster-whisper:{model_size}"

    def _run(self, pcm: bytes, sample_rate: int) -> Transcript:
        if sample_rate != 16_000:
            raise ValueError("WhisperSTT expects 16 kHz audio")
        segments, info = self._model.transcribe(pcm16_to_float(pcm), language=self.language, beam_size=1)
        text = " ".join(s.text.strip() for s in segments).strip()
        return Transcript(text=text, language=info.language, confidence=info.language_probability,
                          provider=self.name)

    async def transcribe(self, pcm: bytes, sample_rate: int) -> Transcript:
        return await asyncio.to_thread(self._run, pcm, sample_rate)

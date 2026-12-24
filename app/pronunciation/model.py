"""wav2vec2 CTC phoneme recogniser (optional: pip install '.[pronunciation]').

facebook/wav2vec2-lv-60-espeak-cv-ft predicts espeak IPA phonemes straight from audio. Inference runs
in a worker thread so it never blocks the event loop that is streaming audio to other learners.
"""

import asyncio
import threading

from app.audio import pcm16_to_float


class Wav2Vec2PhonemeRecognizer:
    def __init__(self, model_id: str = "facebook/wav2vec2-lv-60-espeak-cv-ft", device: str = "cpu") -> None:
        import torch  # lazy heavy imports
        from transformers import AutoModelForCTC, AutoProcessor

        self.name = f"wav2vec2:{model_id.split('/')[-1]}"
        self._torch = torch
        self._processor = AutoProcessor.from_pretrained(model_id)
        self._model = AutoModelForCTC.from_pretrained(model_id).to(device).eval()
        self._device = device
        self._lock = threading.Lock()  # one inference at a time per model copy

    def _run(self, pcm: bytes, sample_rate: int) -> list[str]:
        audio = pcm16_to_float(pcm)
        inputs = self._processor(audio, sampling_rate=sample_rate, return_tensors="pt")
        with self._lock, self._torch.inference_mode():
            logits = self._model(inputs.input_values.to(self._device)).logits
        ids = self._torch.argmax(logits, dim=-1)
        text = self._processor.batch_decode(ids)[0]
        return [p for p in text.split(" ") if p]

    async def recognize(self, pcm: bytes, sample_rate: int) -> list[str]:
        return await asyncio.to_thread(self._run, pcm, sample_rate)

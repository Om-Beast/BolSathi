"""Sarvam AI adapters: Saaras STT (code-mixed Indian speech) and Bulbul TTS (Indian-English voices).

REST endpoints, header auth (api-subscription-key). One retry with backoff on 429/5xx: during a live
conversation a single quick retry beats failing the turn, more retries just add dead air.
"""

import asyncio
import base64

import httpx

from app.audio import pcm_to_wav, wav_to_pcm
from app.providers.base import ProviderError, Transcript

_RETRYABLE = {429, 500, 502, 503, 504}


class _SarvamBase:
    def __init__(self, api_key: str, base_url: str, client: httpx.AsyncClient, timeout_s: float) -> None:
        self._base = base_url.rstrip("/")
        self._headers = {"api-subscription-key": api_key}
        self._client = client
        self._timeout = timeout_s

    async def _post(self, path: str, **kwargs) -> dict:
        for attempt in range(2):
            try:
                resp = await self._client.post(f"{self._base}{path}", headers=self._headers,
                                               timeout=self._timeout, **kwargs)
            except httpx.HTTPError as e:
                if attempt == 0:
                    await asyncio.sleep(0.2)
                    continue
                raise ProviderError(f"sarvam {path} transport error: {e}") from e
            if resp.status_code in _RETRYABLE and attempt == 0:
                await asyncio.sleep(0.25)
                continue
            if resp.status_code >= 400:
                raise ProviderError(f"sarvam {path} HTTP {resp.status_code}: {resp.text[:300]}")
            return resp.json()
        raise ProviderError(f"sarvam {path} failed after retry")


class SarvamSTT(_SarvamBase):
    name = "sarvam-stt"

    def __init__(self, *args, model: str = "saaras:v3", mode: str | None = "codemix",
                 language_code: str | None = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.model = model
        self.mode = mode
        self.language_code = language_code

    async def transcribe(self, pcm: bytes, sample_rate: int) -> Transcript:
        data = {"model": self.model}
        if self.mode:
            data["mode"] = self.mode
        if self.language_code:
            data["language_code"] = self.language_code
        files = {"file": ("utterance.wav", pcm_to_wav(pcm, sample_rate), "audio/wav")}
        body = await self._post("/speech-to-text", data=data, files=files)
        return Transcript(text=(body.get("transcript") or "").strip(), language=body.get("language_code"),
                          provider=f"sarvam:{self.model}")


class SarvamTTS(_SarvamBase):
    name = "sarvam-tts"

    def __init__(self, *args, model: str = "bulbul:v3", speaker: str = "shubh", language_code: str = "en-IN",
                 **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.model = model
        self.speaker = speaker
        self.language_code = language_code

    async def synthesize(self, text: str, sample_rate: int) -> bytes:
        body = await self._post("/text-to-speech", json={
            "text": text[:2500],
            "target_language_code": self.language_code,
            "model": self.model,
            "speaker": self.speaker,
            "speech_sample_rate": sample_rate,
        })
        audios = body.get("audios") or []
        if not audios:
            raise ProviderError("sarvam tts returned no audio")
        pcm = b"".join(wav_to_pcm(base64.b64decode(a), sample_rate) for a in audios)
        return pcm

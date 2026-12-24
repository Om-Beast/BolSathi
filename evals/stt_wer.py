"""Word error rate of STT providers on Indian-accented English.

Manifest: JSONL with {"audio": "path/to/file.wav", "text": "reference transcript"} per line.
Recommended data: AI4Bharat's Svarah (Indian-accented English) - download it yourself and build the
manifest; check its licence before redistributing anything.

  python evals/stt_wer.py --manifest data/svarah_manifest.jsonl --providers sarvam whisper --limit 300
"""

import argparse
import asyncio
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx  # noqa: E402
import jiwer  # noqa: E402

from app.audio import wav_to_pcm  # noqa: E402
from app.config import Settings  # noqa: E402


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s']", " ", s.lower())).strip()


def build(name: str, s: Settings, http: httpx.AsyncClient):
    if name == "sarvam":
        from app.providers.sarvam import SarvamSTT
        return SarvamSTT(api_key=s.sarvam_api_key.get_secret_value(), base_url=s.sarvam_base_url, client=http,
                         timeout_s=30, model=s.sarvam_stt_model, mode="transcribe", language_code="en-IN")
    if name == "whisper":
        from app.providers.whisper_local import WhisperSTT
        return WhisperSTT(s.whisper_model, s.whisper_device)
    raise SystemExit(f"unknown provider {name}")


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--providers", nargs="+", default=["sarvam"])
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--out", default="evals/results/stt_wer.json")
    args = ap.parse_args()
    s = Settings()
    rows = [json.loads(line) for line in Path(args.manifest).read_text().splitlines() if line.strip()][: args.limit]
    report = {"n": len(rows), "providers": {}}
    async with httpx.AsyncClient() as http:
        for name in args.providers:
            stt = build(name, s, http)
            refs, hyps, lat = [], [], []
            for r in rows:
                pcm = wav_to_pcm(Path(r["audio"]).read_bytes(), 16_000)
                t0 = time.perf_counter()
                hyp = (await stt.transcribe(pcm, 16_000)).text
                lat.append((time.perf_counter() - t0) * 1000)
                refs.append(norm(r["text"]))
                hyps.append(norm(hyp))
            lat.sort()
            report["providers"][name] = {
                "wer": round(jiwer.wer(refs, hyps), 4),
                "p50_ms": round(lat[len(lat) // 2], 1),
                "p95_ms": round(lat[int(len(lat) * 0.95) - 1], 1),
            }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    asyncio.run(main())

"""Concurrent voice-session load test.

Each simulated learner streams microphone-like audio in real time (20 ms frames), waits for Sathi's
reply, and repeats. We record two latencies per turn:

  perceived_ms  last voiced frame sent -> first reply audio received (what the learner feels; includes
                the VAD end-of-speech silence window)
  server_v2v_ms end-of-speech detected -> first audio sent (reported by the server in turn_metrics)

Usage:
  python evals/load_test.py --spawn --sessions 50 --turns 4          # starts a fake-mode server
  python evals/load_test.py --url ws://host:8000/ws/voice --sessions 20
In fake mode the provider latencies are simulated, so the result measures orchestration overhead and
concurrency behaviour, not model quality. Run against provider_mode=real for end-to-end numbers.
"""

import argparse
import asyncio
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import websockets

SR = 16_000
FRAME = 320  # samples per 20 ms


def tone(ms: int, amp: float = 0.3) -> bytes:
    t = np.arange(int(SR * ms / 1000)) / SR
    x = amp * (np.sin(2 * math.pi * 170 * t) + 0.3 * np.sin(2 * math.pi * 340 * t))
    return (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()


def silence(ms: int) -> bytes:
    return b"\x00\x00" * int(SR * ms / 1000)


def pct(values: list[float], p: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    return s[min(len(s) - 1, max(0, math.ceil(p / 100 * len(s)) - 1))]


async def stream_realtime(ws, pcm: bytes) -> None:
    step = FRAME * 2
    start = time.perf_counter()
    for i, off in enumerate(range(0, len(pcm), step)):
        await ws.send(pcm[off : off + step])
        delay = start + (i + 1) * 0.02 - time.perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)


async def learner(url: str, turns: int, results: list[dict], errors: list[str]) -> None:
    try:
        async with websockets.connect(url, max_size=2**23) as ws:
            ready = json.loads(await ws.recv())
            assert ready["type"] == "ready", ready
            for _ in range(turns):
                await stream_realtime(ws, silence(200) + tone(1200))
                last_voice = time.perf_counter()
                sender = asyncio.create_task(stream_realtime(ws, silence(1500)))  # learner goes quiet
                first_audio, server = None, None
                while True:
                    msg = await asyncio.wait_for(ws.recv(), timeout=30)
                    if isinstance(msg, bytes):
                        first_audio = first_audio or time.perf_counter()
                        continue
                    ev = json.loads(msg)
                    if ev["type"] == "turn_metrics":
                        server = ev
                        break
                    if ev["type"] == "error":
                        errors.append(ev.get("code", "error"))
                        break
                await sender
                if first_audio and server:
                    results.append({"perceived_ms": (first_audio - last_voice) * 1000,
                                    "server_v2v_ms": server["voice_to_voice_ms"], "stt_ms": server.get("stt_ms"),
                                    "llm_ttft_ms": server.get("llm_ttft_ms"), "tts_first_ms": server.get("tts_first_ms")})
    except Exception as e:  # noqa: BLE001
        errors.append(type(e).__name__)


def spawn_server(port: int) -> subprocess.Popen:
    env = {**os.environ, "BOLSATHI_PROVIDER_MODE": "fake",
           "BOLSATHI_DATABASE_URL": "sqlite+aiosqlite:///./loadtest.db"}
    root = Path(__file__).resolve().parent.parent
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--port", str(port), "--log-level",
                             "warning"], cwd=root, env=env)
    time.sleep(2.5)
    return proc


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://127.0.0.1:8765/ws/voice")
    ap.add_argument("--sessions", type=int, default=50)
    ap.add_argument("--turns", type=int, default=4)
    ap.add_argument("--spawn", action="store_true", help="start a fake-mode server on port 8765")
    ap.add_argument("--out", default="evals/results/load_test.json")
    args = ap.parse_args()

    proc = spawn_server(8765) if args.spawn else None
    try:
        results: list[dict] = []
        errors: list[str] = []
        t0 = time.perf_counter()
        # Stagger joins over 1 s like real traffic instead of a synchronized thundering herd.
        tasks = []
        for _ in range(args.sessions):
            tasks.append(asyncio.create_task(learner(args.url, args.turns, results, errors)))
            await asyncio.sleep(1.0 / max(1, args.sessions))
        await asyncio.gather(*tasks)
        wall = time.perf_counter() - t0
    finally:
        if proc:
            proc.terminate()
            proc.wait(timeout=10)

    summary = {"sessions": args.sessions, "turns_per_session": args.turns, "completed_turns": len(results),
               "errors": len(errors), "error_kinds": sorted(set(errors)), "wall_s": round(wall, 1)}
    for key in ["perceived_ms", "server_v2v_ms", "stt_ms", "llm_ttft_ms", "tts_first_ms"]:
        vals = [r[key] for r in results if r.get(key) is not None]
        if vals:
            summary[key] = {"p50": round(pct(vals, 50), 1), "p95": round(pct(vals, 95), 1),
                            "p99": round(pct(vals, 99), 1), "mean": round(statistics.fmean(vals), 1)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    asyncio.run(main())

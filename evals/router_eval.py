"""Feedback-model and router evaluation on a labelled set of learner sentences.

For each sentence we know the corrected form. A model is right when applying its corrections yields
the expected sentence (case/punctuation-insensitive). For the router we sweep the confidence threshold
and report accuracy, escalation rate and cost per 1k utterances, which is how the production threshold
is picked.

  python evals/router_eval.py                                  # heuristic baseline, offline
  python evals/router_eval.py --primary local --fallback gemini   # needs BOLSATHI_* keys / vLLM URL
"""

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import Settings  # noqa: E402
from app.tutor.heuristic import HeuristicFeedbackModel  # noqa: E402
from app.tutor.router import Pricing  # noqa: E402

DATA = Path(__file__).parent / "data" / "learner_sentences.jsonl"


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s']", "", s.lower())).strip()


def build(name: str, settings: Settings):
    if name == "heuristic":
        return HeuristicFeedbackModel()
    import httpx

    http = httpx.AsyncClient()
    if name == "gemini":
        from app.providers.gemini import GeminiFeedback
        return GeminiFeedback(api_key=settings.gemini_api_key.get_secret_value(), model=settings.gemini_feedback_model,
                              base_url=settings.gemini_base_url, client=http, timeout_s=settings.llm_timeout_s)
    if name == "local":
        from app.providers.local_slm import LocalSLMFeedback
        return LocalSLMFeedback(settings.local_slm_url, settings.local_slm_model, http, timeout_s=10)
    raise SystemExit(f"unknown model {name}")


async def run_model(model, rows):
    out = []
    for r in rows:
        try:
            res = await model.analyze(r["text"], "B1")
            ok = norm(res.feedback.corrected_sentence(r["text"])) == norm(r["expected"])
            out.append({"ok": ok, "conf": res.confidence, "usage": res.usage})
        except Exception as e:  # noqa: BLE001
            out.append({"ok": False, "conf": 0.0, "usage": None, "error": str(e)[:80]})
    return out


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--primary", default="heuristic")
    ap.add_argument("--fallback", default=None)
    ap.add_argument("--out", default="evals/results/router_eval.json")
    args = ap.parse_args()
    settings = Settings()
    rows = [json.loads(line) for line in DATA.read_text().splitlines() if line.strip()]
    pricing = Pricing(settings.frontier_cost_in_per_m, settings.frontier_cost_out_per_m, settings.local_cost_per_m)

    primary = await run_model(build(args.primary, settings), rows)
    report = {"n": len(rows), "primary": args.primary,
              "primary_accuracy": round(sum(p["ok"] for p in primary) / len(rows), 3)}
    by_kind: dict[str, list[bool]] = {}
    for r, p in zip(rows, primary, strict=True):
        by_kind.setdefault(r["kind"], []).append(p["ok"])
    report["primary_accuracy_by_kind"] = {k: round(sum(v) / len(v), 3) for k, v in sorted(by_kind.items())}

    if args.fallback:
        fallback = await run_model(build(args.fallback, settings), rows)
        report["fallback"] = args.fallback
        report["fallback_accuracy"] = round(sum(f["ok"] for f in fallback) / len(rows), 3)
        sweep = []
        for th in [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.01]:
            ok, esc, cost = 0, 0, 0.0
            for p, f in zip(primary, fallback, strict=True):
                if p["usage"]:
                    cost += pricing.cost(p["usage"], local=True)
                if p["conf"] >= th:
                    ok += p["ok"]
                else:
                    esc += 1
                    ok += f["ok"]
                    if f["usage"]:
                        cost += pricing.cost(f["usage"], local=False)
            sweep.append({"threshold": th, "accuracy": round(ok / len(rows), 3),
                          "escalation_rate": round(esc / len(rows), 3),
                          "cost_per_1k_usd": round(cost / len(rows) * 1000, 4)})
        report["threshold_sweep"] = sweep

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    asyncio.run(main())

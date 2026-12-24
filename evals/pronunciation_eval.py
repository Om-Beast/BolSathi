"""Agreement between BolSathi's pronunciation score and expert ratings on speechocean762.

speechocean762 has 5,000 English utterances by non-native speakers with sentence/word/phoneme level
expert scores. We correlate our 0-100 overall score with the sentence-level "accuracy" rating.

  pip install '.[pronunciation,eval]'
  python evals/pronunciation_eval.py --limit 500
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
from datasets import load_dataset  # noqa: E402
from scipy.stats import pearsonr, spearmanr  # noqa: E402

from app.audio import float_to_pcm16, resample  # noqa: E402
from app.pronunciation.model import Wav2Vec2PhonemeRecognizer  # noqa: E402
from app.pronunciation.scorer import score  # noqa: E402


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--out", default="evals/results/pronunciation_eval.json")
    args = ap.parse_args()

    ds = load_dataset("mispeech/speechocean762", split=args.split)
    rec = Wav2Vec2PhonemeRecognizer()
    ours, human, oov = [], [], 0
    for row in ds.select(range(min(args.limit, len(ds)))):
        audio = row["audio"]
        x = resample(np.asarray(audio["array"], dtype=np.float32), audio["sampling_rate"], 16_000)
        heard = await rec.recognize(float_to_pcm16(x), 16_000)
        rep = score(row["text"], heard)
        oov += sum(w.status == "oov" for w in rep.words)
        ours.append(rep.overall)
        human.append(row["accuracy"])
    report = {
        "n": len(ours),
        "pearson": round(float(pearsonr(ours, human)[0]), 3),
        "spearman": round(float(spearmanr(ours, human)[0]), 3),
        "oov_words": oov,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    asyncio.run(main())

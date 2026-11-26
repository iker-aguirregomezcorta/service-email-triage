"""
Runs an AI provider over the evaluation emails (by default the 100 test emails) and caches what it returned.

    python -m evaluation.run_llm --provider transformers           # Qwen2.5-1.5B-Instruct on CPU
    python -m evaluation.run_llm --provider ollama --model qwen2.5:7b

The cache (reports/llm/<name>.jsonl) is what evaluation/evaluate.py scores, so the
slow part runs once. Already processed emails are skipped when the run restarts.
"""
from __future__ import annotations

import argparse
import json
import time

from app.pipeline import BASE
from app.providers import ProviderError, build_provider
from evaluation.dataset import ROOT, load, to_email


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="transformers")
    ap.add_argument("--model", default=None)
    ap.add_argument("--name", default=None, help="cache file name (default: provider-model)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--split", default="test", help="test (100 emails), train or all")
    a = ap.parse_args()
    cfg = {"ai": {"provider": a.provider}}
    if a.model:
        cfg["ai"][a.provider] = {"model": a.model}
    name = a.name or f"{a.provider}-{(a.model or 'default').replace('/', '_').replace(':', '_')}"
    out = ROOT / "reports" / "llm" / f"{name}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in out.read_text(encoding="utf-8").splitlines()} if out.exists() else set()
    provider = build_provider(cfg, BASE)
    rows = [r for r in load(None if a.split == "all" else a.split) if r["id"] not in done][: a.limit]
    with open(out, "a", encoding="utf-8") as f:
        for i, r in enumerate(rows, 1):
            t0 = time.time()
            try:
                ext, err = provider.extract(to_email(r)).model_dump(mode="json"), None
            except ProviderError as e:
                ext, err = None, str(e)
            f.write(json.dumps({"id": r["id"], "extraction": ext, "error": err,
                                "seconds": round(time.time() - t0, 2)}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{i}/{len(rows)} {r['id']} {time.time() - t0:.1f}s {'ERROR ' + err if err else ''}", flush=True)


if __name__ == "__main__":
    main()

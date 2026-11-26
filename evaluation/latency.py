"""
Time per step for one email, on this machine's CPU (median and 95th percentile).

    python -m evaluation.latency            # writes reports/latency.json and reports/latency.md

The AI reader's time comes from the cached run (reports/llm/<name>.jsonl), the rest is measured here.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from datetime import date, datetime

from app import classifier as clf
from app.erp import ERP
from app.manuals import ManualSearch
from app.review_policy import Policy
from app.rules import decide
from app.schema import Extraction
from app.verify import verify
from evaluation.dataset import ROOT, load, text

TODAY = date(2026, 11, 20)


def stats(xs: list[float]) -> dict:
    xs = sorted(xs)
    return {"median_s": round(statistics.median(xs), 3), "p95_s": round(xs[min(len(xs) - 1, int(0.95 * len(xs)))], 3),
            "n": len(xs)}


def timed(fn, *a):
    t0 = time.perf_counter()
    out = fn(*a)
    return out, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="qwen2.5-1.5b-instruct")
    ap.add_argument("--n", type=int, default=30)
    a = ap.parse_args()
    rows = load("test")[: a.n]
    erp, pol = ERP(ROOT / "data" / "erp.sql"), Policy.load(ROOT / "config")
    t = {"verify_rules_policy": [], "classifier": [], "explanation": [], "manual_search": []}
    model = clf.load()
    ms = ManualSearch(ROOT / "data" / "manuals")
    ms.search("warm-up", None)
    if model:
        model.predict("warm-up")
    for r in rows:
        x = text(r)
        ext = Extraction.model_validate(r["truth"])

        def rules(x=x, ext=ext, r=r):
            v = verify(ext, x)
            d = decide(v, erp, datetime.fromisoformat(r["received"]), TODAY)
            pol.mandatory(x, v.value("customer_company"), None, d.warranty_until, TODAY)
        t["verify_rules_policy"].append(timed(rules)[1])
        if model:
            t["classifier"].append(timed(model.distribution, x)[1])
            t["explanation"].append(timed(lambda x=x: (model.explain(x, "category"), model.explain(x, "impact")))[1])
        t["manual_search"].append(timed(ms.search, x, None)[1])
    res = {k: stats(v) for k, v in t.items() if v}
    cache = ROOT / "reports" / "llm" / f"{a.llm}.jsonl"
    if cache.exists():
        secs = [json.loads(line)["seconds"] for line in cache.read_text(encoding="utf-8").splitlines() if line.strip()]
        res = {"ai_reader": {**stats(secs), "model": a.llm}, **res}
    res["machine"] = f"{platform.processor() or platform.machine()}, CPU only"
    (ROOT / "reports" / "latency.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    md = ["# Latency per email\n", f"{res['machine']} · `python -m evaluation.latency`\n", "| Step | Median | 95th percentile |",
          "|---|---|---|"]
    md += [f"| {k.replace('_', ' ')} | {v['median_s']:.3f} s | {v['p95_s']:.3f} s |" for k, v in res.items() if isinstance(v, dict)]
    (ROOT / "reports" / "latency.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()

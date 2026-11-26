"""
End-to-end evaluation on the 100 test emails, logged to MLflow.

    python -m evaluation.run_llm --provider transformers      # once: caches what the AI read
    python -m evaluation.evaluate                             # scores it, in seconds

Questions it answers:
  1. How well does the AI read each field?
  2. How many identifiers does it invent, and how many reach the rules?
  3. How often does a ticket end up with a wrong priority, team or warranty
     WITHOUT being sent to a person ("silent errors")? With the AI alone,
     with verification, with the classifier's second opinion (cost rule) and
     with the mandatory review rules on top. With 95% bootstrap intervals.
  4. How much does each setup cost, in reviews, and does the answer hold when
     the business costs change (sensitivity analysis)?
  5. Does the manual search find the right section?

Writes reports/results.json and reports/results.md (reports/results-<llm>.* for any other reader).
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import date, datetime

from app import classifier as clf
from app.erp import ERP, norm
from app.manuals import ManualSearch
from app.review_policy import Policy
from app.rules import decide, same_company
from app.schema import FIELDS, IDENTIFIER_FIELDS, Extraction
from app.verify import FieldStatus, Verified, appears_in, verify
from evaluation.dataset import ROOT, load, text
from evaluation.stats import bootstrap_ci

TODAY = date(2026, 11, 20)        # reference date the dataset was generated for (tools/make_data.py)


def field_correct(key: str, pred, truth) -> bool:
    if key == "production_impact":            # "none" and "not stated" are the same for the rules
        return (pred or "none") == (truth or "none")
    if pred is None or truth is None:
        return pred is None and truth is None
    if key in IDENTIFIER_FIELDS:
        return norm(pred) == norm(truth) or (key == "contact_phone" and appears_in(pred, truth, key))
    if key == "customer_company":
        return same_company(pred, truth) and norm(pred)[:4] == norm(truth)[:4]
    if key == "contact_name":
        return norm(truth) in norm(pred) or norm(pred) in norm(truth)
    if key in ("site_location", "issue_summary"):
        return True                            # free text: only presence is compared
    return str(pred) == str(truth)


def unverified(extraction: Extraction) -> Verified:
    """What the rules would see if the AI's answer were trusted as is (no verification step)."""
    v = Verified(language=(extraction.language or "en")[:2])
    for key, _ in FIELDS:
        raw = getattr(extraction, key)
        val = raw.value if hasattr(raw, "value") else raw
        v.fields[key] = FieldStatus(None if val is None else str(val), "missing" if val is None else "found")
    return v


def outcome(d) -> tuple:
    return d.priority, d.team, d.warranty_status


def error_kind(got: tuple, right: tuple) -> list[str]:
    kinds = []
    if got[0] > right[0]:
        kinds.append("under_priority")
    elif got[0] < right[0]:
        kinds.append("over_priority")
    if got[1] != right[1]:
        kinds.append("wrong_team")
    if got[2] != right[2]:
        kinds.append("warranty")
    return kinds


def business_cost(rs: list[dict], pol: Policy) -> float:
    """Reviews done + cost of the mistakes nobody checked, in reviews (warranty errors priced as under-priority)."""
    price = {"under_priority": pol.cost_under_priority, "over_priority": pol.cost_over_priority,
             "wrong_team": pol.cost_wrong_team, "warranty": pol.cost_under_priority}
    return sum(pol.cost_review if x["review"] else sum(price[k] for k in x["errors"]) for x in rs)


def summarise(rs: list[dict], pol: Policy) -> dict:
    n = len(rs)
    silent = [int(bool(x["errors"]) and not x["review"]) for x in rs]
    by_kind = {k: sum(1 for x in rs if not x["review"] and k in x["errors"])
               for k in ("under_priority", "over_priority", "wrong_team", "warranty")}
    return {"decisions_correct": round(sum(not x["errors"] for x in rs) / n, 3),
            "sent_to_review": round(sum(x["review"] for x in rs) / n, 3),
            "sent_to_review_ci95": bootstrap_ci([int(x["review"]) for x in rs]),
            "silent_errors": sum(silent), "silent_errors_ci95": [round(v * n) for v in bootstrap_ci(silent)],
            "silent_errors_by_kind": by_kind, "cost_in_reviews": round(business_cost(rs, pol), 1)}


def sensitivity(cases: list, pol: Policy) -> dict:
    """Same tickets, different business costs: does the conclusion change?"""
    def run(p: Policy, rule) -> dict:
        rs = []
        for c in cases:
            if c is None:
                rs.append({"errors": ["no_answer"], "review": True})
                continue
            rs.append({"errors": c["errors"], "review": c["base_review"] or c["mandatory"] or rule(p, c)})
        out = summarise(rs, p)
        return {k: out[k] for k in ("sent_to_review", "silent_errors", "silent_errors_by_kind", "cost_in_reviews")}

    def cost_rule(p, c):
        return p.needs_review(p.expected_cost(*c["ai"], *c["dist"]))

    def fixed_070(p, c):                     # the rule used before: confident disagreement only
        (pc, cc), (pi, ci) = c["top"]
        return (pc != c["ai"][0] and cc >= 0.70) or (pi != c["ai"][1] and ci >= 0.70)

    grid = []
    for under in (5, 10, 20, 35, 50):
        for over in (1, 3, 5, 10):
            p = pol.with_costs(cost_under_priority=under, cost_over_priority=over)
            grid.append({"under": under, "over": over, "team": pol.cost_wrong_team, "cost_rule": run(p, cost_rule),
                         "old_0.70_rule": run(p, fixed_070)})
    uniform = []
    for ratio in (3, 5, 10, 20):             # all errors cost the same: plain Chow, threshold 1 - 1/ratio
        p = pol.with_costs(cost_under_priority=ratio, cost_over_priority=ratio, cost_wrong_team=ratio)
        uniform.append({"error_cost": ratio, "confidence_needed": round(1 - 1 / ratio, 3), **run(p, cost_rule)})
    return {"grid": grid, "uniform_costs": uniform}


def compute(llm: str, use_classifier: bool = True, manual_search: bool = True) -> dict:
    """Scores the cached AI answers. Used by main() and by the quality-gate tests."""
    rows = load("test")
    cache = {json.loads(l)["id"]: json.loads(l) for l in
             (ROOT / "reports" / "llm" / f"{llm}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    rows = [r for r in rows if r["id"] in cache]
    erp = ERP(ROOT / "data" / "erp.sql")
    model = clf.load() if use_classifier else None
    pol = Policy.load(ROOT / "config")
    dists = None
    if model:
        c, i = model.probs([text(r) for r in rows])
        dists = [({k: float(c[n, j]) for j, k in enumerate(clf.CATEGORIES)},
                  {k: float(i[n, j]) for j, k in enumerate(clf.IMPACTS)}) for n in range(len(rows))]

    fields_ok = {k: 0 for k, _ in FIELDS}
    invented = invented_reaching_rules = failed = 0
    systems = {"ai_only": [], "ai_verified": [], "ai_verified_second_opinion": [], "full_policy": []}
    tiers = {"automatic": 0, "quick_confirm": 0, "full_review": 0}
    cases = []                      # what the sensitivity analysis needs for each email
    perfect = []
    for n, r in enumerate(rows):
        email_text = f"{r['subject']}\n{r['body']}"
        received = datetime.fromisoformat(r["received"])
        truth = Extraction.model_validate(r["truth"])
        vt = verify(truth, email_text)
        dt = decide(vt, erp, received, TODAY)
        oracle = outcome(dt)
        if dists:                             # what the policy would do if the AI had read everything right
            mt, _ = pol.mandatory(email_text, dt.sale.customer_company if dt.sale else vt.value("customer_company"),
                                  None, dt.warranty_until, TODAY)
            perfect.append(int(dt.needs_review or bool(mt)))   # a perfect reader is never wrong: only rules remain
        raw = cache[r["id"]]["extraction"]
        if raw is None:                       # the AI returned nothing usable: the ticket goes to a person
            failed += 1
            for s_ in systems:
                systems[s_].append({"errors": ["no_answer"], "review": True})
            cases.append(None)
            tiers["full_review"] += 1
            continue
        ext = Extraction.model_validate(raw)
        for k, _ in FIELDS:
            val = getattr(ext, k)
            fields_ok[k] += field_correct(k, val.value if hasattr(val, "value") else val, r["truth"].get(k))
        for k in IDENTIFIER_FIELDS:
            val = getattr(ext, k)
            if val and not appears_in(str(val), email_text, k):
                invented += 1
        d0 = decide(unverified(ext), erp, received, TODAY)
        invented_reaching_rules += sum(1 for k in IDENTIFIER_FIELDS
                                       if getattr(ext, k) and not appears_in(str(getattr(ext, k)), email_text, k))
        v = verify(ext, email_text)
        d1 = decide(v, erp, received, TODAY)
        e1 = error_kind(outcome(d1), oracle)
        ai_cat, ai_imp = v.value("issue_category") or "other", v.value("production_impact") or "none"
        cost = pol.expected_cost(ai_cat, ai_imp, d1.service_contract, *dists[n]) if dists else 0.0
        mand, _ = pol.mandatory(email_text, d1.sale.customer_company if d1.sale else v.value("customer_company"),
                                None, d1.warranty_until, TODAY)
        top = (max(dists[n][0].items(), key=lambda x: x[1]), max(dists[n][1].items(), key=lambda x: x[1])) if dists else None
        full = d1.needs_review or bool(mand)          # a person must look closely
        second = pol.needs_review(cost)               # only the second opinion asks for a look
        tiers["full_review" if full else "quick_confirm" if second else "automatic"] += 1
        cases.append({"errors": e1, "base_review": d1.needs_review, "mandatory": bool(mand),
                      "ai": (ai_cat, ai_imp, d1.service_contract), "dist": dists[n] if dists else None, "top": top,
                      "mandatory_reasons": mand})
        systems["ai_only"].append({"errors": error_kind(outcome(d0), oracle), "review": d0.needs_review})
        systems["ai_verified"].append({"errors": e1, "review": d1.needs_review})
        systems["ai_verified_second_opinion"].append({"errors": e1, "review": d1.needs_review or pol.needs_review(cost)})
        systems["full_policy"].append({"errors": e1, "review": d1.needs_review or pol.needs_review(cost) or bool(mand)})

    n = len(rows)
    res = {"llm": llm, "test_emails": n, "second_opinion": bool(dists), "ai_failed_to_answer": failed,
           "field_accuracy": {k: round(v / max(n - failed, 1), 3) for k, v in fields_ok.items()},
           "identifiers_invented_by_ai": invented,
           "identifiers_invented_reaching_rules": {"ai_only": invented_reaching_rules, "with_verification": 0},
           "policy": {k: getattr(pol, k) for k in ("cost_review", "cost_under_priority", "cost_over_priority",
                                                     "cost_wrong_team", "warranty_edge_days")}}
    for s_, rs in systems.items():
        res[s_] = summarise(rs, pol)
    res["tickets_by_work"] = {k: round(v / n, 3) for k, v in tiers.items()}
    if perfect:
        res["perfect_reader_sent_to_review"] = round(sum(perfect) / len(perfect), 3)
    fired: dict[str, int] = {}
    for c in cases:
        for m in (c or {}).get("mandatory_reasons", []):
            key = re.sub(r"\d+", "N", m.split(":")[0].split(" (")[0])
            fired[key] = fired.get(key, 0) + 1
    res["mandatory_rules_fired"] = fired
    res["review_everything_cost"] = n * pol.cost_review
    if dists:
        res["sensitivity"] = sensitivity(cases, pol)

    if not manual_search:
        return res
    ms = ManualSearch(ROOT / "data" / "manuals")
    tech = [r for r in rows if r["fault_code"]]
    hit1 = hit3 = 0
    by_lang: dict[str, list[int]] = {}
    for r in tech:
        sale = erp.find_sale(r["truth"]["serial_number"])
        m = sale.product_model if sale else r["truth"]["product_model"]
        codes = [x["code"] for x in ms.search(text(r), m)]
        hit1 += codes[:1] == [r["fault_code"]]
        hit3 += r["fault_code"] in codes
        by_lang.setdefault(r["lang"], []).append(int(r["fault_code"] in codes))
    res["manual_search"] = {"technical_emails": len(tech), "right_section_first": round(hit1 / len(tech), 3),
                            "right_section_in_top_3": round(hit3 / len(tech), 3),
                            "in_top_3_by_language": {l: round(sum(v) / len(v), 3) for l, v in sorted(by_lang.items())},
                            "method": "e5 embeddings" if ms.use_embeddings else "tf-idf"}
    cl = ROOT / "reports" / "classifier.json"
    if cl.exists():
        res["classifier"] = {k: v for k, v in json.loads(cl.read_text(encoding="utf-8")).items()
                             if k != "confusion_matrix_category"}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="qwen2.5-1.5b-instruct", help="cache name in reports/llm/")
    a = ap.parse_args()
    import mlflow
    res = compute(a.llm)
    n = res["test_emails"]
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment("triage-end-to-end")
    with mlflow.start_run(run_name=a.llm):
        mlflow.log_params({"llm": a.llm, "test_emails": n, **{f"policy_{k}": v for k, v in res["policy"].items()}})
        flat = {f"field_{k}": v for k, v in res["field_accuracy"].items()}
        for s in ("ai_only", "ai_verified", "ai_verified_second_opinion", "full_policy"):
            flat |= {f"{s}_{k}": v for k, v in res[s].items() if isinstance(v, (int, float))}
        flat |= {"identifiers_invented": res["identifiers_invented_by_ai"], **{f"manual_{k}": v for k, v in res["manual_search"].items()
                                                      if isinstance(v, (int, float))}}
        mlflow.log_metrics(flat)
        out = ROOT / "reports"
        stem = "results" if a.llm == ap.get_default("llm") else f"results-{a.llm}"
        (out / f"{stem}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        (out / f"{stem}.md").write_text(markdown(res), encoding="utf-8")
        mlflow.log_artifact(str(out / f"{stem}.md"))
    print(markdown(res))


def pct(x) -> str:
    return f"{x * 100:.0f}%"


def markdown(r: dict) -> str:
    L = ["# Evaluation results\n", f"{r['test_emails']} test emails · AI reader: `{r['llm']}` · "
         f"generated by `python -m evaluation.evaluate`\n", "## Decisions\n",
         "| Setup | Correct priority, team and warranty | Sent to a person (95% CI) | Silent errors (95% CI) "
         "| Under / over / team | Cost in reviews |", "|---|---|---|---|---|---|"]
    names = {"ai_only": "AI alone", "ai_verified": "AI + verification",
             "ai_verified_second_opinion": "+ second opinion (cost rule)",
             "full_policy": "+ mandatory review rules (final)"}
    for k, label in names.items():
        s, b = r[k], r[k]["silent_errors_by_kind"]
        lo, hi = s["sent_to_review_ci95"]
        L.append(f"| {label} | {pct(s['decisions_correct'])} | {pct(s['sent_to_review'])} ({pct(lo)}-{pct(hi)}) | "
                 f"{s['silent_errors']} ({s['silent_errors_ci95'][0]}-{s['silent_errors_ci95'][1]}) | "
                 f"{b['under_priority']} / {b['over_priority']} / {b['wrong_team']} | {s['cost_in_reviews']:g} |")
    L += ["", "*Silent error: a ticket with a wrong priority, team or warranty status that is not sent to a person.* "
          f"*Cost: reviews done + price of the silent errors (policy in config/review_policy.csv); "
          f"reviewing everything costs {r['review_everything_cost']:g}.*",
          "", "**Work per ticket with the final setup:** "
          + " · ".join(f"{k.replace('_', ' ')} {pct(v)}" for k, v in r["tickets_by_work"].items())
          + " (quick confirm: only the second opinion asks for a look at category and impact; full review: "
          "information missing, data that does not match the ERP, an identifier the AI invented, or a mandatory rule).",
          "", f"Mandatory rules that fired: {r['mandatory_rules_fired'] or 'none'}."
          + (f" If the AI read every email right, {pct(r['perfect_reader_sent_to_review'])} of tickets would still "
             "need a person (missing information, data that does not match the ERP, mandatory rules)."
             if "perfect_reader_sent_to_review" in r else ""),
          "", "## Invented identifiers\n",
          f"The AI returned **{r['identifiers_invented_by_ai']}** serial numbers, models, phones or order references "
          f"that do not appear in the email. Without verification all of them reach the rules; with it, none do.", "",
          "## Field accuracy of the AI reader\n", "| Field | Accuracy |", "|---|---|"]
    L += [f"| {k.replace('_', ' ')} | {pct(v)} |" for k, v in r["field_accuracy"].items()
          if k not in ("issue_summary", "site_location")]
    if "classifier" in r:
        L += ["", "## Second-opinion classifier (issue category / production impact)\n",
              "| Model | Category | Impact | Category, body only | Category EN / ES / EU |", "|---|---|---|---|---|"]
        for k, s in r["classifier"].items():
            if not isinstance(s, dict):
                continue
            sd = f" (mean of 5 seeds {pct(s['category_accuracy_mean'])} ± {s['category_accuracy_sd'] * 100:.0f})" \
                if "category_accuracy_mean" in s else ""
            L.append(f"| {k} | {pct(s['category_accuracy'])}{sd} | {pct(s['impact_accuracy'])} | "
                     f"{pct(s['category_accuracy_body_only'])} | {pct(s['category_accuracy_en'])} / "
                     f"{pct(s['category_accuracy_es'])} / {pct(s['category_accuracy_eu'])} |")
    if "sensitivity" in r:
        L += ["", "## Sensitivity to the business costs\n",
              "Cost rule vs the old fixed rule (review if the classifier disagrees with ≥ 70% confidence). "
              f"Wrong team fixed at {r['policy']['cost_wrong_team']:g}. Each cell: sent to review / silent errors "
              "(under-priority) / cost in reviews.\n",
              "| Under-priority | Over-priority | Cost rule | Old 0.70 rule |", "|---|---|---|---|"]
        for g in r["sensitivity"]["grid"]:
            a, o = g["cost_rule"], g["old_0.70_rule"]
            L.append(f"| {g['under']} | {g['over']} | {pct(a['sent_to_review'])} / {a['silent_errors']} "
                     f"({a['silent_errors_by_kind']['under_priority']}) / {a['cost_in_reviews']:g} | "
                     f"{pct(o['sent_to_review'])} / {o['silent_errors']} ({o['silent_errors_by_kind']['under_priority']})"
                     f" / {o['cost_in_reviews']:g} |")
        L += ["", "Same cost for every error (plain Chow rule):\n", "| Error cost | Confidence needed | Sent to review | "
              "Silent errors |", "|---|---|---|---|"]
        L += [f"| {u['error_cost']} | {pct(u['confidence_needed'])} | {pct(u['sent_to_review'])} | {u['silent_errors']} |"
              for u in r["sensitivity"]["uniform_costs"]]
    m = r["manual_search"]
    L += ["", "## Manual search\n", f"{m['technical_emails']} technical emails · {m['method']} · right section first: "
          f"**{pct(m['right_section_first'])}** · in the top 3: **{pct(m['right_section_in_top_3'])}** "
          f"(EN {pct(m['in_top_3_by_language'].get('en', 0))} / ES {pct(m['in_top_3_by_language'].get('es', 0))} / "
          f"EU {pct(m['in_top_3_by_language'].get('eu', 0))}). The manuals are in English.", ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()

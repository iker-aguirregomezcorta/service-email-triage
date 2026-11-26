"""
Integration and validation tests for the whole system:

  - data integrity: the ERP in SQL, the 250 labelled emails, the manuals
  - integration: all 250 emails through the full pipeline (oracle reader), outputs and SQL KPIs
  - quality gates: minimum scores the models must keep. If a change makes them worse,
    the tests fail. Gates that need PyTorch or a trained model are skipped when those
    are not installed (the default GitHub Actions job runs without them).

    python -m pytest
"""
import shutil
import sqlite3
import tempfile
import unittest
from datetime import date
from pathlib import Path

from app import classifier as clf
from app.erp import ERP, connect
from app.kpis import run as run_kpis
from app.manuals import parse
from app.pipeline import BASE, Triage
from app.schema import Extraction
from app.verify import verify
from evaluation.dataset import load, to_email

TODAY = date(2026, 11, 20)
ROWS = load()


class OracleProvider:
    """Stands in for a perfect reader: returns the labels. Tests everything after the AI."""
    name = "oracle"

    def __init__(self):
        self.by_id = {r["id"]: r["truth"] for r in ROWS}

    def extract(self, email):
        return Extraction.model_validate(self.by_id[email.source])


class TestData(unittest.TestCase):
    def test_erp_sql_is_consistent(self):
        conn = connect(BASE / "data" / "erp.sql")
        conn.execute("PRAGMA foreign_keys = ON")
        self.assertEqual(conn.execute("PRAGMA foreign_key_check").fetchall(), [])
        self.assertGreaterEqual(conn.execute("SELECT COUNT(*) FROM units").fetchone()[0], 250)
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM products").fetchone()[0], 5)

    def test_demo_units_are_kept(self):
        erp = ERP(BASE / "data" / "erp.sql")
        s = erp.find_sale("vh 2503 01842")
        self.assertEqual((s.product_model, s.customer_company), ("HPU-220", "Brennan Packaging Ltd"))

    def test_email_set_shape(self):
        self.assertEqual(len(ROWS), 250)
        langs = {l: sum(r["lang"] == l for r in ROWS) for l in ("en", "es", "eu")}
        self.assertEqual(langs, {"en": 110, "es": 90, "eu": 50})
        self.assertEqual(sum(r["split"] == "test" for r in ROWS), 100)

    def test_labels_are_in_the_emails(self):
        """Every labelled identifier must appear in its email, or the evaluation would be unfair."""
        for r in ROWS:
            v = verify(Extraction.model_validate(r["truth"]), f"{r['subject']}\n{r['body']}")
            self.assertEqual(v.unverified, [], r["id"])

    def test_test_wordings_never_seen_in_training(self):
        import tools.phrases as P
        train_text = "\n".join(r["body"] for r in ROWS if r["split"] == "train")
        for code, (_, _, langs) in P.FAULTS.items():
            for lang, variants in langs.items():
                tail = variants[2].split("{")[-1].split("}")[-1].strip(" .")
                if len(tail) > 15:
                    self.assertNotIn(tail, train_text, f"{code} {lang}")

    def test_manuals(self):
        sections = parse(BASE / "data" / "manuals")
        self.assertEqual(len(sections), 20)
        fault_codes = {r["fault_code"] for r in ROWS if r["fault_code"]}
        self.assertTrue(fault_codes <= {s.code for s in sections})
        self.assertTrue(all(s.checks() and s.page for s in sections))


class TestFullPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cfg = {"ai": {"provider": "demo"}, "output_dir": str(cls.tmp),
               "ml": {"second_opinion": False, "manual_search": True}}
        cls.t = Triage(cfg, provider=OracleProvider(), today=TODAY)
        cls.tickets = {r["id"]: cls.t.process(to_email(r)) for r in ROWS}

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def test_every_email_becomes_a_ticket(self):
        self.assertEqual(len({t["ticket_id"] for t in self.tickets.values()}), 250)
        with sqlite3.connect(self.tmp / "service.db") as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM tickets").fetchone()[0], 250)

    def test_erp_problems_go_to_review(self):
        expected = {"serial_typo": "serial_not_found", "serial_other_customer": "erp_mismatch",
                    "serial_model_mismatch": "erp_mismatch"}
        for r in ROWS:
            if r["scenario"] in expected:
                t = self.tickets[r["id"]]
                self.assertEqual(t["warranty_status"], expected[r["scenario"]], r["id"])
                self.assertTrue(t["needs_review"], r["id"])

    def test_no_warranty_promise_without_erp_confirmation(self):
        for t in self.tickets.values():
            if t["warranty_status"] != "in_warranty":
                self.assertNotIn("under warranty", t["reply"]["body"])
                self.assertNotIn("en garantía", t["reply"]["body"])

    def test_line_down_is_p1(self):
        for r in ROWS:
            if r["truth"]["production_impact"] == "stopped":
                self.assertEqual(self.tickets[r["id"]]["priority"], 1, r["id"])

    def test_manual_matches_for_technical_requests(self):
        technical = [r for r in ROWS if r["fault_code"]]
        self.assertTrue(all(self.tickets[r["id"]]["manual_matches"] for r in technical))
        hits = sum(r["fault_code"] in [m["code"] for m in self.tickets[r["id"]]["manual_matches"]] for r in technical)
        self.assertGreaterEqual(hits / len(technical), 0.55)        # quality gate, works even with TF-IDF

    def test_kpis_run(self):
        kpis = run_kpis(BASE / "data" / "erp.sql", self.tmp / "service.db")
        self.assertTrue(all("error" not in k for k in kpis))
        backlog = next(k for k in kpis if k["key"] == "backlog")
        self.assertEqual(sum(r[2] for r in backlog["rows"]), 250)


@unittest.skipUnless(clf.available(), "needs PyTorch and a trained classifier (python -m evaluation.train_classifier)")
class TestClassifierGate(unittest.TestCase):
    def test_accuracy_on_test_emails(self):
        model = clf.load()
        test = [r for r in ROWS if r["split"] == "test"]
        c, i = model.probs([f"{r['subject']}\n{r['body']}" for r in test])
        cat = sum(clf.CATEGORIES[int(c[k].argmax())] == r["truth"]["issue_category"] for k, r in enumerate(test))
        # Gate: above the best baseline (frozen e5 + logistic regression, 50%). The 5 seeds scored 54-73%.
        self.assertGreaterEqual(cat / len(test), 0.52)

    def test_explanation_names_words_of_the_email(self):
        text = "Our gear pump has an oil leak at the shaft seal. Production is down."
        words = clf.load().explain(text)
        self.assertTrue(words)
        self.assertTrue(all(w["word"] in text for w in words))

    def test_costly_disagreement_goes_to_review(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            t = Triage({"ai": {"provider": "demo"}, "output_dir": str(tmp)}, today=TODAY)
            wrong = Extraction(customer_company="Acme", issue_category="documentation", production_impact="none")

            class Wrong:
                name = "wrong"
                def extract(self, email):
                    return wrong
            t.provider = Wrong()
            r = next(r for r in ROWS if r["split"] == "test" and r["truth"]["issue_category"] == "leak")
            ticket = t.process(to_email(r))
            self.assertGreater(ticket["second_opinion"]["expected_cost"], 1)   # cost rule: worth a review
            self.assertTrue(any("Second opinion" in x for x in ticket["review_reasons"]))
        finally:
            shutil.rmtree(tmp)


LLM_CACHE = BASE / "reports" / "llm" / "qwen2.5-1.5b-instruct.jsonl"


@unittest.skipUnless(LLM_CACHE.exists(), "needs the cached AI answers (python -m evaluation.run_llm)")
class TestSafetyGate(unittest.TestCase):
    """With real (imperfect) AI answers: the safety layers must reduce silent errors."""

    def test_verification_and_second_opinion_reduce_silent_errors(self):
        from evaluation.evaluate import compute
        r = compute("qwen2.5-1.5b-instruct", use_classifier=clf.available(), manual_search=False)
        self.assertLessEqual(r["ai_verified"]["silent_errors"], r["ai_only"]["silent_errors"])
        self.assertLessEqual(r["ai_verified_second_opinion"]["silent_errors"], r["ai_verified"]["silent_errors"])
        self.assertLessEqual(r["full_policy"]["silent_errors"], r["ai_verified_second_opinion"]["silent_errors"])
        if clf.available():
            self.assertEqual(r["full_policy"]["silent_errors_by_kind"]["under_priority"], 0)   # the expensive kind


if __name__ == "__main__":
    unittest.main()

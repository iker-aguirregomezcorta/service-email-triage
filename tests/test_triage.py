"""
Tests. They never call a real model: the demo provider and fake HTTP
responses stand in for the AI, so the tests check the code that decides.

    python -m pytest            (or: python -m unittest discover tests)
"""
import json
import shutil
import tempfile
import unittest
from datetime import date, datetime, timezone
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from app.emails import from_eml_file, from_text
from app.erp import ERP
from app.pipeline import BASE, Triage
from app.providers import DemoProvider, OllamaProvider, ProviderError, parse_json
from app.rules import add_months, decide
from app.schema import Extraction
from app.verify import appears_in, verify

SAMPLES = BASE / "data" / "samples"
TODAY = date(2026, 10, 29)
ERP_ = ERP(BASE / "data" / "erp.sql")
NOW = datetime(2026, 10, 28, 9, 0, tzinfo=timezone.utc)


def demo():
    return DemoProvider(SAMPLES, BASE / "data" / "demo_responses.json")


def run_sample(name):
    email = from_eml_file(SAMPLES / f"{name}.eml")
    v = verify(demo().extract(email), email.subject + "\n" + email.body)
    return v, decide(v, ERP_, email.received, TODAY)


class TestVerification(unittest.TestCase):
    def test_identifier_formats_are_equivalent(self):
        self.assertTrue(appears_in("VH-2503-01842", "serial vh 2503 01842 on plate", "serial_number"))
        self.assertTrue(appears_in("+44 113 496 0571", "call 0113 496 0571", "contact_phone"))

    def test_invented_identifier_is_discarded(self):
        v = verify(Extraction(serial_number="VH-9999-00001", product_model="GP-45"), "my gear pump is broken")
        self.assertEqual(v.fields["serial_number"].status, "unverified")
        self.assertEqual(v.fields["product_model"].status, "unverified")
        self.assertIsNone(v.value("serial_number"))

    def test_missing_fields_are_reported(self):
        v = verify(Extraction(contact_name="Dave"), "hi, Dave here")
        self.assertEqual(v.fields["contact_name"].status, "found")
        self.assertIn("serial_number", v.missing)

    def test_none_is_a_valid_impact(self):
        self.assertEqual(Extraction(production_impact="none").production_impact.value, "none")


class TestRules(unittest.TestCase):
    def test_add_months(self):
        self.assertEqual(add_months(date(2025, 3, 14), 24), date(2027, 3, 14))
        self.assertEqual(add_months(date(2024, 1, 31), 1), date(2024, 2, 29))

    def test_line_down_in_warranty(self):
        _, d = run_sample("01_line_down_full_info")
        self.assertEqual((d.priority, d.team, d.warranty_status), (1, "Field Service", "in_warranty"))
        self.assertFalse(d.needs_review)
        self.assertEqual(d.missing_required, [])

    def test_expired_warranty(self):
        _, d = run_sample("02_leak_expired_warranty")
        self.assertEqual((d.priority, d.warranty_status), (2, "expired"))

    def test_premium_contract_raises_priority(self):
        _, d = run_sample("05_premium_performance_drop")
        self.assertEqual((d.priority, d.team, d.service_contract), (1, "Application Engineering", "Premium"))

    def test_missing_serial_is_asked(self):
        _, d = run_sample("04_noise_no_serial")
        self.assertEqual(d.warranty_status, "unknown")
        self.assertIn("serial_number", d.missing_required)

    def test_serial_of_another_customer_needs_review(self):
        _, d = run_sample("06_serial_customer_mismatch")
        self.assertEqual(d.warranty_status, "erp_mismatch")
        self.assertTrue(d.needs_review)

    def test_unknown_serial_needs_review(self):
        _, d = run_sample("07_serial_not_in_erp")
        self.assertEqual(d.warranty_status, "serial_not_found")
        self.assertTrue(d.needs_review)

    def test_routing(self):
        self.assertEqual(run_sample("03_spare_parts_request")[1].team, "Parts Desk")
        self.assertEqual(run_sample("08_installation_request")[1].team, "Commissioning")
        self.assertEqual(run_sample("09_documentation_request")[1].team, "Customer Service")

    def test_vague_email_discards_inferred_model(self):
        v, d = run_sample("10_vague_email")
        self.assertEqual(v.fields["product_model"].status, "unverified")
        self.assertTrue(d.needs_review)
        self.assertIn("serial_number", d.missing_required)

    def test_spanish_email(self):
        v, d = run_sample("11_spanish_line_down")
        self.assertEqual((v.language, d.priority, d.warranty_status), ("es", 1, "in_warranty"))

    def test_basque_email(self):
        v, d = run_sample("13_basque_leak")
        self.assertEqual((v.language, d.priority, d.warranty_status, d.service_contract), ("eu", 1, "in_warranty", "Premium"))

    def test_forwarded_thread(self):
        v, d = run_sample("12_forwarded_thread")
        self.assertEqual(v.value("serial_number"), "VH-2508-01377")
        self.assertEqual(d.priority, 2)

    def test_line_down_without_phone_asks_for_it(self):
        e = Extraction(customer_company="Brennan Packaging Ltd", serial_number="VH-2503-01842",
                       issue_category="mechanical_failure", production_impact="stopped")
        v = verify(e, "Brennan Packaging Ltd, serial VH-2503-01842, line stopped")
        self.assertIn("contact_phone", decide(v, ERP_, NOW, TODAY).missing_required)


class TestProviders(unittest.TestCase):
    def test_demo_rejects_unknown_email(self):
        with self.assertRaises(ProviderError):
            demo().extract(from_text("A brand new email about something else"))

    def test_parse_json_with_fences(self):
        e = parse_json('Here you go:\n```json\n{"serial_number": "VH-1", "issue_category": "leak"}\n```')
        self.assertEqual(e.issue_category.value, "leak")

    def test_parse_json_invalid_category(self):
        with self.assertRaises(ProviderError):
            parse_json('{"issue_category": "broken"}')

    def test_ollama_request_and_answer(self):
        seen = {}

        def handler(request):
            seen.update(json.loads(request.content))
            return httpx.Response(200, json={"message": {"content": json.dumps({
                "customer_company": "Acme", "serial_number": "VH-2503-01842", "issue_category": "leak"})}})

        p = OllamaProvider("qwen2.5:7b", transport=httpx.MockTransport(handler))
        e = p.extract(from_text("Acme here, serial VH-2503-01842 is leaking"))
        self.assertEqual(e.customer_company, "Acme")
        self.assertEqual(seen["model"], "qwen2.5:7b")
        self.assertIn("properties", seen["format"])          # structured output schema is sent
        self.assertEqual(seen["options"]["temperature"], 0)

    def test_ollama_not_running(self):
        def handler(request):
            raise httpx.ConnectError("refused")
        with self.assertRaises(ProviderError):
            OllamaProvider("qwen2.5:7b", transport=httpx.MockTransport(handler)).extract(from_text("hello there"))


class TestPipelineAndWeb(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.cfg = {"ai": {"provider": "demo"}, "output_dir": str(self.tmp),
                    "ml": {"second_opinion": False, "manual_search": False}}

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_outputs_and_duplicates(self):
        t = Triage(self.cfg, today=TODAY)
        first = t.process(from_eml_file(SAMPLES / "04_noise_no_serial.eml"))
        self.assertTrue((self.tmp / "tickets.xlsx").exists())
        self.assertTrue((self.tmp / "replies" / f"{first['ticket_id']}.eml").exists())
        self.assertTrue((self.tmp / "tickets" / f"{first['ticket_id']}.json").exists())
        self.assertIn("serial number", first["reply"]["body"])         # the draft asks for it
        again = t.process(from_eml_file(SAMPLES / "04_noise_no_serial.eml"))
        self.assertTrue(again["duplicate"])
        self.assertEqual(again["ticket_id"], first["ticket_id"])

    def test_reply_does_not_promise_warranty_on_mismatch(self):
        t = Triage(self.cfg, today=TODAY).process(from_eml_file(SAMPLES / "06_serial_customer_mismatch.eml"))
        self.assertNotIn("under warranty", t["reply"]["body"])

    def test_spanish_reply(self):
        t = Triage(self.cfg, today=TODAY).process(from_eml_file(SAMPLES / "11_spanish_line_down.eml"))
        self.assertTrue(t["reply"]["body"].startswith("Estimado/a"))

    def test_web_api(self):
        import web
        web.load_config = lambda: self.cfg
        c = TestClient(web.app)
        self.assertEqual(len(c.get("/api/samples").json()), 14)
        r = c.post("/api/triage/sample/01_line_down_full_info").json()
        self.assertEqual(r["priority"], 1)
        self.assertEqual(c.get(f"/api/tickets/{r['ticket_id']}/reply.eml").status_code, 200)
        self.assertEqual(c.get("/api/log.xlsx").status_code, 200)
        self.assertEqual(c.post("/api/triage/text", json={"body": "A new email the demo does not know"}).status_code, 422)
        self.assertEqual(c.get("/api/tickets/..%2Fconfig").status_code, 404)


if __name__ == "__main__":
    unittest.main()

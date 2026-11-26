"""
AI providers. They all do one thing: read an email and return the 10 fields.

  demo       Pre-generated answers for the sample emails. No model, no key, no cost.
  ollama     A local open-source model on your own machine. Data never leaves it.
  transformers  A local open-source model run with Hugging Face transformers (no Ollama needed).
  anthropic  Anthropic API (optional, needs ANTHROPIC_API_KEY).
  openai     Any OpenAI-compatible API (optional, needs OPENAI_API_KEY).

The provider only reads. Warranty, priority, routing and the reply are decided
afterwards by deterministic rules (see rules.py).
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import httpx
from pydantic import ValidationError

from .emails import IncomingEmail, body_hash, from_eml_file
from .schema import Extraction, IssueCategory, ProductionImpact, json_schema


class ProviderError(Exception):
    """The provider could not return a usable answer."""


SYSTEM_PROMPT = f"""You read emails sent to the service department of Vellmar Hydraulics,
a manufacturer of hydraulic pumps, power units, valve blocks and cylinders.

Return ONLY a JSON object with these keys:
customer_company, contact_name, contact_phone, product_model, serial_number,
issue_category, issue_summary, production_impact, site_location, order_reference, language.

Rules:
- If a value is not in the email, use null. Never guess or infer a value.
- Copy phone numbers, product models, serial numbers and order references EXACTLY as written.
- issue_category must be one of: {", ".join(c.value for c in IssueCategory)}.
- production_impact must be one of: {", ".join(p.value for p in ProductionImpact)}.
  stopped = production or the line is down; degraded = still running but slower, reduced
  capacity or quality problems; none = no impact stated.
- issue_summary: one sentence in English, maximum 25 words.
- language: ISO 639-1 code of the email (en, es, eu, de...).
- Read forwarded messages and signatures too: the details may be there."""


def user_prompt(email: IncomingEmail) -> str:
    return f"From: {email.sender_name} <{email.sender_email}>\nSubject: {email.subject}\n\n{email.body}"


def parse_json(text: str) -> Extraction:
    """Accepts a JSON object, also when the model wraps it in ```json fences or prose."""
    match = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not match:
        raise ProviderError("The model did not return a JSON object")
    try:
        return Extraction.model_validate(json.loads(match.group(0)))
    except (json.JSONDecodeError, ValidationError) as e:
        raise ProviderError(f"The model returned invalid data: {e.__class__.__name__}") from None


# ---------------------------------------------------------------- providers

class DemoProvider:
    name = "demo"

    def __init__(self, samples_dir: Path, responses_file: Path):
        answers = json.loads(responses_file.read_text(encoding="utf-8"))
        self.by_hash: dict[str, dict] = {}
        for eml in sorted(samples_dir.glob("*.eml")):
            if eml.stem in answers:
                self.by_hash[body_hash(from_eml_file(eml).body)] = answers[eml.stem]

    def extract(self, email: IncomingEmail) -> Extraction:
        answer = self.by_hash.get(body_hash(email.body))
        if answer is None:
            raise ProviderError(
                "Demo mode only knows the sample emails. To analyse a new email, "
                "switch the provider to 'ollama' (free, local) or an API in config.json."
            )
        return Extraction.model_validate(answer)


class OllamaProvider:
    name = "ollama"

    def __init__(self, model: str, base_url: str = "http://localhost:11434", timeout: float = 120,
                 transport: httpx.BaseTransport | None = None):
        self.model, self.base_url, self.timeout, self.transport = model, base_url.rstrip("/"), timeout, transport

    def extract(self, email: IncomingEmail) -> Extraction:
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": user_prompt(email)}],
            "format": json_schema(),      # structured output: Ollama constrains the answer to the schema
            "stream": False,
            "options": {"temperature": 0},
        }
        try:
            with httpx.Client(timeout=self.timeout, transport=self.transport) as c:
                r = c.post(f"{self.base_url}/api/chat", json=payload)
                r.raise_for_status()
        except httpx.ConnectError:
            raise ProviderError("Cannot reach Ollama. Is it running? Start it and run "
                                f"'ollama pull {self.model}' once.") from None
        except httpx.HTTPError as e:
            raise ProviderError(f"Ollama error: {e}") from None
        return parse_json(r.json().get("message", {}).get("content", ""))


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, model: str, api_key_env: str = "ANTHROPIC_API_KEY", timeout: float = 60,
                 transport: httpx.BaseTransport | None = None):
        self.model, self.timeout, self.transport = model, timeout, transport
        self.api_key = os.environ.get(api_key_env, "")
        if not self.api_key:
            raise ProviderError(f"Set the {api_key_env} environment variable to use the Anthropic API.")

    def extract(self, email: IncomingEmail) -> Extraction:
        payload = {"model": self.model, "max_tokens": 800, "temperature": 0, "system": SYSTEM_PROMPT,
                   "messages": [{"role": "user", "content": user_prompt(email)}]}
        headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"}
        try:
            with httpx.Client(timeout=self.timeout, transport=self.transport) as c:
                r = c.post("https://api.anthropic.com/v1/messages", json=payload, headers=headers)
                r.raise_for_status()
        except httpx.HTTPError as e:
            raise ProviderError(f"Anthropic API error: {e}") from None
        text = "".join(b.get("text", "") for b in r.json().get("content", []) if b.get("type") == "text")
        return parse_json(text)


class OpenAICompatibleProvider:
    name = "openai"

    def __init__(self, model: str, base_url: str = "https://api.openai.com/v1",
                 api_key_env: str = "OPENAI_API_KEY", timeout: float = 60,
                 transport: httpx.BaseTransport | None = None):
        self.model, self.base_url, self.timeout, self.transport = model, base_url.rstrip("/"), timeout, transport
        self.api_key = os.environ.get(api_key_env, "")
        if not self.api_key:
            raise ProviderError(f"Set the {api_key_env} environment variable to use this API.")

    def extract(self, email: IncomingEmail) -> Extraction:
        payload = {"model": self.model, "temperature": 0,
                   "response_format": {"type": "json_object"},
                   "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                                {"role": "user", "content": user_prompt(email)}]}
        try:
            with httpx.Client(timeout=self.timeout, transport=self.transport) as c:
                r = c.post(f"{self.base_url}/chat/completions", json=payload,
                           headers={"Authorization": f"Bearer {self.api_key}"})
                r.raise_for_status()
        except httpx.HTTPError as e:
            raise ProviderError(f"API error: {e}") from None
        return parse_json(r.json()["choices"][0]["message"]["content"])


class TransformersProvider:
    """Runs an open model locally with Hugging Face transformers (CPU or GPU).

    Default: Qwen2.5-1.5B-Instruct (Apache 2.0), about 3 GB, downloaded once from the Hugging Face Hub.
    """
    name = "transformers"

    def __init__(self, model: str = "Qwen/Qwen2.5-1.5B-Instruct", max_new_tokens: int = 320):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError:
            raise ProviderError("Install the ML extras first: pip install -r requirements-ml.txt") from None
        self.model_name, self.max_new_tokens, self.torch = model, max_new_tokens, torch
        self.tok = AutoTokenizer.from_pretrained(model)
        self.lm = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.float32)
        self.lm.eval()

    def extract(self, email: IncomingEmail) -> Extraction:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt(email)}]
        prompt = self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        ids = self.tok(prompt, return_tensors="pt")["input_ids"]
        with self.torch.no_grad():
            out = self.lm.generate(ids, max_new_tokens=self.max_new_tokens, do_sample=False)
        return parse_json(self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))


def build_provider(cfg: dict, base: Path):
    ai = cfg.get("ai", {})
    kind = ai.get("provider", "demo")
    if kind == "demo":
        return DemoProvider(base / "data" / "samples", base / "data" / "demo_responses.json")
    if kind == "ollama":
        o = ai.get("ollama", {})
        return OllamaProvider(o.get("model", "qwen2.5:7b"), o.get("base_url", "http://localhost:11434"))
    if kind == "transformers":
        return TransformersProvider(ai.get("transformers", {}).get("model", "Qwen/Qwen2.5-1.5B-Instruct"))
    if kind == "anthropic":
        a = ai.get("anthropic", {})
        return AnthropicProvider(a.get("model", ""), a.get("api_key_env", "ANTHROPIC_API_KEY"))
    if kind == "openai":
        o = ai.get("openai", {})
        return OpenAICompatibleProvider(o.get("model", ""), o.get("base_url", "https://api.openai.com/v1"),
                                        o.get("api_key_env", "OPENAI_API_KEY"))
    raise ProviderError(f"Unknown AI provider '{kind}'. Use demo, ollama, transformers, anthropic or openai.")

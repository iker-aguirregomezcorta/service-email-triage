"""
Our own classifier: a second opinion next to the language model.

multilingual-e5-small (Hugging Face, MIT licence) fine-tuned end to end with
PyTorch on the labelled training emails, with two outputs: the issue category
and the production impact, the two things the priority and routing rules
depend on.

It does not decide anything. If it confidently disagrees with what the language
model read, the ticket goes to a person (see pipeline.py). It also explains
itself: `explain` shows which words moved its prediction the most.

Trained by `python -m evaluation.train_classifier` (about 10 minutes on a laptop
CPU). Saved in models/triage-classifier/ (about 470 MB, not committed to Git).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from .schema import IssueCategory, ProductionImpact

CATEGORIES = [c.value for c in IssueCategory]
IMPACTS = [p.value for p in ProductionImpact]          # stopped, degraded, none ("none" also covers "not stated")
BASE_MODEL = "intfloat/multilingual-e5-small"
MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "triage-classifier"


def available() -> bool:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except Exception:
        return False
    return (MODEL_DIR / "heads.pt").exists()


def build(encoder_name_or_path: str = BASE_MODEL):
    """Encoder + mean pooling + two linear heads (multi-task)."""
    import torch
    from transformers import AutoModel

    class TriageModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(encoder_name_or_path)
            dim = self.encoder.config.hidden_size
            self.category = torch.nn.Linear(dim, len(CATEGORIES))
            self.impact = torch.nn.Linear(dim, len(IMPACTS))

        def forward(self, input_ids, attention_mask):
            h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            m = attention_mask.unsqueeze(-1).float()
            pooled = (h * m).sum(1) / m.sum(1)
            return self.category(pooled), self.impact(pooled)

    return TriageModel()


def tokenize(tok, texts: list[str]):
    # e5 models expect a "query: " prefix
    return tok([f"query: {t}" for t in texts], padding=True, truncation=True, max_length=256, return_tensors="pt")


@dataclass
class Prediction:
    category: str
    category_confidence: float
    impact: str
    impact_confidence: float

    def as_dict(self) -> dict:
        return {"category": self.category, "category_confidence": round(self.category_confidence, 3),
                "impact": self.impact, "impact_confidence": round(self.impact_confidence, 3)}


class Classifier:
    def __init__(self, model_dir: Path = MODEL_DIR):
        import torch
        from transformers import AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = build(str(model_dir))
        heads = torch.load(model_dir / "heads.pt", map_location="cpu", weights_only=True)
        self.model.category.load_state_dict(heads["category"])
        self.model.impact.load_state_dict(heads["impact"])
        self.model.eval()
        self.meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
        # temperature scaling fitted on validation emails: makes confidences honest (Guo et al. 2017)
        self.t_cat = float(self.meta.get("temperature", {}).get("category", 1.0))
        self.t_imp = float(self.meta.get("temperature", {}).get("impact", 1.0))

    def probs(self, texts: list[str], batch_size: int = 32):
        cs, is_ = [], []
        with self.torch.no_grad():
            for i in range(0, len(texts), batch_size):
                c, im = self.model(**tokenize(self.tok, texts[i:i + batch_size]))
                cs.append((c / self.t_cat).softmax(-1))
                is_.append((im / self.t_imp).softmax(-1))
        return self.torch.cat(cs), self.torch.cat(is_)

    def distribution(self, text: str) -> tuple[dict[str, float], dict[str, float]]:
        """Calibrated probabilities for every category and every impact."""
        c, i = self.probs([text])
        return ({k: float(c[0, n]) for n, k in enumerate(CATEGORIES)},
                {k: float(i[0, n]) for n, k in enumerate(IMPACTS)})

    def predict(self, text: str) -> Prediction:
        c, i = self.probs([text])
        ci, ii = int(c[0].argmax()), int(i[0].argmax())
        return Prediction(CATEGORIES[ci], float(c[0, ci]), IMPACTS[ii], float(i[0, ii]))

    def explain(self, text: str, task: str = "category", top: int = 6) -> list[dict]:
        """Occlusion: remove one word at a time and measure how much the predicted class loses.

        Model-agnostic and easy to read: the words whose removal hurts the prediction
        most are the ones the model relied on.
        """
        words = re.findall(r"\S+", text)[:200]
        if not words:
            return []
        c, i = self.probs([text])
        p = c if task == "category" else i
        k = int(p[0].argmax())
        base = float(p[0, k])
        c2, i2 = self.probs([" ".join(words[:j] + words[j + 1:]) for j in range(len(words))])
        drops = (base - (c2 if task == "category" else i2)[:, k]).tolist()
        best: dict[str, float] = {}
        for w, d in zip(words, drops):
            key = re.sub(r"^\W+|\W+$", "", w)
            if len(key) > 1 and d > 0.005:
                best[key] = max(best.get(key, 0.0), d)
        ranked = sorted(best.items(), key=lambda x: -x[1])[:top]
        return [{"word": w, "weight": round(d, 3)} for w, d in ranked]


_cached: Classifier | None = None


def load() -> Classifier | None:
    """The trained classifier, or None if PyTorch or the trained model are not available."""
    global _cached
    if _cached is None and available():
        try:
            _cached = Classifier()
        except Exception:
            return None
    return _cached

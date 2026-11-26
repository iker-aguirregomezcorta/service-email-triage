"""
Multilingual sentence encoder shared by the classifier and the manual search.

Model: intfloat/multilingual-e5-small (MIT licence, about 470 MB, 100 languages
including English, Spanish and Basque). Downloaded once from the Hugging Face Hub.
If PyTorch or transformers are not installed, `available()` is False and the
rest of the app keeps working without the ML features.
"""
from __future__ import annotations

from functools import lru_cache

MODEL = "intfloat/multilingual-e5-small"


def available() -> bool:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        return True
    except Exception:          # not installed, or installed but broken (e.g. a DLL error on Windows)
        return False


class Encoder:
    def __init__(self, model: str = MODEL):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModel.from_pretrained(model).eval()

    def encode(self, texts: list[str], kind: str = "query", batch_size: int = 32):
        """Returns L2-normalised embeddings (n, 384). e5 expects 'query: ' / 'passage: ' prefixes."""
        torch = self.torch
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = [f"{kind}: {t}" for t in texts[i:i + batch_size]]
                enc = self.tok(batch, padding=True, truncation=True, max_length=512, return_tensors="pt")
                hidden = self.model(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).float()
                emb = (hidden * mask).sum(1) / mask.sum(1)          # mean pooling
                out.append(torch.nn.functional.normalize(emb, dim=-1))
        return torch.cat(out) if out else torch.zeros((0, 384))


@lru_cache(maxsize=1)
def get() -> Encoder:
    return Encoder()

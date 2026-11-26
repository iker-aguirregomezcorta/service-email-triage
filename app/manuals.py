"""
Search in the service manuals (retrieval, the "R" of RAG).

For technical requests, the ticket shows the technician the manual sections that
best match the customer's description, with the page to open. Nothing is
generated: the text shown is the manual's own, so it cannot invent a procedure.

Each "## p. <page> · <fault code> · <title>" heading in data/manuals/*.md is one
section. Search uses multilingual-e5-small embeddings, so a Basque or Spanish
email finds the English manual. Without PyTorch it falls back to TF-IDF.
If the product model is known (from the ERP or the email), only that manual is searched.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from . import encoder
from .erp import norm

HEADING = re.compile(r"^## p\. (\d+) · ([A-Z0-9-]+) · (.+)$", re.M)


@dataclass
class Section:
    model: str
    page: int
    code: str
    title: str
    text: str

    def checks(self) -> list[str]:
        m = re.search(r"\*\*Checks:\*\*\n((?:\d\..*\n?)+)", self.text)
        return [re.sub(r"^\d\.\s*", "", l).strip() for l in m.group(1).strip().splitlines()] if m else []


def parse(folder: Path) -> list[Section]:
    out = []
    for f in sorted(Path(folder).glob("*.md")):
        md = f.read_text(encoding="utf-8")
        heads = list(HEADING.finditer(md))
        for h, nxt in zip(heads, heads[1:] + [None]):
            body = md[h.end(): nxt.start() if nxt else len(md)].strip()
            out.append(Section(f.stem, int(h.group(1)), h.group(2), h.group(3).strip(), body))
    return out


class ManualSearch:
    def __init__(self, folder: Path, use_embeddings: bool | None = None):
        self.sections = parse(folder)
        self.use_embeddings = encoder.available() if use_embeddings is None else use_embeddings
        docs = [f"{s.model} {s.title}. {s.text}" for s in self.sections]
        if self.use_embeddings:
            try:
                self.enc = encoder.get()
                self.matrix = self.enc.encode(docs, kind="passage")
            except Exception as e:     # model cannot be downloaded or loaded: fall back to TF-IDF
                print(f"Manual search: embeddings unavailable ({type(e).__name__}: {e}); using TF-IDF")
                self.use_embeddings = False
        if not self.use_embeddings:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
            self.matrix = self.vec.fit_transform(docs)

    def _scores(self, query: str) -> list[float]:
        if self.use_embeddings:
            return (self.matrix @ self.enc.encode([query])[0]).tolist()
        return (self.matrix @ self.vec.transform([query]).T).toarray().ravel().tolist()

    def search(self, query: str, model: str | None = None, k: int = 3) -> list[dict]:
        scores = self._scores(query)
        idx = [i for i, s in enumerate(self.sections) if not model or norm(s.model) == norm(model)]
        idx = sorted(idx or range(len(self.sections)), key=lambda i: -scores[i])[:k]
        return [{"manual": f"{self.sections[i].model} service manual", "model": self.sections[i].model,
                 "page": self.sections[i].page, "code": self.sections[i].code, "title": self.sections[i].title,
                 "checks": self.sections[i].checks(), "score": round(scores[i], 3)} for i in idx]

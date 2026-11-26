"""
Trains the second-opinion classifier and two simpler references, and logs everything to MLflow.

    python -m evaluation.train_classifier          (about 20 minutes on a laptop CPU)

  1. tfidf-logreg      TF-IDF (word + character n-grams) + logistic regression    scikit-learn
  2. e5-frozen-logreg  multilingual-e5-small embeddings as they come + logistic regression
  3. e5-finetuned      multilingual-e5-small fine-tuned end to end, two outputs     PyTorch  <- used by the app

Protocol, so that no number depends on luck or on peeking at the test set:
  - 150 training emails and 100 test emails. Test emails use wordings and subjects that
    never appear in training (tools/phrases.py).
  - Validation must be as hard as the test, so it is made of unseen wordings too: the model
    trains on the 76 emails with the first wording and is validated on the 74 with the second.
    Validation chooses the number of epochs and calibrates the probabilities (temperature
    scaling, Guo et al. 2017); the model is then refit on all 150 for that number of epochs.
    The test set is scored once, at the end.
  - The fine-tuned model is trained with 5 seeds: the report gives mean and standard
    deviation, and the app keeps the seed with the best validation score.
  - Test accuracy comes with a 95% bootstrap interval, and is also reported with the
    subject removed (body only), to show the model does not rely on the subject line.
"""
from __future__ import annotations

import hashlib
import json
import random
import statistics
import time

import mlflow
import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline, make_union
from transformers import AutoTokenizer

from app.classifier import BASE_MODEL, CATEGORIES, IMPACTS, MODEL_DIR, build, tokenize
from evaluation.dataset import EMAILS, ROOT, load, text
from evaluation.stats import bootstrap_ci, ece

SEEDS = [7, 11, 23, 42, 99]
EPOCHS, BATCH, LR_ENCODER, LR_HEADS = 12, 16, 4e-5, 2e-3


def body(r):
    return r["body"]


def y(rows, task):
    if task == "category":
        return [r["truth"]["issue_category"] for r in rows]
    return [r["truth"]["production_impact"] or "none" for r in rows]


def scores(rows, pred_c, pred_i) -> dict:
    out = {}
    for task, pred in (("category", pred_c), ("impact", pred_i)):
        true = y(rows, task)
        out[f"{task}_accuracy"] = accuracy_score(true, pred)
        out[f"{task}_macro_f1"] = f1_score(true, pred, average="macro")
        for lang in ("en", "es", "eu"):
            idx = [i for i, r in enumerate(rows) if r["lang"] == lang]
            out[f"{task}_accuracy_{lang}"] = accuracy_score([true[i] for i in idx], [pred[i] for i in idx])
    return {k: round(float(v), 4) for k, v in out.items()}


def tfidf_logreg(train, test, fn):
    def model():
        return make_pipeline(make_union(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                                        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
                             LogisticRegression(max_iter=3000, C=10))
    xtr, xte = [fn(r) for r in train], [fn(r) for r in test]
    return scores(test, list(model().fit(xtr, y(train, "category")).predict(xte)),
                  list(model().fit(xtr, y(train, "impact")).predict(xte)))


def embed(model, tok, rows, fn):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(rows), 32):
            b = tokenize(tok, [fn(r) for r in rows[i:i + 32]])
            h = model.encoder(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).float()
            out.append(((h * m).sum(1) / m.sum(1)).numpy())
    return np.concatenate(out)


def e5_frozen_logreg(train, test, tok, fn):
    model = build(BASE_MODEL)
    xtr, xte = embed(model, tok, train, fn), embed(model, tok, test, fn)

    def fit(task):
        return list(LogisticRegression(max_iter=5000, C=100).fit(xtr, y(train, task)).predict(xte))
    return scores(test, fit("category"), fit("impact"))


def logits(model, tok, rows, fn=text):
    model.eval()
    cs, is_ = [], []
    with torch.no_grad():
        for i in range(0, len(rows), 32):
            c, im = model(**tokenize(tok, [fn(r) for r in rows[i:i + 32]]))
            cs.append(c)
            is_.append(im)
    return torch.cat(cs), torch.cat(is_)


def fit_temperature(lg: torch.Tensor, labels: list[int]) -> float:
    """Temperature scaling: one scalar T > 0 so that softmax(logits / T) is calibrated on validation."""
    log_t = torch.zeros(1, requires_grad=True)
    target = torch.tensor(labels)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(lg / log_t.exp(), target)
        loss.backward()
        return loss
    opt.step(closure)
    return float(log_t.exp())


def train_one(seed, train, val, tok, epochs=EPOCHS):
    """With validation: early stopping and temperature on it. Without (val=None): train a fixed number of epochs."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = build(BASE_MODEL)
    opt = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": LR_ENCODER},
        {"params": list(model.category.parameters()) + list(model.impact.parameters()), "lr": LR_HEADS}])
    loss_fn = torch.nn.CrossEntropyLoss()
    best, best_state, best_epoch, t0 = -1.0, None, 0, time.time()
    order = list(train)
    for epoch in range(1, epochs + 1):
        model.train()
        rng.shuffle(order)
        total = 0.0
        for i in range(0, len(order), BATCH):
            b = order[i:i + BATCH]
            c, im = model(**tokenize(tok, [text(r) for r in b]))
            loss = loss_fn(c, torch.tensor([CATEGORIES.index(v) for v in y(b, "category")])) + \
                loss_fn(im, torch.tensor([IMPACTS.index(v) for v in y(b, "impact")]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        if val is None:
            print(f"seed {seed} refit epoch {epoch}: loss {total / len(order):.3f} ({time.time() - t0:.0f}s)", flush=True)
            continue
        lc, li = logits(model, tok, val)
        v = scores(val, [CATEGORIES[k] for k in lc.argmax(-1).tolist()], [IMPACTS[k] for k in li.argmax(-1).tolist()])
        val_score = (v["category_accuracy"] + v["impact_accuracy"]) / 2
        mlflow.log_metrics({"train_loss": total / len(order), "val_category_accuracy": v["category_accuracy"],
                            "val_impact_accuracy": v["impact_accuracy"]}, step=epoch)
        print(f"seed {seed} epoch {epoch}: loss {total / len(order):.3f}, validation {val_score:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        if val_score > best:
            best, best_epoch = val_score, epoch
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
    if val is None:
        return model, None, epochs, None
    model.load_state_dict(best_state)
    lc, li = logits(model, tok, val)
    temps = {"category": fit_temperature(lc, [CATEGORIES.index(v) for v in y(val, "category")]),
             "impact": fit_temperature(li, [IMPACTS.index(v) for v in y(val, "impact")])}
    return model, best, best_epoch, temps


def test_report(model, tok, test, temps) -> tuple[dict, list[str]]:
    lc, li = logits(model, tok, test)
    pc = [CATEGORIES[k] for k in lc.argmax(-1).tolist()]
    pi = [IMPACTS[k] for k in li.argmax(-1).tolist()]
    out = scores(test, pc, pi)
    bc, bi = logits(model, tok, test, body)
    body_s = scores(test, [CATEGORIES[k] for k in bc.argmax(-1).tolist()], [IMPACTS[k] for k in bi.argmax(-1).tolist()])
    out["category_accuracy_body_only"] = body_s["category_accuracy"]
    out["impact_accuracy_body_only"] = body_s["impact_accuracy"]
    for task, lg, pred in (("category", lc, pc), ("impact", li, pi)):
        hits = [int(p == t) for p, t in zip(pred, y(test, task))]
        lo, hi = bootstrap_ci(hits)
        out[f"{task}_accuracy_ci95_low"], out[f"{task}_accuracy_ci95_high"] = lo, hi
        raw = lg.softmax(-1).max(-1).values.tolist()
        cal = (lg / temps[task]).softmax(-1).max(-1).values.tolist()
        out[f"{task}_ece_raw"], out[f"{task}_ece_calibrated"] = ece(raw, hits), ece(cal, hits)
    return out, pc


def main():
    pool, test = load("train"), load("test")
    # Validation must look like the test: wordings the model has not trained on. Training emails
    # use two wordings per phrase (tools/phrases.py); train on the first, validate on the second.
    train, val = [r for r in pool if r["wording"] == 0], [r for r in pool if r["wording"] == 1]
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    data_hash = hashlib.sha256(EMAILS.read_bytes()).hexdigest()[:16]
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment("triage-classifier")
    common = {"train_emails": len(pool), "selection_train_emails": len(train), "validation_emails": len(val), "test_emails": len(test),
              "dataset_sha256": data_hash}
    results = {}
    for name, fn in (("tfidf-logreg", tfidf_logreg), ("e5-frozen-logreg", None)):
        with mlflow.start_run(run_name=name):
            mlflow.log_params(common)
            if fn:
                r, rb = fn(pool, test, text), fn(pool, test, body)
            else:
                r, rb = e5_frozen_logreg(pool, test, tok, text), e5_frozen_logreg(pool, test, tok, body)
            r["category_accuracy_body_only"], r["impact_accuracy_body_only"] = rb["category_accuracy"], rb["impact_accuracy"]
            results[name] = r
            mlflow.log_metrics(r)

    runs, best = [], None
    for seed in SEEDS:
        with mlflow.start_run(run_name=f"e5-finetuned-seed{seed}"):
            mlflow.log_params({**common, "seed": seed, "epochs_max": EPOCHS, "batch": BATCH,
                               "lr_encoder": LR_ENCODER, "lr_heads": LR_HEADS})
            _, val_score, epoch, temps = train_one(seed, train, val, tok)
            # Refit on all 150 training emails for the number of epochs validation chose; the
            # temperatures fitted on held-out wordings are kept (checked on the test set: ECE below).
            model = train_one(seed, pool, None, tok, epochs=epoch)[0]
            rep, pred_c = test_report(model, tok, test, temps)
            mlflow.log_params({"best_epoch": epoch, "temperature_category": round(temps["category"], 3),
                               "temperature_impact": round(temps["impact"], 3)})
            mlflow.log_metrics({**rep, "val_score": val_score})
            runs.append({"seed": seed, "val_score": val_score, **rep})
            if best is None or val_score > best[0]:
                best = (val_score, seed, model, temps, rep, pred_c)
    _, seed, model, temps, rep, pred_c = best
    keys = ["category_accuracy", "impact_accuracy", "category_accuracy_body_only"]
    results["e5-finetuned"] = {**rep, "seed": seed, **{
        f"{k}_mean": round(statistics.mean(r[k] for r in runs), 4) for k in keys}, **{
        f"{k}_sd": round(statistics.stdev(r[k] for r in runs), 4) for k in keys}}
    results["e5-finetuned-seeds"] = runs

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.encoder.save_pretrained(MODEL_DIR)
    tok.save_pretrained(MODEL_DIR)
    torch.save({"category": model.category.state_dict(), "impact": model.impact.state_dict()}, MODEL_DIR / "heads.pt")
    meta = {"base_model": BASE_MODEL, "categories": CATEGORIES, "impacts": IMPACTS, **common, "seed": seed,
            "temperature": temps, "test": rep}
    (MODEL_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    cm = confusion_matrix(y(test, "category"), pred_c, labels=CATEGORIES).tolist()
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "classifier.json").write_text(
        json.dumps({**results, "confusion_matrix_category": {"labels": CATEGORIES, "matrix": cm}}, indent=2),
        encoding="utf-8")
    with mlflow.start_run(run_name="e5-finetuned-selected"):
        mlflow.log_params({**common, "selected_seed": seed})
        mlflow.log_metrics({k: v for k, v in results["e5-finetuned"].items() if isinstance(v, (int, float))})
        mlflow.log_dict(meta, "meta.json")
        mlflow.log_artifact(str(ROOT / "MODEL_CARD.md")) if (ROOT / "MODEL_CARD.md").exists() else None
    print(json.dumps({k: v for k, v in results.items() if k != "e5-finetuned-seeds"}, indent=2))


if __name__ == "__main__":
    main()

# Changelog

## 1.2 · 2026-11-26

- Results for a second AI reader: Qwen2.5-7B-Instruct through Ollama on a consumer GPU. Same 100 test emails and same pipeline; full reviews fall from 68% to 44%, invented identifiers from 52 to 1, and silent errors stay at 0 with the review policy.
- `evaluation/evaluate.py --llm <name>` writes `reports/results-<name>.md` for readers other than the default, so reports can be compared side by side.

## 1.1 · 2026-11-26

- Results now lead with the work saved: how closely a person has to look at each ticket (not at all, quick confirm or full review), and how that changes with a better reader.
- *What would let it automate more*: larger reader, more labels, and trusting two readers that agree (future work).
- The evaluation report counts tickets by how much attention they need (`evaluation/evaluate.py`).

## 1.0 · 2026-11-26

First public version: LLM extraction with verification, fine-tuned multilingual classifier as second opinion, cost-based review policy and mandatory review rules, manual search, SQL ERP and KPIs, MLflow, Docker, tests and CI.

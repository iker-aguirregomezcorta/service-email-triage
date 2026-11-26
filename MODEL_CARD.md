# Model card: triage second-opinion classifier

| | |
|---|---|
| Base model | [`intfloat/multilingual-e5-small`](https://huggingface.co/intfloat/multilingual-e5-small) (MIT licence, 118M parameters) |
| Fine-tuning | End to end with PyTorch, mean pooling, two linear heads: issue category (8 classes) and production impact (3 classes) |
| Training data | 150 synthetic, labelled service emails (English 63, Spanish 55, Basque 32), `data/eval/emails.jsonl`, split `train` |
| Test data | 100 synthetic emails, split `test`, with sentence wordings and subject lines that never appear in training |
| Code | `evaluation/train_classifier.py`; every run is logged to MLflow with the dataset's SHA-256 |
| Output | Calibrated probabilities for both heads, and word-level explanations by occlusion |

## Intended use

A **second opinion** for a service desk. It reads the same email as the language model and gives probabilities for category and production impact. The review policy (`app/review_policy.py`) uses them to estimate the cost of an unchecked mistake and sends the ticket to a person when that cost is higher than one review. It **never overrides** the main reading and never acts on its own.

Not intended for: deciding priority or warranty by itself, emails outside industrial equipment service, or languages other than English, Spanish and Basque.

## Training protocol

- Validation must be as hard as the test, so it uses unseen wordings too: train on the 76 training emails written with the first wording of each phrase, validate on the 74 written with the second.
- Validation chooses the number of epochs (early stopping) and fits one temperature per head (temperature scaling, Guo et al. 2017). The model is then refit on all 150 emails for that number of epochs.
- 5 seeds (7, 11, 23, 42, 99). The app uses the seed with the best validation score; the test set is scored once, at the end.

## Results on the 100 test emails

| Model | Category accuracy | Impact accuracy | Category, body only |
|---|---|---|---|
| TF-IDF + logistic regression | 36% | 67% | 36% |
| Frozen e5 embeddings + logistic regression | 50% | 63% | 45% |
| **Fine-tuned e5, mean ± sd over 5 seeds** | **62% ± 8** | **71% ± 2** | 61% ± 7 |
| Fine-tuned e5, selected seed (95% bootstrap CI) | 66% (57-75%) | 71% (62-80%) | 64% |

By language (selected seed), category: English 70%, Spanish 51%, Basque 83%. Basque scores higher, but only 18 test emails are in Basque and its phrases were written for this project, so they are probably more regular than real Basque emails. That number should not be read as "better at Basque".

Calibration, expected calibration error (lower is better): impact 0.12 → 0.11 after temperature scaling; category 0.18 → 0.21, so **calibration did not transfer to the test set for the category head**. 74 validation emails are few for fitting it. The review policy is checked against this with a sensitivity analysis (`reports/results.md`).

Confusions worth knowing: *noise/vibration* is often read as *mechanical failure*, and *documentation* and *other* requests are often read as *installation*. Both mistakes keep the request in a reviewed queue.

## Limitations

- Trained on 150 synthetic emails: the accuracy is a property of this dataset, not a promise for real mail. Retrain and re-measure on real, labelled tickets before relying on it.
- Subject lines were made generic half of the time and held out for the test, so the model cannot learn the label from the subject; the body-only score above confirms it.
- Occlusion explanations show which words the prediction depends on, not why the model learned them; their faithfulness has not been measured.
- Probabilities assume the two heads are independent when the policy multiplies them.

## Ethical and privacy notes

All emails, people and companies are fictional. In production the model runs locally, so no customer email leaves the company to get a second opinion.

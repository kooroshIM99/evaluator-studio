![Evaluator Studio: architecture overview](docs/assets/overview.svg)

# Evaluator Studio

**Build a judge, label examples, and inspect where model judgment disagrees with people.**

Python · HTTP Server · Browser UI · CSV/JSON · Alignment Metrics

A local interface for configuring an LLM-as-a-Judge evaluator and checking its alignment with human labels. Create datasets, edit examples, run a judge, inspect disagreements, and retain a history of evaluator runs.

The useful output is more than a scalar score: it is a visible connection between a rubric, a decision, the evidence for that decision, and a human correction.

## Workflow

```mermaid
flowchart TD
  Rubric[Prompt and output schema] --> Judge[Configured judge]
  Dataset[Dataset and human labels] --> Judge
  Judge --> Predictions[Structured decisions and evidence]
  Dataset --> Metrics[Alignment metrics]
  Predictions --> Metrics
  Metrics --> Review[Disagreement review]
  Review --> Corrections[Few-shot correction examples]
  Corrections --> Judge
```

## Capabilities

- Reusable evaluator templates for inventory disclosure, PII leakage, groundedness, and answer relevance.
- Prompt variables: `{{input}}`, `{{output}}`, and `{{reference}}`.
- Dataset creation, example editing, CSV import/export, and complete workspace JSON export.
- Human pass/fail labels and individual or batch judge execution.
- Accuracy, precision, recall, F1, Cohen's kappa, and a confusion matrix.
- Local run history and state in `data/studio.json`.
- Provider key kept on the Python server; browser state exposes configuration status rather than the key.

## Run locally

Requires Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py --host 127.0.0.1 --port 8765
```

Run these commands from the directory containing `app.py`. Open `http://127.0.0.1:8765`.

Before starting the server, export `LLM_API_KEY` or `OPENAI_API_KEY` in the shell. Configure the endpoint and model in the UI or with `LLM_BASE_URL` and `LLM_MODEL_NAME`. The standalone app also loads an optional `.env` beside `app.py`; no ancestor course checkout is required.

## Dataset format

| Field | Role |
| --- | --- |
| `input` | User request or task context. |
| `output` | Assistant response to judge. |
| `reference` | Optional reference answer or evidence. |
| `human_label` | Human pass/fail judgment. |
| `category`, `risk` | Optional analysis metadata. |

The importer accepts documented aliases such as `question`, `answer`, `expected`, and `risk_level`.

## Verification

```bash
python -m unittest -q test_app
```

**Recorded local audit — 2026-12-03:** 4 tests passed, covering judge-output parsing, legacy output compatibility, prompt substitution/corrections, and alignment arithmetic. These tests are not a live judge-quality evaluation or a complete HTTP security audit.

## Evaluation boundaries

Human corrections become few-shot examples for later runs. Keep a separate, untouched holdout dataset before using improved alignment as evidence of generalization. Scores on the same examples used for correction are development results.

The server is intended for local use. It was added inside the [LangChain reliable-agents course repository](https://github.com/langchain-ai/lca-reliable-agents); the studio application is the local addition. The surrounding course should not be presented as original work.

## Source map

[app.py](app.py) contains the server, judge calls, state handling, and metrics. The browser assets are in [static](static/), and the deterministic tests are in [test_app.py](test_app.py).

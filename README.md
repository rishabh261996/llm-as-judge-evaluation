# LLM-as-a-Judge Evaluation Harness

A small, explainable project that grades student technical answers with a local LLM and compares AI grades against human reference scores.

## Problem

Can an LLM grade technical answers consistently? This project makes the comparison measurable instead of relying on a few impressive examples.

## Rubric

Each response is assessed from 0–5 on four criteria:

| Criterion | What it measures |
|---|---|
| Correctness | Technical accuracy |
| Relevance | Whether the answer addresses the question |
| Completeness | Coverage of important points |
| Clarity | How understandable the explanation is |

The overall grade is the arithmetic mean of the four criterion scores, rounded to one decimal place.

## Architecture

1. A CSV stores technical questions and human reference grades.
2. `judge.py` asks a local Ollama model for rubric-based JSON scores.
3. `evaluation.py` compares AI and human grades.
4. `app.py` presents grading and agreement metrics in Streamlit.

## Metrics

- **Quadratic weighted Cohen's kappa:** agreement while giving partial credit for near misses. Scores are rounded half-up to the integer 0–5 scale for this metric.
- **Spearman correlation:** similarity in the ranking of answers.
- **Mean absolute error (MAE):** average absolute score difference, on the original 0–5 values.

These metrics answer different questions. Correlation is not the same as agreement, and a low MAE alone does not establish reliable grading. A statistic that is undefined for a particular dataset is shown as N/A rather than being reported as zero.

## Run locally

Requires Python 3.10 or newer.

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
streamlit run app.py
```

The **Demo** mode works without a model. It displays fixed, clearly labelled illustrative output to demonstrate the interface; it does not grade the text entered into the form and is not an LLM prediction.

## Run with Ollama

1. Install and start [Ollama](https://ollama.com/).
2. Download a model, for example:

```bash
ollama pull llama3.2
```

3. In the app sidebar, select **Ollama (local model)** and enter the model name. Optional environment settings:

```bash
OLLAMA_MODEL=llama3.2
OLLAMA_BASE_URL=http://localhost:11434
```

The app sends the question and answer to the local Ollama API. A model response is validated before its scores are displayed.

## Dataset

`data/sample_answers.csv` is synthetic and intentionally small. Its AI scores are illustrative placeholders so the comparison tab can be demonstrated immediately. Replace them with real judge outputs and independently assigned human scores before making performance claims.

For a meaningful study, use multiple human graders or adjudicated references, diverse questions, and a held-out test set. Keep the rubric and prompts fixed while comparing model or prompt variants.

## Tests

```bash
python -m pytest -q
```

The tests cover metric calculations, invalid score inputs, prompt rubric content, and validation of model responses. The Ollama server is not required for tests.

## Project structure

```text
├── app.py
├── judge.py
├── evaluation.py
├── data/
│   └── sample_answers.csv
├── tests/
│   ├── test_evaluation.py
│   └── test_judge.py
├── requirements.txt
└── README.md
```

## Known limitations

- Agreement statistics from ten synthetic examples are only a UI demonstration.
- A single LLM judge can be sensitive to prompt wording and model version.
- This starter does not claim a rubric change improved agreement; that requires a controlled before/after experiment.
- Human scores should be independently assigned and quality-checked.

## 3–5 minute walkthrough

1. Open **Grade an answer** and explain the four rubric dimensions.
2. Connect Ollama to run an actual local-model evaluation (or show the clearly labelled demo mode).
3. Open **Compare against human grades** and explain kappa, Spearman, and MAE.
4. Point out that the sample data are synthetic and not evidence of production reliability.

## License

MIT

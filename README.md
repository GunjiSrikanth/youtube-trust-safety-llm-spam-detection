# YouTube Trust & Safety — LLM-Assisted Spam Detection

An experimental YouTube comment spam-classification project using a local LLM (Llama 3.2 3B via Ollama), prompt engineering, and classical machine-learning baselines.

## Project overview

The Colab workflow describes:
- Running Llama 3.2 3B locally through Ollama
- Comparing two prompt versions (V1 and V2)
- Evaluating rule-based and TF-IDF + Logistic Regression baselines
- Reviewing false positives and false negatives
- Reporting precision, recall, F1-score, accuracy, and unusable LLM replies

## Evaluation results

Evaluation split: 300 samples. Values below are taken from `results/results.md`.

| Model | Precision | Recall | F1-score | Accuracy |
|---|---:|---:|---:|---:|
| Llama 3.2 3B — Prompt V2 | 95.1% | 91.3% | 93.2% | 93.3% |
| Rules baseline | 97.8% | 89.3% | 93.4% | 93.7% |
| TF-IDF + Logistic Regression | 98.6% | 91.3% | 94.8% | 95.0% |

The V1 development run (100 samples) achieved 86.4% F1 and 88.0% accuracy. The V2 development run (100 samples) achieved 94.0% F1 and 94.0% accuracy. See the detailed metrics file for confusion-matrix counts.

## Repository structure

```text
.
├── notebooks/
│   └── spam_classifier_colab.ipynb
├── src/
│   └── prompts.py
├── results/
│   ├── results.md
│   └── misses_*.csv
└── predictions/
    └── *.csv
```

## Important reproducibility note

The uploaded Colab notebook expects a separate archive named `yt-comment-abuse-llm.zip`. That archive supplies the project implementation (including scripts under `src/`, tests, and data) used by the notebook. It was not included with the uploaded notebook and results archive, so this repository currently contains the notebook, prompt file, and saved evaluation artifacts, but not the complete runnable source project.

To make the project fully reproducible, add the original `yt-comment-abuse-llm.zip` contents (or the underlying source files and permitted dataset) before presenting this repository as a complete implementation. Do not claim that the notebook runs from this repository alone.

## Running

The notebook is designed for Google Colab. It instructs users to select a T4 GPU runtime, upload `yt-comment-abuse-llm.zip`, install Ollama, pull `llama3.2:3b`, and execute the workflow from top to bottom. See the notebook for the exact commands.

## Limitations

- This is an experimental classification/evaluation project, not a production YouTube moderation or enforcement system.
- Results reflect the supplied evaluation split and should not be generalized beyond it without further testing.
- Review dataset licensing and privacy before publishing any underlying comment data.

## Author

Independent AI-Assisted Project Developer

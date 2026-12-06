# YouTube Trust & Safety – LLM-Assisted Spam Detection

## Project Overview

An AI-assisted content enforcement project designed to identify spam and promotional comments on YouTube.

The project evaluates Llama 3.2 3B using iterative prompt engineering and compares its classification performance against rule-based detection and TF-IDF with Logistic Regression.

## Objectives

- Detect spam and promotional YouTube comments.
- Distinguish genuine audience engagement from unwanted promotion.
- Improve classification through prompt engineering.
- Evaluate precision, recall, F1-score and accuracy.
- Analyze false positives and false negatives.

## Technology Stack

- Python
- Google Colab
- Llama 3.2 3B
- Large Language Models (LLMs)
- Prompt Engineering
- Scikit-learn
- TF-IDF
- Logistic Regression
- Pandas

## Evaluation Results

Evaluation dataset: 300 samples.

| Model | Precision | Recall | F1 | Accuracy |
|---|---:|---:|---:|---:|
| LLM V2 – Llama 3.2 3B | 95.1% | 91.3% | 93.2% | 93.3% |
| Rules Baseline | 97.8% | 89.3% | 93.4% | 93.7% |
| TF-IDF + Logistic Regression | 98.6% | 91.3% | 94.8% | 95.0% |

## LLM Prompt Engineering

Two prompt versions were developed:

- V1: Basic spam classification.
- V2: Detailed content-enforcement instructions covering promotional content, engagement bait, suspicious links, copy-paste comments and mixed promotional content.

## Key Findings

- LLM V2 achieved 93.2% F1-score on the evaluation set.
- The TF-IDF + Logistic Regression baseline achieved the highest F1-score of 94.8%.
- LLM V2 produced zero unusable responses across its 300 evaluation samples.
- Error analysis was conducted to examine false positives and false negatives.

## Project Structure

- `notebooks/` – Google Colab implementation.
- `src/` – LLM prompts.
- `results/` – Evaluation metrics.
- `predictions/` – Model predictions.

## Limitations

This is an experimental classification project, not a production YouTube enforcement system. Results depend on the evaluated dataset and experimental setup.

## Author

Author: Srikanth Gunji
Role: Independent AI-Assisted Project Developer
Location: Hyderabad, India

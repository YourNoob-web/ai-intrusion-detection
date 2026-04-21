# AI-Powered Intrusion Detection System

A beginner-friendly machine learning project that uses the NSL-KDD dataset to classify network traffic as either `normal` or `attack`.

This repository is designed to be simple enough for a student to explain in an interview while still looking polished on a resume or GitHub profile.

## Overview

This project already includes a complete end-to-end workflow:

- Load and preprocess the NSL-KDD training and test data
- Convert the original labels into a simple binary classification problem
- Train a 100-tree Random Forest baseline model
- Evaluate the model on held-out test data
- Save the trained model for reuse
- Run sample predictions with a separate inference script

## Why This Project Is Useful

- It connects machine learning with a real cybersecurity use case.
- It shows a full workflow instead of only a notebook or one script.
- It stays simple enough to discuss clearly in a class project, internship interview, or portfolio review.

## Dataset

This project uses the **NSL-KDD** dataset, a common benchmark for intrusion detection research.

The repository includes:

- `data/train.csv`
- `data/test.csv`

These files are based on the NSL-KDD train and test splits.

## Model Baseline

The current baseline intentionally stays simple:

- Model: `RandomForestClassifier`
- Trees: `100`
- Goal: classify each network connection as `normal` or `attack`

### Baseline Results

| Metric | Value |
| --- | ---: |
| Accuracy | `0.767654` |
| Attack recall | `0.612561` |

Confusion matrix:

```text
[[7861, 4972],
 [ 266, 9445]]
```

The confusion matrix is saved as an image after training:

![Confusion Matrix](results/confusion_matrix.png)

## Tech Stack

- Python
- pandas
- scikit-learn
- matplotlib
- joblib

## Project Structure

```text
ai-intrusion-detection/
├── data/
│   ├── train.csv
│   └── test.csv
├── models/
│   ├── intrusion_model.pkl
│   └── model_columns.pkl
├── results/
│   └── confusion_matrix.png
├── predict.py
├── train_model.py
├── requirements.txt
└── README.md
```

## How It Works

1. The training script loads NSL-KDD data from CSV files.
2. Labels are simplified into two classes: `normal` and `attack`.
3. Categorical features are one-hot encoded.
4. A 100-tree Random Forest model is trained on the processed data.
5. The script prints evaluation metrics and saves the model files.
6. The prediction script reloads the saved model and shows sample predictions.

## Quick Start

### 1. Create and activate a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Train the model

```bash
python train_model.py
```

Training will:

- print the accuracy, classification report, and confusion matrix
- save the trained model in `models/`
- save the confusion matrix image in `results/`

### 4. Run predictions

```bash
python predict.py
```

This prints a clean preview of model predictions on the test dataset.

## Example Output

`train_model.py` reports the full evaluation metrics, including:

- overall accuracy
- attack recall
- classification report
- confusion matrix

`predict.py` shows a small, readable preview of actual vs. predicted labels.

## Beginner-Friendly Interview Explanation

If you need to explain this project quickly, a simple summary is:

> "I built a Python-based intrusion detection project using the NSL-KDD dataset. I trained a Random Forest model to classify network traffic as normal or malicious, evaluated it on test data, saved the model, and added a prediction script plus confusion matrix visualization for easier analysis."

## Notes

- This is a strong learning and portfolio project, not a production security product.
- The current focus is a clean and explainable baseline rather than advanced model tuning.
- The baseline is intentionally preserved unless a clear, validated improvement is proven.

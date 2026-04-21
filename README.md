# AI-Powered Intrusion Detection System

This project is a machine learning-based intrusion detection system built in Python using the NSL-KDD dataset. It classifies network traffic as either **normal** or **attack**.

## Project Goal

The goal of this project is to use machine learning to detect suspicious network activity and build a beginner-friendly cybersecurity project that demonstrates AI applied to intrusion detection.

## Dataset

This project uses the **NSL-KDD** dataset.

Files used:
- `KDDTrain+.TXT`
- `KDDTest+.TXT`

These were renamed in the project as:
- `data/train.csv`
- `data/test.csv`

## Tools and Technologies

- Python
- pandas
- scikit-learn
- joblib
- Random Forest Classifier

## Project Structure

```bash
ai-intrusion-detection/
├── data/
│   ├── train.csv
│   └── test.csv
├── models/
│   ├── intrusion_model.pkl
│   └── model_columns.pkl
├── src/
├── train_model.py
├── predict.py
├── requirements.txt
└── README.md
```

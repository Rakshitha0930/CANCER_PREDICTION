# Breast Cancer Prediction using Logistic Regression

A machine learning project that predicts whether a breast tumor is **Malignant** (cancerous) or **Benign** (non-cancerous) based on measurements taken from cell nuclei in a biopsy sample.

## Problem Statement
Given 30 numeric features describing the characteristics of cell nuclei (radius, texture, smoothness, symmetry, etc.), classify each sample as malignant or benign. This is a **binary classification** problem.

## Dataset
- **Breast Cancer Wisconsin (Diagnostic) Dataset** — 569 samples, 30 features, built into `scikit-learn`.
- Target classes: `0 = Malignant`, `1 = Benign`.

## Tech Stack
- Python
- pandas, numpy — data handling
- scikit-learn — model training and evaluation
- matplotlib, seaborn — visualization

## Workflow
1. **Load & explore data** — check shape, class balance, missing values (none found).
2. **Train-test split** — 80/20 split, stratified to preserve class ratio.
3. **Feature scaling** — `StandardScaler` applied (fit on train, transform on test only, to avoid data leakage).
4. **Model** — Logistic Regression (binary classifier; outputs a probability via the sigmoid function, thresholded at 0.5).
5. **Evaluation** — Accuracy, Confusion Matrix, Precision/Recall/F1-score.
6. **Feature importance** — Identify which measurements most influence the prediction.

## Results
- **Accuracy:** ~98%
- **Confusion Matrix:** Only 1 false negative and 1 false positive out of 114 test samples.
- Most influential features: `worst texture`, `radius error`, `worst concave points`, `worst area`.

![Confusion Matrix](confusion_matrix.png)
![Feature Importance](feature_importance.png)

## Why Logistic Regression?
- The problem is binary classification, which Logistic Regression handles natively.
- It's interpretable — the learned weights show which features push predictions toward malignant vs. benign, which matters in a medical context where explainability is important.

## Why Recall Matters Most Here
In cancer diagnosis, a **false negative** (predicting benign when the tumor is actually malignant) is far more dangerous than a false positive. So **recall on the malignant class** is prioritized as the key metric, not just overall accuracy.

## How to Run
```bash
pip install -r requirements.txt
python cancer_prediction.py
```

## Learnings
- Importance of feature scaling before training distance/weight-sensitive models.
- Why train-test split (and avoiding data leakage) matters for honest evaluation.
- Why accuracy alone can be misleading in imbalanced, high-stakes classification problems.

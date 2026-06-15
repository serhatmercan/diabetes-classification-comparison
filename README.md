# Diabetes Classification Comparison

Comparing **SVM**, **Logistic Regression**, and **Naive Bayes** classifiers on the Pima Indians Diabetes dataset.

## Dataset

`Diabetes.csv` — 768 samples, 8 features, binary outcome (diabetic / not diabetic).

Dropped columns: `SkinThickness` and `Insulin` (contain many zero/missing values).

## Models & Results

| Model               | Accuracy |
|---------------------|----------|
| SVM (RBF kernel)    | 77.27%   |
| Naive Bayes         | 75.32%   |
| Logistic Regression | 74.03%   |

## Evaluation Metrics

Each model is evaluated using:
- **Accuracy Score**
- **Confusion Matrix**
- **Classification Report** (precision, recall, F1-score)

## Requirements

```
scikit-learn
pandas
```

Install with:

```bash
pip install scikit-learn pandas
```

## Usage

```bash
python main.py
```

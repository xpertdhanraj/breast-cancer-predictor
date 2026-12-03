# 🩺 Breast Cancer Predictor

An end-to-end **machine-learning classification** project on the Wisconsin Diagnostic Breast Cancer dataset. It covers model comparison, hyper-parameter tuning, evaluation and a Flask web app for predictions.

![Predictor screenshot](docs/screenshot.png)

## 🔬 ML workflow
1. Load the 569 samples × 30 features (built into scikit-learn)
2. Compare **Logistic Regression, Random Forest, SVM and KNN** with 5-fold stratified cross-validation (F1 score)
3. Tune the winner with **GridSearchCV** in a `StandardScaler → model` pipeline
4. Evaluate on a held-out 20% test set and explain the model with **permutation importance**

## 📊 Results (held-out test set)
| Metric | Score |
|---|---|
| Accuracy | 96.5% |
| Precision | 97.5% |
| Recall | 92.9% |
| ROC AUC | 0.996 |

| Model comparison | Confusion matrix | Feature importance |
|---|---|---|
| ![](artifacts/model_comparison.png) | ![](artifacts/confusion_matrix.png) | ![](artifacts/feature_importance.png) |

## 📊 Dataset
**Breast Cancer Wisconsin (Diagnostic)**: 569 samples (212 malignant, 357 benign) with 30 features. It is bundled with scikit-learn.
- Original source: [UCI – Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)
- scikit-learn docs: [`load_breast_cancer`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html)
- CSV mirror: [Kaggle](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data)

## 🛠 Tech Stack
`Python` · `scikit-learn` · `pandas` · `Matplotlib` · `Flask` · `pytest`

## 🚀 Run it locally
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python train.py                 # trains, evaluates and saves charts to artifacts/
python app.py                   # http://127.0.0.1:5000
pytest
```

> ⚠️ This is an educational project. It is not a medical device and must not be used for diagnosis.

**Author:** [Dhanraj Kumar](https://github.com/xpertdhanraj)

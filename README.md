# 🫀 Heart Disease Classification — Decision Tree & Random Forest

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange?logo=scikit-learn)](https://scikit-learn.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

A complete end-to-end machine learning classification project using **Decision Tree** and **Random Forest** algorithms to predict the presence of heart disease, including thorough EDA, model training, evaluation, visualisation, and interpretation.

---

## 📁 Project Structure

```
t5/
├── main.py                    # Full ML pipeline (EDA → training → evaluation)
├── heart.csv                  # Heart Disease Dataset (UCI / Kaggle johnsmith88)
├── requirements.txt           # Python dependencies
├── interview_questions.md     # 16 interview Q&A on DT, RF, Entropy, Bagging
├── README.md                  # This file
└── plots/
    ├── 01_class_distribution.png
    ├── 02_correlation_heatmap.png
    ├── 03_feature_distributions.png
    ├── 04_decision_tree_structure.png
    ├── 05_depth_vs_accuracy.png
    ├── 06_dt_confusion_matrix.png
    ├── 07_rf_confusion_matrix.png
    ├── 08_dt_feature_importance.png
    ├── 09_rf_feature_importance.png
    ├── 10_model_comparison.png
    ├── 11_cross_validation.png
    └── decision_tree.dot       # Graphviz dot file for the trained tree
```

---

## 📊 Dataset

**Source**: [Kaggle — Heart Disease Dataset (johnsmith88)](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset)

| Feature | Description |
|---|---|
| `age` | Age in years |
| `sex` | Sex (1 = male, 0 = female) |
| `cp` | Chest pain type (0–3) |
| `trestbps` | Resting blood pressure (mm Hg) |
| `chol` | Serum cholesterol (mg/dl) |
| `fbs` | Fasting blood sugar > 120 mg/dl (1 = true) |
| `restecg` | Resting ECG results (0–2) |
| `thalach` | Maximum heart rate achieved |
| `exang` | Exercise-induced angina (1 = yes) |
| `oldpeak` | ST depression induced by exercise |
| `slope` | Slope of peak exercise ST segment |
| `ca` | Number of major vessels coloured by fluoroscopy (0–3) |
| `thal` | Thalassemia (0–3) |
| `target` | **1 = Heart Disease, 0 = No Disease** |

> **Note**: If you have the full Kaggle CSV (`heart.csv`), place it in the project root before running. Otherwise, the script auto-generates a representative sample.

---

## 🚀 Setup & Run

### 1. Clone the Repository
```bash
git clone https://github.com/<your-username>/heart-disease-classification.git
cd heart-disease-classification
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

> Optional: Install [Graphviz](https://graphviz.org/download/) system binary + `pip install graphviz` to render the `decision_tree_graphviz.png` file.

### 3. (Optional) Add the Full Dataset
Download from Kaggle and place `heart.csv` in the project root. The script auto-generates a sample dataset if the file is not present.

### 4. Run the Pipeline
```bash
python main.py
```

All 11 plots are saved to the `plots/` directory.

---

## 🔬 Pipeline Overview

```
Load Data
    │
    ▼
Exploratory Data Analysis
    ├── Dataset shape, dtypes, summary statistics
    ├── Missing value analysis
    ├── Class distribution (bar + pie chart)
    ├── Correlation heatmap
    └── Feature distributions by class
    │
    ▼
Preprocessing
    ├── Median imputation for missing values
    ├── Label encoding for categorical features
    └── Stratified 80/20 train-test split
    │
    ▼
Decision Tree Classifier (max_depth=4, criterion=entropy)
    ├── Tree structure visualisation (Matplotlib + Graphviz)
    └── Depth vs. Accuracy study (overfitting analysis)
    │
    ▼
Random Forest Classifier (100 trees, max_depth=6)
    │
    ▼
Evaluation
    ├── Accuracy, Precision, Recall, F1-Score
    ├── Confusion Matrix (both models)
    └── Classification Report
    │
    ▼
Feature Importance Analysis (DT + RF)
    │
    ▼
Model Comparison (bar chart)
    │
    ▼
5-Fold Stratified Cross-Validation
    │
    ▼
Summary Report & Interpretation
```

---

## 📈 Results Summary

| Metric | Decision Tree | Random Forest |
|---|---|---|
| Accuracy | *(see output)* | *(see output)* |
| Precision | *(see output)* | *(see output)* |
| Recall | *(see output)* | *(see output)* |
| F1-Score | *(see output)* | *(see output)* |
| CV Mean Acc | *(see output)* | *(see output)* |

> Run `python main.py` to populate the results table above with live metrics.

---

## 🖼️ Visualisations

| Plot | Description |
|---|---|
| `01_class_distribution` | Bar + pie chart of class balance |
| `02_correlation_heatmap` | Pearson correlation matrix of all features |
| `03_feature_distributions` | Histogram of each feature split by class |
| `04_decision_tree_structure` | Full tree rendered by Matplotlib |
| `05_depth_vs_accuracy` | Overfitting study: train vs. test accuracy by depth |
| `06_dt_confusion_matrix` | Confusion matrix for Decision Tree |
| `07_rf_confusion_matrix` | Confusion matrix for Random Forest |
| `08_dt_feature_importance` | Feature importances from Decision Tree |
| `09_rf_feature_importance` | Feature importances from Random Forest |
| `10_model_comparison` | Side-by-side bar chart of all metrics |
| `11_cross_validation` | 5-fold CV accuracy per fold for both models |

---

## 🧠 Key Concepts

| Concept | Summary |
|---|---|
| **Entropy** | Measures node impurity: `H = -Σ p·log₂(p)`. Zero = pure node. |
| **Information Gain** | Entropy reduction after splitting: `IG = H(parent) − Σ weighted H(children)`. |
| **Overfitting** | Tree too deep → memorises noise. Fix: limit `max_depth`, prune. |
| **Bagging** | Train N trees on N bootstrap samples; aggregate predictions. |
| **Feature Importance** | Weighted impurity decrease per feature, averaged across trees (RF). |
| **Ensemble Learning** | Combining weak learners (trees) into a strong learner (RF). |

---

## 🤔 Strengths & Weaknesses

### Decision Tree
| ✅ Strengths | ❌ Weaknesses |
|---|---|
| Interpretable, visualisable | Prone to overfitting |
| Fast training & prediction | High variance |
| No scaling required | Sensitive to data changes |

### Random Forest
| ✅ Strengths | ❌ Weaknesses |
|---|---|
| High accuracy & generalisability | Computationally heavy |
| Robust to overfitting | Slow inference |
| Stable feature importances | Less interpretable |

---

## 📚 Interview Preparation

See [`interview_questions.md`](interview_questions.md) for 16 detailed interview Q&A covering:
- Decision tree working principles
- Entropy & Information Gain
- Random Forest & Bagging
- Overfitting, pruning, and regularisation
- Feature Importance
- Cross-Validation
- Ensemble Learning

---

## 🛠️ Dependencies

```
scikit-learn >= 1.3.0
pandas       >= 2.0.0
numpy        >= 1.24.0
matplotlib   >= 3.7.0
seaborn      >= 0.12.0
graphviz     >= 0.20.0   (optional — for rendering .dot file)
```

---

## 📄 License

[MIT License](LICENSE) — Feel free to use, modify, and distribute.

---

*Project built as part of the Elevate Labs ML curriculum — Task 5.*

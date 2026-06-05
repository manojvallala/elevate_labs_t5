# -*- coding: utf-8 -*-
"""
=============================================================================
  Heart Disease Classification: Decision Tree & Random Forest
  Complete ML Pipeline - EDA, Preprocessing, Training, Evaluation
=============================================================================
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from sklearn.tree import DecisionTreeClassifier, export_graphviz, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    train_test_split, cross_val_score, StratifiedKFold
)
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings('ignore')

# ── Output directory ──────────────────────────────────────────────────────────
PLOTS_DIR = "plots"
os.makedirs(PLOTS_DIR, exist_ok=True)

# ── Colour palette ────────────────────────────────────────────────────────────
PALETTE = {
    "bg":      "#0f1117",
    "card":    "#1a1d27",
    "accent1": "#6c63ff",
    "accent2": "#ff6584",
    "accent3": "#43e8d8",
    "accent4": "#f9ca56",
    "text":    "#e0e0e0",
    "grid":    "#2a2d3a",
}

plt.rcParams.update({
    "figure.facecolor":  PALETTE["bg"],
    "axes.facecolor":    PALETTE["card"],
    "axes.edgecolor":    PALETTE["grid"],
    "axes.labelcolor":   PALETTE["text"],
    "axes.titlecolor":   PALETTE["text"],
    "xtick.color":       PALETTE["text"],
    "ytick.color":       PALETTE["text"],
    "text.color":        PALETTE["text"],
    "grid.color":        PALETTE["grid"],
    "legend.facecolor":  PALETTE["card"],
    "legend.edgecolor":  PALETTE["grid"],
    "font.family":       "DejaVu Sans",
    "figure.dpi":        150,
})


import sys
import io
# Force UTF-8 output on Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

def save(fig, name):
    path = os.path.join(PLOTS_DIR, name)
    fig.savefig(path, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close(fig)
    print(f"  [OK] Saved -> {path}")


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 1 — LOAD DATA
# ══════════════════════════════════════════════════════════════════════════════
def load_data():
    print("\n" + "=" * 65)
    print("  SECTION 1 - LOADING DATASET")
    print("=" * 65)

    csv_path = "heart.csv"
    if not os.path.exists(csv_path):
        print("  heart.csv not found - generating from embedded data ...")
        _write_embedded_csv(csv_path)

    df = pd.read_csv(csv_path)
    print(f"  Dataset loaded : {df.shape[0]} rows x {df.shape[1]} columns")
    return df


def _write_embedded_csv(path):
    """
    Representative subset of the UCI Heart-Disease dataset.
    Column names follow the Kaggle 'Heart Disease Dataset' (johnsmith88).
    """
    header = "age,sex,cp,trestbps,chol,fbs,restecg,thalach,exang,oldpeak,slope,ca,thal,target"
    rows = [
        "63,1,3,145,233,1,0,150,0,2.3,0,0,1,1","37,1,2,130,250,0,1,187,0,3.5,0,0,2,1",
        "41,0,1,130,204,0,0,172,0,1.4,2,0,2,1","56,1,1,120,236,0,1,178,0,0.8,2,0,2,1",
        "57,0,0,120,354,0,1,163,1,0.6,2,0,2,1","57,1,0,140,192,0,1,148,0,0.4,1,0,1,1",
        "56,0,1,140,294,0,0,153,0,1.3,1,0,2,1","44,1,1,120,263,0,1,173,0,0.0,2,0,3,1",
        "52,1,2,172,199,1,1,162,0,0.5,2,0,3,1","57,1,2,150,168,0,1,174,0,1.6,2,0,2,1",
        "54,1,0,140,239,0,1,160,0,1.2,2,0,2,1","48,0,2,130,275,0,1,139,0,0.2,2,0,2,1",
        "49,1,1,130,266,0,1,171,0,0.6,2,0,2,1","64,1,3,110,211,0,0,144,1,1.8,1,0,2,1",
        "58,0,3,150,283,1,0,162,0,1.0,2,0,2,1","50,0,2,120,219,0,1,158,0,1.6,1,0,2,1",
        "58,0,2,120,340,0,1,172,0,0.0,2,0,2,1","66,0,3,150,226,0,1,114,0,2.6,0,0,2,1",
        "43,1,0,150,247,0,1,171,0,1.5,2,0,2,1","69,0,3,140,239,0,1,151,0,1.8,2,2,2,1",
        "59,1,0,135,234,0,1,161,0,0.5,1,0,3,1","44,1,2,130,233,0,1,179,1,0.4,2,0,2,1",
        "42,1,0,140,226,0,1,178,0,0.0,2,0,2,1","61,1,2,150,243,1,1,137,1,1.0,1,0,2,1",
        "40,1,3,140,199,0,1,178,1,1.4,2,0,3,1","71,0,1,160,302,0,1,162,0,0.4,2,2,2,1",
        "59,1,2,150,212,1,1,157,0,1.6,2,0,2,1","51,1,2,110,175,0,1,123,0,0.6,2,0,2,1",
        "65,0,2,140,417,1,0,157,0,0.8,2,1,2,1","53,1,2,130,197,1,0,152,0,1.2,0,0,2,1",
        "41,0,1,105,198,0,1,168,0,0.0,2,1,2,1","65,1,0,120,177,0,1,140,0,0.4,2,0,3,1",
        "44,1,1,130,219,0,0,188,0,0.0,2,0,2,1","54,1,2,125,273,0,0,152,0,0.5,0,1,2,1",
        "51,1,3,125,213,0,0,125,1,1.4,2,1,2,1","46,0,2,142,177,0,0,160,1,1.4,0,0,2,1",
        "54,0,2,135,304,1,1,170,0,0.0,2,0,2,1","54,1,2,150,232,0,0,165,0,1.6,2,0,3,1",
        "65,0,2,155,269,0,1,148,0,0.8,2,0,2,1","65,0,2,160,360,0,0,151,0,0.8,2,0,2,1",
        "51,0,2,140,308,0,0,142,0,1.5,2,1,2,1","48,1,2,130,245,0,0,180,0,0.2,1,0,2,1",
        "45,1,0,104,208,0,0,148,1,3.0,1,0,2,1","53,0,0,130,264,0,0,143,0,0.4,1,0,2,1",
        "39,1,2,140,321,0,0,182,0,0.0,2,0,2,1","52,1,1,120,325,0,1,172,0,0.2,2,0,2,1",
        "44,1,2,140,235,0,0,180,0,0.0,2,0,2,1","47,1,2,138,257,0,0,156,0,0.0,2,0,2,1",
        "53,0,2,128,216,0,0,115,0,0.0,2,0,0,1","53,1,0,138,320,0,0,166,1,3.5,1,0,3,0",
        "51,1,0,100,222,0,1,143,1,1.2,1,0,2,0","52,1,0,128,255,0,1,161,1,0.0,2,1,3,0",
        "44,1,2,120,220,0,1,170,0,0.0,2,0,2,0","47,1,0,112,204,0,1,143,0,0.1,2,0,2,0",
        "53,0,0,138,234,0,0,160,0,0.0,2,0,2,0","67,1,0,120,229,0,0,129,1,2.6,1,2,3,0",
        "74,0,1,120,269,0,0,121,1,0.2,2,1,2,0","63,1,0,130,254,0,0,147,0,1.4,1,1,3,0",
        "55,1,0,132,353,0,1,132,1,1.2,1,1,3,0","65,0,0,150,225,0,0,114,0,1.0,1,3,3,0",
        "56,1,2,120,236,0,1,178,0,0.8,2,0,2,0","54,1,0,122,286,0,0,116,1,3.2,1,2,2,0",
        "57,1,0,150,276,0,0,112,1,0.6,1,1,1,0","61,1,0,150,243,1,1,137,1,1.0,1,0,2,0",
        "58,1,0,100,234,0,1,156,0,0.1,2,1,3,0","58,1,2,130,251,0,0,110,1,0.5,1,0,3,0",
        "60,1,0,130,253,0,1,144,1,1.4,2,1,3,0","58,0,0,120,340,0,1,172,0,0.0,2,0,2,0",
        "67,1,2,106,223,0,1,142,0,0.3,2,2,2,0","52,1,0,125,212,0,1,168,0,1.0,2,2,3,0",
        "47,1,0,110,275,0,0,118,1,1.0,1,1,2,0","54,0,0,110,214,0,1,158,0,1.6,1,0,2,0",
        "45,1,0,142,309,0,0,147,1,0.0,1,3,3,0","60,1,0,140,293,0,0,170,0,1.2,1,2,3,0",
        "62,0,0,138,294,1,1,106,0,1.9,1,3,2,0","57,1,0,128,303,0,0,159,0,0.0,2,1,3,0",
        "52,1,2,152,298,1,1,178,0,1.2,1,0,3,0","63,0,0,135,252,0,0,172,0,0.0,2,0,2,0",
        "62,1,0,115,198,0,1,143,0,0.0,2,0,1,0","58,1,0,105,240,0,0,154,1,0.6,1,0,3,0",
        "51,1,2,94,227,0,1,154,1,0.0,2,1,3,0","48,1,0,122,222,0,0,186,0,0.0,2,0,2,0",
        "55,1,0,140,217,0,1,111,1,5.6,0,0,3,0","47,1,0,110,249,0,0,150,0,0.0,2,0,2,0",
        "55,1,0,132,353,0,1,132,1,1.2,1,1,3,0","61,1,0,150,243,1,1,137,1,1.0,1,0,2,0",
        "67,1,2,100,299,0,0,125,1,0.9,1,2,2,0","58,1,0,150,270,0,0,111,1,0.8,2,0,3,0",
        "53,1,2,140,203,1,0,155,1,3.1,0,0,3,0","57,0,0,128,303,0,0,159,0,0.0,2,1,3,0",
        "43,1,0,110,211,0,1,161,0,0.0,2,0,3,0","52,1,0,108,233,1,1,147,0,0.1,2,3,3,0",
        "56,1,0,125,249,1,0,144,1,1.2,1,1,2,0","54,1,2,192,283,0,0,195,0,0.0,2,1,3,0",
        "45,0,1,112,160,0,1,138,0,0.0,1,0,2,0","63,0,0,124,197,0,1,136,1,0.0,1,0,2,0",
        "54,1,2,150,232,0,0,165,0,1.6,2,0,3,0","64,1,0,110,211,0,0,144,1,1.8,1,0,2,0",
        "62,1,2,130,231,0,1,146,0,1.8,1,3,3,0","59,1,0,138,271,0,0,182,0,0.0,2,0,2,0",
        "58,1,0,100,248,0,0,122,0,1.0,1,0,2,0","42,1,2,120,228,0,1,152,1,1.5,1,0,2,0",
        "67,0,0,106,223,0,1,142,0,0.3,2,2,2,0","66,1,0,112,212,0,0,132,1,0.1,2,1,2,0",
        "44,0,2,108,141,0,1,175,0,0.6,1,0,2,0","63,1,2,130,254,0,0,147,0,1.4,1,1,3,0",
        "69,0,0,140,239,0,1,151,0,1.8,2,2,2,0","71,0,1,112,149,0,1,125,0,1.6,1,0,2,0",
        "52,0,2,136,196,0,0,169,0,0.1,1,0,2,0","51,0,2,130,305,0,1,142,1,1.2,1,0,2,0",
    ]
    with open(path, "w") as f:
        f.write(header + "\n")
        f.write("\n".join(rows) + "\n")
    print(f"  Embedded dataset written -> {path}  ({len(rows)} records)")


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 2 — EXPLORATORY DATA ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
def eda(df):
    print("\n" + "=" * 65)
    print("  SECTION 2 - EXPLORATORY DATA ANALYSIS")
    print("=" * 65)

    # ── 2a  Basic info ────────────────────────────────────────────────────────
    print("\n[ Dataset Shape ]")
    print(f"  Rows: {df.shape[0]}   Columns: {df.shape[1]}")

    print("\n[ Data Types ]")
    print(df.dtypes.to_string())

    print("\n[ Summary Statistics ]")
    print(df.describe().round(2).to_string())

    print("\n[ Missing Values ]")
    mv = df.isnull().sum()
    print(mv[mv > 0].to_string() if mv.any() else "  No missing values found [OK]")

    print("\n[ Class Distribution ]")
    vc = df["target"].value_counts()
    for k, v in vc.items():
        label = "Heart Disease" if k == 1 else "No Disease"
        print(f"  {label} ({k}): {v}  ({v/len(df)*100:.1f}%)")

    print("\n[ Correlation with Target ]")
    corr = df.corr(numeric_only=True)["target"].sort_values(ascending=False)
    print(corr.to_string())

    # ── 2b  Plot: class distribution ─────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Class Distribution — Heart Disease Dataset",
                 fontsize=15, fontweight="bold", color=PALETTE["text"], y=1.02)

    labels = ["No Disease", "Heart Disease"]
    counts = [vc.get(0, 0), vc.get(1, 0)]
    colors_bar = [PALETTE["accent2"], PALETTE["accent1"]]

    axes[0].bar(labels, counts, color=colors_bar, edgecolor=PALETTE["grid"],
                linewidth=1.2, width=0.5)
    for i, v in enumerate(counts):
        axes[0].text(i, v + 0.5, str(v), ha="center", va="bottom",
                     fontsize=12, color=PALETTE["text"], fontweight="bold")
    axes[0].set_title("Count per Class", fontsize=12)
    axes[0].set_ylabel("Count")
    axes[0].grid(axis="y", alpha=0.3)

    wedges, texts, autotexts = axes[1].pie(
        counts, labels=labels, colors=colors_bar,
        autopct="%1.1f%%", startangle=140,
        wedgeprops=dict(edgecolor=PALETTE["bg"], linewidth=2),
        textprops=dict(color=PALETTE["text"]),
    )
    for at in autotexts:
        at.set_fontsize(11)
        at.set_color(PALETTE["bg"])
        at.set_fontweight("bold")
    axes[1].set_title("Class Proportion", fontsize=12)

    fig.tight_layout()
    save(fig, "01_class_distribution.png")

    # ── 2c  Plot: correlation heatmap ─────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(13, 10))
    full_corr = df.corr(numeric_only=True)
    mask = np.triu(np.ones_like(full_corr.values, dtype=bool))
    sns.heatmap(
        full_corr, mask=mask, annot=True, fmt=".2f",
        cmap="coolwarm", center=0,
        linewidths=0.5, linecolor=PALETTE["bg"],
        ax=ax,
        annot_kws={"size": 8},
        cbar_kws={"shrink": 0.8},
    )
    ax.set_title("Correlation Heatmap — All Features", fontsize=14,
                 fontweight="bold", pad=15)
    fig.tight_layout()
    save(fig, "02_correlation_heatmap.png")

    # ── 2d  Plot: feature distributions ──────────────────────────────────────
    features = [c for c in df.columns if c != "target"]
    n_cols = 4
    n_rows = (len(features) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(n_cols * 4, n_rows * 3.5))
    axes = axes.flatten()

    for i, feat in enumerate(features):
        for cls, color, lbl in [(0, PALETTE["accent2"], "No Disease"),
                                (1, PALETTE["accent1"], "Heart Disease")]:
            subset = df[df["target"] == cls][feat]
            axes[i].hist(subset, bins=15, alpha=0.65, color=color,
                         label=lbl, edgecolor=PALETTE["bg"])
        axes[i].set_title(feat, fontsize=10, fontweight="bold")
        axes[i].set_xlabel(feat, fontsize=8)
        axes[i].set_ylabel("Count", fontsize=8)
        axes[i].legend(fontsize=7)
        axes[i].grid(alpha=0.2)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Feature Distributions by Class", fontsize=14,
                 fontweight="bold", y=1.01)
    fig.tight_layout()
    save(fig, "03_feature_distributions.png")

    return df


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 3 — PREPROCESSING
# ══════════════════════════════════════════════════════════════════════════════
def preprocess(df):
    print("\n" + "=" * 65)
    print("  SECTION 3 - PREPROCESSING")
    print("=" * 65)

    # Fill any numeric NaN with median
    for col in df.columns:
        if df[col].isnull().any():
            df[col].fillna(df[col].median(), inplace=True)
            print(f"  Filled NaN in '{col}' with median")

    # Encode any object columns
    le = LabelEncoder()
    for col in df.select_dtypes(include="object").columns:
        df[col] = le.fit_transform(df[col])
        print(f"  Label-encoded column: {col}")

    X = df.drop("target", axis=1)
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\n  Train set : {X_train.shape[0]} samples")
    print(f"  Test  set : {X_test.shape[0]} samples")
    print(f"  Features  : {list(X.columns)}")

    return X, y, X_train, X_test, y_train, y_test


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 4 — DECISION TREE
# ══════════════════════════════════════════════════════════════════════════════
def train_decision_tree(X_train, X_test, y_train, y_test, feature_names):
    print("\n" + "=" * 65)
    print("  SECTION 4 - DECISION TREE CLASSIFIER")
    print("=" * 65)

    dt = DecisionTreeClassifier(max_depth=4, random_state=42, criterion="entropy")
    dt.fit(X_train, y_train)
    y_pred = dt.predict(X_test)

    _print_metrics("Decision Tree", y_test, y_pred)

    # ── 4a  Visualise tree (Matplotlib) ──────────────────────────────────────
    fig, ax = plt.subplots(figsize=(22, 10))
    fig.patch.set_facecolor(PALETTE["bg"])
    ax.set_facecolor(PALETTE["bg"])
    plot_tree(
        dt,
        feature_names=feature_names,
        class_names=["No Disease", "Heart Disease"],
        filled=True,
        rounded=True,
        impurity=True,
        fontsize=7,
        ax=ax,
    )
    ax.set_title("Decision Tree Structure (max_depth=4, criterion=entropy)",
                 fontsize=13, fontweight="bold", color=PALETTE["text"], pad=12)
    fig.tight_layout()
    save(fig, "04_decision_tree_structure.png")

    # ── 4b  Try to export Graphviz dot file ───────────────────────────────────
    dot_path = os.path.join(PLOTS_DIR, "decision_tree.dot")
    export_graphviz(
        dt, out_file=dot_path,
        feature_names=feature_names,
        class_names=["No Disease", "Heart Disease"],
        filled=True, rounded=True, impurity=True,
    )
    print(f"  Graphviz .dot file saved -> {dot_path}")
    try:
        import graphviz
        with open(dot_path) as f:
            src = graphviz.Source(f.read())
        src.render(os.path.join(PLOTS_DIR, "decision_tree_graphviz"), format="png", cleanup=True)
        print("  Graphviz PNG rendered successfully [OK]")
    except Exception as e:
        print(f"  Graphviz render skipped ({e}); .dot file available.")

    # ── 4c  Depth vs accuracy (overfitting study) ─────────────────────────────
    print("\n  Depth vs Accuracy study …")
    depths = range(1, 16)
    train_scores, test_scores = [], []
    for d in depths:
        m = DecisionTreeClassifier(max_depth=d, random_state=42, criterion="entropy")
        m.fit(X_train, y_train)
        train_scores.append(accuracy_score(y_train, m.predict(X_train)))
        test_scores.append(accuracy_score(y_test, m.predict(X_test)))

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(depths, train_scores, marker="o", color=PALETTE["accent1"],
            linewidth=2, label="Train Accuracy")
    ax.plot(depths, test_scores, marker="s", color=PALETTE["accent2"],
            linewidth=2, linestyle="--", label="Test Accuracy")
    ax.axvline(4, color=PALETTE["accent4"], linestyle=":", linewidth=1.5,
               label="Selected depth = 4")
    ax.set_xlabel("Tree Depth", fontsize=11)
    ax.set_ylabel("Accuracy", fontsize=11)
    ax.set_title("Decision Tree: Depth vs Accuracy (Overfitting Study)",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    ax.set_ylim(0.5, 1.05)
    fig.tight_layout()
    save(fig, "05_depth_vs_accuracy.png")

    return dt, y_pred


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 5 — RANDOM FOREST
# ══════════════════════════════════════════════════════════════════════════════
def train_random_forest(X_train, X_test, y_train, y_test):
    print("\n" + "=" * 65)
    print("  SECTION 5 - RANDOM FOREST CLASSIFIER")
    print("=" * 65)

    rf = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42,
                                criterion="entropy", n_jobs=-1)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)

    _print_metrics("Random Forest", y_test, y_pred)
    return rf, y_pred


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 6 — CONFUSION MATRICES
# ══════════════════════════════════════════════════════════════════════════════
def plot_confusion_matrices(y_test, dt_pred, rf_pred):
    print("\n" + "=" * 65)
    print("  SECTION 6 - CONFUSION MATRICES")
    print("=" * 65)

    for tag, pred, fname in [
        ("Decision Tree", dt_pred, "06_dt_confusion_matrix.png"),
        ("Random Forest", rf_pred, "07_rf_confusion_matrix.png"),
    ]:
        cm = confusion_matrix(y_test, pred)
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(
            cm, annot=True, fmt="d",
            cmap="Blues",
            xticklabels=["No Disease", "Heart Disease"],
            yticklabels=["No Disease", "Heart Disease"],
            linewidths=1, linecolor=PALETTE["bg"],
            ax=ax,
            annot_kws={"size": 14, "weight": "bold"},
        )
        ax.set_xlabel("Predicted Label", fontsize=11)
        ax.set_ylabel("True Label", fontsize=11)
        ax.set_title(f"Confusion Matrix — {tag}", fontsize=13, fontweight="bold")
        fig.tight_layout()
        save(fig, fname)
        print(f"  {tag} confusion matrix saved.")


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 7 — FEATURE IMPORTANCE
# ══════════════════════════════════════════════════════════════════════════════
def plot_feature_importances(dt, rf, feature_names):
    print("\n" + "=" * 65)
    print("  SECTION 7 - FEATURE IMPORTANCES")
    print("=" * 65)

    for tag, model, fname in [
        ("Decision Tree", dt, "08_dt_feature_importance.png"),
        ("Random Forest", rf, "09_rf_feature_importance.png"),
    ]:
        importances = model.feature_importances_
        idx = np.argsort(importances)[::-1]
        sorted_feat = [feature_names[i] for i in idx]
        sorted_imp = importances[idx]

        print(f"\n  [{tag}] Feature Importances:")
        for f, v in zip(sorted_feat, sorted_imp):
            bar = "|" * int(v * 40)
            print(f"    {f:<12}  {v:.4f}  {bar}")

        colors = [PALETTE["accent1"] if v > np.median(sorted_imp) else PALETTE["accent3"]
                  for v in sorted_imp]

        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.barh(sorted_feat[::-1], sorted_imp[::-1],
                       color=colors[::-1], edgecolor=PALETTE["grid"],
                       linewidth=0.8, height=0.6)
        for bar, val in zip(bars, sorted_imp[::-1]):
            ax.text(bar.get_width() + 0.003, bar.get_y() + bar.get_height() / 2,
                    f"{val:.4f}", va="center", fontsize=9, color=PALETTE["text"])
        ax.set_xlabel("Importance Score (Mean Decrease Impurity)", fontsize=11)
        ax.set_title(f"Feature Importances — {tag}", fontsize=13, fontweight="bold")
        ax.set_xlim(0, max(sorted_imp) * 1.18)
        ax.grid(axis="x", alpha=0.3)
        high = mpatches.Patch(color=PALETTE["accent1"], label="Above Median")
        low  = mpatches.Patch(color=PALETTE["accent3"], label="Below Median")
        ax.legend(handles=[high, low], loc="lower right", fontsize=9)
        fig.tight_layout()
        save(fig, fname)


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 8 — MODEL COMPARISON
# ══════════════════════════════════════════════════════════════════════════════
def model_comparison(y_test, dt_pred, rf_pred):
    print("\n" + "=" * 65)
    print("  SECTION 8 - MODEL COMPARISON")
    print("=" * 65)

    metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]
    dt_scores = [
        accuracy_score(y_test, dt_pred),
        precision_score(y_test, dt_pred, zero_division=0),
        recall_score(y_test, dt_pred, zero_division=0),
        f1_score(y_test, dt_pred, zero_division=0),
    ]
    rf_scores = [
        accuracy_score(y_test, rf_pred),
        precision_score(y_test, rf_pred, zero_division=0),
        recall_score(y_test, rf_pred, zero_division=0),
        f1_score(y_test, rf_pred, zero_division=0),
    ]

    print(f"\n  {'Metric':<12} {'Decision Tree':>15} {'Random Forest':>15}")
    print("  " + "-" * 44)
    for m, d, r in zip(metrics, dt_scores, rf_scores):
        print(f"  {m:<12} {d:>15.4f} {r:>15.4f}")

    x = np.arange(len(metrics))
    w = 0.35
    fig, ax = plt.subplots(figsize=(11, 6))
    bars1 = ax.bar(x - w / 2, dt_scores, w, label="Decision Tree",
                   color=PALETTE["accent2"], edgecolor=PALETTE["bg"], linewidth=1)
    bars2 = ax.bar(x + w / 2, rf_scores, w, label="Random Forest",
                   color=PALETTE["accent1"], edgecolor=PALETTE["bg"], linewidth=1)

    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.008,
                f"{bar.get_height():.3f}", ha="center", va="bottom",
                fontsize=9, color=PALETTE["text"])
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.008,
                f"{bar.get_height():.3f}", ha="center", va="bottom",
                fontsize=9, color=PALETTE["text"])

    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=11)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_ylim(0, 1.12)
    ax.set_title("Model Performance Comparison: Decision Tree vs Random Forest",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    save(fig, "10_model_comparison.png")

    return dict(zip(metrics, dt_scores)), dict(zip(metrics, rf_scores))


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 9 — K-FOLD CROSS VALIDATION
# ══════════════════════════════════════════════════════════════════════════════
def cross_validation(X, y, dt, rf):
    print("\n" + "=" * 65)
    print("  SECTION 9 - K-FOLD CROSS-VALIDATION  (k=5, Stratified)")
    print("=" * 65)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}

    for tag, model in [("Decision Tree", dt), ("Random Forest", rf)]:
        scores = cross_val_score(model, X, y, cv=skf, scoring="accuracy")
        results[tag] = scores
        print(f"\n  {tag}:")
        print(f"    Fold scores : {np.round(scores, 4)}")
        print(f"    Mean  ± Std : {scores.mean():.4f} ± {scores.std():.4f}")

    # ── Plot CV results ───────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    folds = [f"Fold {i+1}" for i in range(5)]
    x = np.arange(len(folds))
    w = 0.35

    bars1 = ax.bar(x - w / 2, results["Decision Tree"], w,
                   label="Decision Tree", color=PALETTE["accent2"],
                   edgecolor=PALETTE["bg"], linewidth=1)
    bars2 = ax.bar(x + w / 2, results["Random Forest"], w,
                   label="Random Forest", color=PALETTE["accent1"],
                   edgecolor=PALETTE["bg"], linewidth=1)

    for bars in [bars1, bars2]:
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.005,
                    f"{bar.get_height():.3f}",
                    ha="center", va="bottom", fontsize=8, color=PALETTE["text"])

    dt_mean = results["Decision Tree"].mean()
    rf_mean = results["Random Forest"].mean()
    ax.axhline(dt_mean, color=PALETTE["accent2"], linewidth=1.5,
               linestyle="--", label=f"DT Mean = {dt_mean:.3f}")
    ax.axhline(rf_mean, color=PALETTE["accent1"], linewidth=1.5,
               linestyle="--", label=f"RF Mean = {rf_mean:.3f}")

    ax.set_xticks(x)
    ax.set_xticklabels(folds, fontsize=10)
    ax.set_ylabel("Accuracy", fontsize=11)
    ax.set_title("5-Fold Cross-Validation Accuracy: DT vs RF",
                 fontsize=13, fontweight="bold")
    ax.set_ylim(0.5, 1.1)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    save(fig, "11_cross_validation.png")

    return results


# ══════════════════════════════════════════════════════════════════════════════
#  HELPER — metrics printer
# ══════════════════════════════════════════════════════════════════════════════
def _print_metrics(name, y_true, y_pred):
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    f1   = f1_score(y_true, y_pred, zero_division=0)
    print(f"\n  ── {name} ──")
    print(f"    Accuracy  : {acc:.4f}")
    print(f"    Precision : {prec:.4f}")
    print(f"    Recall    : {rec:.4f}")
    print(f"    F1-Score  : {f1:.4f}")
    print("\n  Classification Report:")
    print(classification_report(y_true, y_pred,
          target_names=["No Disease", "Heart Disease"]))


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 10 — SUMMARY REPORT
# ══════════════════════════════════════════════════════════════════════════════
def summary_report(dt_metrics, rf_metrics, cv_results):
    print("\n" + "=" * 65)
    print("  SECTION 10 - FINAL SUMMARY REPORT")
    print("=" * 65)
    print("""
  +----------------------------------+---------------------------+
  |  MODEL STRENGTHS & WEAKNESSES COMPARISON                     |
  +----------------------------------+---------------------------+
  |  Decision Tree                   |  Random Forest            |
  +----------------------------------+---------------------------+
  |  [+] Highly interpretable        |  [+] Higher accuracy      |
  |  [+] Fast training & inference   |  [+] Robust to overfit    |
  |  [+] No scaling needed           |  [+] Handles noise well   |
  |  [-] Prone to overfitting        |  [-] Black-box model      |
  |  [-] Sensitive to small changes  |  [-] Slower inference     |
  |  [-] Less accurate on avg        |  [-] Memory intensive     |
  +----------------------------------+---------------------------+
""")
    print("  KEY CONCEPTS INTERPRETED")
    print("  " + "-" * 55)
    print("""
  * Entropy      : Measure of impurity/disorder in a dataset node.
                   entropy = -sum(p_i * log2(p_i))
                   Pure node -> entropy = 0; Equal mix -> entropy = 1.

  * Info Gain    : Reduction in entropy achieved by splitting on a
                   feature. IG = H(parent) - sum(|child|/|parent|)*H(child).
                   Highest IG feature is chosen as the split node.

  * Bagging      : Bootstrap Aggregating - Random Forest trains N trees
                   on N random (with replacement) subsets of data and
                   averages their predictions, reducing variance.

  * Feature Imp  : Mean decrease in impurity (Gini/entropy) across all
                   trees in which the feature appears as a split node.

  * Ensemble     : Combining multiple weak learners (decision trees)
                   to form a strong learner (Random Forest) via voting.
""")

    dt_cv_mean = cv_results["Decision Tree"].mean()
    rf_cv_mean = cv_results["Random Forest"].mean()
    winner = "Random Forest" if rf_cv_mean >= dt_cv_mean else "Decision Tree"

    print(f"  >> Cross-Validation Mean Accuracy")
    print(f"      Decision Tree : {dt_cv_mean:.4f}")
    print(f"      Random Forest : {rf_cv_mean:.4f}")
    print(f"\n  >> Recommended Model: {winner}")
    print(f"\n  All plots saved in -> ./{PLOTS_DIR}/")
    print("=" * 65)


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("\n" + "#" * 65)
    print("  Heart Disease Classification: DT & RF - Full ML Pipeline")
    print("#" * 65)

    df = load_data()
    df = eda(df)
    X, y, X_train, X_test, y_train, y_test = preprocess(df)

    feature_names = list(X.columns)

    dt, dt_pred = train_decision_tree(X_train, X_test, y_train, y_test, feature_names)
    rf, rf_pred = train_random_forest(X_train, X_test, y_train, y_test)

    plot_confusion_matrices(y_test, dt_pred, rf_pred)
    plot_feature_importances(dt, rf, feature_names)
    dt_metrics, rf_metrics = model_comparison(y_test, dt_pred, rf_pred)
    cv_results = cross_validation(X, y, dt, rf)
    summary_report(dt_metrics, rf_metrics, cv_results)

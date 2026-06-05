# 🎤 Interview Questions: Decision Trees & Random Forests

> Concise, interview-ready answers covering core ML concepts explored in this project.

---

## 🌳 Decision Trees

### Q1. How does a Decision Tree algorithm work?
A Decision Tree recursively partitions the feature space by selecting the **best split feature** at each node — the one that maximises **Information Gain** (or minimises Gini impurity). Starting from the root node containing all training samples, it:
1. Evaluates each feature as a potential split point.
2. Chooses the feature/threshold with the highest Information Gain.
3. Creates child nodes and repeats recursively.
4. Stops when a stopping criterion is met (e.g., max depth, min samples, pure node).

At prediction time, a new sample travels from root to leaf by following split conditions, and the leaf's majority class is returned.

---

### Q2. What is Entropy?
**Entropy** measures the **impurity or disorder** of a set of labels:

```
H(S) = -Σ p_i · log₂(p_i)
```

- `p_i` = proportion of class `i` in set `S`
- **H = 0** → perfectly pure node (all one class)
- **H = 1** → maximum disorder (equal class split in binary)

In `sklearn`, `criterion="entropy"` uses this measure to guide splits.

---

### Q3. What is Information Gain?
**Information Gain (IG)** measures how much entropy is reduced by splitting on a feature `A`:

```
IG(S, A) = H(S) - Σ [ (|S_v| / |S|) · H(S_v) ]
```

- `S_v` = subset of `S` where feature `A = v`
- The feature with the **highest IG** is selected as the split attribute.
- Related measure: **Gini Impurity** (lower impurity = better split).

---

### Q4. What causes overfitting in Decision Trees?
A Decision Tree overfits when it grows too deep and **memorises training noise** instead of learning general patterns. Signs:
- Training accuracy ≈ 100%, but test accuracy drops sharply
- Very deep trees with many leaves

**Remedies:**
- Limit `max_depth`
- Set `min_samples_split` / `min_samples_leaf`
- Prune the tree (cost-complexity pruning via `ccp_alpha`)

---

### Q5. How do you visualise a Decision Tree?
Two approaches used in this project:
1. **Matplotlib** — `sklearn.tree.plot_tree()` renders the tree inline.
2. **Graphviz** — `export_graphviz()` exports a `.dot` file that Graphviz renders to a high-resolution image with coloured nodes showing class distributions.

---

### Q6. What is Feature Importance in a Decision Tree?
Feature importance in a Decision Tree is computed as the **total (weighted) impurity reduction** contributed by each feature across all splits, normalised to sum to 1:

```
FI(feature) = Σ [ (n_samples_node / n_total) · ΔImpurity(node) ]
```

Higher score → the feature splits the data more effectively → more predictive.

---

### Q7. What are the advantages and disadvantages of Decision Trees?

| Advantages | Disadvantages |
|---|---|
| Highly interpretable (white-box) | Prone to overfitting |
| Handles both numerical & categorical data | Sensitive to small data changes |
| No feature scaling needed | Biased towards features with more levels |
| Fast training and prediction | High variance model |
| Non-linear boundaries captured | Struggles on complex relationships |

---

## 🌲 Random Forests

### Q8. What is a Random Forest?
A **Random Forest** is an **ensemble of Decision Trees** trained using **Bagging + Random Feature Selection**:

1. **Bootstrap Sampling**: Each tree is trained on a random sample *with replacement* from the training data.
2. **Random Feature Subsets**: At each node, only a random subset of features (`√n_features`) is considered for splitting.
3. **Voting**: For classification, the final prediction is the majority vote across all trees.

This diversity reduces correlation between trees, dramatically lowering variance.

---

### Q9. What is Bagging (Bootstrap Aggregating)?
**Bagging** is a technique to reduce model variance:
1. Draw `B` bootstrap samples (random samples *with replacement*) from the training data.
2. Train a base model (e.g., Decision Tree) on each sample independently.
3. Aggregate predictions — majority vote (classification) or mean (regression).

Each tree sees ~63% unique training samples; the rest (~37%) are **Out-Of-Bag (OOB)** samples used for validation.

---

### Q10. How does Random Forest differ from Bagging?
| Aspect | Bagging | Random Forest |
|---|---|---|
| Feature selection at split | All features | Random subset (√p) |
| Tree correlation | Higher | Lower (more diverse) |
| Variance reduction | Good | Better |
| Bias | Similar | Similar |

Random Forest adds **random feature selection** on top of bagging, further decorrelating trees for better generalisation.

---

### Q11. Why is Random Forest more robust to overfitting than Decision Trees?
- Each tree in RF is trained on a **different data subset** (bagging) → no single tree sees the full dataset.
- Random feature selection at each split → trees are **less correlated**.
- Averaging (voting) over many diverse trees **cancels out individual tree errors**.
- The **Law of Large Numbers** guarantees that ensemble error decreases as trees increase.

---

### Q12. What is Feature Importance in Random Forests?
Feature importance in RF is computed as the **average impurity decrease** across all trees and all nodes where the feature is used as a split:

```
FI_RF(feature) = (1/B) · Σ_trees [ FI_tree(feature) ]
```

This is more **stable and reliable** than a single tree's feature importance since it averages across hundreds of trees trained on different data subsets.

---

### Q13. What are the advantages and disadvantages of Random Forests?

| Advantages | Disadvantages |
|---|---|
| High accuracy and generalisability | Computationally expensive |
| Robust to overfitting | Slow inference (100+ trees) |
| Handles missing values & outliers | Memory intensive |
| Built-in OOB error estimate | Harder to interpret (black-box) |
| Works well without hyperparameter tuning | Not ideal for very sparse data |

---

### Q14. What is Cross-Validation and why use it?
**K-Fold Cross-Validation** splits the dataset into `k` folds:
- Train on `k-1` folds, validate on the remaining fold.
- Repeat `k` times (each fold used once as validation).
- Report mean ± std of the metric.

**Why?** It provides a more **reliable performance estimate** than a single train/test split, especially on small datasets, and detects overfitting through consistency across folds.

---

### Q15. How do you choose between a Decision Tree and a Random Forest?

| Criteria | Choose Decision Tree | Choose Random Forest |
|---|---|---|
| Interpretability needed | ✅ Yes | ❌ No |
| Limited compute resources | ✅ Yes | ❌ No |
| Small dataset | ✅ Acceptable | ⚠️ May overfit |
| Maximum accuracy needed | ❌ No | ✅ Yes |
| Feature importance needed | ✅ Basic | ✅ More robust |
| Production latency constraints | ✅ Fast | ⚠️ Slower |

**Rule of thumb**: Start with Random Forest for best accuracy; use Decision Tree when interpretability or speed is critical.

---

### Q16. What is Ensemble Learning?
**Ensemble Learning** combines multiple base models to produce a single, superior model. The key insight is that a group of *diverse, weak learners* can collectively outperform any individual learner.

Types:
- **Bagging** (e.g., Random Forest) — parallel training, reduces variance
- **Boosting** (e.g., XGBoost, AdaBoost) — sequential training, reduces bias
- **Stacking** — meta-model learns from base models' predictions

---

*End of Interview Q&A — Project: Heart Disease Classification with DT & RF*

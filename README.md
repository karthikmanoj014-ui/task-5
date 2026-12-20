# Task 5: Decision Trees and Random Forests (Classification & Regression)

**Internship:** Elevate Labs – AI & ML Internship  
**Objective:** Learn tree-based models for classification and regression using Scikit-learn and Graphviz DOT visualization, analyze overfitting via depth control, compare single trees against Random Forests, interpret feature importances, and evaluate with cross-validation.

---

## Project Structure

```text
Task_5_Decision_Trees_Random_Forests/
├── data/
│   ├── heart.csv                  # Kaggle Heart Disease dataset (1025 raw -> 302 unique rows)
│   └── diabetes_dataset.csv       # Scikit-learn Diabetes dataset for tree regression comparison
├── outputs/
│   ├── decision_tree.dot          # Graphviz DOT source exported via export_graphviz
│   ├── 01_decision_tree.png
│   ├── 02_overfitting_depth_analysis.png
│   ├── 03_model_and_cv_comparison.png
│   ├── 04_feature_importances.png
│   ├── depth_analysis.csv
│   ├── model_comparison.csv
│   ├── feature_importances.csv
│   └── regression_comparison.csv
├── requirements.txt
├── task5_trees_and_forests.py
└── README.md
```

---

## Steps & Results

### 1. Classification: Heart Disease Dataset
- **Data Cleaning:** Loaded Kaggle `heart.csv` (`1,025` rows × `14` columns, `0` nulls). Removed `723` duplicate rows (`302` unique patients remaining) to prevent train/test leakage during splitting and cross-validation.
- **Overfitting & Depth Control (`max_depth=1..10`):**
  - Unconstrained tree (`Decision Tree (Full)`) memorized the training set (`1.0000` train accuracy) while generalizing poorly (`0.7213` test accuracy; `0.7550 ± 0.0451` 5-fold CV).
  - Pruning to **`max_depth=3`** improved test accuracy to `0.7705` (`0.8382` train; `0.7614 ± 0.0615` 5-fold CV).
- **Random Forest & Cross-Validation (`StratifiedKFold`, 5 folds):**

| Model | Train Accuracy | Test Accuracy | 5-Fold CV Mean ± Std |
|---|---:|---:|---:|
| Decision Tree (Full) | `1.0000` | `0.7213` | `0.7550 ± 0.0451` |
| Decision Tree (`max_depth=3`) | `0.8382` | `0.7705` | `0.7614 ± 0.0615` |
| Random Forest (`100` trees) | `1.0000` | `0.7541` | **`0.8247 ± 0.0331`** |

- **Tree Visualization:** Exported Graphviz DOT format (`outputs/decision_tree.dot`) and rendered the pruned tree (`outputs/01_decision_tree.png`).
- **Feature Importances:** Top Random Forest predictors were `cp` (`0.1740`), `thalach` (`0.1316`), `ca` (`0.1057`), `oldpeak` (`0.0966`), and `thal` (`0.0904`).

### 2. Regression Bonus: Diabetes Dataset
- **Decision Tree Regressor (Full):** Train $R^2 = 1.0000$, Test $R^2 = 0.0607$ (severe overfitting), 5-fold CV $R^2 = -0.1325$.
- **Pruned Decision Tree Regressor (`max_depth=4`):** Test $R^2 = 0.3264$, 5-fold CV $R^2 = 0.3136$, RMSE $= 59.74$.
- **Random Forest Regressor (`100` trees):** Test $R^2 = 0.4428$, 5-fold CV $R^2 = 0.4294$, RMSE $= 54.33$.

---

## How to Run

```bash
pip install -r requirements.txt
python task5_trees_and_forests.py
```

---

## Interview Questions & Answers

1. **How does a decision tree work?**
   - It recursively splits the feature space into axis-aligned regions using greedy binary tests (`feature <= threshold`) chosen to maximize node purity (or minimize MSE in regression) until stopping criteria (`max_depth`, `min_samples_split`, or pure leaves) are met.

2. **What is entropy and information gain?**
   - **Entropy** $H(S) = -\sum_c p_c \log_2(p_c)$ measures class impurity/uncertainty in a node ($0$ when pure, maximal when classes are evenly split).
   - **Information Gain** is the reduction in entropy after splitting on a feature: $IG(S, A) = H(S) - \sum_v \frac{|S_v|}{|S|} H(S_v)$. Trees pick splits with the highest information gain.

3. **How is random forest better than a single tree?**
   - A single unpruned tree has high variance and overfits easily (`0.7550` CV accuracy here). Random Forest averages predictions across many decorrelated trees trained on bootstrap samples and random feature subsets, reducing variance (`0.8247 ± 0.0331` CV accuracy).

4. **What is overfitting and how do you prevent it?**
   - Overfitting occurs when a model memorizes training noise instead of general patterns (e.g., Full Decision Tree: `1.0000` train vs. `0.7213` test). Prevent it with pre-pruning (`max_depth`, `min_samples_split`, `min_samples_leaf`), post-pruning (`ccp_alpha`), or bagging ensembles (Random Forest).

5. **What is bagging?**
   - **Bootstrap Aggregating:** Training multiple base learners independently on different bootstrap samples (sampling with replacement) of the training set and combining predictions by majority vote (classification) or averaging (regression).

6. **How do you visualize a decision tree?**
   - Export the tree structure to Graphviz DOT format via `sklearn.tree.export_graphviz(...)` (renderable with Graphviz `dot -Tpng`) or plot directly in Matplotlib with `sklearn.tree.plot_tree(...)`.

7. **How do you interpret feature importance?**
   - Impurity-based feature importance (Mean Decrease in Impurity) sums each feature's weighted reduction in entropy/Gini/MSE across all splits and forests, normalized to `1.0`. Higher values mean stronger split contributions—though correlated or high-cardinality features can share or inflate importance, so permutation importance is often used alongside it.

8. **What are the pros/cons of random forests?**
   - **Pros:** Strong accuracy out of the box, handles non-linearities and mixed feature scales without standardization, robust to outliers and overfitting compared to single trees.
   - **Cons:** Less interpretable than a single tree, slower training/inference and larger memory footprint with many deep trees, and cannot extrapolate beyond training target ranges in regression.

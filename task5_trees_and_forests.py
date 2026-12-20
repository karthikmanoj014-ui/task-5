"""Task 5: Decision Trees and Random Forests (Classification & Regression)."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes, load_wine
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, mean_squared_error, r2_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_graphviz, plot_tree


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"


def load_classification_dataset() -> tuple[pd.DataFrame, pd.Series, list[str], str]:
    """Load heart.csv if present; otherwise export and use scikit-learn's Wine dataset."""
    heart_path = DATA_DIR / "heart.csv"
    if heart_path.exists():
        raw_df = pd.read_csv(heart_path)
        dup_count = int(raw_df.duplicated().sum())
        df = raw_df.drop_duplicates().reset_index(drop=True)
        print(f"Loaded heart.csv: {raw_df.shape[0]} raw rows -> removed {dup_count} duplicate rows -> {df.shape[0]} unique rows")
        X = df.drop(columns=["target"])
        y = df["target"]
        class_names = ["No Heart Disease (0)", "Heart Disease (1)"]
        return X, y, class_names, "Heart Disease (Kaggle)"

    wine = load_wine(as_frame=True)
    df = wine.frame.copy()
    df.to_csv(DATA_DIR / "wine_dataset.csv", index=False)
    X = df.drop(columns=["target"])
    y = df["target"]
    class_names = [str(c) for c in wine.target_names]
    return X, y, class_names, "Wine Cultivars (scikit-learn)"


def analyze_overfitting_depth(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    output_dir: Path,
) -> tuple[int, pd.DataFrame]:
    """Sweep max_depth=1..10 to analyze overfitting and select optimal tree depth."""
    rows = []
    for depth in range(1, 11):
        dt = DecisionTreeClassifier(criterion="entropy", max_depth=depth, random_state=42)
        dt.fit(X_train, y_train)
        rows.append(
            {
                "max_depth": depth,
                "train_accuracy": accuracy_score(y_train, dt.predict(X_train)),
                "test_accuracy": accuracy_score(y_test, dt.predict(X_test)),
            }
        )

    depth_df = pd.DataFrame(rows)
    depth_df.to_csv(output_dir / "depth_analysis.csv", index=False)

    # Pick shallowest depth achieving maximum test accuracy
    best_depth = int(depth_df.loc[depth_df["test_accuracy"].idxmax(), "max_depth"])

    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.plot(depth_df["max_depth"], depth_df["train_accuracy"], marker="o", linewidth=2, label="Train Accuracy")
    ax.plot(depth_df["max_depth"], depth_df["test_accuracy"], marker="s", linewidth=2, label="Test Accuracy")
    ax.axvline(best_depth, color="#D62728", linestyle="--", label=f"Selected Depth = {best_depth}")
    ax.set_title("Decision Tree Overfitting Analysis: Train vs Test Accuracy by Depth", fontsize=12, fontweight="bold")
    ax.set_xlabel("max_depth")
    ax.set_ylabel("Accuracy")
    ax.set_xticks(range(1, 11))
    ax.set_ylim([0.5, 1.03])
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(output_dir / "02_overfitting_depth_analysis.png", dpi=150)
    plt.close()

    return best_depth, depth_df


def visualize_tree(
    model: DecisionTreeClassifier,
    feature_names: list[str],
    class_names: list[str],
    output_dir: Path,
) -> None:
    """Export Graphviz DOT source and render high-resolution Decision Tree PNG."""
    dot_path = output_dir / "decision_tree.dot"
    export_graphviz(
        model,
        out_file=str(dot_path),
        feature_names=feature_names,
        class_names=class_names,
        filled=True,
        rounded=True,
        special_characters=True,
    )

    fig, ax = plt.subplots(figsize=(16, 9))
    plot_tree(
        model,
        feature_names=feature_names,
        class_names=class_names,
        filled=True,
        rounded=True,
        fontsize=9,
        ax=ax,
    )
    ax.set_title(f"Decision Tree Visualization (criterion='entropy', max_depth={model.max_depth})",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_dir / "01_decision_tree.png", dpi=150)
    plt.close()


def plot_feature_importances(
    dt_model: DecisionTreeClassifier,
    rf_model: RandomForestClassifier,
    feature_names: list[str],
    output_dir: Path,
) -> pd.DataFrame:
    """Compare and plot feature importances from Pruned Decision Tree and Random Forest."""
    imp_df = pd.DataFrame(
        {
            "feature": feature_names,
            "decision_tree_importance": dt_model.feature_importances_,
            "random_forest_importance": rf_model.feature_importances_,
        }
    ).sort_values("random_forest_importance", ascending=False)
    imp_df.to_csv(output_dir / "feature_importances.csv", index=False)

    plot_df = imp_df.sort_values("random_forest_importance", ascending=True)
    y_pos = np.arange(len(plot_df))
    height = 0.38

    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.barh(y_pos - height / 2, plot_df["decision_tree_importance"], height, label="Pruned Decision Tree", color="#E1812C")
    ax.barh(y_pos + height / 2, plot_df["random_forest_importance"], height, label="Random Forest (100 trees)", color="#3274A1")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df["feature"])
    ax.set_xlabel("Gini / Entropy Importance")
    ax.set_title("Feature Importance Comparison: Decision Tree vs Random Forest", fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(True, axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(output_dir / "04_feature_importances.png", dpi=150)
    plt.close()

    return imp_df


def plot_model_comparison(comp_df: pd.DataFrame, cm_rf: np.ndarray, class_names: list[str], output_dir: Path) -> None:
    """Plot accuracy + 5-fold CV comparison and Random Forest confusion matrix."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5))

    x = np.arange(len(comp_df))
    width = 0.35
    axes[0].bar(x - width / 2, comp_df["test_accuracy"], width, label="Test Accuracy", color="#3274A1")
    axes[0].bar(
        x + width / 2,
        comp_df["cv_mean_accuracy"],
        width,
        yerr=comp_df["cv_std_accuracy"],
        capsize=4,
        label="5-Fold CV Mean ± Std",
        color="#2CA02C",
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(comp_df["model"], rotation=12, ha="right")
    axes[0].set_ylim([0.65, 1.05])
    axes[0].set_ylabel("Accuracy")
    axes[0].set_title("Model Accuracy & 5-Fold Cross-Validation", fontweight="bold")
    axes[0].legend()
    axes[0].grid(True, axis="y", linestyle="--", alpha=0.4)

    im = axes[1].imshow(cm_rf, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    axes[1].set_xticks(range(len(class_names)))
    axes[1].set_yticks(range(len(class_names)))
    axes[1].set_xticklabels(class_names, rotation=15, ha="right")
    axes[1].set_yticklabels(class_names)
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")
    axes[1].set_title("Random Forest Confusion Matrix (Test Set)", fontweight="bold")
    thresh = cm_rf.max() / 2.0
    for i in range(cm_rf.shape[0]):
        for j in range(cm_rf.shape[1]):
            axes[1].text(
                j, i, str(cm_rf[i, j]),
                ha="center", va="center",
                color="white" if cm_rf[i, j] > thresh else "black",
                fontsize=12, fontweight="bold",
            )

    plt.tight_layout()
    plt.savefig(output_dir / "03_model_and_cv_comparison.png", dpi=150)
    plt.close()


def run_regression_comparison(data_dir: Path, output_dir: Path) -> pd.DataFrame:
    """Demonstrate Decision Tree vs Random Forest on Regression (Diabetes dataset)."""
    diabetes = load_diabetes(as_frame=True)
    df_reg = diabetes.frame.copy()
    df_reg.to_csv(data_dir / "diabetes_dataset.csv", index=False)

    X = df_reg.drop(columns=["target"])
    y = df_reg["target"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    reg_models = {
        "Decision Tree Regressor (Full)": DecisionTreeRegressor(random_state=42),
        "Decision Tree Regressor (max_depth=4)": DecisionTreeRegressor(max_depth=4, random_state=42),
        "Random Forest Regressor (100 trees)": RandomForestRegressor(n_estimators=100, random_state=42),
    }

    rows = []
    for name, reg in reg_models.items():
        reg.fit(X_train, y_train)
        pred_train = reg.predict(X_train)
        pred_test = reg.predict(X_test)
        cv_r2 = cross_val_score(reg, X, y, cv=cv, scoring="r2")
        rows.append(
            {
                "model": name,
                "train_r2": r2_score(y_train, pred_train),
                "test_r2": r2_score(y_test, pred_test),
                "test_rmse": float(np.sqrt(mean_squared_error(y_test, pred_test))),
                "cv_mean_r2": float(cv_r2.mean()),
            }
        )

    reg_df = pd.DataFrame(rows)
    reg_df.to_csv(output_dir / "regression_comparison.csv", index=False)
    return reg_df


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    X, y, class_names, dataset_label = load_classification_dataset()
    print("=" * 65)
    print(f"TASK 5 CLASSIFICATION DATASET: {dataset_label}")
    print("=" * 65)
    print(f"Shape: {X.shape[0]} rows x {X.shape[1]} features | Classes: {class_names}")
    print(f"Missing values: {X.isnull().sum().sum()}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # 1. Overfitting & Depth Control
    best_depth, depth_df = analyze_overfitting_depth(X_train, X_test, y_train, y_test, OUTPUT_DIR)
    print("\nDepth Sweep (Train vs Test Accuracy):")
    print(depth_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"Selected optimal pruned depth: max_depth={best_depth}")

    # 2. Train Models
    dt_full = DecisionTreeClassifier(criterion="entropy", random_state=42)
    dt_pruned = DecisionTreeClassifier(criterion="entropy", max_depth=best_depth, random_state=42)
    rf = RandomForestClassifier(n_estimators=100, random_state=42)

    models = {
        "Decision Tree (Full)": dt_full,
        f"Decision Tree (max_depth={best_depth})": dt_pruned,
        "Random Forest (100 trees)": rf,
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    comp_rows = []
    for name, clf in models.items():
        clf.fit(X_train, y_train)
        train_acc = accuracy_score(y_train, clf.predict(X_train))
        test_acc = accuracy_score(y_test, clf.predict(X_test))
        cv_scores = cross_val_score(clf, X, y, cv=cv, scoring="accuracy")
        comp_rows.append(
            {
                "model": name,
                "train_accuracy": train_acc,
                "test_accuracy": test_acc,
                "cv_mean_accuracy": float(cv_scores.mean()),
                "cv_std_accuracy": float(cv_scores.std()),
            }
        )

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

    print("\n" + "=" * 65)
    print("CLASSIFICATION COMPARISON (TRAIN / TEST / 5-FOLD CV)")
    print("=" * 65)
    print(comp_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    rf_pred = rf.predict(X_test)
    cm_rf = confusion_matrix(y_test, rf_pred)
    print("\nRandom Forest Classification Report (Test Set):")
    print(classification_report(y_test, rf_pred, target_names=class_names))

    # 3. Tree Visualization, Model Comparison Plot & Feature Importances
    visualize_tree(dt_pruned, list(X.columns), class_names, OUTPUT_DIR)
    plot_model_comparison(comp_df, cm_rf, class_names, OUTPUT_DIR)
    imp_df = plot_feature_importances(dt_pruned, rf, list(X.columns), OUTPUT_DIR)

    print("=" * 65)
    print("TOP FEATURE IMPORTANCES")
    print("=" * 65)
    print(imp_df.head(8).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # 4. Tree-Based Regression Comparison (Diabetes Dataset)
    reg_df = run_regression_comparison(DATA_DIR, OUTPUT_DIR)
    print("\n" + "=" * 65)
    print("REGRESSION COMPARISON (DIABETES DATASET)")
    print("=" * 65)
    print(reg_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print(f"\nSaved all Task 5 outputs to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

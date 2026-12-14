"""Train and compare four classifiers that predict whether a bearing functions correctly.

Models: Decision Tree, k-Nearest Neighbours, Multi-Layer Perceptron, Gaussian Naive Bayes.
All models share the same train/test split (random_state=42) so the comparison is fair.
"""
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    recall_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from common import FIG_DIR, RESULTS_DIR, load_field_data

SEED = 42
CATEGORICAL = ["Bearing manufacturer", "Lubricant manufacturer", "Place of manufacture"]
DROPPED = ["Product ID", "Batch number", "Supplier", "Note", "Function OK"]


def prepare(df: pd.DataFrame):
    df = df.drop(columns=DROPPED)
    for col in CATEGORICAL:
        df[col] = LabelEncoder().fit_transform(df[col].astype(str))
    df = df.fillna(df.median(numeric_only=True))
    X = df.drop(columns=["Function_binary"])
    y = df["Function_binary"]
    return X, y


def main() -> None:
    X, y = prepare(load_field_data())
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED
    )

    # The tree is scale-invariant; the other three models get standardised inputs
    models = {
        "Decision Tree": DecisionTreeClassifier(random_state=SEED),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier()),
        "MLP": make_pipeline(StandardScaler(), MLPClassifier(random_state=SEED, max_iter=500)),
        "Naive Bayes": make_pipeline(StandardScaler(), GaussianNB()),
    }

    rows = []
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for ax, (name, model) in zip(axes.flatten(), models.items()):
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()

        cv = cross_val_score(model, X, y, cv=5, scoring="accuracy")
        rows.append(
            {
                "Model": name,
                "Test accuracy": round(accuracy_score(y_test, y_pred), 3),
                "5-fold CV accuracy": f"{cv.mean():.3f} ± {cv.std():.3f}",
                # A faulty bearing predicted as OK is the costly error in a safety-critical setting
                "Missed failures (faulty predicted OK)": f"{fp}/{tn + fp} ({fp / (tn + fp):.1%})",
                "Recall on faulty bearings": round(recall_score(y_test, y_pred, pos_label=0), 3),
            }
        )

        ConfusionMatrixDisplay(cm, display_labels=["No", "Yes"]).plot(ax=ax, colorbar=False)
        ax.set_title(f"{name} (acc={accuracy_score(y_test, y_pred):.3f})")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "confusion_matrices.png", dpi=150)
    plt.close()

    results = pd.DataFrame(rows)
    print(results.to_string(index=False))
    results.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)


if __name__ == "__main__":
    main()

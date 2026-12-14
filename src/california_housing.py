"""Warm-up regression on the California Housing dataset (scikit-learn).

Compares a Ridge regression with an MLP regressor and plots the Ridge coefficients.
"""
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor

from common import FIG_DIR

SEED = 42


def report(name: str, y_true, y_pred, y_mean: float) -> None:
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    # Target is in units of 100,000 USD
    print(
        f"{name:6s} | RMSE: ${rmse * 100_000:,.0f} ({rmse / y_mean:.1%})"
        f" | MAE: ${mae * 100_000:,.0f} ({mae / y_mean:.1%})"
    )


def main() -> None:
    data = fetch_california_housing(as_frame=True)
    frame = data.frame

    frame.hist(bins=30, figsize=(11, 7), edgecolor="black")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "housing_histograms.png", dpi=120)
    plt.close()

    plt.figure(figsize=(12, 7))
    sns.scatterplot(data=frame, x="Longitude", y="Latitude", size="MedHouseVal",
                    hue="MedHouseVal", palette="viridis", alpha=0.5)
    plt.legend(title="MedHouseVal", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.title("Median house value by location")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "housing_map.png", dpi=120)
    plt.close()

    X, y = data.data.values, data.target.values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)

    ridge = Ridge().fit(X_train, y_train)
    report("Ridge", y_test, ridge.predict(X_test), y.mean())

    mlp = MLPRegressor(random_state=SEED, max_iter=500).fit(X_train, y_train)
    report("MLP", y_test, mlp.predict(X_test), y.mean())

    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(12, 5))
    sns.barplot(x=data.feature_names, y=ridge.coef_, color="steelblue")
    plt.title("Ridge regression coefficients")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "ridge_coefficients.png", dpi=120)
    plt.close()


if __name__ == "__main__":
    main()

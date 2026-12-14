"""Exploratory analysis of the bearing field data.

1. Checks whether the batch number carries any predictive information.
2. Computes bearing reliability for every bearing/lubricant manufacturer combination.
"""
import matplotlib.pyplot as plt
import seaborn as sns

from common import FIG_DIR, RESULTS_DIR, load_field_data


def main() -> None:
    df = load_field_data()

    print(f"Rows: {len(df)}  |  Function OK: {df['Function_binary'].mean():.1%}")

    # Batch number: almost every row has its own batch, so it cannot generalise
    n_batches = df["Batch number"].nunique()
    print(f"Unique batch numbers: {n_batches} of {len(df)} rows")

    # Reliability per manufacturer combination
    combo = (
        df.groupby(["Bearing manufacturer", "Lubricant manufacturer"])
        .agg(Total=("Function_binary", "count"), OK=("Function_binary", "sum"))
        .reset_index()
    )
    combo["Reliability %"] = (combo["OK"] / combo["Total"] * 100).round(1)
    combo = combo.sort_values("Reliability %", ascending=False)
    print("\nReliability by manufacturer combination:")
    print(combo.to_string(index=False))
    combo.to_csv(RESULTS_DIR / "reliability_by_combination.csv", index=False)

    sns.barplot(
        data=combo.sort_values("Bearing manufacturer"),
        x="Bearing manufacturer",
        y="Reliability %",
        hue="Lubricant manufacturer",
    )
    plt.title("Bearing Reliability by Manufacturer Combination")
    plt.ylabel("% Function OK")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "bearing_reliability.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()

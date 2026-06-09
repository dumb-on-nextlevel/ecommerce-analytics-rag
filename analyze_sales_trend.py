from __future__ import annotations

import os
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
MATPLOTLIB_CONFIG_DIR = PROJECT_DIR / ".matplotlib"
LOCAL_CACHE_DIR = PROJECT_DIR / ".cache"
MATPLOTLIB_CONFIG_DIR.mkdir(exist_ok=True)
LOCAL_CACHE_DIR.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MATPLOTLIB_CONFIG_DIR))
os.environ.setdefault("XDG_CACHE_HOME", str(LOCAL_CACHE_DIR))

import matplotlib
import pandas as pd


matplotlib.use("Agg")
import matplotlib.pyplot as plt

SALES_CSV = PROJECT_DIR / "sales_data.csv"
CHART_PATH = PROJECT_DIR / "trend_analysis.png"


def load_monthly_revenue(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"{path.name} was not found. Run generate_mock_data.py before this analysis."
        )

    sales = pd.read_csv(path, parse_dates=["order_date"])
    required_columns = {"order_date", "category", "revenue"}
    missing_columns = required_columns.difference(sales.columns)

    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"{path.name} is missing required columns: {missing}")

    sales["month"] = sales["order_date"].dt.to_period("M").dt.to_timestamp()

    return (
        sales.groupby(["month", "category"], as_index=False)["revenue"]
        .sum()
        .sort_values(["category", "month"])
    )


def find_largest_monthly_drop(monthly_revenue: pd.DataFrame) -> pd.Series:
    monthly_revenue = monthly_revenue.copy()
    monthly_revenue["previous_revenue"] = monthly_revenue.groupby("category")[
        "revenue"
    ].shift(1)
    monthly_revenue["revenue_change"] = (
        monthly_revenue["revenue"] - monthly_revenue["previous_revenue"]
    )

    valid_changes = monthly_revenue.dropna(subset=["revenue_change"])
    if valid_changes.empty:
        raise ValueError("At least two months of sales data are required for trend analysis.")

    return valid_changes.loc[valid_changes["revenue_change"].idxmin()]


def plot_category_trend(
    monthly_revenue: pd.DataFrame,
    category: str,
    largest_drop: pd.Series,
    output_path: Path,
) -> None:
    category_data = monthly_revenue[monthly_revenue["category"] == category]

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.plot(
        category_data["month"],
        category_data["revenue"],
        marker="o",
        linewidth=2.5,
        color="#2F80ED",
    )

    ax.scatter(
        largest_drop["month"],
        largest_drop["revenue"],
        s=95,
        color="#C0392B",
        zorder=3,
        label="Largest month-over-month drop",
    )

    month_label = largest_drop["month"].strftime("%b %Y")
    drop_amount = abs(largest_drop["revenue_change"])
    ax.annotate(
        f"Largest drop\n{month_label}: -${drop_amount:,.0f}",
        xy=(largest_drop["month"], largest_drop["revenue"]),
        xytext=(18, 28),
        textcoords="offset points",
        arrowprops={"arrowstyle": "->", "color": "#555555"},
        fontsize=10,
    )

    ax.set_title(f"Monthly Revenue Trend: {category}", fontsize=16, pad=15)
    ax.set_xlabel("Month")
    ax.set_ylabel("Revenue ($)")
    ax.legend(loc="best")
    ax.yaxis.set_major_formatter(lambda value, _: f"${value:,.0f}")
    fig.autofmt_xdate(rotation=35)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def main() -> None:
    monthly_revenue = load_monthly_revenue(SALES_CSV)
    largest_drop = find_largest_monthly_drop(monthly_revenue)
    category = str(largest_drop["category"])

    plot_category_trend(monthly_revenue, category, largest_drop, CHART_PATH)

    print("Largest month-over-month revenue drop")
    print(f"Category: {category}")
    print(f"Month: {largest_drop['month'].strftime('%B %Y')}")
    print(f"Drop: ${abs(largest_drop['revenue_change']):,.2f}")
    print(f"Chart saved to {CHART_PATH.name}")


if __name__ == "__main__":
    main()

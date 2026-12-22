"""Step 2: data exploration. Prints the key facts, saves them to reports/eda_summary.json
and draws three figures into reports/figures/.

validation.csv is read here only to compare its *inputs* (dates, cities, missing values)
with the training data. It has no labels and nothing here is fitted on it.
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from features import REPORTS, TARGET, load
from utils import rounded

FIGURES = REPORTS / "figures"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def style(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#bbbbbb")
    axis.tick_params(colors=INK2, labelsize=9)
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)


def rate_ratio(frame: pl.DataFrame) -> pl.DataFrame:
    """Rate per mile divided by the median for the same equipment and 100-mile band."""
    band = (pl.col("distance") // 100).alias("band")
    frame = frame.with_columns(band, rate_per_mile=pl.col(TARGET) / pl.col("distance"))
    reference = frame.group_by("equipment", "band").agg(pl.col("rate_per_mile").median().alias("reference"))
    return frame.join(reference, on=["equipment", "band"], how="left", maintain_order="left").with_columns(
        ratio=pl.col("rate_per_mile") / pl.col("reference")
    )


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    train = load("train_test")
    valid = load("validation")
    december = load("december")

    train_cities = set(train["pickup"]) | set(train["delivery"])
    valid_cities = set(valid["pickup"]) | set(valid["delivery"])
    new_cities = sorted(valid_cities - train_cities)
    train_lanes = train.select("pickup", "delivery").unique()
    negative = train.filter(pl.col("weight") < 0)
    ratio = rate_ratio(train)
    high = ratio.filter(pl.col("ratio") > 2)
    low = ratio.filter(pl.col("ratio") < 0.5)

    summary = {
        "train_rows": train.height,
        "train_date_range": [str(train["date"].min()), str(train["date"].max())],
        "validation_rows": valid.height,
        "validation_date_range": [str(valid["date"].min()), str(valid["date"].max())],
        "december_rows": december.height,
        "duplicate_load_ids": int(train["load_id"].is_duplicated().sum()),
        "duplicate_rows_ignoring_id": int(train.drop("load_id").is_duplicated().sum()),
        "train_missing": {c: int(n) for c, n in train.null_count().row(0, named=True).items() if n},
        "validation_missing": {c: int(n) for c, n in valid.null_count().row(0, named=True).items() if n},
        "negative_weight_rows": negative.height,
        "negative_weight_abs_range": [float(-negative["weight"].max()), float(-negative["weight"].min())],
        "positive_weight_range": [float(train.filter(pl.col("weight") > 0)["weight"].min()), float(train["weight"].max())],
        "validation_negative_weight_rows": valid.filter(pl.col("weight") < 0).height,
        "weight_capped_at_47500_rows": train.filter(pl.col("weight") == 47_500).height,
        "rate_range": [float(train[TARGET].min()), float(train[TARGET].max())],
        "rate_median": float(train[TARGET].median()),
        "distance_range": [float(train["distance"].min()), float(train["distance"].max())],
        "equipment_counts": dict(train["equipment"].value_counts().sort("equipment").iter_rows()),
        "cities_train": len(train_cities),
        "lanes_train": train_lanes.height,
        "loads_per_lane_median": float(train.group_by("pickup", "delivery").len()["len"].median()),
        "cities_with_more_than_one_coordinate": int(
            pl.concat([
                train.select(city="pickup", lat="pickup_lat", lon="pickup_lon"),
                train.select(city="delivery", lat="delivery_lat", lon="delivery_lon"),
            ]).unique().group_by("city").len().filter(pl.col("len") > 1).height
        ),
        "validation_new_cities": new_cities,
        "validation_rows_touching_new_city": valid.filter(
            pl.col("pickup").is_in(new_cities) | pl.col("delivery").is_in(new_cities)
        ).height,
        "validation_rows_on_unseen_lane": valid.join(train_lanes, on=["pickup", "delivery"], how="anti").height,
        "december_lane_loads_in_train": train.filter(
            (pl.col("pickup") == "Lexington") & (pl.col("delivery") == "Fort Wayne")
        ).height,
        "label_outliers_high_ratio_gt_2": high.height,
        "label_outliers_low_ratio_lt_0_5": low.height,
        "label_outlier_share": (high.height + low.height) / train.height,
        "high_outlier_ratio_median": float(high["ratio"].median()),
        "low_outlier_ratio_median": float(low["ratio"].median()),
        "corr_rate_distance": float(train.select(pl.corr(TARGET, "distance")).item()),
        "monthly": train.group_by(pl.col("date").dt.month().alias("month"))
        .agg(
            loads=pl.len(),
            median_rate=pl.col(TARGET).median(),
            mean_market_index=pl.col("market_index").mean(),
            mean_quote_signal=pl.col("quote_signal").mean(),
        )
        .sort("month")
        .to_dicts(),
        "validation_monthly_market_index": valid.group_by(pl.col("date").dt.month().alias("month"))
        .agg(loads=pl.len(), mean_market_index=pl.col("market_index").mean())
        .sort("month")
        .to_dicts(),
        "rate_per_mile_by_equipment": ratio.group_by("equipment").agg(pl.col("rate_per_mile").median()).sort("equipment").to_dicts(),
        "high_outlier_ratio_range": [float(high["ratio"].min()), float(high["ratio"].max())],
        "low_outlier_ratio_range": [float(low["ratio"].min()), float(low["ratio"].max())],
        "normal_ratio_range": [float(ratio.filter((pl.col("ratio") >= 0.5) & (pl.col("ratio") <= 2))["ratio"].min()),
                               float(ratio.filter((pl.col("ratio") >= 0.5) & (pl.col("ratio") <= 2))["ratio"].max())],
        "outlier_share_by_month_range": list(
            ratio.group_by(pl.col("date").dt.month()).agg(((pl.col("ratio") > 2) | (pl.col("ratio") < 0.5)).mean().alias("s"))
            .select(pl.col("s").min().alias("lowest"), pl.col("s").max().alias("highest")).row(0)
        ),
        "outlier_share_by_equipment": ratio.group_by("equipment")
        .agg(((pl.col("ratio") > 2) | (pl.col("ratio") < 0.5)).mean().alias("share")).sort("equipment").to_dicts(),
        # like-for-like price level: median ratio of normal loads, per month, in % vs 1.0
        "price_level_monthly_pct": ratio.filter((pl.col("ratio") > 0.5) & (pl.col("ratio") < 2))
        .group_by(pl.col("date").dt.month().alias("month"))
        .agg(level_pct=(pl.col("ratio").median() - 1) * 100, mean_market_index=pl.col("market_index").mean())
        .sort("month")
        .to_dicts(),
        # quote_signal vs the label, month by month, on normal labels only
        "quote_signal_monthly": ratio.filter((pl.col("ratio") > 0.5) & (pl.col("ratio") < 2))
        .group_by(pl.col("date").dt.month().alias("month"))
        .agg(
            corr_with_rate_per_mile=pl.corr("rate_per_mile", "quote_signal"),
            share_within_3pct_of_rate_per_mile=((pl.col("rate_per_mile") / pl.col("quote_signal")).log().abs() < 0.03).mean(),
        )
        .sort("month")
        .to_dicts(),
    }
    (REPORTS / "eda_summary.json").write_text(json.dumps(rounded(summary), indent=2))
    for key, value in summary.items():
        if key not in ("monthly", "validation_monthly_market_index"):
            print(f"{key}: {value}")

    # Figure 1: rate grows almost linearly with distance; equipment shifts the level.
    sample = train.sample(6000, seed=0)
    figure, axis = plt.subplots(figsize=(7.5, 4.6), dpi=150)
    for name, color in zip(["Dry Van", "Reefer", "Flatbed"], [BLUE, ORANGE, AQUA]):
        part = sample.filter(pl.col("equipment") == name)
        axis.scatter(part["distance"], part[TARGET], s=6, alpha=0.35, color=color, label=name, linewidths=0)
    axis.set_xscale("log"); axis.set_yscale("log")
    axis.set_xlabel("Distance (miles, log scale)", color=INK2); axis.set_ylabel("Posted rate ($, log scale)", color=INK2)
    axis.set_title("Rate vs distance (6,000-load sample)", loc="left", color=INK, fontsize=12)
    axis.legend(frameon=False, markerscale=3, fontsize=9)
    style(axis); figure.tight_layout(); figure.savefig(FIGURES / "eda_rate_vs_distance.png"); plt.close(figure)

    # Figure 2: the ratio to a like-for-like median shows a clean peak plus two error clusters.
    figure, axis = plt.subplots(figsize=(7.5, 4.0), dpi=150)
    bins = np.logspace(np.log10(0.1), np.log10(10), 80)
    axis.hist(ratio["ratio"].to_numpy(), bins=bins, color=BLUE, edgecolor="white", linewidth=0.4)
    axis.set_xscale("log"); axis.set_yscale("log")
    for x in (0.5, 2.0):
        axis.axvline(x, color=INK2, linestyle="--", linewidth=1)
    axis.text(2.1, axis.get_ylim()[1] * 0.3, "outlier cut-offs\n(x0.5, x2)", color=INK2, fontsize=8)
    axis.set_xlabel("Rate per mile / median for same equipment and 100-mile band (log)", color=INK2)
    axis.set_ylabel("Loads (log scale)", color=INK2)
    axis.set_title("Label outliers: 1.4% of rates sit far from comparable loads", loc="left", color=INK, fontsize=12)
    style(axis); figure.tight_layout(); figure.savefig(FIGURES / "eda_rate_ratio_hist.png"); plt.close(figure)

    # Figure 3: price level over time vs market_index (two panels, one axis each).
    weekly = (
        ratio.filter((pl.col("ratio") > 0.5) & (pl.col("ratio") < 2))
        .group_by_dynamic("date", every="1w")
        .agg(level=pl.col("ratio").median(), market_index=pl.col("market_index").mean())
        .sort("date")
    )
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(7.5, 5.2), dpi=150, sharex=True)
    top.plot(weekly["date"], (weekly["level"] - 1) * 100, color=BLUE, linewidth=2)
    top.axhline(0, color="#bbbbbb", linewidth=0.8)
    top.set_ylabel("Price level vs\nyear median (%)", color=INK2)
    top.set_title("Weekly price level (like-for-like) and market_index", loc="left", color=INK, fontsize=12)
    bottom.plot(weekly["date"], weekly["market_index"], color=ORANGE, linewidth=2)
    bottom.set_ylabel("market_index\n(weekly mean)", color=INK2)
    for axis in (top, bottom):
        style(axis)
    figure.tight_layout(); figure.savefig(FIGURES / "eda_price_level_over_time.png"); plt.close(figure)

    # Figure 4: quote_signal is a copy of the label whose sign flips by month.
    monthly = summary["quote_signal_monthly"]
    figure, axis = plt.subplots(figsize=(7.5, 3.6), dpi=150)
    months = [m["month"] for m in monthly]
    corr = [m["corr_with_rate_per_mile"] for m in monthly]
    axis.bar(months, corr, color=[BLUE if c > 0.5 else ORANGE if c < -0.5 else "#999999" for c in corr], width=0.7)
    axis.axhline(0, color="#bbbbbb", linewidth=0.8)
    axis.set_xticks(months, ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct"][: len(months)])
    axis.set_ylim(-1.1, 1.1)
    axis.set_ylabel("Correlation", color=INK2)
    axis.set_title("quote_signal vs actual rate per mile, by month", loc="left", color=INK, fontsize=12)
    style(axis); figure.tight_layout(); figure.savefig(FIGURES / "eda_quote_signal_by_month.png"); plt.close(figure)
    print("quote_signal monthly correlation:", [round(c, 3) for c in corr])
    print(f"Saved figures to {FIGURES}")


if __name__ == "__main__":
    main()

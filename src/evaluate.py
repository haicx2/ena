"""Step 3: held-out evaluation on train_test.csv only.

Split: train on loads dated before 2025-09-01, test on Sep-Oct 2025. validation.csv is
Nov-Dec 2025, i.e. the 1-2 months after the labeled data ends, so the test months sit in
the same position relative to their training data.

Writes reports/metrics.json and two figures. Every number in the report comes from here.
"""
import json
import time
from datetime import date

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from sklearn.inspection import permutation_importance

from features import (
    FEATURES, REPORTS, SEED, TARGET, add_features, clean_inputs, fit, label_outlier_mask, load, predict,
)
from utils import error_metrics, peak_memory_mb, rounded

SPLIT_DATE = date(2025, 9, 1)
ROLLING_ORIGINS = [  # (train before, test until): each test window is the next 2 months
    (date(2025, 7, 1), date(2025, 9, 1)),
    (date(2025, 8, 1), date(2025, 10, 1)),
    (date(2025, 9, 1), date(2025, 11, 1)),
]
DISTANCE_BANDS = [0, 250, 500, 1000, 2000, 10_000]
FIGURES = REPORTS / "figures"
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"


# ---------- baselines ----------
def baseline_lane_median(train: pl.DataFrame, test: pl.DataFrame) -> np.ndarray:
    """Median posted rate of the same pickup->delivery lane. Unseen lane: distance x
    median rate per mile for the equipment."""
    lane = train.group_by("pickup", "delivery").agg(lane_rate=pl.col(TARGET).median())
    rpm = train.group_by("equipment").agg(rpm=(pl.col(TARGET) / pl.col("distance")).median())
    out = (
        test.join(lane, on=["pickup", "delivery"], how="left", maintain_order="left")
        .join(rpm, on="equipment", how="left", maintain_order="left")
        .select(pl.col("lane_rate").fill_null(pl.col("rpm") * pl.col("distance")))
    )
    return out.to_series().to_numpy()


def baseline_lane_equipment_rpm(train: pl.DataFrame, test: pl.DataFrame) -> np.ndarray:
    """Median rate per mile of the same lane and equipment, times this load's distance.
    Unseen combination: median rate per mile for the equipment."""
    per_mile = (pl.col(TARGET) / pl.col("distance")).median()
    lane = train.group_by("pickup", "delivery", "equipment").agg(lane_rpm=per_mile)
    equip = train.group_by("equipment").agg(equip_rpm=per_mile)
    out = (
        test.join(lane, on=["pickup", "delivery", "equipment"], how="left", maintain_order="left")
        .join(equip, on="equipment", how="left", maintain_order="left")
        .select(pl.col("lane_rpm").fill_null(pl.col("equip_rpm")) * pl.col("distance"))
    )
    return out.to_series().to_numpy()


# ---------- helpers ----------
def split(frame: pl.DataFrame, train_before: date, test_until: date | None = None):
    train = frame.filter(pl.col("date") < train_before)
    test = frame.filter(pl.col("date") >= train_before)
    if test_until is not None:
        test = test.filter(pl.col("date") < test_until)
    return train, test


def both_views(test: pl.DataFrame, predicted: np.ndarray, clean: np.ndarray) -> dict:
    """Metrics on all test labels (what the hidden score sees) and on clean labels only."""
    y = test[TARGET].to_numpy()
    return {"all_labels": error_metrics(y, predicted), "clean_labels": error_metrics(y[clean], predicted[clean])}


def breakdown(test: pl.DataFrame, predicted: dict, clean: np.ndarray, by: pl.Expr, name: str) -> list:
    frame = test.with_columns(by.alias(name), clean=pl.Series(clean))
    for label, values in predicted.items():
        frame = frame.with_columns(pl.Series(f"err_{label}", np.abs(values - test[TARGET].to_numpy())))
    aggregations = [pl.len().alias("loads"), pl.col("clean").not_().sum().alias("outlier_labels")]
    for label in predicted:
        aggregations.append(pl.col(f"err_{label}").mean().alias(f"MAE_{label}"))
        aggregations.append(pl.col(f"err_{label}").filter(pl.col("clean")).mean().alias(f"MAE_clean_{label}"))
    return frame.group_by(name).agg(aggregations).sort(name).to_dicts()


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    data = add_features(clean_inputs(load("train_test")))
    data = data.with_columns(days_since_start=(pl.col("date") - pl.date(2025, 1, 1)).dt.total_days())
    train, test = split(data, SPLIT_DATE)
    clean_test = ~label_outlier_mask(test, reference=train)
    results = {
        "split": {
            "train_period": [str(train["date"].min()), str(train["date"].max())],
            "test_period": [str(test["date"].min()), str(test["date"].max())],
            "train_rows": train.height,
            "test_rows": test.height,
            "train_label_outliers_dropped": int(label_outlier_mask(train).sum()),
            "test_label_outliers": int((~clean_test).sum()),
            "test_rows_on_lanes_unseen_in_train": test.join(
                train.select("pickup", "delivery").unique(), on=["pickup", "delivery"], how="anti"
            ).height,
        }
    }

    # ---- main comparison ----
    start = time.perf_counter()
    model = fit(train)
    fit_seconds = time.perf_counter() - start
    start = time.perf_counter()
    p_model = predict(model, test)
    predict_seconds = time.perf_counter() - start
    p_lane = baseline_lane_median(train, test)
    p_lane_eq = baseline_lane_equipment_rpm(train, test)
    predictions = {"lane_median": p_lane, "lane_equipment_rpm": p_lane_eq, "model": p_model}
    results["holdout"] = {name: both_views(test, p, clean_test) for name, p in predictions.items()}
    results["model_trees_used"] = int(model.n_iter_)
    y = test[TARGET].to_numpy()
    errors = np.abs(p_model - y)
    results["share_of_model_abs_error_from_outlier_labels"] = float(errors[~clean_test].sum() / errors.sum())

    # ---- where the error is ----
    band = pl.lit("")
    for low, high in zip(DISTANCE_BANDS[:-1], DISTANCE_BANDS[1:]):
        label = f"{low}-{high}" if high < 10_000 else f"{low}+"
        band = pl.when((pl.col("distance") >= low) & (pl.col("distance") < high)).then(pl.lit(label)).otherwise(band)
    results["by_month"] = breakdown(test, predictions, clean_test, pl.col("date").dt.month(), "month")
    results["by_equipment"] = breakdown(test, predictions, clean_test, pl.col("equipment"), "equipment")
    results["by_distance_band"] = breakdown(test, predictions, clean_test, band, "distance_band")
    lane_errors = (
        test.with_columns(err=pl.Series(errors), clean=pl.Series(clean_test), ape=pl.Series(errors / y))
        .filter(pl.col("clean"))
        .group_by("pickup", "delivery")
        .agg(loads=pl.len(), MAE_clean=pl.col("err").mean(), MAPE_clean_pct=pl.col("ape").mean() * 100,
             distance=pl.col("distance").mean())
        .filter(pl.col("loads") >= 5)
    )
    results["worst_lanes_by_clean_MAPE"] = lane_errors.sort("MAPE_clean_pct", descending=True).head(10).to_dicts()
    results["lanes_with_5plus_clean_test_loads"] = lane_errors.height

    # ---- stability ----
    rolling = []
    for train_before, test_until in ROLLING_ORIGINS:
        tr, te = split(data, train_before, test_until)
        clean = ~label_outlier_mask(te, reference=tr)
        row = {"train_before": str(train_before), "test_until": str(test_until), "test_rows": te.height}
        for name, p in [("lane_equipment_rpm", baseline_lane_equipment_rpm(tr, te)), ("model", predict(fit(tr), te))]:
            views = both_views(te, p, clean)
            row[f"MAE_{name}"] = views["all_labels"]["MAE"]
            row[f"MAE_clean_{name}"] = views["clean_labels"]["MAE"]
            row[f"bias_{name}"] = views["all_labels"]["median_log_bias"]
        rolling.append(row)
    results["rolling_origin"] = rolling
    results["seeds"] = [
        {"seed": s, **{k: v for k, v in both_views(test, predict(fit(train, seed=s), test), clean_test)["all_labels"].items() if k in ("MAE", "MedAE", "MAPE_pct")}}
        for s in range(5)
    ]

    # ---- ablations: why each modelling choice was made ----
    variants = {
        "final model": dict(),
        "no outlier cleaning": dict(drop_outliers=False),
        "no cleaning + absolute-error loss": dict(drop_outliers=False, loss="absolute_error"),
        "+ market_index": dict(features=FEATURES + ["market_index"]),
        "+ quote_signal": dict(features=FEATURES + ["quote_signal"]),
        "+ market_index + quote_signal": dict(features=FEATURES + ["market_index", "quote_signal"]),
        "+ days_since_start (trend)": dict(features=FEATURES + ["days_since_start"]),
        "- day_of_week": dict(features=[f for f in FEATURES if f != "day_of_week"]),
        "- weight": dict(features=[f for f in FEATURES if f != "weight"]),
    }
    # Each variant is scored at all three rolling origins: a change that only helps on
    # Sep-Oct (as quote_signal does, because September is a "+" month) is not trusted.
    results["ablations"] = []
    for name, kwargs in variants.items():
        row = {"variant": name}
        for train_before, test_until in ROLLING_ORIGINS:
            tr, te = split(data, train_before, test_until)
            views = both_views(te, predict(fit(tr, **kwargs), te), ~label_outlier_mask(te, reference=tr))
            row[f"MAE_{train_before:%b}"] = views["all_labels"]["MAE"]
            row[f"MAE_clean_{train_before:%b}"] = views["clean_labels"]["MAE"]
        row["MAE_mean"] = float(np.mean([row[f"MAE_{o:%b}"] for o, _ in ROLLING_ORIGINS]))
        row["MAE_clean_mean"] = float(np.mean([row[f"MAE_clean_{o:%b}"] for o, _ in ROLLING_ORIGINS]))
        results["ablations"].append(row)

    # ---- small hyperparameter check on the Sep-Oct holdout ----
    results["hyperparameter_check"] = []
    for overrides in [{}, {"learning_rate": 0.1}, {"max_leaf_nodes": 63}, {"max_leaf_nodes": 15},
                      {"min_samples_leaf": 50}, {"max_iter": 1500, "n_iter_no_change": 50}]:
        views = both_views(test, predict(fit(train, **overrides), test), clean_test)
        results["hyperparameter_check"].append({"change": str(overrides or "final settings"),
                                                "MAE": views["all_labels"]["MAE"], "MAE_clean": views["clean_labels"]["MAE"]})

    # ---- what a random split would have said (to show why it misleads) ----
    shuffled = data.sample(fraction=1.0, shuffle=True, seed=SEED)
    cut = int(0.8 * shuffled.height)
    r_train, r_test = shuffled[:cut], shuffled[cut:]
    r_clean = ~label_outlier_mask(r_test, reference=r_train)
    results["random_split_comparison"] = []
    for name, feats in [("final model", FEATURES), ("+ market_index", FEATURES + ["market_index"]),
                        ("+ quote_signal", FEATURES + ["quote_signal"])]:
        random_views = both_views(r_test, predict(fit(r_train, features=feats), r_test), r_clean)
        time_row = next(a for a in results["ablations"] if a["variant"] == name)
        results["random_split_comparison"].append({
            "variant": name, "random_split_MAE": random_views["all_labels"]["MAE"],
            "random_split_MAE_clean": random_views["clean_labels"]["MAE"], "time_split_mean_MAE": time_row["MAE_mean"],
        })

    # ---- unseen cities: hold out every load touching 8 random cities ----
    rng = np.random.default_rng(SEED)
    cities = sorted(set(train["pickup"]) | set(train["delivery"]))
    results["unseen_city_simulation"] = []
    for repeat in range(3):
        held = rng.choice(cities, 8, replace=False).tolist()
        reduced = train.filter(~pl.col("pickup").is_in(held) & ~pl.col("delivery").is_in(held))
        touches = (test["pickup"].is_in(held) | test["delivery"].is_in(held)).to_numpy()
        err = np.abs(predict(fit(reduced), test) - y)
        results["unseen_city_simulation"].append({
            "held_out_cities": held, "new_city_rows": int(touches.sum()),
            "MAE_seen": float(err[~touches].mean()), "MAE_new_city": float(err[touches].mean()),
            "MAE_clean_seen": float(err[~touches & clean_test].mean()),
            "MAE_clean_new_city": float(err[touches & clean_test].mean()),
        })

    # ---- feature importance (drop in accuracy when a column is shuffled) ----
    imp = permutation_importance(
        model, test.filter(pl.Series(clean_test)).select(FEATURES).to_numpy(),
        np.log(y[clean_test]), n_repeats=5, random_state=SEED, scoring="neg_mean_absolute_error",
    )
    results["permutation_importance_log_MAE"] = sorted(
        [{"feature": f, "importance": float(m), "std": float(s)} for f, m, s in zip(FEATURES, imp.importances_mean, imp.importances_std)],
        key=lambda r: -r["importance"],
    )
    results["timing"] = {
        "fit_seconds_on_train_split": fit_seconds,
        "predict_seconds_on_test_split": predict_seconds,
        "peak_memory_mb_evaluate_process": peak_memory_mb(),
    }
    (REPORTS / "metrics.json").write_text(json.dumps(rounded(results), indent=2, default=str))

    # ---- figures ----
    figure, axis = plt.subplots(figsize=(6.4, 5.6), dpi=150)
    axis.scatter(y[clean_test], p_model[clean_test], s=5, alpha=0.3, color=BLUE, linewidths=0, label="normal labels")
    axis.scatter(y[~clean_test], p_model[~clean_test], s=9, alpha=0.8, color=ORANGE, linewidths=0, label="outlier labels")
    lims = [50, 30_000]
    axis.plot(lims, lims, color=INK2, linewidth=1, linestyle="--")
    axis.set_xscale("log"); axis.set_yscale("log"); axis.set_xlim(lims); axis.set_ylim(lims)
    axis.set_xlabel("Actual posted rate ($, log)", color=INK2); axis.set_ylabel("Predicted rate ($, log)", color=INK2)
    axis.set_title("Held-out Sep-Oct 2025: predicted vs actual", loc="left", color=INK, fontsize=12)
    axis.legend(frameon=False, markerscale=3, fontsize=9)
    axis.spines[["top", "right"]].set_visible(False); axis.tick_params(colors=INK2, labelsize=9)
    figure.tight_layout(); figure.savefig(FIGURES / "holdout_pred_vs_actual.png"); plt.close(figure)

    bands = results["by_distance_band"]
    order = sorted(bands, key=lambda r: int(r["distance_band"].split("-")[0].rstrip("+")))
    x = np.arange(len(order))
    figure, axis = plt.subplots(figsize=(7.5, 4.0), dpi=150)
    axis.bar(x - 0.2, [r["MAE_clean_lane_equipment_rpm"] for r in order], 0.38, color=ORANGE, label="baseline: lane x equipment rate/mile")
    axis.bar(x + 0.2, [r["MAE_clean_model"] for r in order], 0.38, color=BLUE, label="final model")
    axis.set_xticks(x, [r["distance_band"] + " mi" for r in order])
    axis.set_ylabel("MAE on normal labels ($)", color=INK2)
    axis.set_title("Held-out error by trip distance", loc="left", color=INK, fontsize=12)
    axis.legend(frameon=False, fontsize=9)
    axis.spines[["top", "right"]].set_visible(False); axis.grid(axis="y", color=GRID); axis.set_axisbelow(True)
    axis.tick_params(colors=INK2, labelsize=9)
    figure.tight_layout(); figure.savefig(FIGURES / "holdout_mae_by_distance.png"); plt.close(figure)

    h = results["holdout"]
    for name in predictions:
        print(f"{name:20s} MAE {h[name]['all_labels']['MAE']:8.2f}  MAE(clean) {h[name]['clean_labels']['MAE']:7.2f}  "
              f"MAPE {h[name]['all_labels']['MAPE_pct']:5.2f}%  RMSE {h[name]['all_labels']['RMSE']:7.2f}")
    print("rolling:", [(r["train_before"], round(r["MAE_lane_equipment_rpm"], 1), round(r["MAE_model"], 1)) for r in rolling])
    print("seeds MAE:", [round(s["MAE"], 2) for s in results["seeds"]])
    for a in results["ablations"]:
        print(f"  {a['variant']:36s} Jul {a['MAE_Jul']:7.2f}  Aug {a['MAE_Aug']:7.2f}  Sep {a['MAE_Sep']:7.2f}  "
              f"mean {a['MAE_mean']:7.2f}  clean mean {a['MAE_clean_mean']:6.2f}")
    print("hyperparameters:", [(r["change"], round(r["MAE"], 2)) for r in results["hyperparameter_check"]])
    print("random vs time split:", results["random_split_comparison"])
    print("timing:", results["timing"])


if __name__ == "__main__":
    main()

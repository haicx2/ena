"""Step 4: fit the final model on ALL of train_test.csv (Jan-Oct 2025) and write:

- validation_predictions.csv          load_id,predicted_rate for the 12,000 validation loads
- data/december_chart_inputs.csv      the same file with predicted_rate filled
- models/final_model.pkl              the fitted model
- reports/predict_stats.json          timing, memory and prediction summaries
"""
import json
import pickle
import time

import numpy as np
import polars as pl

from features import (
    FEATURES, REPORTS, ROOT, TARGET, add_features, city_coordinates, clean_inputs, fit, label_outlier_mask, load, predict,
)
from utils import peak_memory_mb, rounded

DATA = ROOT / "data"


def main() -> None:
    train = add_features(clean_inputs(load("train_test")))
    start = time.perf_counter()
    model = fit(train)
    fit_seconds = time.perf_counter() - start

    # ---- validation loads ----
    validation = add_features(clean_inputs(load("validation")))
    start = time.perf_counter()
    validation = validation.with_columns(predicted_rate=pl.Series(predict(model, validation)).round(2))
    predict_seconds = time.perf_counter() - start
    template = pl.read_csv(DATA / "validation_predictions_template.csv").select("load_id")
    submission = template.join(validation.select("load_id", "predicted_rate"), on="load_id", how="left", maintain_order="left")
    assert submission.height == 12_000 and submission["predicted_rate"].is_not_null().all()
    assert np.isfinite(submission["predicted_rate"].to_numpy()).all() and (submission["predicted_rate"] > 0).all()
    submission.write_csv(ROOT / "validation_predictions.csv")

    # ---- December chart rows: fixed lane, only the date changes ----
    # The file has no coordinates, market_index or quote_signal. Coordinates come from the
    # training data's city table; the model does not use the other two columns.
    raw_december = pl.read_csv(DATA / "december_chart_inputs.csv", try_parse_dates=True)
    columns = raw_december.columns
    coords = city_coordinates(train)
    december = (
        raw_december.join(coords.rename({"city": "pickup", "lat": "pickup_lat", "lon": "pickup_lon"}), on="pickup", how="left", maintain_order="left")
        .join(coords.rename({"city": "delivery", "lat": "delivery_lat", "lon": "delivery_lon"}), on="delivery", how="left", maintain_order="left")
        .pipe(clean_inputs)
        .pipe(add_features)
    )
    assert december.select(FEATURES).null_count().sum_horizontal().item() == 0
    filled = raw_december.with_columns(predicted_rate=pl.Series(predict(model, december)).round(2)).select(columns)
    filled.write_csv(DATA / "december_chart_inputs.csv")

    (ROOT / "models").mkdir(exist_ok=True)
    with open(ROOT / "models" / "final_model.pkl", "wb") as handle:
        pickle.dump(model, handle)

    rates = submission["predicted_rate"]
    dec = filled["predicted_rate"]
    stats = {
        "training_rows": train.height,
        "training_label_outliers_dropped": int(label_outlier_mask(train).sum()),
        "trees_used": int(model.n_iter_),
        "fit_seconds_all_labeled_rows": fit_seconds,
        "predict_seconds_12000_rows": predict_seconds,
        "peak_memory_mb_predict_process": peak_memory_mb(),
        "validation_predicted_rate": {"min": rates.min(), "median": rates.median(), "max": rates.max(), "mean": rates.mean()},
        "december": {
            "min": dec.min(), "max": dec.max(), "mean": dec.mean(),
            "by_weekday": filled.group_by(pl.col("date").dt.weekday().alias("weekday"))
            .agg(pl.col("predicted_rate").mean()).sort("weekday").to_dicts(),
        },
        "december_lane_training_loads": train.filter(
            (pl.col("pickup") == "Lexington") & (pl.col("delivery") == "Fort Wayne")
        ).select(pl.len(), pl.col(TARGET).median().alias("median_rate"),
                 pl.col(TARGET).filter(pl.col("equipment") == "Dry Van").median().alias("median_dry_van_rate")).to_dicts()[0],
    }
    (REPORTS / "predict_stats.json").write_text(json.dumps(rounded(stats), indent=2, default=str))
    print(json.dumps(stats, indent=2, default=str))


if __name__ == "__main__":
    main()

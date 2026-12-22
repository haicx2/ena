"""Cleaning and feature engineering, shared by evaluate.py and predict.py.

Everything here is a plain function of the rows it is given, so the same code runs on
the training split, the held-out split, validation.csv and the December chart rows.
"""
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]
PARQUET = ROOT / "data" / "parquet"
REPORTS = ROOT / "reports"

SEED = 0
TARGET = "posted_rate"

# Model inputs. Each one is known when a rate is quoted (see README "Features").
FEATURES = [
    "distance",       # trip miles, on the load
    "equipment_code", # Dry Van / Reefer / Flatbed, on the load
    "weight",         # declared weight in lb, on the load (missing kept as NaN)
    "pickup_lat",     # origin coordinates: fixed property of the pickup city
    "pickup_lon",
    "delivery_lat",   # destination coordinates: fixed property of the delivery city
    "delivery_lon",
    "day_of_week",    # from the load date, known when quoting
]
EQUIPMENT_CODES = {"Dry Van": 0, "Reefer": 1, "Flatbed": 2}

# A training label is treated as a data error when its rate per mile is more than
# OUTLIER_RATIO times (or less than 1/OUTLIER_RATIO of) the median rate per mile of
# loads with the same equipment and 100-mile distance band.
OUTLIER_RATIO = 2.0

# Gradient-boosting settings (see README "Model" for how they were chosen).
MODEL_PARAMS = dict(
    loss="squared_error",     # on log(rate), after dropping label outliers
    learning_rate=0.05,
    max_iter=600,
    max_leaf_nodes=31,
    min_samples_leaf=20,
    early_stopping=True,      # stops adding trees when a 10% internal split stops improving
    validation_fraction=0.1,
    n_iter_no_change=20,
)


def load(name: str) -> pl.DataFrame:
    """Read one of the parquet files written by prepare_data.py."""
    return pl.read_parquet(PARQUET / f"{name}.parquet")


def clean_inputs(frame: pl.DataFrame) -> pl.DataFrame:
    """Fix input-column problems. Safe for any frame: it never looks at the label.

    - Negative weights (0.6% of rows) have normal magnitudes, so they are sign errors:
      take the absolute value.
    - Missing weights stay missing; the model routes NaN to its own branch.
    """
    return frame.with_columns(pl.col("weight").abs())


def add_features(frame: pl.DataFrame) -> pl.DataFrame:
    """Add the derived model inputs."""
    return frame.with_columns(
        equipment_code=pl.col("equipment").replace_strict(EQUIPMENT_CODES),
        day_of_week=pl.col("date").dt.weekday(),  # 1 = Monday ... 7 = Sunday
    )


def label_outlier_mask(frame: pl.DataFrame, reference: pl.DataFrame | None = None) -> np.ndarray:
    """True for rows whose posted_rate looks like a data error.

    The medians come from `reference` (default: the frame itself). On the held-out
    evaluation they always come from the training split only.
    """
    reference = frame if reference is None else reference
    band = (pl.col("distance") // 100).alias("band")
    rate_per_mile = (pl.col(TARGET) / pl.col("distance")).alias("rate_per_mile")
    medians = (
        reference.with_columns(band, rate_per_mile)
        .group_by("equipment", "band")
        .agg(pl.col("rate_per_mile").median().alias("median_rpm"))
    )
    ratio = (
        frame.with_columns(band, rate_per_mile)
        .join(medians, on=["equipment", "band"], how="left", maintain_order="left")
        .select(pl.col("rate_per_mile") / pl.col("median_rpm"))
        .to_series()
        .to_numpy()
    )
    ratio = np.nan_to_num(ratio, nan=1.0)  # band missing from the reference: keep the row
    return (ratio > OUTLIER_RATIO) | (ratio < 1 / OUTLIER_RATIO)


def make_model(seed: int = SEED, **overrides) -> HistGradientBoostingRegressor:
    params = {**MODEL_PARAMS, **overrides}
    return HistGradientBoostingRegressor(
        categorical_features=["equipment_code" == f for f in FEATURES],
        random_state=seed,
        **params,
    )


def fit(train: pl.DataFrame, features=FEATURES, seed: int = SEED, drop_outliers: bool = True, **overrides):
    """Drop label outliers, then fit gradient boosting on log(rate)."""
    if drop_outliers:
        train = train.filter(~pl.Series(label_outlier_mask(train)))
    model = make_model(seed, **overrides)
    if list(features) != FEATURES:  # ablations use other column lists
        model.set_params(categorical_features=["equipment_code" == f for f in features])
    model.fit(train.select(features).to_numpy(), np.log(train[TARGET].to_numpy()))
    model.feature_names_used_ = list(features)
    return model


def predict(model, frame: pl.DataFrame) -> np.ndarray:
    """Predicted rate in dollars (the model works in log dollars)."""
    return np.exp(model.predict(frame.select(model.feature_names_used_).to_numpy()))


def city_coordinates(frame: pl.DataFrame) -> pl.DataFrame:
    """One row per city with its latitude and longitude (each city has exactly one)."""
    pickup = frame.select(city="pickup", lat="pickup_lat", lon="pickup_lon")
    delivery = frame.select(city="delivery", lat="delivery_lat", lon="delivery_lon")
    return pl.concat([pickup, delivery]).unique().sort("city")

"""Train and compare freight-rate models, then write the submission predictions."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler


ROOT = Path(__file__).resolve().parent
TARGET = "posted_rate"
CATEGORIES = ["pickup", "delivery", "equipment", "weekday"]
DISTANCE_BANDS = [0, 150, 250, 400, 600, 900, 1200, 1600, 2000, 2500, 3000, np.inf]
DEVELOPMENT_MONTHS = ("2025-08", "2025-09")
HOLDOUT_MONTH = "2025-10"


def read_input_csv(path: Path) -> pd.DataFrame:
    """Read the supplied CSVs, including copies padded for display in an editor."""
    frame = pd.read_csv(path, skipinitialspace=True)
    frame.columns = frame.columns.str.strip()
    if frame.columns.has_duplicates:
        raise ValueError(f"{path.name} has duplicate column names")
    for column in frame.select_dtypes(include=["object", "string"]):
        frame[column] = frame[column].str.strip()
    return frame


def read_loads(path: Path) -> pd.DataFrame:
    loads = read_input_csv(path)
    loads["date"] = pd.to_datetime(loads["date"], errors="coerce")
    if loads["date"].isna().any():
        raise ValueError(f"{path.name} must contain valid dates")
    if not (np.isfinite(loads["distance"]) & loads["distance"].gt(0)).all():
        raise ValueError(f"{path.name} must contain positive, finite distances")
    if TARGET in loads and not (np.isfinite(loads[TARGET]) & loads[TARGET].gt(0)).all():
        raise ValueError(f"{path.name} must contain positive, finite rates")
    return loads


class MileageBaseline:
    """Median dollars per mile by equipment and distance band."""

    def __init__(self, train: pd.DataFrame):
        data = self.group_keys(train)
        data["rate_per_mile"] = train[TARGET] / train["distance"]
        self.band_rates = data.groupby(["equipment", "band"], observed=True)["rate_per_mile"].median()
        self.equipment_rates = data.groupby("equipment")["rate_per_mile"].median()
        self.default_rate = data["rate_per_mile"].median()

    @staticmethod
    def group_keys(loads: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({
            "equipment": loads["equipment"],
            "band": pd.cut(loads["distance"], DISTANCE_BANDS, labels=False),
        })

    def predict(self, loads: pd.DataFrame) -> np.ndarray:
        groups = self.group_keys(loads)
        keys = pd.MultiIndex.from_frame(groups)
        rate = pd.Series(self.band_rates.reindex(keys).to_numpy(), index=loads.index)
        rate = rate.fillna(groups["equipment"].map(self.equipment_rates)).fillna(self.default_rate)
        return (rate * loads["distance"]).to_numpy()


@dataclass(frozen=True)
class ModelConfig:
    family: str
    market: bool = False
    quote: bool = False


CONFIGS = {
    "huber_core": ModelConfig("huber"),
    "huber_market": ModelConfig("huber", market=True),
    "catboost_core": ModelConfig("catboost"),
    "catboost_market": ModelConfig("catboost", market=True),
    "catboost_quote": ModelConfig("catboost", market=True, quote=True),
}
CORE_MODELS = ("huber_core", "catboost_core")


def city_coordinates(train: pd.DataFrame) -> pd.DataFrame:
    locations = pd.concat([
        train[[side, f"{side}_lat", f"{side}_lon"]].set_axis(["city", "lat", "lon"], axis=1)
        for side in ("pickup", "delivery")
    ])
    return locations.groupby("city")[["lat", "lon"]].median()


def make_features(loads: pd.DataFrame, coordinates: pd.DataFrame, config: ModelConfig) -> pd.DataFrame:
    features = loads[["pickup", "delivery", "equipment", "distance"]].copy()
    features["weight"] = loads["weight"].where(loads["weight"].gt(0))
    features["weekday"] = loads["date"].dt.dayofweek.astype(str)
    annual_phase = 2.0 * np.pi * (loads["date"].dt.dayofyear - 1) / 365.25
    features["annual_sin"] = np.sin(annual_phase)
    features["annual_cos"] = np.cos(annual_phase)

    for side in ("pickup", "delivery"):
        for axis in ("lat", "lon"):
            name = f"{side}_{axis}"
            fallback = loads[side].map(coordinates[axis])
            features[name] = loads[name].fillna(fallback) if name in loads else fallback

    north = features["delivery_lat"] - features["pickup_lat"]
    mid_latitude = (features["delivery_lat"] + features["pickup_lat"]) / 2
    east = (features["delivery_lon"] - features["pickup_lon"]) * np.cos(np.deg2rad(mid_latitude))
    direction = np.arctan2(north, east)
    features["northward"] = np.sin(direction)
    features["eastward"] = np.cos(direction)

    if config.market:
        features["market_index"] = loads["market_index"]
    if config.quote:
        features["quote_signal"] = loads["quote_signal"]
    return features


class FreightModel:
    """Fit dollars per mile and scale the prediction back to dollars per load."""

    def __init__(self, config: ModelConfig, train: pd.DataFrame):
        self.config = config
        self.coordinates = city_coordinates(train)
        features = make_features(train, self.coordinates, config)
        distance = train["distance"]
        target = train[TARGET] / distance
        # The same error per mile costs more dollars on a longer trip.
        sample_weight = distance / distance.median()

        if config.family == "catboost":
            self.estimator = CatBoostRegressor(
                loss_function="MAE",
                boost_from_average=True,
                iterations=550,
                depth=5,
                learning_rate=0.07,
                l2_leaf_reg=5,
                random_seed=42,
                thread_count=4,
                allow_writing_files=False,
                verbose=False,
            )
            self.estimator.fit(features, target, cat_features=CATEGORIES, sample_weight=sample_weight)
        else:
            numeric = [name for name in features if name not in CATEGORIES and name != "distance"]
            preprocess = ColumnTransformer([
                ("mileage", SplineTransformer(n_knots=7, include_bias=False), ["distance"]),
                ("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORIES),
                ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
            ])
            self.estimator = make_pipeline(preprocess, HuberRegressor(epsilon=1.5, alpha=1, max_iter=1200))
            self.estimator.fit(features, target, huberregressor__sample_weight=sample_weight)

    def predict(self, loads: pd.DataFrame) -> np.ndarray:
        features = make_features(loads, self.coordinates, self.config)
        predicted_rate_per_mile = np.maximum(self.estimator.predict(features), 0.01)
        return predicted_rate_per_mile * loads["distance"].to_numpy()


def scores(actual: pd.Series, prediction: np.ndarray) -> dict:
    errors = prediction - actual.to_numpy()
    return {
        "rows": len(actual),
        "mae": float(np.abs(errors).mean()),
        "rmse": float(np.sqrt(np.square(errors).mean())),
        "bias": float(errors.mean()),
        "wape": float(np.abs(errors).sum() / actual.sum()),
    }


def monthly_split(train: pd.DataFrame, month: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    start = pd.Timestamp(month)
    end = start + pd.offsets.MonthBegin()
    dates = train["date"]
    return train.loc[dates < start], train.loc[(dates >= start) & (dates < end)]


def unseen_city_mask(fit: pd.DataFrame, loads: pd.DataFrame) -> pd.Series:
    known_cities = set(fit["pickup"]) | set(fit["delivery"])
    return ~loads["pickup"].isin(known_cities) | ~loads["delivery"].isin(known_cities)


def unseen_city_split(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    fit, holdout = monthly_split(train, DEVELOPMENT_MONTHS[-1])
    known_cities = sorted(set(fit["pickup"]) | set(fit["delivery"]))
    cities = sorted(np.random.default_rng(42).choice(known_cities, size=8, replace=False).tolist())
    fit = fit.loc[~(fit["pickup"].isin(cities) | fit["delivery"].isin(cities))]
    holdout = holdout.loc[holdout["pickup"].isin(cities) | holdout["delivery"].isin(cities)]
    return fit, holdout, cities


def evaluate(train: pd.DataFrame) -> dict:
    development = {}
    development_fit_rows = {}
    for month in DEVELOPMENT_MONTHS:
        fit, holdout = monthly_split(train, month)
        development_fit_rows[month] = len(fit)
        result = {"baseline": scores(holdout[TARGET], MileageBaseline(fit).predict(holdout))}
        for name, config in CONFIGS.items():
            result[name] = scores(holdout[TARGET], FreightModel(config, fit).predict(holdout))
            print(f"{month} {name} MAE: ${result[name]['mae']:.2f}", flush=True)
        development[month] = result

    def development_mae(name: str) -> float:
        rows = [result[name] for result in development.values()]
        return sum(row["mae"] * row["rows"] for row in rows) / sum(row["rows"] for row in rows)

    best_core = min(CORE_MODELS, key=development_mae)
    candidates = [name for name in CONFIGS if name != "catboost_quote"]
    # The quote signal changed direction across months. Require a gain in both folds.
    if all(row["catboost_quote"]["mae"] < row["catboost_market"]["mae"] for row in development.values()):
        candidates.append("catboost_quote")
    selected = min(candidates, key=development_mae)
    names = list(dict.fromkeys([selected, best_core]))

    fit, holdout = monthly_split(train, HOLDOUT_MONTH)
    october_fit_rows = len(fit)
    october = {"baseline": scores(holdout[TARGET], MileageBaseline(fit).predict(holdout))}
    for name in names:
        october[name] = scores(holdout[TARGET], FreightModel(CONFIGS[name], fit).predict(holdout))
    print(f"{HOLDOUT_MONTH} MAE: " + ", ".join(f"{name}=${row['mae']:.2f}" for name, row in october.items()), flush=True)

    fit, holdout, withheld = unseen_city_split(train)
    unseen = {"baseline": scores(holdout[TARGET], MileageBaseline(fit).predict(holdout))}
    unseen[selected] = scores(holdout[TARGET], FreightModel(CONFIGS[selected], fit).predict(holdout))
    print(f"Unseen-city September MAE: baseline=${unseen['baseline']['mae']:.2f}, "
          f"{selected}=${unseen[selected]['mae']:.2f}", flush=True)
    return {
        "development": development,
        "development_fit_rows": development_fit_rows,
        "holdout": {"month": HOLDOUT_MONTH, "fit_rows": october_fit_rows, "models": october},
        "unseen_city": {"fit_rows": len(fit), "withheld": withheld, "models": unseen},
        "selected": selected,
        "december_model": best_core,
    }


def write_predictions(data_dir: Path, output_dir: Path) -> None:
    train = read_loads(data_dir / "train-test.csv")
    final = read_loads(data_dir / "validation.csv")
    template = read_input_csv(data_dir / "validation-predictions-template.csv")
    december = read_loads(data_dir / "december-chart-inputs.csv")

    final_ids = pd.Index(final["load_id"])
    template_ids = pd.Index(template["load_id"])
    if (
        not final_ids.is_unique or not template_ids.is_unique or final_ids.hasnans or template_ids.hasnans
        or set(template_ids) != set(final_ids)
    ):
        raise ValueError("Validation inputs and template must have the same unique load IDs")

    metrics = evaluate(train)
    models = {
        name: FreightModel(CONFIGS[name], train)
        for name in dict.fromkeys([metrics["selected"], metrics["december_model"]])
    }
    predictions = pd.Series(models[metrics["selected"]].predict(final), index=final_ids)
    template["predicted_rate"] = template["load_id"].map(predictions)
    december["predicted_rate"] = models[metrics["december_model"]].predict(december)

    metrics["data"] = {
        "train_rows": len(train),
        "final_rows": len(final),
        "train_missing_weight": int(train["weight"].isna().sum()),
        "train_nonpositive_weight": int(train["weight"].le(0).sum()),
        "train_missing_market": int(train["market_index"].isna().sum()),
        "final_missing_weight": int(final["weight"].isna().sum()),
        "final_nonpositive_weight": int(final["weight"].le(0).sum()),
        "final_missing_market": int(final["market_index"].isna().sum()),
        "final_unseen_city_rows": int(unseen_city_mask(train, final).sum()),
        "december_rows": len(december),
        "december_min": float(december["predicted_rate"].min()),
        "december_max": float(december["predicted_rate"].max()),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    template.to_csv(output_dir / "validation_predictions.csv", index=False, float_format="%.2f")
    december.to_csv(output_dir / "december_predictions.csv", index=False, float_format="%.2f", date_format="%Y-%m-%d")
    (output_dir / "validation_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote predictions and validation metrics to {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    args = parser.parse_args()
    write_predictions(args.data_dir, args.output_dir)


if __name__ == "__main__":
    main()

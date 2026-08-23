"""
Leakage-safe, reproducible well-candidate classification demo.

This public portfolio version uses synthetic data that mirrors the feature
schema described in the thesis. It does not contain production data.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover
    XGBClassifier = None


FEATURES = [
    "reservoir_pressure_mpa",
    "water_cut_percent",
    "gas_rate_th_m3_day",
    "temperature_c",
    "previous_repairs",
    "complications",
    "previous_gtm",
]
CATEGORICAL_FEATURES = ["complications", "previous_gtm"]
NUMERICAL_FEATURES = [c for c in FEATURES if c not in CATEGORICAL_FEATURES]
TARGET = "predicted_candidate"


@dataclass
class EvaluationResult:
    metrics: pd.DataFrame
    models: Dict[str, Pipeline]
    best_model_name: str


def make_synthetic_well_data(n: int = 300, seed: int = 42) -> pd.DataFrame:
    """Create a synthetic benchmark with the thesis feature schema."""
    rng = np.random.default_rng(seed)

    complications_values = np.array(["Коррозия", "АСПО", "Обводнение", "Нет"])
    gtm_values = np.array(["КРС", "ГРП", "Кислотная обработка", "Нет"])

    reservoir = rng.normal(22, 5, n).clip(10, 35)
    water_cut = rng.normal(30, 18, n).clip(2, 90)
    gas_rate = rng.normal(95, 28, n).clip(20, 180)
    temperature = rng.normal(70, 18, n).clip(25, 125)
    previous_repairs = rng.poisson(1.5, n).clip(0, 7)
    complications = rng.choice(complications_values, n, p=[0.25, 0.2, 0.25, 0.3])
    previous_gtm = rng.choice(gtm_values, n, p=[0.25, 0.2, 0.25, 0.3])

    # Synthetic target only; deliberately not claimed to represent real wells.
    score = (
        0.18 * (reservoir - 20)
        + 0.025 * (gas_rate - 80)
        - 0.028 * (water_cut - 25)
        - 0.11 * previous_repairs
        - 0.012 * np.maximum(temperature - 80, 0)
        + 0.35 * (complications == "Нет")
        + 0.25 * (previous_gtm == "КРС")
        + rng.normal(0, 0.9, n)
    )
    probability = 1 / (1 + np.exp(-score))
    target = (probability >= np.quantile(probability, 0.55)).astype(int)

    return pd.DataFrame(
        {
            "well_id": [f"WELL-{1000+i}" for i in range(n)],
            "reservoir_pressure_mpa": reservoir.round(2),
            "water_cut_percent": water_cut.round(2),
            "gas_rate_th_m3_day": gas_rate.round(2),
            "temperature_c": temperature.round(2),
            "previous_repairs": previous_repairs,
            "complications": complications,
            "previous_gtm": previous_gtm,
            TARGET: target,
        }
    )


def _preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
            ("num", StandardScaler(), NUMERICAL_FEATURES),
        ]
    )


def build_models(seed: int = 42, pos_weight: float = 1.0) -> Dict[str, Pipeline]:
    """Return the five classification pipelines used in the thesis."""
    models: Dict[str, object] = {
        "Logistic Regression": LogisticRegression(
            random_state=seed, solver="liblinear", class_weight="balanced"
        ),
        "Decision Tree": DecisionTreeClassifier(
            random_state=seed, class_weight="balanced"
        ),
        "Random Forest": RandomForestClassifier(
            random_state=seed, class_weight="balanced", n_estimators=300
        ),
        "SVM": SVC(
            random_state=seed, probability=True, class_weight="balanced"
        ),
    }

    if XGBClassifier is not None:
        models["XGBoost"] = XGBClassifier(
            random_state=seed,
            eval_metric="logloss",
            scale_pos_weight=pos_weight,
        )

    return {
        name: Pipeline([("preprocess", _preprocessor()), ("model", model)])
        for name, model in models.items()
    }


def train_and_evaluate(
    train_df: pd.DataFrame,
    test_size: float = 0.2,
    seed: int = 42,
) -> EvaluationResult:
    """Train all candidate models and select by validation F1."""
    from sklearn.model_selection import train_test_split

    X = train_df[FEATURES]
    y = train_df[TARGET]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    pos_count = max(int((y_train == 1).sum()), 1)
    neg_count = max(int((y_train == 0).sum()), 1)
    pos_weight = neg_count / pos_count

    models = build_models(seed=seed, pos_weight=pos_weight)
    rows = []

    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        pred = pipeline.predict(X_val)
        proba = pipeline.predict_proba(X_val)[:, 1]

        rows.append(
            {
                "Model": name,
                "Accuracy": accuracy_score(y_val, pred),
                "Precision": precision_score(y_val, pred, zero_division=0),
                "Recall": recall_score(y_val, pred, zero_division=0),
                "F1-score": f1_score(y_val, pred, zero_division=0),
                "ROC-AUC": roc_auc_score(y_val, proba),
            }
        )

    metrics = pd.DataFrame(rows).sort_values("F1-score", ascending=False).reset_index(drop=True)
    best_name = str(metrics.iloc[0]["Model"])
    return EvaluationResult(metrics=metrics, models=models, best_model_name=best_name)


def score_wells(model: Pipeline, wells_df: pd.DataFrame) -> pd.DataFrame:
    """Score wells with probability, class and well ID."""
    X = wells_df[FEATURES]
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)

    result = pd.DataFrame(
        {
            "well_id": wells_df["well_id"].values,
            "probability": proba,
            "predicted_candidate": pred,
        }
    )
    return result.sort_values("probability", ascending=False).reset_index(drop=True)

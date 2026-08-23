import pandas as pd

from src.well_candidate_classification import (
    FEATURES,
    TARGET,
    make_synthetic_well_data,
    train_and_evaluate,
    score_wells,
)


def test_synthetic_schema():
    df = make_synthetic_well_data(50, seed=1)
    assert set(FEATURES + [TARGET, "well_id"]).issubset(df.columns)
    assert len(df) == 50


def test_training_returns_metrics_and_models():
    df = make_synthetic_well_data(180, seed=42)
    result = train_and_evaluate(df)
    assert not result.metrics.empty
    assert result.best_model_name in result.models
    assert {"Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"}.issubset(
        result.metrics.columns
    )


def test_scoring_returns_ranked_probabilities():
    df = make_synthetic_well_data(120, seed=42)
    result = train_and_evaluate(df)
    scores = score_wells(result.models[result.best_model_name], df.head(20))
    assert list(scores.columns) == ["well_id", "probability", "predicted_candidate"]
    assert scores["probability"].between(0, 1).all()
    assert scores["probability"].is_monotonic_decreasing

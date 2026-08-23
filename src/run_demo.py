from pathlib import Path
from well_candidate_classification import make_synthetic_well_data, train_and_evaluate, score_wells

if __name__ == "__main__":
    data = make_synthetic_well_data(n=300, seed=42)
    result = train_and_evaluate(data)

    print("\nModel comparison:")
    print(result.metrics.round(3).to_string(index=False))
    print(f"\nBest model by F1-score: {result.best_model_name}")

    scores = score_wells(result.models[result.best_model_name], data)
    out = Path("data/sample/synthetic_candidate_scores.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(out, index=False)
    print(f"\nSaved synthetic scores to: {out}")
    print(scores.head(10).round(3).to_string(index=False))

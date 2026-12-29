"""Reproducible training-only CV and simple baseline comparison."""
import json
from pathlib import Path
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import train_test_split, KFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer
from features import INPUT_COLUMNS, build_features

ROOT = Path(__file__).resolve().parent

def compare_models(x, y):
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    models = {
        "mean_baseline": DummyRegressor(strategy="mean"),
        "gradient_boosting": GradientBoostingRegressor(random_state=42),
        "random_forest": RandomForestRegressor(n_estimators=100, random_state=42),
    }
    report = {}
    for name, model in models.items():
        pipeline = make_pipeline(FunctionTransformer(build_features, validate=False), model)
        scores = cross_validate(pipeline, x, y, cv=cv,
            scoring={"r2": "r2", "mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error"})
        report[name] = {"r2_mean": float(scores["test_r2"].mean()),
                        "mae_mean": float(-scores["test_mae"].mean()),
                        "rmse_mean": float(-scores["test_rmse"].mean()),
                        "rmse_std": float(scores["test_rmse"].std())}
    return report

if __name__ == "__main__":
    data = pd.read_csv(ROOT / "DATABASE" / "Student_performance_data _.csv")
    train_x, _, train_y, _ = train_test_split(data[INPUT_COLUMNS], data["GPA"], test_size=0.2, random_state=42)
    print(json.dumps({"scope": "5-fold CV on original 80% training split; held-out rows untouched",
                      "models": compare_models(train_x, train_y)}, indent=2, allow_nan=False))

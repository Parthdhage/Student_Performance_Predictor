"""Train on the bundled data and write an honest held-out evaluation."""
import json
from pathlib import Path
import joblib
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from features import build_features, INPUT_COLUMNS

ROOT = Path(__file__).resolve().parent

def train():
    data = pd.read_csv(ROOT / 'DATABASE' / 'Student_performance_data _.csv')
    train_x, test_x, train_y, test_y = train_test_split(
        data[INPUT_COLUMNS], data['GPA'], test_size=0.2, random_state=42)
    results = {}
    # Keep Gradient Boosting as the serving model; the test set is only used for reporting.
    for name, estimator in [
        ('random_forest', RandomForestRegressor(n_estimators=100, random_state=42)),
        ('gradient_boosting', GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)),
    ]:
        pipeline = Pipeline([
            ('features', FunctionTransformer(build_features, validate=False)),
            ('scale', StandardScaler()),
            ('regressor', estimator),
        ])
        pipeline.fit(train_x, train_y)
        predictions = pipeline.predict(test_x)
        mse = float(mean_squared_error(test_y, predictions))
        results[name] = {'r2': float(r2_score(test_y, predictions)), 'mse': mse, 'rmse': mse ** 0.5}
        if name == 'gradient_boosting': joblib.dump(pipeline, ROOT / 'student_model.joblib')
    report = {'target': 'Original GPA on the dataset 0–4 scale', 'rows': len(data),
              'train_rows': len(train_x), 'test_rows': len(test_x), 'random_state': 42,
              'scikit_learn': sklearn.__version__, 'models': results,
              'limits': 'One random split of the bundled dataset. No external-school validation or causal conclusions.'}
    (ROOT / 'evaluation.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))

if __name__ == '__main__': train()

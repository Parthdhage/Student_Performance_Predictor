import sys
from pathlib import Path
import joblib
import pandas as pd
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import app, validate_input
from features import build_features

VALID = {'StudyTimeWeekly': 10, 'Absences': 3, 'Tutoring': 'Yes', 'Extracurricular': 'No', 'Volunteering': 'No'}

def test_absences_have_the_same_unit_at_training_and_serving():
    frame = validate_input(VALID)
    assert build_features(frame).iloc[0]['StudyTimeAbsences'] == 30
    model = joblib.load(Path(__file__).resolve().parents[1] / 'student_model.joblib')
    expected = model.predict(frame)[0]
    response = app.test_client().post('/predict', json=VALID)
    assert response.status_code == 200
    assert response.json['predicted_gpa'] == round(float(expected), 2)
    assert response.json['scale'] == '0–4'

@pytest.mark.parametrize('patch', [{'StudyTimeWeekly': -1}, {'StudyTimeWeekly': 'ten'}, {'Absences': 3.5}, {'Absences': 100}, {'Tutoring': 'maybe'}])
def test_bad_input_returns_400(patch):
    assert app.test_client().post('/predict', json={**VALID, **patch}).status_code == 400

def test_missing_json_is_not_a_prediction():
    client = app.test_client()
    assert client.post('/predict', json={}).status_code == 400
    assert client.post('/predict', data='invalid', content_type='application/json').status_code == 400

def test_form_posts_to_this_server():
    assert b"fetch('/predict'" in app.test_client().get('/').data


def test_comparison_uses_same_model_and_validates_both_profiles():
    client = app.test_client()
    scenario = {**VALID, 'Absences': 1}
    response = client.post('/compare', json={'baseline': VALID, 'scenario': scenario})
    assert response.status_code == 200
    baseline = client.post('/predict', json=VALID).json['predicted_gpa']
    alternative = client.post('/predict', json=scenario).json['predicted_gpa']
    assert response.json['baseline'] == baseline
    assert response.json['scenario'] == alternative
    assert response.json['delta'] == round(alternative - baseline, 2)
    assert client.post('/compare', json={'baseline': VALID, 'scenario': {}}).status_code == 400

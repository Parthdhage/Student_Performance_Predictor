from pathlib import Path
import math
import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request
from features import INPUT_COLUMNS

ROOT = Path(__file__).resolve().parent

def validate_input(data):
    if not isinstance(data, dict): raise ValueError('Send a JSON object with all five fields.')
    if set(data) != set(INPUT_COLUMNS): raise ValueError('Required fields: ' + ', '.join(INPUT_COLUMNS))
    values = {}
    for key in ('StudyTimeWeekly', 'Absences'):
        value = data[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(key + ' must be a finite number.')
        values[key] = value
    if not 0 <= values['StudyTimeWeekly'] <= 20: raise ValueError('Study time must be between 0 and 20 hours per week (the training range).')
    if not 0 <= values['Absences'] <= 30 or values['Absences'] != int(values['Absences']):
        raise ValueError('Absences must be a whole number of days between 0 and 30.')
    for key in ('Tutoring', 'Extracurricular', 'Volunteering'):
        if data[key] not in ('Yes', 'No'): raise ValueError(key + ' must be Yes or No.')
        values[key] = int(data[key] == 'Yes')
    return pd.DataFrame([values], columns=INPUT_COLUMNS)

def create_app(model=None):
    app = Flask(__name__)
    app.config['MAX_CONTENT_LENGTH'] = 16 * 1024
    if model is None: model = joblib.load(ROOT / 'student_model.joblib')

    @app.get('/')
    def home(): return render_template('index.html')

    @app.post('/predict')
    def predict():
        try: inputs = validate_input(request.get_json(silent=True))
        except ValueError as error: return jsonify(error=str(error)), 400
        predicted = float(model.predict(inputs)[0])
        return jsonify(predicted_gpa=round(predicted, 2), scale='0–4',
                       note='Dataset-based estimate, not an academic assessment.')
    @app.post('/compare')
    def compare():
        payload = request.get_json(silent=True)
        try:
            if not isinstance(payload, dict) or set(payload) != {'baseline', 'scenario'}:
                raise ValueError('Supply baseline and scenario profiles.')
            base = validate_input(payload['baseline'])
            scenario = validate_input(payload['scenario'])
        except ValueError as error:
            return jsonify(error=str(error)), 400
        values = model.predict(pd.concat([base, scenario], ignore_index=True))
        before, after = (round(float(value), 2) for value in values)
        return jsonify(baseline=before, scenario=after, delta=round(after-before, 2),
                       note='Model comparison, not a causal estimate or academic assessment.')
    return app

app = create_app()
if __name__ == '__main__': app.run(host='127.0.0.1', port=5000)

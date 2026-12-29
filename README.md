# Student Performance Predictor

A small regression demo that estimates GPA from study time, absence days, tutoring and two activity indicators. Flask serves a form and a JSON prediction endpoint. The current model predicts the bundled dataset's original **0–4 GPA**; it does not rescale it to 1–10.

## Run

Use Python 3.10 or 3.11 from this repository directory:

```sh
python -m venv .venv
# Activate .venv using your shell's normal command.
python -m pip install -r requirements-dev.txt
python app.py
```

Open http://127.0.0.1:5000. The form posts to this Flask server, so no external Render service is needed. The tracked model is ready to use; only load model files from sources you trust.

## Train and test

```sh
python train.py
python -m pytest -q
```

Training reads `DATABASE/Student_performance_data _.csv`, uses an 80/20 split with seed 42, compares Random Forest and Gradient Boosting, and saves the Gradient Boosting pipeline as `student_model.joblib`. `evaluation.json` records the actual held-out results and package version. Both training and inference call the same `build_features` transformation inside that pipeline. StandardScaler is retained for consistency with the original experiment; tree models do not require scaling.

## Inputs and limitations

Study time is 0–20 hours per week and absences are whole days from 0–30, close to the bundled training ranges. The activity fields accept Yes or No. This is a dataset exercise: it does not show that changing one activity causes a GPA change, and it has not been validated at another school. A random held-out split is not independent real-world validation. The original notebook is marked as historical because it used a different target scale.

Dataset provenance is not established in the original repository; do not claim original data collection or redistribute it under a newly invented license. Verify its upstream source and terms before broader reuse.

See [change notes](docs/CHANGES.md) for a walkthrough of the fix.

## Model comparison without touching the held-out test set

Run `python evaluate_cv.py` to compare five-fold training-only CV R², MAE and RMSE (including variability) against a mean-GPA baseline. This script does not change the deployed model or the committed held-out evaluation. The results are not external-school validation or individual prediction intervals.

## Vercel deployment

Import this repository as a Flask project on Vercel. The deployed app uses the committed trusted model artifacts and local templates; training datasets and notebooks are excluded from the function bundle. No database or API key is required. Inference is a learning demo and must not be used for real-world assessments.

## Showcase interface

GradeLab includes synthetic presets, synchronized range controls, live model output, held-out evaluation and a one-input `/compare` endpoint. A scenario difference is explicitly a model response, not a causal or individual academic claim.

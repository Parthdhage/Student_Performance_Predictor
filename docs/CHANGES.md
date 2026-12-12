# Changes and explanation

The main bug was a unit mismatch. Training multiplied study hours by absence **count**, but the web app multiplied hours by a percentage. A student with 10 hours and 3 absences could become 30 in one path and 500 in the other.

The current `features.py` uses absence days throughout. A scikit-learn Pipeline stores feature building, scaling and the regressor together. `train.py` fits it only on the training split and reports held-out results in `evaluation.json`. The API loads that whole pipeline and supplies the same raw fields.

The original GPA is now used directly on its 0–4 scale. Old 1–10 notebook metrics are historical and should not be quoted as current serving results. Requirements now contain direct runtime dependencies; the form uses `/predict`, and invalid/missing input returns 400 instead of an invented default prediction.

To explain it: run the tests, show the 10-hours/3-days interaction test, run `train.py`, then point to the train/test row counts and metrics in `evaluation.json`. Say that these numbers describe one split of this dataset, not real-world student assessment. This cleanup used coding-assistant help; understand the pipeline before describing it in an interview.

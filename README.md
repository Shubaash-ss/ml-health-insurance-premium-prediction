# Health Insurance Premium Predictor

A regression-based ML app that predicts an annual health insurance premium from applicant demographics, lifestyle and medical history. It uses two separate models, one for applicants aged 25 or under and one for applicants over 25.

**Live demo:** https://ml-health-insurance-premium-prediction-ss.streamlit.app

<!-- TODO: add a screenshot of the app here, e.g. ![App screenshot](assets/app.png) -->

## About and attribution

This project is based on the Codebasics machine learning course project and the instructor's repository [codebasics/ml-project-premium-prediction](https://github.com/codebasics/ml-project-premium-prediction), licensed under Apache 2.0. The model training, the Streamlit app code and the trained artifacts come from the course.

My changes:
- Relaxed the exact dependency pins in `requirements.txt` (for example pandas and Streamlit were raised) so the app installs on Python 3.12 on Streamlit Community Cloud.
- Deployed the app on Streamlit Community Cloud.
- Wrote this documentation.

<!-- TODO: add any further changes you really made (input validation, constants, tests), then keep this list accurate. -->

## What it does

- Collects 12 applicant inputs through a Streamlit form: age, dependants, income, genetical risk, insurance plan, employment status, gender, marital status, BMI category, smoking status, region and medical history.
- Converts medical history into a normalised risk score weighted by condition severity.
- Encodes categorical fields and scales numeric fields with a pre-fitted `MinMaxScaler` for each age group.
- Routes the prediction to one of two trained models by age (25 or under, or over 25).
- Returns the predicted premium in the UI.

## How the risk score works

Each condition has a severity weight, summed for combined conditions:

| Condition | Weight |
|---|---|
| Heart disease | 8 |
| Diabetes | 6 |
| High blood pressure | 6 |
| Thyroid | 5 |
| No disease | 0 |

The total is divided by 14 (the largest possible total, heart disease 8 + 6) to give a score from 0 to 1.

## Models

| Segment | Algorithm | Result in the course training notebooks |
|---|---|---|
| Age 25 or under | Linear Regression | R² 0.989 (test set) |
| Age over 25 | XGBoost, tuned with RandomizedSearchCV | R² 0.997 (3-fold cross-validation) |

A single model trained on all ages had a test R² of 0.93, with about 30% of predictions more than 10% away from the actual premium. After splitting at age 25 and adding the genetical-risk feature, extreme errors fell to about 2% for the younger group and 0.3% for the older group. The split and the new feature were introduced in sequence, so these results show their combined effect.

These figures come from the course training notebooks, not from a rerun of mine.

<!-- TODO: if you rerun the notebooks yourself, replace the last sentence with "Reproduced by rerunning the training notebooks (see notebooks/)". -->

## Limitations

- Genetical risk has no effect on predictions for applicants over 25, because the older-segment training data uses a constant placeholder for it.
- The income input allows up to 200 lakhs, but training data was capped at 100 lakhs.
- The medical-history severity weights are hand-set heuristics.
- A 25-year-old and a 26-year-old with identical profiles use different models, so their premiums can differ noticeably.
- The age threshold is hard-coded in two places in `prediction_helper.py`.
- An empty employment-status option is silently treated as the baseline (Freelancer), and an unrecognised medical-history term scores 0.
- The scaler was fitted before `income_level` was dropped, so the app supplies an empty placeholder column.
- Only R² is reported. MAE and RMSE are not.

## Tech stack

Python · pandas · scikit-learn · XGBoost · joblib · Streamlit

## Project structure

```
├── artifacts/              # Trained models and scalers (young / rest)
├── main.py                 # Streamlit UI
├── prediction_helper.py    # Risk scoring, preprocessing, routing and prediction
├── requirements.txt
├── LICENSE                 # Apache License 2.0 (from the source repository)
└── README.md
```

## Run locally

```bash
pip install -r requirements.txt
streamlit run main.py
```

## License

Apache License 2.0, as in the source repository. See `LICENSE`. The source files carry the original course attribution comment; modifications are listed above.

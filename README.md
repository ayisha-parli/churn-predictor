# NayePankh Volunteer & Donor Retention Predictor

A machine learning project built for NayePankh Foundation's Machine Learning Internship task (Option 2).

## The Problem

NayePankh Foundation runs almost entirely on volunteers and donors — people who show up for a food drive, donate once during a campaign, or sign up after seeing a post on Instagram. The hard part for any youth-led NGO isn't getting that first contribution, it's keeping people engaged afterward. A volunteer who participates once and never returns, or a donor who gives once and disappears, represents lost long-term impact and wasted outreach effort.

This project builds a **churn prediction model**: given someone's engagement history (donations, volunteering hours, campaign participation, email engagement, recency of activity), predict whether they're likely to disengage. The goal is to give the team an early-warning signal so they can re-engage at-risk volunteers/donors with a personal message or invite, instead of losing them silently.

## Dataset

Since real organizational data wasn't available for this task, I generated a synthetic dataset of 800 volunteer/donor records (`data/generate_data.py`) with realistic features:

- Demographics: age, region, signup channel (Instagram, Referral, Campus Drive, etc.), role (Donor / Volunteer / Both)
- Engagement: months active, campaigns participated, volunteer hours, donation count & amount, email open rate, days since last activity
- Target: `churned` (1 = disengaged, 0 = still active)

The churn label isn't random — it's generated from a weighted combination of the engagement features (recency of activity and campaign participation matter most), passed through a logistic function with some noise. This mirrors real life: engagement explains most, but not all, of why someone leaves.

## Approach

`src/train_models.py` does the full pipeline:

1. Preprocesses the data (standard scaling for numeric features, one-hot encoding for categorical ones)
2. Trains three classifiers: Logistic Regression, Random Forest, and Gradient Boosting
3. Evaluates each on a held-out test set (Accuracy, Precision, Recall, F1, ROC-AUC)
4. Picks the best model by ROC-AUC and generates visualizations

## Results

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | **0.70** | **0.70** | **0.72** | **0.71** | **0.74** |
| Random Forest | 0.65 | 0.65 | 0.68 | 0.66 | 0.72 |
| Gradient Boosting | 0.64 | 0.65 | 0.63 | 0.64 | 0.70 |

Logistic Regression came out on top here — a good reminder that simpler models can beat more complex ones, especially on a moderately-sized dataset with mostly linear relationships between engagement and churn.

![ROC Curves](outputs/roc_curves.png)

![Confusion Matrix](outputs/confusion_matrix.png)

### What drives churn?

![Feature Importance](outputs/feature_importance.png)

Recency of activity (`last_activity_days_ago`) and the number of campaigns someone has participated in are the two strongest predictors — which lines up with intuition: people who've gone quiet recently, or who never got involved in multiple campaigns, are the most likely to drift away entirely.

![Churn by Region](outputs/churn_by_region.png)

Churn also varies by region, which suggests local outreach teams could use this kind of breakdown to prioritize where to focus re-engagement efforts.

## How This Could Actually Help NayePankh

If built on real data, this model could power a simple weekly report: "these 20 volunteers/donors are at high risk of disengaging — here's who to reach out to personally this week." Combined with the website (which currently has no login/dashboard for volunteers), this could eventually plug into a volunteer portal that nudges people back in before they fully drop off, rather than finding out months later that engagement has quietly declined.

## How to Run

```bash
pip install -r requirements.txt
cd data && python generate_data.py
cd ../src && python train_models.py
```

Outputs (comparison table + 4 charts) are written to `outputs/`.

## Project Structure

```
nayepankh-ml-project/
├── data/
│   ├── generate_data.py       # synthetic dataset generator
│   └── volunteers_donors.csv  # generated dataset
├── src/
│   └── train_models.py        # preprocessing, training, evaluation, plots
├── outputs/
│   ├── model_comparison.csv
│   ├── roc_curves.png
│   ├── confusion_matrix.png
│   ├── feature_importance.png
│   └── churn_by_region.png
├── requirements.txt
└── README.md
```

## Possible Next Steps

- Replace synthetic data with real (anonymized) engagement data once available
- Try hyperparameter tuning (GridSearchCV) on the Random Forest / Gradient Boosting models
- Wrap the best model in a small Streamlit app so non-technical team members can check risk scores directly
- Retrain periodically as new engagement data comes in, and track model drift over time

---
*Built as part of the NayePankh Foundation Machine Learning Internship selection task.*

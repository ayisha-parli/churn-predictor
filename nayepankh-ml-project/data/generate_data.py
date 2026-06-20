"""
generate_data.py
-----------------
Generates a synthetic but realistic dataset simulating volunteer/donor
engagement records for an NGO like NayePankh Foundation.

Since real organizational data isn't available for this internship task,
this script builds a plausible dataset with realistic relationships between
features and the target (churn), so the downstream ML models have genuine
signal to learn from rather than pure noise.

Run: python generate_data.py
Output: ../data/volunteers_donors.csv (relative to src/, or data/volunteers_donors.csv if run from data/)
"""

import numpy as np
import pandas as pd

np.random.seed(42)

N = 800  # number of volunteer/donor records

regions = ["Kanpur", "Lucknow", "Delhi NCR", "Mumbai", "Bengaluru", "Other"]
channels = ["Instagram", "Facebook", "Referral", "Campus Drive", "Website", "WhatsApp"]
roles = ["Donor", "Volunteer", "Donor+Volunteer"]

region = np.random.choice(regions, N, p=[0.25, 0.15, 0.2, 0.15, 0.15, 0.1])
signup_channel = np.random.choice(channels, N)
role = np.random.choice(roles, N, p=[0.4, 0.35, 0.25])

age = np.random.randint(17, 45, N)
months_active = np.random.randint(1, 36, N)

# Engagement-related features
campaigns_participated = np.random.poisson(lam=3, size=N)
campaigns_participated = np.clip(campaigns_participated, 0, 15)

volunteer_hours = np.where(
    role == "Donor",
    np.random.poisson(0.5, N),
    np.random.poisson(12, N)
)

donation_count = np.where(
    role == "Volunteer",
    np.random.poisson(0.5, N),
    np.random.poisson(4, N)
)
avg_donation_amount = np.round(np.random.gamma(shape=2.0, scale=400, size=N), 2)
total_donation_amount = np.round(donation_count * avg_donation_amount * np.random.uniform(0.8, 1.2, N), 2)

email_open_rate = np.clip(np.random.beta(2, 2, N), 0, 1)
last_activity_days_ago = np.random.exponential(scale=45, size=N).astype(int)
last_activity_days_ago = np.clip(last_activity_days_ago, 0, 365)


def z(x):
    """Standardize a feature to mean 0, std 1 for combining on a common scale."""
    return (x - x.mean()) / (x.std() + 1e-9)


# Composite engagement signal built from standardized features. Weights reflect
# a plausible real-world intuition: recent activity and consistent participation
# matter most for whether someone sticks around.
engagement_z = (
    0.30 * z(campaigns_participated)
    + 0.25 * z(volunteer_hours)
    + 0.20 * z(donation_count)
    + 0.15 * z(email_open_rate)
    - 0.35 * z(last_activity_days_ago)
)

# Logistic transform: strong, learnable relationship between engagement and churn,
# with a noise term so the problem isn't trivially separable (mirrors real life,
# where engagement explains most but not all of why someone leaves).
noise = np.random.normal(0, 0.45, N)
churn_logit = -2.6 * engagement_z + noise
churn_prob = 1 / (1 + np.exp(-churn_logit))
churned = np.random.binomial(1, churn_prob)

df = pd.DataFrame({
    "age": age,
    "region": region,
    "signup_channel": signup_channel,
    "role": role,
    "months_active": months_active,
    "campaigns_participated": campaigns_participated,
    "volunteer_hours": volunteer_hours,
    "donation_count": donation_count,
    "avg_donation_amount": avg_donation_amount,
    "total_donation_amount": total_donation_amount,
    "email_open_rate": np.round(email_open_rate, 3),
    "last_activity_days_ago": last_activity_days_ago,
    "churned": churned,
})

df.to_csv("volunteers_donors.csv", index=False)
print(f"Generated {len(df)} records -> volunteers_donors.csv")
print(f"Churn rate: {df['churned'].mean():.2%}")

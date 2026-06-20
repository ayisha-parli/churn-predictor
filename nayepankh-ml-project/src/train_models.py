"""
train_models.py
----------------
Loads the volunteer/donor dataset, trains three classification models to
predict churn (whether someone stops engaging with NayePankh Foundation),
compares their performance, and saves evaluation visualizations.

Run: python train_models.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix
)

sns.set_style("whitegrid")
OUT = "../outputs"

# ---------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------
df = pd.read_csv("../data/volunteers_donors.csv")

target = "churned"
categorical_cols = ["region", "signup_channel", "role"]
numeric_cols = [c for c in df.columns if c not in categorical_cols + [target]]

X = df[categorical_cols + numeric_cols]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# ---------------------------------------------------------------
# 2. Preprocessing pipeline
# ---------------------------------------------------------------
preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numeric_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
])

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
}

results = []
roc_data = {}
fitted_pipelines = {}

# ---------------------------------------------------------------
# 3. Train + evaluate each model
# ---------------------------------------------------------------
for name, model in models.items():
    pipe = Pipeline([("prep", preprocessor), ("model", model)])
    pipe.fit(X_train, y_train)
    fitted_pipelines[name] = pipe

    preds = pipe.predict(X_test)
    probs = pipe.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds)
    rec = recall_score(y_test, preds)
    f1 = f1_score(y_test, preds)
    auc = roc_auc_score(y_test, probs)

    results.append({
        "Model": name, "Accuracy": acc, "Precision": prec,
        "Recall": rec, "F1 Score": f1, "ROC-AUC": auc
    })

    fpr, tpr, _ = roc_curve(y_test, probs)
    roc_data[name] = (fpr, tpr, auc)

results_df = pd.DataFrame(results).sort_values("ROC-AUC", ascending=False)
results_df.to_csv(f"{OUT}/model_comparison.csv", index=False)
print("\n=== Model Comparison ===")
print(results_df.to_string(index=False))

best_model_name = results_df.iloc[0]["Model"]
print(f"\nBest model by ROC-AUC: {best_model_name}")

# ---------------------------------------------------------------
# 4. Visualization: ROC curves for all models
# ---------------------------------------------------------------
plt.figure(figsize=(7, 6))
for name, (fpr, tpr, auc) in roc_data.items():
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})", linewidth=2)
plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random guess")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison: Predicting Volunteer/Donor Churn")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(f"{OUT}/roc_curves.png", dpi=150)
plt.close()

# ---------------------------------------------------------------
# 5. Visualization: Confusion matrix for best model
# ---------------------------------------------------------------
best_pipe = fitted_pipelines[best_model_name]
best_preds = best_pipe.predict(X_test)
cm = confusion_matrix(y_test, best_preds)

plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Stayed", "Churned"], yticklabels=["Stayed", "Churned"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title(f"Confusion Matrix — {best_model_name}")
plt.tight_layout()
plt.savefig(f"{OUT}/confusion_matrix.png", dpi=150)
plt.close()

# ---------------------------------------------------------------
# 6. Visualization: Feature importance (Random Forest)
# ---------------------------------------------------------------
rf_pipe = fitted_pipelines["Random Forest"]
ohe = rf_pipe.named_steps["prep"].named_transformers_["cat"]
cat_feature_names = list(ohe.get_feature_names_out(categorical_cols))
all_feature_names = numeric_cols + cat_feature_names

importances = rf_pipe.named_steps["model"].feature_importances_
feat_imp_df = pd.DataFrame({
    "feature": all_feature_names, "importance": importances
}).sort_values("importance", ascending=False).head(12)

plt.figure(figsize=(8, 6))
sns.barplot(data=feat_imp_df, y="feature", x="importance", color="#3b6e8f")
plt.title("Top Features Driving Churn Predictions (Random Forest)")
plt.xlabel("Importance")
plt.ylabel("")
plt.tight_layout()
plt.savefig(f"{OUT}/feature_importance.png", dpi=150)
plt.close()

# ---------------------------------------------------------------
# 7. Visualization: Churn rate by region (business-relevant insight)
# ---------------------------------------------------------------
churn_by_region = df.groupby("region")["churned"].mean().sort_values(ascending=False)

plt.figure(figsize=(7, 5))
sns.barplot(x=churn_by_region.values, y=churn_by_region.index, color="#c0533e")
plt.xlabel("Churn Rate")
plt.ylabel("")
plt.title("Volunteer/Donor Churn Rate by Region")
plt.tight_layout()
plt.savefig(f"{OUT}/churn_by_region.png", dpi=150)
plt.close()

print("\nAll visualizations saved to outputs/")

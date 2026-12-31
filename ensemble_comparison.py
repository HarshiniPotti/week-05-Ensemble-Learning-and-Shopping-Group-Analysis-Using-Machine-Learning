from pathlib import Path
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[1]
OUT, REPORTS = ROOT / "outputs", ROOT / "reports"
OUT.mkdir(exist_ok=True)
REPORTS.mkdir(exist_ok=True)
SEED = 42

data = load_breast_cancer()
X, y = data.data, data.target
models = {
    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=SEED),
    "Random Forest": RandomForestClassifier(n_estimators=150, random_state=SEED),
    "AdaBoost": AdaBoostClassifier(n_estimators=100, learning_rate=0.5, random_state=SEED),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=2, random_state=SEED),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
scoring = {"accuracy": "accuracy", "precision": "precision", "recall": "recall", "f1": "f1"}
rows = []
for name, model in models.items():
    result = cross_validate(model, X, y, cv=cv, scoring=scoring)
    row = {"Model": name}
    for metric in scoring:
        row[f"{metric.title()} mean"] = result[f"test_{metric}"].mean()
        row[f"{metric.title()} std"] = result[f"test_{metric}"].std()
    rows.append(row)

df = pd.DataFrame(rows)
df.to_csv(OUT / "ensemble_cv_metrics.csv", index=False)
print(df.round(4).to_string(index=False))

lines = [
    "# Classification Metrics Report",
    "",
    "Dataset: built-in Breast Cancer Wisconsin dataset from scikit-learn.",
    "Validation: 5-fold StratifiedKFold (shuffle=True, random_state=42).",
    "Metrics: accuracy, precision, recall and F1; values below are fold means and standard deviations.",
    "",
    df.round(4).to_markdown(index=False),
    "",
    "Observation: compare the mean scores and standard deviations. A higher mean indicates stronger average performance on these folds; a lower standard deviation indicates more consistent fold results. No model is guaranteed to perform best on other datasets.",
]
(REPORTS / "classification_metrics.md").write_text("\n".join(lines), encoding="utf-8")

from pathlib import Path
import sys
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
REPORTS = ROOT / "reports"
OUT.mkdir(exist_ok=True)
REPORTS.mkdir(exist_ok=True)
SEED = 42

data = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.25, random_state=SEED, stratify=data.target
)

models = {
    "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=SEED),
    "Random Forest": RandomForestClassifier(n_estimators=150, random_state=SEED),
}
rows = []
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    rows.append({"Model": name, "Accuracy": accuracy_score(y_test, pred)})
    print(f"\n{name}\n{classification_report(y_test, pred, target_names=data.target_names)}")

pd.DataFrame(rows).to_csv(OUT / "iris_tree_forest_metrics.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
plot_tree(models["Decision Tree"], feature_names=data.feature_names,
          class_names=data.target_names, filled=True, rounded=True, ax=axes[0])
axes[0].set_title("Decision Tree on Iris")
importances = models["Random Forest"].feature_importances_
axes[1].barh(data.feature_names, importances)
axes[1].set_title("Random Forest Feature Importances")
fig.tight_layout()
fig.savefig(OUT / "iris_tree_forest.png", dpi=160)
plt.close(fig)

print("\nAccuracy summary:")
print(pd.DataFrame(rows).to_string(index=False))

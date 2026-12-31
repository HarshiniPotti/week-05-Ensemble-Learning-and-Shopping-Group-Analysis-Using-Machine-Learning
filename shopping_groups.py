from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT, REPORTS = ROOT / "outputs", ROOT / "reports"
OUT.mkdir(exist_ok=True)
REPORTS.mkdir(exist_ok=True)
SEED = 21
rng = np.random.default_rng(SEED)

# Synthetic two-feature dataset. Values are illustrative, not real customer data.
centres = np.array([[22, 28], [65, 75], [35, 82]], dtype=float)
groups = [centres[i] + rng.normal(0, [7, 8], size=(35, 2)) for i in range(3)]
X = np.vstack(groups)
X = np.clip(X, 0, 100)
df = pd.DataFrame(X, columns=["Visit frequency", "Spending score"])
df.to_csv(OUT / "shopping_synthetic_data.csv", index=False)

scaled = StandardScaler().fit_transform(X)
models = {
    "K-means": KMeans(n_clusters=3, random_state=SEED, n_init=10),
    "Hierarchical": AgglomerativeClustering(n_clusters=3, linkage="ward"),
    "DBSCAN": DBSCAN(eps=0.38, min_samples=4),
}
labels = {name: model.fit_predict(scaled) for name, model in models.items()}
pca_coords = PCA(n_components=2, random_state=SEED).fit_transform(scaled)

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, (name, lab) in zip(axes, labels.items()):
    ax.scatter(X[:, 0], X[:, 1], c=lab, cmap="tab10", s=35)
    ax.set_title(name + (" (-1 = noise)" if name == "DBSCAN" else ""))
    ax.set_xlabel("Visit frequency")
    ax.set_ylabel("Spending score")
fig.tight_layout()
fig.savefig(OUT / "shopping_cluster_comparison.png", dpi=160)
plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, (name, lab) in zip(axes, labels.items()):
    ax.scatter(pca_coords[:, 0], pca_coords[:, 1], c=lab, cmap="tab10", s=35)
    ax.set_title(name + " labels on PCA coordinates")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
fig.tight_layout()
fig.savefig(OUT / "shopping_pca_comparison.png", dpi=160)
plt.close(fig)

summary = []
for name, lab in labels.items():
    counts = pd.Series(lab).value_counts().sort_index().to_dict()
    summary.append({"Algorithm": name, "Cluster label counts": str(counts)})
    print(name, "label counts:", counts)
pd.DataFrame(summary).to_csv(OUT / "shopping_cluster_counts.csv", index=False)

report = [
    "# Clustering Observations Report",
    "",
    "Data: synthetic two-feature dataset generated with NumPy (seed=21); features are visit frequency and spending score.",
    "Preprocessing: StandardScaler was fitted before clustering. K-means and hierarchical clustering used three clusters; DBSCAN used eps=0.38 and min_samples=4.",
    "",
    "## Actual run results",
    *[f"- **{r['Algorithm']}** label counts: `{r['Cluster label counts']}`" for r in summary],
    "",
    "## Interpretation",
    "- K-means and hierarchical clustering are configured to form three groups, while DBSCAN determines groups from density and may label points as noise (-1).",
    "- Scaling matters because distance-based methods can be dominated by features with larger numeric ranges.",
    "- PCA provides a two-dimensional representation for plotting; it does not prove that groups are meaningful customer categories.",
    "- These are synthetic, unlabeled groups and must not be described as verified customer categories.",
]
(REPORTS / "clustering_observations.md").write_text("\n".join(report), encoding="utf-8")

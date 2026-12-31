from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT, REPORTS = ROOT / "outputs", ROOT / "reports"
OUT.mkdir(exist_ok=True)
REPORTS.mkdir(exist_ok=True)
SEED = 42
rng = np.random.default_rng(SEED)

# 30 synthetic observations: visit frequency and spending amount.
centres = np.array([[3, 35], [8, 90], [14, 55]], dtype=float)
chunks = [centres[i] + rng.normal(0, [1.0, 9.0], size=(10, 2)) for i in range(3)]
X = np.vstack(chunks)
X = np.clip(X, [1, 5], [20, 150])
df = pd.DataFrame(X, columns=["Visits", "Spending"])
df.to_csv(OUT / "visits_spending_data.csv", index=False)

scaled = StandardScaler().fit_transform(X)
kmeans = KMeans(n_clusters=3, random_state=SEED, n_init=10).fit(scaled)
dbscan = DBSCAN(eps=0.55, min_samples=3).fit(scaled)
pca = PCA(n_components=2, random_state=SEED)
coords = pca.fit_transform(scaled)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].scatter(X[:, 0], X[:, 1], c=kmeans.labels_, cmap="tab10", s=55)
axes[0].set(title="K-means: Visits vs Spending", xlabel="Visits", ylabel="Spending")
axes[1].scatter(X[:, 0], X[:, 1], c=dbscan.labels_, cmap="tab10", s=55)
axes[1].set(title="DBSCAN: Visits vs Spending (-1 = noise)", xlabel="Visits", ylabel="Spending")
fig.tight_layout()
fig.savefig(OUT / "visits_spending_comparison.png", dpi=160)
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].scatter(coords[:, 0], coords[:, 1], c=kmeans.labels_, cmap="tab10", s=55)
axes[0].set_title("PCA coordinates coloured by K-means")
axes[1].scatter(coords[:, 0], coords[:, 1], c=dbscan.labels_, cmap="tab10", s=55)
axes[1].set_title("PCA coordinates coloured by DBSCAN")
for ax in axes:
    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")
fig.tight_layout()
fig.savefig(OUT / "visits_spending_pca.png", dpi=160)
plt.close(fig)

print("K-means cluster sizes:", pd.Series(kmeans.labels_).value_counts().sort_index().to_dict())
print("DBSCAN labels/counts:", pd.Series(dbscan.labels_).value_counts().sort_index().to_dict())
print("PCA explained variance ratio:", pca.explained_variance_ratio_.round(4).tolist())

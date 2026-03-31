import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from kmeans_hw3 import kmeans_with_restarts

np.random.seed(42)
X, _ = make_blobs(n_samples=300, centers=4, random_state=42)

sse_values = []
K_range = range(1, 10)

for K in K_range:
    _, _, sse = kmeans_with_restarts(X, K, n_runs=10)
    sse_values.append(sse)

plt.figure(figsize=(7, 4))
plt.plot(list(K_range), sse_values, 'bo-', linewidth=2, markersize=7)
plt.xlabel('Number of Clusters (K)')
plt.ylabel('SSE')
plt.title('Elbow Method for Optimal K')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('elbow_curve.png', dpi=150)
plt.show()
print("SSE values:", sse_values)

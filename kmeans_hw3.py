import numpy as np

def initialize_centroids(X, K):
    indices = np.random.choice(X.shape[0], K, replace=False)
    return X[indices].copy()


def assign_clusters(X, centroids):
    diffs = X[:, np.newaxis, :] - centroids[np.newaxis, :, :]  # (n, K, d)
    distances = np.sqrt((diffs ** 2).sum(axis=2))              # (n, K)
    return np.argmin(distances, axis=1)


def update_centroids(X, labels, K):
    n_features = X.shape[1]
    centroids = np.zeros((K, n_features))
    for k in range(K):
        mask = labels == k
        if mask.sum() > 0:
            centroids[k] = X[mask].mean(axis=0)
    return centroids


def compute_sse(X, labels, centroids):
    sse = 0.0
    for k in range(len(centroids)):
        mask = labels == k
        if mask.sum() > 0:
            diffs = X[mask] - centroids[k]
            sse += (diffs ** 2).sum()
    return float(sse)


def kmeans(X, K, max_iter=100):
    centroids = initialize_centroids(X, K)

    for _ in range(max_iter):
        labels = assign_clusters(X, centroids)
        new_centroids = update_centroids(X, labels, K)

        if np.allclose(centroids, new_centroids):
            break

        centroids = new_centroids

    labels = assign_clusters(X, centroids)
    sse = compute_sse(X, labels, centroids)

    return labels, centroids, sse


def kmeans_with_restarts(X, K, n_runs=10):
    best_labels = None
    best_centroids = None
    best_sse = float('inf')

    for _ in range(n_runs):
        labels, centroids, sse = kmeans(X, K)
        if sse < best_sse:
            best_sse = sse
            best_labels = labels
            best_centroids = centroids

    return best_labels, best_centroids, best_sse

import numpy as np
from scipy.linalg import eigh


def laplacian_eigen(A):
    n = len(A)
    D = np.zeros((n, n))
    for i in range(n):
        D[i, i] = A[i].sum()
    L = D - A
    # solves L u = lambda D u, eigenvalues are sorted from the smallest
    eigenvalues, eigenvectors = eigh(L, D)
    return eigenvalues, eigenvectors


def choose_k(eigenvalues):
    # the biggest jump between eigenvalues, starting from k = 2
    best_k = 2
    best_gap = 0
    for k in range(2, len(eigenvalues) // 2 + 1):
        gap = eigenvalues[k] - eigenvalues[k - 1]
        if gap > best_gap:
            best_gap = gap
            best_k = k
    return best_k


def start_centers(X, k, rng):
    # k-means++, far points have a bigger chance to be chosen
    n = len(X)
    centers = [X[rng.integers(n)]]
    while len(centers) < k:
        distances = np.zeros(n)
        for i in range(n):
            distances[i] = ((np.array(centers) - X[i]) ** 2).sum(axis=1).min()
        new = rng.choice(n, p=distances / distances.sum())
        centers.append(X[new])
    return np.array(centers)


def kmeans_once(X, k, rng):
    n = len(X)
    centers = start_centers(X, k, rng)
    labels = np.zeros(n, dtype=int)

    for step in range(100):
        old_labels = labels.copy()

        # nearest center for each point
        error = 0
        for i in range(n):
            distances = ((centers - X[i]) ** 2).sum(axis=1)
            labels[i] = distances.argmin()
            error += distances.min()

        if step > 0 and np.array_equal(labels, old_labels):
            break

        # move centers
        for c in range(k):
            points = X[labels == c]
            if len(points) > 0:
                centers[c] = points.mean(axis=0)

    return labels, error


def kmeans(X, k, tries=50):
    rng = np.random.default_rng(0)
    best_labels = None
    best_error = np.inf

    for t in range(tries):
        labels, error = kmeans_once(X, k, rng)
        if error < best_error:
            best_error = error
            best_labels = labels

    return best_labels


def spectral_clustering(A, k=None):
    eigenvalues, eigenvectors = laplacian_eigen(A)
    if k is None:
        k = choose_k(eigenvalues)
    X = eigenvectors[:, :k]
    labels = kmeans(X, k)
    return labels + 1

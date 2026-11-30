"""
evaluation.py — How good is a clustering, and which K should we choose?

There are no "correct answers" in unsupervised learning, so we use INTERNAL metrics
that only look at the geometry of the clusters:

1. ELBOW METHOD  — WCSS always decreases when K grows (K = N gives WCSS = 0), but the
   decrease slows down sharply once K matches the natural structure. The "elbow" is the
   K where the curve bends the most. We detect it automatically with the
   MAXIMUM PERPENDICULAR DISTANCE rule:
        draw the straight line from (K_min, J_min) to (K_max, J_max); the elbow is the
        point of the curve that lies furthest from that line.
   Both axes are first normalised to [0, 1] so the result does not depend on the units
   of WCSS.

2. SILHOUETTE    s(i) = (b(i) - a(i)) / max(a(i), b(i))       in [-1, 1], higher = better
        a(i) = mean distance from i to the other members of its own cluster (cohesion)
        b(i) = mean distance from i to the members of the NEAREST other cluster (separation)

3. DAVIES-BOULDIN  DBI = (1/K) sum_k max_{j!=k} (s_k + s_j) / d(mu_k, mu_j)   >= 0, lower = better
        s_k = average distance of cluster-k points to mu_k (scatter)

4. CALINSKI-HARABASZ  CHI = [B / (K-1)] / [W / (N-K)]   higher = better
        B = between-cluster dispersion, W = within-cluster dispersion (= WCSS)
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import (calinski_harabasz_score, davies_bouldin_score,
                             silhouette_samples, silhouette_score)

from core.kmeans_scratch import KMeansScratch


def total_sum_of_squares(X: np.ndarray) -> float:
    """WCSS for K = 1 (one centroid = the global mean)."""
    return float(np.sum((X - X.mean(axis=0)) ** 2))


def detect_elbow(k_values: List[int], wcss: List[float]) -> int:
    """
    Maximum perpendicular distance elbow detection.

    For the normalised points P_i = (k_i, J_i) and the line through P_first and P_last,
    the distance of P_i to the line is |cross(P_last - P_first, P_first - P_i)| / |P_last - P_first|.
    """
    k = np.asarray(k_values, dtype=float)
    j = np.asarray(wcss, dtype=float)
    if len(k) < 3:
        return int(k_values[0])
    kn = (k - k.min()) / (k.max() - k.min())
    jr = j.max() - j.min()
    jn = (j - j.min()) / jr if jr > 0 else np.zeros_like(j)
    p1, p2 = np.array([kn[0], jn[0]]), np.array([kn[-1], jn[-1]])
    line = p2 - p1
    norm = np.linalg.norm(line)
    dists = np.abs(line[0] * (p1[1] - jn) - line[1] * (p1[0] - kn)) / norm
    return int(k_values[int(np.argmax(dists))])


def cluster_metrics(X: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    """Silhouette / DBI / CHI for one labelling (None when undefined, e.g. 1 cluster)."""
    n_labels = len(np.unique(labels))
    if n_labels < 2 or n_labels >= len(X):
        return {"silhouette": None, "davies_bouldin": None, "calinski_harabasz": None}
    return {
        "silhouette": float(silhouette_score(X, labels)),
        "davies_bouldin": float(davies_bouldin_score(X, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(X, labels)),
    }


def silhouette_knife(X: np.ndarray, labels: np.ndarray) -> Dict[str, Any]:
    """
    Per-patient silhouette values grouped by cluster and sorted descending —
    exactly the data needed to draw a silhouette "knife" plot.
    """
    s = silhouette_samples(X, labels)
    clusters = []
    for k in sorted(np.unique(labels)):
        vals = np.sort(s[labels == k])[::-1]
        clusters.append({"cluster": int(k), "values": [round(float(v), 4) for v in vals]})
    return {"average": float(s.mean()), "clusters": clusters}


def evaluate_k_range(
    X: np.ndarray, k_min: int = 2, k_max: int = 10, init: str = "kmeans++",
    seed: int = 42, n_init: int = 10,
) -> Dict[str, Any]:
    """
    Sweep K and compute every metric.
      * WCSS for K = 1..k_max  (K = 1 is needed to draw the full elbow curve)
      * Silhouette / DBI / CHI and per-sample silhouettes for K = k_min..k_max
    Each K uses the best of `n_init` KMeansScratch runs for stable curves.
    """
    k_max = int(min(k_max, len(X) - 1))
    wcss_k = list(range(1, k_max + 1))
    wcss = [total_sum_of_squares(X)]
    k_values: List[int] = []
    sil, dbi, chi = [], [], []
    knives: Dict[str, Any] = {}

    for k in range(2, k_max + 1):
        model = KMeansScratch(n_clusters=k, init=init, random_state=seed, n_init=n_init).fit(X)
        wcss.append(model.inertia_)
        if k >= k_min:
            m = cluster_metrics(X, model.labels_)
            k_values.append(k)
            sil.append(m["silhouette"])
            dbi.append(m["davies_bouldin"])
            chi.append(m["calinski_harabasz"])
            knives[str(k)] = silhouette_knife(X, model.labels_)

    def best(values: List[float], fn) -> int:
        return int(k_values[int(fn(np.asarray(values, dtype=float)))])

    return {
        "k_values": k_values,
        "wcss_k_values": wcss_k,
        "wcss": wcss,
        "elbow_k": detect_elbow(wcss_k, wcss),
        "silhouette": sil,
        "davies_bouldin": dbi,
        "calinski_harabasz": chi,
        "best_silhouette_k": best(sil, np.argmax),
        "best_davies_bouldin_k": best(dbi, np.argmin),
        "best_calinski_harabasz_k": best(chi, np.argmax),
        "silhouette_samples_by_k": knives,
    }

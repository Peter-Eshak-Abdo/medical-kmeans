"""
kmeans_scratch.py — K-Means clustering implemented FROM SCRATCH with NumPy only.

THE MATHEMATICS (spec §3)
-------------------------
Given N patients x_1..x_N in R^d, K-Means looks for K centroids mu_1..mu_K that minimise
the Within-Cluster Sum of Squares (WCSS, also called "inertia"):

        J = sum_{k=1..K} sum_{x_i in C_k} || x_i - mu_k ||^2

Lloyd's algorithm alternates two steps until the centroids stop moving:

    Phase A — ASSIGNMENT:  c_i = argmin_k || x_i - mu_k ||^2      (nearest centroid)
    Phase B — UPDATE:      mu_k = mean of all x_i with c_i = k    (centre of mass)

Each phase can only DECREASE J (or keep it equal), therefore the algorithm always
converges — but possibly to a local minimum, which is why initialisation matters:

  * init="random"   : pick K distinct data points uniformly at random.
  * init="kmeans++" : pick the 1st centroid at random, then every next centroid with
                      probability P(x) = D(x)^2 / sum D(x')^2, where D(x) is the distance
                      from x to its closest already-chosen centroid. Far-away points are
                      more likely to be chosen -> centroids start well spread out.
  * init=<ndarray>  : use the given (K, d) array as the starting centroids
                      (used by the unit test to compare with scikit-learn exactly).

Convergence:  max_k || mu_k(t) - mu_k(t-1) || < tol   (tol = 1e-4)   or  t = max_iter.

Edge case — EMPTY CLUSTER: if no patient is assigned to cluster k, its centroid is
re-initialised to the data point that is FURTHEST from its currently assigned centroid
(that point is the worst-explained one, so it is a sensible new "seed").
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Union

import numpy as np


class KMeansScratch:
    """
    Pure-NumPy K-Means with full iteration history (used for the step-by-step animation).

    Parameters
    ----------
    n_clusters   : K, the number of clusters.
    init         : "kmeans++" (default), "random", or a (K, d) array of initial centroids.
    max_iter     : maximum number of Lloyd iterations per run.
    tol          : convergence threshold on the largest centroid displacement.
    random_state : seed for reproducibility (same seed -> same result).
    n_init       : number of independent runs (different initialisations); the run with
                   the LOWEST WCSS is kept. n_init=1 keeps the animation deterministic.

    Attributes after fit()
    ----------------------
    centroids_          (K, d) final centroids
    labels_             (N,)   final cluster index of every sample
    inertia_            final WCSS
    n_iter_             number of Lloyd iterations performed
    converged_          True if the tol criterion was reached before max_iter
    initial_centroids_  the starting centroids of the kept run
    history             list of dicts, one per iteration (see `_record`)
    """

    def __init__(
        self,
        n_clusters: int = 3,
        init: Union[str, np.ndarray] = "kmeans++",
        max_iter: int = 100,
        tol: float = 1e-4,
        random_state: Optional[int] = 42,
        n_init: int = 1,
    ) -> None:
        if n_clusters < 1:
            raise ValueError("n_clusters must be >= 1")
        if isinstance(init, str) and init not in ("random", "kmeans++"):
            raise ValueError("init must be 'random', 'kmeans++' or an array of centroids")
        self.n_clusters = int(n_clusters)
        self.init = init
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.random_state = random_state
        self.n_init = max(1, int(n_init))

        self.centroids_: Optional[np.ndarray] = None
        self.labels_: Optional[np.ndarray] = None
        self.inertia_: Optional[float] = None
        self.n_iter_: int = 0
        self.converged_: bool = False
        self.initial_centroids_: Optional[np.ndarray] = None
        self.history: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------------------
    # Distance helpers
    # ------------------------------------------------------------------------------
    @staticmethod
    def squared_distances(X: np.ndarray, C: np.ndarray) -> np.ndarray:
        """
        Squared Euclidean distance between every sample and every centroid -> (N, K).

        Vectorised with broadcasting:  X[:, None, :] has shape (N, 1, d), C[None, :, :]
        has shape (1, K, d); their difference is (N, K, d); summing the squares over the
        last axis gives ||x_i - mu_k||^2 for all i, k at once (no Python loops).
        """
        diff = X[:, None, :] - C[None, :, :]
        return np.einsum("nkd,nkd->nk", diff, diff)

    @staticmethod
    def compute_wcss(X: np.ndarray, C: np.ndarray, labels: np.ndarray) -> float:
        """J = sum of squared distances of each sample to the centroid of ITS cluster."""
        return float(np.sum((X - C[labels]) ** 2))

    # ------------------------------------------------------------------------------
    # Initialisation strategies
    # ------------------------------------------------------------------------------
    def _init_random(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Random init: K DISTINCT data points chosen uniformly."""
        idx = rng.choice(X.shape[0], size=self.n_clusters, replace=False)
        return X[idx].copy()

    def _init_kmeanspp(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """K-Means++ init: D(x)^2-weighted sampling (Arthur & Vassilvitskii, 2007)."""
        n = X.shape[0]
        centroids = [X[rng.integers(n)]]                 # 1) first centroid: uniform
        closest_sq = np.sum((X - centroids[0]) ** 2, 1)   # D(x)^2 to the closest centroid
        for _ in range(1, self.n_clusters):
            total = closest_sq.sum()
            if total <= 0:                                # all points identical -> uniform
                probs = np.full(n, 1.0 / n)
            else:
                probs = closest_sq / total                # 2) P(x) = D(x)^2 / sum D^2
            new_c = X[rng.choice(n, p=probs)]             # 3) sample the next centroid
            centroids.append(new_c)
            # 4) update D(x)^2 with the newly added centroid
            closest_sq = np.minimum(closest_sq, np.sum((X - new_c) ** 2, 1))
        return np.array(centroids, dtype=float)

    def _initial_centroids(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if isinstance(self.init, np.ndarray) or isinstance(self.init, list):
            C = np.asarray(self.init, dtype=float).copy()
            if C.shape != (self.n_clusters, X.shape[1]):
                raise ValueError(f"init array must have shape {(self.n_clusters, X.shape[1])}")
            return C
        if self.init == "random":
            return self._init_random(X, rng)
        return self._init_kmeanspp(X, rng)

    # ------------------------------------------------------------------------------
    # One complete Lloyd run (with history)
    # ------------------------------------------------------------------------------
    def _single_run(self, X: np.ndarray, rng: np.random.Generator) -> Dict[str, Any]:
        C = self._initial_centroids(X, rng)
        C0 = C.copy()
        history: List[Dict[str, Any]] = []

        # Iteration 0 = the initial state: centroids from the init, everybody assigned
        labels = np.argmin(self.squared_distances(X, C), axis=1)
        history.append(self._record(0, C, labels, self.compute_wcss(X, C, labels), 0.0))

        converged = False
        n_iter = 0
        for t in range(1, self.max_iter + 1):
            n_iter = t
            # ---------- Phase A: assignment step ----------
            d2 = self.squared_distances(X, C)
            labels = np.argmin(d2, axis=1)

            # ---------- Phase B: update step ----------
            new_C = C.copy()
            for k in range(self.n_clusters):
                members = X[labels == k]
                if len(members) > 0:
                    new_C[k] = members.mean(axis=0)
                else:
                    # EMPTY CLUSTER: move centroid to the point furthest from its own
                    # currently assigned centroid, and give that point to cluster k.
                    own_dist = d2[np.arange(len(X)), labels]
                    far = int(np.argmax(own_dist))
                    new_C[k] = X[far]
                    labels[far] = k
                    d2[far] = 0.0  # never pick the same point twice in this iteration

            shift = float(np.max(np.linalg.norm(new_C - C, axis=1)))
            C = new_C
            history.append(self._record(t, C, labels, self.compute_wcss(X, C, labels), shift))

            if shift < self.tol:          # convergence: centroids (almost) stopped moving
                converged = True
                break

        # Final E-step so that labels_ are consistent with the final centroids
        final_labels = np.argmin(self.squared_distances(X, C), axis=1)
        return {
            "centroids": C, "labels": final_labels, "init": C0, "n_iter": n_iter,
            "converged": converged, "history": history,
            "inertia": self.compute_wcss(X, C, final_labels),
        }

    @staticmethod
    def _record(t: int, C: np.ndarray, labels: np.ndarray, wcss: float, shift: float) -> Dict[str, Any]:
        """
        One history entry (JSON-friendly):
          iteration      -> t (0 = initial centroids)
          centroids      -> mu(t), i.e. centroids AFTER the update step of iteration t
          labels         -> c(t), the assignment computed in Phase A of iteration t
          wcss           -> J(c(t), mu(t))
          centroid_shift -> max_k ||mu_k(t) - mu_k(t-1)||
        """
        return {
            "iteration": int(t),
            "centroids": C.tolist(),
            "labels": labels.astype(int).tolist(),
            "wcss": float(wcss),
            "centroid_shift": float(shift),
        }

    # ------------------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------------------
    def fit(self, X: np.ndarray) -> "KMeansScratch":
        """Run K-Means `n_init` times and keep the run with the smallest WCSS."""
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be a 2-D array (n_samples, n_features)")
        if X.shape[0] < self.n_clusters:
            raise ValueError(f"Need at least K={self.n_clusters} samples, got {X.shape[0]}")

        rng = np.random.default_rng(self.random_state)
        runs = 1 if not isinstance(self.init, str) else self.n_init
        best = None
        for _ in range(runs):
            result = self._single_run(X, rng)
            if best is None or result["inertia"] < best["inertia"] - 1e-12:
                best = result

        self.centroids_ = best["centroids"]
        self.labels_ = best["labels"]
        self.inertia_ = float(best["inertia"])
        self.n_iter_ = int(best["n_iter"])
        self.converged_ = bool(best["converged"])
        self.initial_centroids_ = best["init"]
        self.history = best["history"]
        return self

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).labels_

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Assign each row of X to its nearest learned centroid."""
        self._check_fitted()
        return np.argmin(self.squared_distances(np.asarray(X, float), self.centroids_), axis=1)

    def predict_single(self, x_scaled: np.ndarray) -> Dict[str, Any]:
        """
        Classify ONE new (already preprocessed) patient.

        Returns
        -------
        assigned_cluster       : index of the nearest centroid
        distances_to_centroids : Euclidean distance d(x, mu_k) to EVERY centroid
        confidence_score       : normalised inverse-distance ratio
                                 (1/d_assigned) / sum_k (1/d_k)  in [1/K, 1].
                                 1.0 = the patient sits exactly on its centroid,
                                 1/K = equally far from every centroid (ambiguous).
        """
        self._check_fitted()
        x = np.asarray(x_scaled, dtype=float).reshape(-1)
        dists = np.sqrt(np.sum((self.centroids_ - x) ** 2, axis=1))
        k = int(np.argmin(dists))
        if dists[k] < 1e-12:
            confidence = 1.0
        else:
            inv = 1.0 / np.maximum(dists, 1e-12)
            confidence = float(inv[k] / inv.sum())
        return {
            "assigned_cluster": k,
            "distances_to_centroids": dists.tolist(),
            "confidence_score": confidence,
        }

    def _check_fitted(self) -> None:
        if self.centroids_ is None:
            raise RuntimeError("KMeansScratch is not fitted yet — call fit(X) first.")

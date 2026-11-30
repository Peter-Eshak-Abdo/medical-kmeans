"""
test_backend.py — Automated verification checklist (spec §8).

Run from the backend folder:   python -m pytest -v tests

Checks
  1. KMeansScratch WCSS == sklearn.cluster.KMeans WCSS (|diff| < 1e-2) for the same seed.
  2. All 6 API endpoints answer correctly (plus validation / leakage / upload edge cases).
  3. The silhouette score changes clearly between scale=False and scale=True.
  4. Algorithm internals: monotone WCSS, empty-cluster repair, predict_single, elbow.
"""

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.cluster import KMeans

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.evaluation import detect_elbow  # noqa: E402
from core.kmeans_scratch import KMeansScratch  # noqa: E402
from core.preprocessing import CORE_FEATURES, Preprocessor  # noqa: E402
from data.seed_data import CSV_PATH, EXPECTED_COLUMNS, generate_synthetic_dataset  # noqa: E402
from main import app  # noqa: E402

client = TestClient(app)


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(CSV_PATH)


@pytest.fixture(scope="module")
def X(df):
    return Preprocessor(CORE_FEATURES, scale=True, clip_outliers=True).fit(df).transform(df)


# ---------------------------------------------------------------- 1. sklearn parity
@pytest.mark.parametrize("init", ["kmeans++", "random"])
@pytest.mark.parametrize("k", [2, 3, 4, 5])
@pytest.mark.parametrize("seed", [0, 42])
def test_wcss_matches_sklearn_same_seed(X, init, k, seed):
    """
    sklearn draws its k-means++ seeds with its own RNG, so we let the seed choose the
    starting centroids ONCE (KMeansScratch, random_state=seed) and give exactly those
    centroids to sklearn. Lloyd's algorithm is deterministic from there on, so both
    implementations must reach the same WCSS and the same partition.
    """
    ours = KMeansScratch(n_clusters=k, init=init, random_state=seed, max_iter=300, tol=1e-8).fit(X)
    sk = KMeans(n_clusters=k, init=ours.initial_centroids_, n_init=1, max_iter=300, tol=1e-8,
                algorithm="lloyd").fit(X)
    assert abs(ours.inertia_ - sk.inertia_) < 1e-2
    # same partition (cluster ids identical because the initial order is identical)
    assert np.array_equal(ours.labels_, sk.labels_)
    # our WCSS is also recomputable from scratch
    assert abs(ours.inertia_ - np.sum((X - ours.centroids_[ours.labels_]) ** 2)) < 1e-8


def test_best_of_n_init_close_to_sklearn(X):
    """With 10 restarts each, both should find (nearly) the same optimum."""
    ours = KMeansScratch(3, random_state=42, n_init=10).fit(X).inertia_
    sk = KMeans(3, n_init=10, random_state=42).fit(X).inertia_
    assert abs(ours - sk) / sk < 0.01


# ---------------------------------------------------------------- 2. API endpoints
def test_health():
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["rows"] == 299


def test_summary():
    r = client.get("/api/dataset/summary")
    assert r.status_code == 200
    b = r.json()
    assert b["rows"] == 299
    assert b["default_features"] == CORE_FEATURES
    assert set(b["forbidden_features"]) == {"time", "DEATH_EVENT"}
    assert len(b["preview_rows"]) == 15
    n = len(b["numeric_features"])
    assert len(b["correlation_matrix"]["matrix"]) == n


def test_run_full_response():
    r = client.post("/api/kmeans/run", json={"features": CORE_FEATURES, "k": 3, "init_method": "kmeans++",
                                             "scale": True, "clip_outliers": True, "seed": 42})
    assert r.status_code == 200, r.text
    b = r.json()
    for key in ["iterations_count", "converged", "final_wcss", "silhouette", "davies_bouldin",
                "calinski_harabasz", "pca_variance_ratio", "pca_points_2d", "pca_points_3d",
                "history_2d", "cluster_profiles"]:
        assert key in b
    assert b["converged"] is True
    assert len(b["pca_points_2d"]) == 299 and len(b["pca_points_3d"][0]) == 3
    assert len(b["cluster_profiles"]) == 3
    assert {p["risk_level"] for p in b["cluster_profiles"]} == {"Low-Risk", "Moderate-Risk", "High-Risk"}
    # history WCSS never increases (Lloyd's monotonicity)
    w = [h["wcss"] for h in b["history_2d"]]
    assert all(w[i + 1] <= w[i] + 1e-9 for i in range(len(w) - 1))
    # profile centroids are in CLINICAL units (age in years, not z-scores)
    ages = [p["centroid"]["age"] for p in b["cluster_profiles"]]
    assert all(40 <= a <= 95 for a in ages)
    # high-risk cluster really has the highest observed mortality
    hi = next(p for p in b["cluster_profiles"] if p["risk_level"] == "High-Risk")
    assert hi["outcome_rate"] == max(p["outcome_rate"] for p in b["cluster_profiles"])


def test_labels_unique_for_large_k():
    b = client.post("/api/kmeans/run", json={"k": 6, "set_active": False}).json()
    labels = [p["label"] for p in b["cluster_profiles"]]
    colors = [p["color"] for p in b["cluster_profiles"]]
    assert len(set(labels)) == 6 and len(set(colors)) == 6


def test_run_pca2d_space_for_simulator():
    r = client.post("/api/kmeans/run", json={"k": 4, "space": "pca2d", "n_init": 1})
    assert r.status_code == 200, r.text
    b = r.json()
    assert len(b["history_2d"][0]["centroids"][0]) == 2


def test_run_rejects_leakage_and_bad_k():
    assert client.post("/api/kmeans/run", json={"features": ["age", "time"]}).status_code == 400
    assert client.post("/api/kmeans/run", json={"features": ["age", "DEATH_EVENT"]}).status_code == 400
    assert client.post("/api/kmeans/run", json={"k": 1}).status_code == 422
    assert client.post("/api/kmeans/run", json={"features": ["nope", "age"]}).status_code == 400


def test_evaluate():
    r = client.post("/api/kmeans/evaluate", json={"features": CORE_FEATURES, "scale": True,
                                                  "clip_outliers": True, "k_max": 10})
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["k_values"] == list(range(2, 11))
    assert len(b["wcss"]) == 10 and b["wcss_k_values"][0] == 1
    assert all(b["wcss"][i + 1] <= b["wcss"][i] + 1e-6 for i in range(9))
    assert 2 <= b["elbow_k"] <= 9
    assert set(b["silhouette_samples_by_k"].keys()) == {str(k) for k in range(2, 11)}
    assert sum(len(c["values"]) for c in b["silhouette_samples_by_k"]["3"]["clusters"]) == 299


def test_predict_presets_are_ordered_by_risk():
    client.post("/api/kmeans/run", json={"k": 3})
    healthy = {"age": 48, "ejection_fraction": 55, "serum_creatinine": 0.9, "serum_sodium": 139,
               "creatinine_phosphokinase": 120, "platelets": 260000}
    critical = {"age": 78, "ejection_fraction": 20, "serum_creatinine": 3.8, "serum_sodium": 128,
                "creatinine_phosphokinase": 900, "platelets": 200000}
    h = client.post("/api/kmeans/predict", json={"patient_values": healthy}).json()
    c = client.post("/api/kmeans/predict", json={"patient_values": critical}).json()
    assert len(h["distances"]) == 3 and len(h["pca_coords_2d"]) == 2
    assert h["cluster_id"] == int(np.argmin(h["distances"]))
    assert 1 / 3 <= h["confidence"] <= 1
    assert c["risk_level"] == "High-Risk"
    assert h["risk_level"] != "High-Risk"
    # partial input is allowed (missing -> median)
    p = client.post("/api/kmeans/predict", json={"patient_values": {"age": 70}})
    assert p.status_code == 200
    assert client.post("/api/kmeans/predict", json={"patient_values": {"time": 5}}).status_code == 400


def test_upload_custom_csv_and_reset():
    rng = np.random.default_rng(0)
    custom = pd.DataFrame({
        "Age": rng.integers(18, 60, 120), "SystolicBP": rng.normal(120, 15, 120).round(),
        "DiastolicBP": rng.normal(80, 10, 120).round(), "BS": rng.normal(7, 2, 120).round(1),
        "HeartRate": rng.normal(75, 8, 120).round(),
    })
    buf = io.BytesIO(custom.to_csv(index=False).encode())
    r = client.post("/api/dataset/upload", files={"file": ("maternal_health.csv", buf, "text/csv")})
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["name"] == "maternal_health" and b["rows"] == 120 and b["outcome_column"] is None
    run = client.post("/api/kmeans/run", json={"k": 3}).json()
    labels = sorted(p["label"] for p in run["cluster_profiles"])
    assert labels == ["Phenotype A", "Phenotype B", "Phenotype C"]
    bad = client.post("/api/dataset/upload", files={"file": ("x.csv", io.BytesIO(b"a\n1\n2"), "text/csv")})
    assert bad.status_code == 400
    assert client.post("/api/dataset/reset").json()["rows"] == 299


# ---------------------------------------------------------------- 3. scaling proof
def test_silhouette_changes_with_scaling():
    on = client.post("/api/kmeans/run", json={"k": 3, "scale": True, "set_active": False}).json()
    off = client.post("/api/kmeans/run", json={"k": 3, "scale": False, "set_active": False}).json()
    # The raw score differs a lot (unscaled clusters are 1-D platelet stripes) ...
    assert abs(on["silhouette"] - off["silhouette"]) > 0.1
    # ... and measured fairly in the standardised space, scaling clearly WINS.
    assert on["silhouette_standardized"] > off["silhouette_standardized"] + 0.05


# ---------------------------------------------------------------- 4. internals
def test_empty_cluster_is_repaired():
    X = np.array([[0.0, 0], [0.1, 0], [0, 0.1], [10, 10], [10.1, 10]])
    # two centroids start far away from every point -> they would get no members
    init = np.array([[0.0, 0.0], [100.0, 100.0], [-100.0, -100.0]])
    m = KMeansScratch(3, init=init).fit(X)
    assert len(np.unique(m.labels_)) == 3


def test_predict_single_confidence():
    X = np.array([[0.0, 0], [0, 1], [10, 10], [10, 11]])
    m = KMeansScratch(2, random_state=0).fit(X)
    out = m.predict_single(m.centroids_[0])
    assert out["confidence_score"] == 1.0 and out["distances_to_centroids"][out["assigned_cluster"]] == 0


def test_elbow_detection():
    assert detect_elbow(list(range(1, 11)), [1000, 400, 150, 130, 115, 105, 98, 92, 88, 85]) == 3


def test_synthetic_fallback_generator():
    s = generate_synthetic_dataset()
    assert list(s.columns) == EXPECTED_COLUMNS and len(s) == 299
    assert 55 < s["age"].mean() < 66 and 33 < s["ejection_fraction"].mean() < 43
    assert 0.2 < s["DEATH_EVENT"].mean() < 0.45


# ---------------------------------------------------------------- 5. deployment / CORS
@pytest.mark.parametrize("origin,allowed", [
    ("https://medical-kmeans.vercel.app", True),                     # Vercel production
    ("https://medical-kmeans-git-main-peter.vercel.app", True),      # Vercel preview
    ("http://localhost:5173", True),                                 # local dev
    ("https://evil-site.com", False),
    ("https://vercel.app.evil.com", False),
])
def test_cors_policy(origin, allowed):
    r = client.options("/api/kmeans/run", headers={"Origin": origin, "Access-Control-Request-Method": "POST",
                                                   "Access-Control-Request-Headers": "content-type"})
    assert (r.headers.get("access-control-allow-origin") == origin) is allowed


def test_root_endpoint():
    assert client.get("/").json()["status"] == "ok"

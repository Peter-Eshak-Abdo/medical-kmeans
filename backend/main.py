"""
main.py — FastAPI entry point of MedCluster AI.

Run:   uvicorn main:app --reload --port 8000        (Swagger docs: http://localhost:8000/docs)

ENDPOINTS
  GET  /api/health            -> liveness + active dataset
  GET  /api/dataset/summary   -> EDA statistics, correlations, first 15 rows
  POST /api/dataset/upload    -> upload any medical CSV (multipart field "file")
  POST /api/dataset/reset     -> switch back to the Heart Failure dataset (helper)
  POST /api/kmeans/run        -> fit K-Means: history, metrics, PCA, clinical profiles
  POST /api/kmeans/evaluate   -> sweep K = 2..10: elbow, silhouette, DBI, CHI
  POST /api/kmeans/predict    -> classify a new patient with the last fitted model

STATE: the server keeps ONE active dataset and ONE active model in memory (`STATE`).
`/run` (space="features") replaces the active model; `/predict` uses it. If nothing has
been fitted yet, `/predict` first fits the default model (K=3, K-Means++, scaled).
"""

from __future__ import annotations

import io
import math
import os
import threading
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from core.clinical_profiler import build_profiles, interpret_patient
from core.evaluation import cluster_metrics, evaluate_k_range
from core.kmeans_scratch import KMeansScratch
from core.preprocessing import (Preprocessor, coerce_numeric, default_features, detect_outcome_column,
                                feature_info, fit_pca, forbidden_features, is_binary, numeric_columns,
                                pca_project, pca_variance)
from data.seed_data import ensure_dataset
from schemas.models import (DatasetSummary, EvaluateRequest, EvaluateResponse, HealthResponse,
                            PredictRequest, PredictResponse, RunRequest, RunResponse)

app = FastAPI(
    title="MedCluster AI — K-Means Clinical Analytics API",
    description="From-scratch K-Means for unsupervised heart-failure patient stratification.",
    version="1.0.0",
)

# CORS — which websites may call this API from the browser:
#   * the local Vite dev / preview servers
#   * every Vercel deployment: https://<anything>.vercel.app (production AND preview URLs)
#   * extra origins from the CORS_ORIGINS env var (comma-separated), e.g. a custom domain:
#       CORS_ORIGINS=https://medcluster.example.com
#   * a different pattern can replace the Vercel one via CORS_ORIGIN_REGEX
LOCAL_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173",
                 "http://localhost:4173", "http://127.0.0.1:4173"]
EXTRA_ORIGINS = [o.strip().rstrip("/") for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()]
ORIGIN_REGEX = os.getenv("CORS_ORIGIN_REGEX", r"https://([a-z0-9-]+\.)*vercel\.app")

app.add_middleware(
    CORSMiddleware,
    allow_origins=LOCAL_ORIGINS + EXTRA_ORIGINS,
    allow_origin_regex=ORIGIN_REGEX,
    allow_credentials=False,       # the API uses no cookies or auth headers
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root() -> Dict[str, str]:
    """Landing response for "/" (Render health checks and people opening the URL)."""
    return {"service": "MedCluster AI API", "status": "ok", "docs": "/docs", "health": "/api/health"}

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
DEFAULT_NAME = "Heart Failure Clinical Records"


# ======================================================================================
# In-memory application state
# ======================================================================================
@dataclass
class ActiveModel:
    model: KMeansScratch
    prep: Preprocessor
    pca: Any
    profiles: List[Dict[str, Any]]


class AppState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.df: pd.DataFrame = pd.DataFrame()
        self.name = DEFAULT_NAME
        self.source = "uci"
        self.model: Optional[ActiveModel] = None

    def load_default(self) -> None:
        path = ensure_dataset()                    # downloads or generates if missing
        self.df = coerce_numeric(pd.read_csv(path))
        self.name, self.source, self.model = DEFAULT_NAME, "default", None


STATE = AppState()
STATE.load_default()


# ======================================================================================
# Helpers
# ======================================================================================
def _clean(value: Any) -> Any:
    """Make numbers JSON-safe (NaN/inf -> None, numpy scalars -> Python)."""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        v = float(value)
        return None if math.isnan(v) or math.isinf(v) else v
    return value


def _resolve_features(df: pd.DataFrame, requested: Optional[List[str]]) -> List[str]:
    """Validate requested features (exist, numeric, no leakage) or fall back to defaults."""
    feats = requested or default_features(df)
    numeric = set(numeric_columns(df))
    banned = set(forbidden_features(df))
    bad = [f for f in feats if f not in df.columns]
    if bad:
        raise HTTPException(400, f"Unknown feature(s): {bad}")
    non_num = [f for f in feats if f not in numeric]
    if non_num:
        raise HTTPException(400, f"Non-numeric feature(s): {non_num}")
    leak = [f for f in feats if f in banned]
    if leak:
        raise HTTPException(400, f"Feature(s) {leak} cause data leakage and cannot be used for training")
    if len(feats) < 2:
        raise HTTPException(400, "Select at least 2 features")
    return list(dict.fromkeys(feats))


def _summary(df: pd.DataFrame) -> Dict[str, Any]:
    numeric = numeric_columns(df)
    stats: Dict[str, Dict[str, Optional[float]]] = {}
    for c in numeric:
        s = df[c].astype(float)
        q = s.quantile([0.25, 0.5, 0.75])
        stats[c] = {k: _clean(v) for k, v in {
            "mean": s.mean(), "std": s.std(), "min": s.min(), "q1": q[0.25], "median": q[0.5],
            "q3": q[0.75], "max": s.max(), "missing": float(s.isna().sum()),
        }.items()}
    corr = df[numeric].corr().round(3)
    preview = df.head(15).astype(object).where(df.head(15).notna(), None)
    return {
        "name": STATE.name,
        "source": STATE.source,
        "rows": int(len(df)),
        "features": list(df.columns),
        "numeric_features": numeric,
        "default_features": default_features(df),
        "forbidden_features": forbidden_features(df),
        "binary_features": [c for c in numeric if is_binary(df[c])],
        "outcome_column": detect_outcome_column(df),
        "summary_stats": stats,
        "correlation_matrix": {
            "features": numeric,
            "matrix": [[_clean(v) for v in row] for row in corr.to_numpy()],
        },
        "preview_rows": [{k: _clean(v) for k, v in r.items()} for r in preview.to_dict("records")],
        "feature_info": {c: feature_info(c) for c in numeric},
    }


def _fit(req: RunRequest) -> Dict[str, Any]:
    """The full modelling pipeline behind /api/kmeans/run."""
    df = STATE.df
    feats = _resolve_features(df, req.features)
    outcome = detect_outcome_column(df)

    # 1) preprocessing (impute -> IQR capping -> z-score)
    prep = Preprocessor(feats, scale=req.scale, clip_outliers=req.clip_outliers).fit(df)
    X = prep.transform(df)

    # 2) PCA (fitted on the model-space matrix, for visualisation)
    pca = fit_pca(X, 3, req.seed)
    P2, P3 = pca_project(pca, X, 2), pca_project(pca, X, 3)

    # 3) K-Means — in the full clinical space, or in PCA-2D for the simulator
    X_fit = P2 if req.space == "pca2d" else X
    model = KMeansScratch(n_clusters=req.k, init=req.init_method, max_iter=req.max_iter,
                          random_state=req.seed, n_init=req.n_init).fit(X_fit)
    labels = model.labels_

    # 4) history in 2-D (project each iteration's centroids onto PC1/PC2)
    history_2d = []
    for h in model.history:
        C = np.asarray(h["centroids"])
        C2 = C if req.space == "pca2d" else pca_project(pca, C, 2)
        history_2d.append({**h, "centroids": C2.tolist()})

    # 5) metrics (in the space K-Means used) + "fair" silhouette in z-space
    metrics = cluster_metrics(X_fit, labels)
    sil_std = cluster_metrics(prep.standardized(df), labels)["silhouette"]

    # 6) clinical profiles (centroids back in clinical units)
    if req.space == "pca2d":   # 2-D centroids cannot be inverted -> use member means
        raw = prep.clean(df).to_numpy()
        cent_clin = np.array([raw[labels == k].mean(0) if np.any(labels == k) else raw.mean(0)
                              for k in range(req.k)])
        cent_model = None
    else:
        cent_clin = prep.inverse_transform(model.centroids_)
        cent_model = model.centroids_
    profiles = build_profiles(df, labels, cent_clin, prep, outcome)

    C2 = model.centroids_ if req.space == "pca2d" else pca_project(pca, cent_model, 2)
    C3 = (np.hstack([model.centroids_, np.zeros((req.k, 1))]) if req.space == "pca2d"
          else pca_project(pca, cent_model, 3))

    # 7) per-patient records for hover tooltips / tables (ORIGINAL units)
    raw_df = df[feats].astype(float)
    patients = []
    for i in range(len(df)):
        rec = {"id": i + 1, "cluster": int(labels[i])}
        rec.update({f: _clean(raw_df.iat[i, j]) for j, f in enumerate(feats)})
        if outcome:
            rec[outcome] = _clean(df[outcome].iat[i])
        patients.append(rec)

    if req.space == "features" and req.set_active:
        with STATE.lock:
            STATE.model = ActiveModel(model=model, prep=prep, pca=pca, profiles=profiles)

    return {
        "k": req.k, "features": feats, "init_method": req.init_method, "scale": req.scale,
        "clip_outliers": req.clip_outliers, "space": req.space,
        "iterations_count": model.n_iter_, "converged": model.converged_,
        "final_wcss": model.inertia_,
        "silhouette": metrics["silhouette"], "silhouette_standardized": sil_std,
        "davies_bouldin": metrics["davies_bouldin"], "calinski_harabasz": metrics["calinski_harabasz"],
        "pca_variance_ratio": pca_variance(pca, 3),
        "pca_points_2d": np.round(P2, 5).tolist(), "pca_points_3d": np.round(P3, 5).tolist(),
        "pca_centroids_2d": np.asarray(C2).tolist(), "pca_centroids_3d": np.asarray(C3).tolist(),
        "labels": labels.astype(int).tolist(),
        "history_2d": history_2d,
        "cluster_profiles": profiles,
        "patients": patients,
        "outcome_column": outcome,
        "feature_info": {f: feature_info(f) for f in feats},
    }


# ======================================================================================
# Endpoints
# ======================================================================================
@app.get("/api/health", response_model=HealthResponse)
def health() -> Dict[str, Any]:
    return {"status": "ok", "active_dataset": STATE.name, "rows": int(len(STATE.df)),
            "model_fitted": STATE.model is not None}


@app.get("/api/dataset/summary", response_model=DatasetSummary)
def dataset_summary() -> Dict[str, Any]:
    return _summary(STATE.df)


@app.post("/api/dataset/upload", response_model=DatasetSummary)
async def dataset_upload(file: UploadFile = File(...)) -> Dict[str, Any]:
    content = await file.read()
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File too large (max 10 MB)")
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(400, f"Could not parse CSV: {exc}") from exc
    df.columns = [str(c).strip() for c in df.columns]
    df = coerce_numeric(df)
    if len(df) < 10:
        raise HTTPException(400, "Dataset must contain at least 10 rows")
    if len(default_features(df)) < 2:
        raise HTTPException(400, "Need at least 2 continuous numeric columns to cluster")
    with STATE.lock:
        STATE.df = df.reset_index(drop=True)
        STATE.name = (file.filename or "Custom dataset").rsplit(".", 1)[0]
        STATE.source = "upload"
        STATE.model = None          # the old model belongs to the old dataset
    return _summary(STATE.df)


@app.post("/api/dataset/reset", response_model=DatasetSummary)
def dataset_reset() -> Dict[str, Any]:
    with STATE.lock:
        STATE.load_default()
    return _summary(STATE.df)


@app.post("/api/kmeans/run", response_model=RunResponse)
def kmeans_run(req: RunRequest) -> Dict[str, Any]:
    return _fit(req)


@app.post("/api/kmeans/evaluate", response_model=EvaluateResponse)
def kmeans_evaluate(req: EvaluateRequest) -> Dict[str, Any]:
    df = STATE.df
    feats = _resolve_features(df, req.features)
    prep = Preprocessor(feats, scale=req.scale, clip_outliers=req.clip_outliers).fit(df)
    X = prep.transform(df)
    result = evaluate_k_range(X, 2, req.k_max, req.init_method, req.seed, req.n_init)
    return {**result, "features": feats, "scale": req.scale, "clip_outliers": req.clip_outliers}


@app.post("/api/kmeans/predict", response_model=PredictResponse)
def kmeans_predict(req: PredictRequest) -> Dict[str, Any]:
    if STATE.model is None:     # nothing fitted yet -> fit the default clinical model
        _fit(RunRequest())
    am = STATE.model
    feats = am.prep.features
    unknown = [f for f in req.patient_values if f not in feats]
    if unknown:
        raise HTTPException(400, f"Feature(s) {unknown} are not part of the active model {feats}")

    used = {f: float(req.patient_values[f]) if req.patient_values.get(f) is not None
            else float(am.prep.medians[f]) for f in feats}
    x = am.prep.transform_one(used)                 # same capping + scaling as training
    pred = am.model.predict_single(x)
    k = pred["assigned_cluster"]
    profile = am.profiles[k]
    return {
        "cluster_id": k,
        "cluster_label": profile["label"],
        "risk_level": profile["risk_level"],
        "color": profile["color"],
        "distances": pred["distances_to_centroids"],
        "confidence": pred["confidence_score"],
        "pca_coords_2d": pca_project(am.pca, x[None, :], 2)[0].tolist(),
        "pca_coords_3d": pca_project(am.pca, x[None, :], 3)[0].tolist(),
        "clinical_interpretation": interpret_patient(used, profile, pred["distances_to_centroids"], k),
        "profile": profile,
        "used_values": used,
        "model_k": am.model.n_clusters,
        "features": feats,
    }

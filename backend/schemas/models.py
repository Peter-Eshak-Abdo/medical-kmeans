"""
models.py — Pydantic schemas: they VALIDATE every request body automatically
(wrong types / out-of-range values -> HTTP 422) and DOCUMENT every response in the
interactive Swagger UI at http://localhost:8000/docs.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


# ======================================================================================
# Requests
# ======================================================================================
class RunRequest(BaseModel):
    """Body of POST /api/kmeans/run."""
    features: Optional[List[str]] = Field(None, description="Columns to cluster on (default: core biomarkers)")
    k: int = Field(3, ge=2, le=10, description="Number of clusters K")
    init_method: Literal["kmeans++", "random"] = "kmeans++"
    scale: bool = Field(True, description="Apply StandardScaler (z-score)")
    clip_outliers: bool = Field(True, description="Apply IQR outlier capping")
    seed: int = Field(42, description="Random seed (reproducibility)")
    n_init: int = Field(10, ge=1, le=50, description="Restarts; best WCSS is kept")
    max_iter: int = Field(100, ge=1, le=1000)
    space: Literal["features", "pca2d"] = Field(
        "features",
        description="'features' = cluster in the full clinical space (the real model); "
                    "'pca2d' = cluster the 2-D PCA projection (used by the Tab-1 simulator so "
                    "the Voronoi regions drawn on screen are exact)",
    )
    set_active: bool = Field(True, description="Store this model for /api/kmeans/predict")


class EvaluateRequest(BaseModel):
    """Body of POST /api/kmeans/evaluate."""
    features: Optional[List[str]] = None
    scale: bool = True
    clip_outliers: bool = True
    k_max: int = Field(10, ge=3, le=15)
    init_method: Literal["kmeans++", "random"] = "kmeans++"
    seed: int = 42
    n_init: int = Field(10, ge=1, le=50)


class PredictRequest(BaseModel):
    """Body of POST /api/kmeans/predict. Missing features are filled with the cohort median."""
    patient_values: Dict[str, Optional[float]]


# ======================================================================================
# Responses
# ======================================================================================
class HealthResponse(BaseModel):
    status: str
    active_dataset: str
    rows: int
    model_fitted: bool


class DatasetSummary(BaseModel):
    name: str
    source: str
    rows: int
    features: List[str]
    numeric_features: List[str]
    default_features: List[str]
    forbidden_features: List[str]
    binary_features: List[str]
    outcome_column: Optional[str]
    summary_stats: Dict[str, Dict[str, Optional[float]]]
    correlation_matrix: Dict[str, Any]
    preview_rows: List[Dict[str, Any]]
    feature_info: Dict[str, Dict[str, Any]]


class HistoryStep(BaseModel):
    iteration: int
    centroids: List[List[float]]
    labels: List[int]
    wcss: float
    centroid_shift: float


class RunResponse(BaseModel):
    k: int
    features: List[str]
    init_method: str
    scale: bool
    clip_outliers: bool
    space: str
    iterations_count: int
    converged: bool
    final_wcss: float
    silhouette: Optional[float]
    silhouette_standardized: Optional[float]
    davies_bouldin: Optional[float]
    calinski_harabasz: Optional[float]
    pca_variance_ratio: List[float]
    pca_points_2d: List[List[float]]
    pca_points_3d: List[List[float]]
    pca_centroids_2d: List[List[float]]
    pca_centroids_3d: List[List[float]]
    labels: List[int]
    history_2d: List[HistoryStep]
    cluster_profiles: List[Dict[str, Any]]
    patients: List[Dict[str, Any]]
    outcome_column: Optional[str]
    feature_info: Dict[str, Dict[str, Any]]


class EvaluateResponse(BaseModel):
    k_values: List[int]
    wcss_k_values: List[int]
    wcss: List[float]
    elbow_k: int
    silhouette: List[Optional[float]]
    davies_bouldin: List[Optional[float]]
    calinski_harabasz: List[Optional[float]]
    best_silhouette_k: int
    best_davies_bouldin_k: int
    best_calinski_harabasz_k: int
    silhouette_samples_by_k: Dict[str, Any]
    features: List[str]
    scale: bool
    clip_outliers: bool


class PredictResponse(BaseModel):
    cluster_id: int
    cluster_label: str
    risk_level: str
    color: str
    distances: List[float]
    confidence: float
    pca_coords_2d: List[float]
    pca_coords_3d: List[float]
    clinical_interpretation: Dict[str, Any]
    profile: Dict[str, Any]
    used_values: Dict[str, float]
    model_k: int
    features: List[str]

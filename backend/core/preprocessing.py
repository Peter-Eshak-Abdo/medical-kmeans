"""
preprocessing.py — Everything that happens to the data BEFORE K-Means sees it.

Pipeline (each step can be switched on/off from the UI):

  raw CSV  ->  1) select clinical features (never `time`, never `DEATH_EVENT`)
           ->  2) impute missing values with the column median
           ->  3) IQR outlier capping (Winsorisation) [optional]
           ->  4) StandardScaler z = (x - mean) / std  [optional]
           ->  K-Means
           ->  PCA (2D + 3D) for visualisation only

WHY SCALING MATTERS: Euclidean distance adds squared differences of every feature.
`platelets` (~250,000) varies ~100,000x more than `serum_creatinine` (~1.2), so
without scaling the distance is basically |platelets_i - platelets_j| and K-Means
just slices the patients into platelet "stripes". Z-scores give every biomarker
mean 0 and std 1, i.e. an equal vote in the distance.

WHY OUTLIER CAPPING: K-Means minimises SQUARED distance, so one extreme value
(e.g. CPK = 7861) pulls a centroid strongly toward itself. Capping each feature to
[Q1 - 1.5*IQR, Q3 + 1.5*IQR] limits that influence without deleting patients.

DATA LEAKAGE: `time` (follow-up days) is shorter for patients who died, and
`DEATH_EVENT` IS the outcome — using either would leak the answer into the clusters.
They are excluded from training and only used afterwards for clinical validation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

# The 6 core continuous biomarkers recommended by the specification.
CORE_FEATURES: List[str] = [
    "age", "creatinine_phosphokinase", "ejection_fraction",
    "platelets", "serum_creatinine", "serum_sodium",
]

# Columns that must never be used to FIT K-Means (leakage / outcome).
LEAKAGE_COLUMNS = {"time"}
OUTCOME_CANDIDATES = ["DEATH_EVENT", "death_event", "Outcome", "outcome", "target", "Target"]

# Human-friendly metadata for known clinical features (units + normal reference range).
FEATURE_INFO: Dict[str, Dict] = {
    "age": {"label": "Age", "unit": "years", "normal": None, "normal_text": "Adult patients 40–95"},
    "creatinine_phosphokinase": {"label": "CPK Enzyme", "unit": "mcg/L", "normal": [10, 120],
                                 "normal_text": "Normal 10–120 mcg/L"},
    "ejection_fraction": {"label": "Ejection Fraction", "unit": "%", "normal": [50, 70],
                          "normal_text": "Normal 50–70 % (HFrEF < 40 %)"},
    "platelets": {"label": "Platelets", "unit": "kiloplatelets/mL", "normal": [150000, 450000],
                  "normal_text": "Normal 150k–450k /mL"},
    "serum_creatinine": {"label": "Serum Creatinine", "unit": "mg/dL", "normal": [0.6, 1.3],
                         "normal_text": "Normal 0.6–1.3 mg/dL"},
    "serum_sodium": {"label": "Serum Sodium", "unit": "mEq/L", "normal": [135, 145],
                     "normal_text": "Normal 135–145 mEq/L"},
}


def feature_info(name: str) -> Dict:
    """Metadata for a feature; unknown (uploaded) features get a generic description."""
    info = FEATURE_INFO.get(name)
    if info:
        return {"name": name, **info}
    return {"name": name, "label": name.replace("_", " ").title(), "unit": "", "normal": None,
            "normal_text": ""}


# --------------------------------------------------------------------------------------
# Column detection helpers (dataset-agnostic: works for any uploaded medical CSV)
# --------------------------------------------------------------------------------------
def coerce_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Convert columns that are 'mostly numbers' (>= 90 %) to numeric dtype."""
    out = df.copy()
    for col in out.columns:
        if not pd.api.types.is_numeric_dtype(out[col]):
            conv = pd.to_numeric(out[col], errors="coerce")
            if conv.notna().mean() >= 0.9:
                out[col] = conv
    return out


def detect_outcome_column(df: pd.DataFrame) -> Optional[str]:
    """Find a binary 0/1 outcome column usable for post-hoc validation (e.g. DEATH_EVENT)."""
    for name in OUTCOME_CANDIDATES:
        if name in df.columns:
            vals = set(pd.to_numeric(df[name], errors="coerce").dropna().unique().tolist())
            if vals and vals <= {0, 1}:
                return name
    return None


def is_binary(series: pd.Series) -> bool:
    vals = series.dropna().unique()
    return len(vals) <= 2


def is_id_like(name: str, series: pd.Series) -> bool:
    """An identifier column (e.g. 'id', 'patient_id' with all-unique integers)."""
    lname = name.lower()
    return (lname in {"id", "index", "unnamed: 0"} or lname.endswith("_id")) and series.is_unique


def numeric_columns(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]


def default_features(df: pd.DataFrame) -> List[str]:
    """
    Default clustering features:
      * Heart Failure dataset -> the 6 core biomarkers.
      * Any other CSV -> all continuous numeric columns except outcome/binary/id/leakage.
    """
    if all(f in df.columns for f in CORE_FEATURES):
        return list(CORE_FEATURES)
    outcome = detect_outcome_column(df)
    return [
        c for c in numeric_columns(df)
        if c != outcome and c not in LEAKAGE_COLUMNS and not is_binary(df[c]) and not is_id_like(c, df[c])
    ]


def forbidden_features(df: pd.DataFrame) -> List[str]:
    """Columns the API refuses to train on (leakage + outcome)."""
    out = [c for c in df.columns if c in LEAKAGE_COLUMNS]
    oc = detect_outcome_column(df)
    if oc:
        out.append(oc)
    return out


# --------------------------------------------------------------------------------------
# The fitted preprocessing pipeline
# --------------------------------------------------------------------------------------
@dataclass
class Preprocessor:
    """
    Learns (fit) and applies (transform) imputation, IQR capping and z-scoring.

    Everything is stored so that a NEW patient can be transformed exactly like the
    training data, and centroids can be mapped BACK to clinical units.
    """
    features: List[str]
    scale: bool = True
    clip_outliers: bool = True
    medians: Dict[str, float] = field(default_factory=dict)
    lower: Dict[str, float] = field(default_factory=dict)
    upper: Dict[str, float] = field(default_factory=dict)
    mean_: Optional[np.ndarray] = None
    std_: Optional[np.ndarray] = None

    def fit(self, df: pd.DataFrame) -> "Preprocessor":
        data = df[self.features].astype(float)
        self.medians = data.median().to_dict()
        data = data.fillna(self.medians)
        for f in self.features:
            q1, q3 = np.percentile(data[f], [25, 75])
            iqr = q3 - q1
            self.lower[f] = float(q1 - 1.5 * iqr)   # Tukey fences
            self.upper[f] = float(q3 + 1.5 * iqr)
        capped = self._cap(data)
        self.mean_ = capped.mean(axis=0).to_numpy()
        std = capped.std(axis=0, ddof=0).to_numpy()   # population std, like StandardScaler
        self.std_ = np.where(std > 0, std, 1.0)        # avoid division by zero
        return self

    def _cap(self, data: pd.DataFrame) -> pd.DataFrame:
        if not self.clip_outliers:
            return data
        return data.clip(lower=pd.Series(self.lower), upper=pd.Series(self.upper), axis=1)

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """Imputed + (optionally) capped data, still in ORIGINAL clinical units."""
        data = df[self.features].astype(float).fillna(self.medians)
        return self._cap(data)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Return the matrix K-Means is trained on."""
        X = self.clean(df).to_numpy(dtype=float)
        if self.scale:
            X = (X - self.mean_) / self.std_            # z = (x - mean) / std
        return X

    def transform_one(self, values: Dict[str, float]) -> np.ndarray:
        """Transform a single patient given as {feature: value}; missing -> median."""
        row = {f: float(values[f]) if values.get(f) is not None else self.medians[f] for f in self.features}
        return self.transform(pd.DataFrame([row]))[0]

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        """Back to original clinical units:  x = z * std + mean  (identity if not scaled)."""
        X = np.asarray(X, dtype=float)
        return X * self.std_ + self.mean_ if self.scale else X.copy()

    def standardized(self, df: pd.DataFrame) -> np.ndarray:
        """Z-scored version regardless of `scale` (used for FAIR metric comparisons)."""
        X = self.clean(df).to_numpy(dtype=float)
        return (X - self.mean_) / self.std_


def fit_pca(X: np.ndarray, n_components: int = 3, random_state: int = 42) -> PCA:
    """PCA projection used ONLY for visualisation (K-Means runs in the full space)."""
    n = max(1, min(n_components, X.shape[1], X.shape[0]))
    return PCA(n_components=n, random_state=random_state).fit(X)


def pca_project(pca: PCA, X: np.ndarray, dims: int) -> np.ndarray:
    """Project and zero-pad to `dims` columns (a 2-feature dataset still gets a 3-D view)."""
    Z = pca.transform(np.asarray(X, dtype=float))[:, :dims]
    if Z.shape[1] < dims:
        Z = np.hstack([Z, np.zeros((Z.shape[0], dims - Z.shape[1]))])
    return Z


def pca_variance(pca: PCA, dims: int = 3) -> List[float]:
    r = list(pca.explained_variance_ratio_[:dims])
    return [float(v) for v in r] + [0.0] * (dims - len(r))

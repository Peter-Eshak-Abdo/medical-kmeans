"""
clinical_profiler.py — Translate clusters (math) into clinical insight (medicine).

For every discovered cluster we compute:
  * patient count and % of the cohort
  * centroid in ORIGINAL clinical units (inverse z-transform:  x = z * std + mean)
  * mean and std of every feature of the cluster's patients (original units)
  * normalised [0, 1] feature means for the radar chart
  * the most distinguishing biomarkers (largest deviation from the cohort average)
  * POST-HOC validation: if an outcome column (DEATH_EVENT) exists, the observed
    mortality rate per cluster is used to label clusters Low / Moderate / High risk.
    The outcome is NEVER used to fit K-Means — it is only looked at afterwards, as an
    independent check that the unsupervised groups are clinically meaningful.
  * Without an outcome column (custom uploads) clusters are ranked by their average
    absolute deviation from the cohort mean and named "Phenotype A, B, C ...".
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from core.preprocessing import Preprocessor, feature_info

RISK_STYLES = {
    "Low-Risk": {"name": "Low-Risk / Stable Phenotype", "color": "#14B8A6"},
    "Moderate-Risk": {"name": "Moderate-Risk Phenotype", "color": "#F59E0B"},
    "High-Risk": {"name": "High-Risk / Critical Phenotype", "color": "#F43F5E"},
}
MODERATE_SHADES = ["#F59E0B", "#A78BFA", "#60A5FA", "#F472B6", "#84CC16", "#FB923C", "#E879F9", "#FACC15"]
PHENOTYPE_COLORS = ["#06B6D4", "#A78BFA", "#F59E0B", "#14B8A6", "#F43F5E", "#60A5FA",
                    "#F472B6", "#84CC16", "#FB923C", "#E879F9"]


def _assign_risk(rates: List[float]) -> List[str]:
    """Rank clusters by observed outcome rate: lowest -> Low, highest -> High, rest Moderate."""
    order = np.argsort(rates)
    levels = ["Moderate-Risk"] * len(rates)
    levels[int(order[0])] = "Low-Risk"
    levels[int(order[-1])] = "High-Risk"
    return levels


def build_profiles(
    df: pd.DataFrame,
    labels: np.ndarray,
    centroids_clinical: np.ndarray,
    prep: Preprocessor,
    outcome_col: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    `centroids_clinical` must already be in ORIGINAL units — the caller obtains it with
    `prep.inverse_transform(model.centroids_)` (x = z * std + mean).
    """
    features = prep.features
    raw = df[features].astype(float).fillna(prep.medians)     # true clinical values
    centroids = np.asarray(centroids_clinical, dtype=float)
    K = centroids.shape[0]
    n = len(df)

    cohort_mean = raw.mean()
    cohort_std = raw.std(ddof=0).replace(0, 1.0)
    # Radar normalisation uses the 5th–95th percentile so a few extreme values
    # (e.g. CPK = 7861) do not flatten every other cluster to ~0.
    lo = raw.quantile(0.05)
    hi = raw.quantile(0.95)
    span = (hi - lo).replace(0, 1.0)

    profiles: List[Dict[str, Any]] = []
    for k in range(K):
        members = raw[labels == k]
        mean = members.mean() if len(members) else cohort_mean
        std = members.std(ddof=0).fillna(0.0) if len(members) else cohort_std * 0
        z_dev = (mean - cohort_mean) / cohort_std                  # deviation in SD units
        top = z_dev.abs().sort_values(ascending=False).index[:3]

        prof: Dict[str, Any] = {
            "cluster_id": k,
            "count": int(len(members)),
            "percentage": round(100.0 * len(members) / n, 2),
            "centroid": {f: float(centroids[k, i]) for i, f in enumerate(features)},
            "mean": {f: float(mean[f]) for f in features},
            "std": {f: float(std[f]) for f in features},
            "normalized_mean": {f: float(np.clip((mean[f] - lo[f]) / span[f], 0, 1)) for f in features},
            "deviation_z": {f: float(z_dev[f]) for f in features},
            "key_biomarkers": [
                {
                    "feature": f, "label": feature_info(f)["label"], "unit": feature_info(f)["unit"],
                    "value": float(mean[f]), "cohort_mean": float(cohort_mean[f]),
                    "direction": "up" if z_dev[f] > 0 else "down", "z": float(z_dev[f]),
                }
                for f in top
            ],
            "outcome_rate": None,
        }
        if outcome_col is not None and outcome_col in df.columns:
            y = pd.to_numeric(df[outcome_col], errors="coerce")[labels == k]
            prof["outcome_rate"] = float(y.mean()) if len(y) else 0.0
            prof["outcome_events"] = int(y.sum()) if len(y) else 0
        profiles.append(prof)

    # ---------------------------- naming / risk badges -----------------------------
    if outcome_col is not None and K >= 2:
        rates = [p["outcome_rate"] for p in profiles]
        levels = _assign_risk(rates)
        for p, lvl in zip(profiles, levels):
            p["risk_level"] = lvl
            p["label"] = RISK_STYLES[lvl]["name"]
            p["color"] = RISK_STYLES[lvl]["color"]
        # K >= 4: several "moderate" clusters -> give each a distinct label and colour,
        # ordered by observed outcome rate (A = lowest), so they stay distinguishable.
        moderate = sorted((i for i, l in enumerate(levels) if l == "Moderate-Risk"), key=lambda i: rates[i])
        if len(moderate) > 1:
            for rank, i in enumerate(moderate):
                profiles[i]["label"] = f"Moderate-Risk Phenotype {chr(65 + rank)}"
                profiles[i]["color"] = MODERATE_SHADES[rank % len(MODERATE_SHADES)]
    else:
        deviation = [np.mean(np.abs(list(p["deviation_z"].values()))) for p in profiles]
        for rank, idx in enumerate(np.argsort(deviation)):
            p = profiles[int(idx)]
            p["risk_level"] = "Unlabeled"
            p["label"] = f"Phenotype {chr(65 + rank)}"
            p["color"] = PHENOTYPE_COLORS[rank % len(PHENOTYPE_COLORS)]

    for p in profiles:  # short descriptive subtitle, e.g. "↓ Ejection Fraction · ↑ Serum Creatinine"
        p["subtitle"] = " · ".join(
            f"{'↑' if b['direction'] == 'up' else '↓'} {b['label']}" for b in p["key_biomarkers"][:2]
        )
    return profiles


def interpret_patient(
    values: Dict[str, float], profile: Dict[str, Any], distances: List[float], cluster_id: int,
) -> Dict[str, Any]:
    """Plain-language explanation of a prediction for the Tab-5 output panel."""
    order = np.argsort(distances)
    nearest = float(distances[cluster_id])
    runner_up = float(distances[int(order[1])]) if len(distances) > 1 else None

    findings = []
    for f, v in values.items():
        info = feature_info(f)
        rng = info.get("normal")
        if not rng or v is None:
            continue
        if v < rng[0]:
            findings.append(f"{info['label']} {v:g} {info['unit']} is BELOW the normal range ({info['normal_text']}).")
        elif v > rng[1]:
            findings.append(f"{info['label']} {v:g} {info['unit']} is ABOVE the normal range ({info['normal_text']}).")

    reason = f"Assigned to Cluster {cluster_id} because its centroid is the nearest (Euclidean distance {nearest:.2f}"
    reason += f" vs. {runner_up:.2f} for the next closest)." if runner_up is not None else ")."
    summary = f"{profile['label']}: {profile['count']} similar patients ({profile['percentage']:.1f}% of cohort)."
    if profile.get("outcome_rate") is not None:
        summary += f" Observed mortality in this group: {100 * profile['outcome_rate']:.1f}% (post-hoc)."
    return {"reason": reason, "summary": summary, "findings": findings}

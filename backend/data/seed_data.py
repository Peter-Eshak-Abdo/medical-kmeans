"""
seed_data.py — Obtain the Heart Failure Clinical Records dataset.

WHAT THIS SCRIPT DOES
---------------------
1. Tries to DOWNLOAD the official UCI file `heart_failure_clinical_records_dataset.csv`
   (Chicco & Jurman, 2020 — 299 patients, 13 columns) from several public mirrors.
2. Validates the download (all 13 expected columns, ~299 rows, numeric values).
3. Saves it next to this script as `heart_failure_clinical_records.csv`.
4. If there is NO internet (or every mirror fails) it GENERATES a realistic,
   clinically-calibrated synthetic dataset with the SAME columns, value ranges and
   approximate statistical distributions, so the application never crashes offline.

Run it directly:
    python data/seed_data.py            # download (or fallback) if the CSV is missing
    python data/seed_data.py --force    # re-download even if the CSV exists
    python data/seed_data.py --synthetic  # force the offline generator (for testing)

It is also imported by `main.py` (function `ensure_dataset()`) on server start-up.
"""

from __future__ import annotations

import argparse
import io
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------------------
# Paths & constants
# --------------------------------------------------------------------------------------
DATA_DIR = Path(__file__).resolve().parent
CSV_PATH = DATA_DIR / "heart_failure_clinical_records.csv"

# Several mirrors of the same official UCI file (tried in order).
SOURCE_URLS = [
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00519/heart_failure_clinical_records_dataset.csv",
    "https://raw.githubusercontent.com/LeoFernanndes/datasets/master/heart_failure_clinical_records_dataset.csv",
    "https://raw.githubusercontent.com/kb22/Heart-Disease-Prediction/master/heart_failure_clinical_records_dataset.csv",
]

# The 13 columns of the official dataset, in their original order.
EXPECTED_COLUMNS = [
    "age", "anaemia", "creatinine_phosphokinase", "diabetes", "ejection_fraction",
    "high_blood_pressure", "platelets", "serum_creatinine", "serum_sodium", "sex",
    "smoking", "time", "DEATH_EVENT",
]


# --------------------------------------------------------------------------------------
# 1) Download path
# --------------------------------------------------------------------------------------
def _validate(df: pd.DataFrame) -> bool:
    """Return True if `df` looks like the genuine Heart Failure dataset."""
    if list(df.columns) != EXPECTED_COLUMNS:
        return False
    if not (250 <= len(df) <= 400):
        return False
    # every column must be numeric and complete
    return bool(df.apply(pd.to_numeric, errors="coerce").notna().all().all())


def download_dataset(timeout: float = 15.0) -> pd.DataFrame | None:
    """Try every mirror in SOURCE_URLS; return the DataFrame of the first valid one."""
    for url in SOURCE_URLS:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "medcluster-seed/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8")
            df = pd.read_csv(io.StringIO(raw))
            df.columns = [c.strip() for c in df.columns]
            if _validate(df):
                print(f"[seed] Downloaded official dataset from: {url}")
                return df
            print(f"[seed] Mirror returned unexpected content, skipping: {url}")
        except Exception as exc:  # network errors, HTTP errors, parse errors ...
            print(f"[seed] Could not download from {url}: {exc.__class__.__name__}: {exc}")
    return None


# --------------------------------------------------------------------------------------
# 2) Offline fallback generator
# --------------------------------------------------------------------------------------
def generate_synthetic_dataset(n: int = 299, seed: int = 2020) -> pd.DataFrame:
    """
    Generate a clinically-calibrated synthetic replica of the Heart Failure dataset.

    Calibration targets (published summary statistics of the real dataset):
        age                       mean ~60.8, sd ~11.9, range 40–95
        creatinine_phosphokinase  right-skewed, median ~250, range 23–7861 mcg/L
        ejection_fraction         mean ~38,  sd ~11.8, range 14–80 %
        platelets                 mean ~263k, sd ~98k, range 25.1k–850k
        serum_creatinine          right-skewed, median ~1.1, range 0.5–9.4 mg/dL
        serum_sodium              mean ~136.6, sd ~4.4, range 113–148 mEq/L
        anaemia 43%, diabetes 42%, high_blood_pressure 35%, sex(male) 65%, smoking 32%
        DEATH_EVENT ~32%, time 4–285 days

    Medical realism: a hidden "severity" variable drives the biomarkers the same way
    the real disease does (older age, lower ejection fraction, higher creatinine and
    lower sodium go together), and the death probability is a logistic function of
    that severity. Hence clustering this data gives clinically meaningful groups.
    """
    rng = np.random.default_rng(seed)
    severity = rng.normal(0.0, 1.0, n)  # latent disease severity (unobserved)

    age = np.clip(np.round(60.8 + 6.0 * severity + rng.normal(0, 10.3, n)), 40, 95)
    ef = np.clip(np.round(38 - 5.5 * severity + rng.normal(0, 10.4, n)), 14, 80)
    creat = np.clip(np.round(np.exp(np.log(1.1) + 0.22 * severity + rng.normal(0, 0.33, n)), 2), 0.5, 9.4)
    sodium = np.clip(np.round(136.6 - 1.6 * severity + rng.normal(0, 4.1, n)), 113, 148)
    cpk = np.clip(np.round(np.exp(rng.normal(np.log(250), 0.95, n))), 23, 7861)
    platelets = np.clip(np.round(rng.normal(263_358, 97_804, n), -2), 25_100, 850_000)

    anaemia = (rng.random(n) < 0.43).astype(int)
    diabetes = (rng.random(n) < 0.42).astype(int)
    hbp = (rng.random(n) < 0.35).astype(int)
    sex = (rng.random(n) < 0.65).astype(int)
    smoking = ((rng.random(n) < 0.32) & ((sex == 1) | (rng.random(n) < 0.15))).astype(int)

    # Outcome: logistic model of severity (+ small effect of hypertension / anaemia)
    logit = -0.95 + 1.35 * severity + 0.25 * hbp + 0.2 * anaemia
    death = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

    # Follow-up time: patients who died had shorter follow-up on average
    time = np.where(death == 1, rng.gamma(2.0, 35.0, n), rng.uniform(30, 285, n))
    time = np.clip(np.round(time), 4, 285).astype(int)

    df = pd.DataFrame({
        "age": age, "anaemia": anaemia, "creatinine_phosphokinase": cpk.astype(int),
        "diabetes": diabetes, "ejection_fraction": ef.astype(int),
        "high_blood_pressure": hbp, "platelets": platelets, "serum_creatinine": creat,
        "serum_sodium": sodium.astype(int), "sex": sex, "smoking": smoking,
        "time": time, "DEATH_EVENT": death,
    })
    return df[EXPECTED_COLUMNS]


# --------------------------------------------------------------------------------------
# 3) Public helper used by the API
# --------------------------------------------------------------------------------------
def ensure_dataset(force: bool = False, synthetic: bool = False) -> Path:
    """Make sure CSV_PATH exists; download it or generate the fallback. Returns the path."""
    if CSV_PATH.exists() and not force and not synthetic:
        return CSV_PATH

    df = None if synthetic else download_dataset()
    if df is None:
        print("[seed] Using the offline clinically-calibrated synthetic generator.")
        df = generate_synthetic_dataset()
    df.to_csv(CSV_PATH, index=False)
    print(f"[seed] Saved {len(df)} rows x {df.shape[1]} columns -> {CSV_PATH}")
    return CSV_PATH


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download / generate the Heart Failure dataset")
    parser.add_argument("--force", action="store_true", help="re-download even if the CSV exists")
    parser.add_argument("--synthetic", action="store_true", help="force the offline generator")
    args = parser.parse_args()
    path = ensure_dataset(force=args.force, synthetic=args.synthetic)
    print(pd.read_csv(path).describe().T.round(2).to_string())
    sys.exit(0)

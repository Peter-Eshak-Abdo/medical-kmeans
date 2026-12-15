# 🫀 MedCluster AI — K-Means Clinical Analytics

**Unsupervised patient stratification of heart-failure patients with K-Means clustering**, built as a from-scratch NumPy implementation and verified against scikit-learn. The project has three parts:

| Deliverable                                          | Technology                                                                       | Location     |
| ---------------------------------------------------- | -------------------------------------------------------------------------------- | ------------ |
| Academic ML notebook (9 sections)                    | Jupyter · NumPy · pandas · Matplotlib · Seaborn · scikit-learn                   | `notebooks/` |
| REST API that computes real K-Means                  | Python · FastAPI · Pydantic                                                      | `backend/`   |
| Interactive teaching and clinical dashboard (5 tabs) | React · Vite · Tailwind CSS · Plotly.js · Framer Motion · Lucide · Axios · KaTeX | `frontend/`  |

> **نبذة بالعربية:** المشروع يطبّق خوارزمية K-Means من الصفر بمكتبة NumPy على بيانات 299 مريض قصور قلب حقيقية (UCI)، لاكتشاف مجموعات مرضى متشابهة **بدون استخدام عمود الوفاة أثناء التدريب**. بعد التدريب نستخدم عمود `DEATH_EVENT` فقط للتحقق من أن المجموعات لها معنى طبي (معدل الوفاة: حوالي 18٪ في المجموعة المستقرة مقابل حوالي 60٪ في المجموعة الحرجة). كل ملف في المشروع يحتوي على شرح تفصيلي (Docstrings وتعليقات) ليسهل على كل عضو في الفريق شرح الجزء الخاص به.

---

## 1. The idea & the mathematics

### 1.1 Problem

Heart-failure patients are heterogeneous. Without being told who is high-risk, can an algorithm discover **natural patient groups (phenotypes)** from routine blood tests? This is **unsupervised learning**: there are no labels during training.

### 1.2 Dataset

_Heart Failure Clinical Records_ (Chicco & Jurman 2020, UCI ML Repository): 299 patients, 13 columns.

| Role                                              | Columns                                                                                                 |
| ------------------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| **Clustering features** (6 continuous biomarkers) | `age`, `creatinine_phosphokinase`, `ejection_fraction`, `platelets`, `serum_creatinine`, `serum_sodium` |
| Descriptive only                                  | `anaemia`, `diabetes`, `high_blood_pressure`, `sex`, `smoking`                                          |
| **Excluded: data leakage**                        | `time` (patients who died had shorter follow-up)                                                        |
| **Excluded: outcome** (post-hoc validation only)  | `DEATH_EVENT`                                                                                           |

### 1.3 K-Means objective (WCSS / inertia)

$$J = \sum_{k=1}^{K} \sum_{x_i \in C_k} \lVert x_i - \mu_k \rVert_2^2$$

### 1.4 Lloyd's algorithm

Repeat until $\max_k \lVert \mu_k^{(t)} - \mu_k^{(t-1)} \rVert < 10^{-4}$:

1. **Phase A, assignment:** $c_i = \arg\min_k \lVert x_i - \mu_k \rVert^2$ (each patient joins the nearest centroid).
2. **Phase B, update:** $\mu_k = \frac{1}{|C_k|}\sum_{x_i\in C_k} x_i$ (each centroid moves to the mean of its patients).

Both phases can only decrease $J$, so the algorithm always converges, possibly to a local minimum.
**Empty cluster rule:** the centroid jumps to the point that is furthest from its own centroid.

### 1.5 Initialisation

- **Random:** $K$ distinct patients chosen uniformly.
- **K-Means++:** the first centroid is uniform; each next one is drawn with $P(x) = D(x)^2 / \sum D(x')^2$, which spreads the starting centroids out. The API also keeps the best of `n_init = 10` restarts.

### 1.6 Why preprocessing is mandatory

- **Z-score scaling** $z = (x-\bar x)/\sigma$: `platelets` (~263,000) would otherwise dominate the Euclidean distance over `serum_creatinine` (~1.4), producing "platelet stripes".
- **IQR capping** to $[Q_1-1.5\,IQR,\; Q_3+1.5\,IQR]$: squared distance makes K-Means sensitive to extreme values such as CPK = 7861.

### 1.7 Evaluation (no labels needed)

| Metric                                  | Better | Idea                                                                                                      |
| --------------------------------------- | ------ | --------------------------------------------------------------------------------------------------------- |
| Elbow                                   | knee   | WCSS vs K; knee = maximum perpendicular distance to the chord $(1,J_1)\to(10,J_{10})$, on normalised axes |
| Silhouette $s(i)=\frac{b-a}{\max(a,b)}$ | ↑      | cohesion vs separation per patient                                                                        |
| Davies-Bouldin                          | ↓      | scatter / centroid separation                                                                             |
| Calinski-Harabasz                       | ↑      | between / within dispersion                                                                               |

**PCA** (2-D / 3-D) is used **only for visualisation**. Clustering runs in the full 6-D space.

### 1.8 Key results on the real data (K = 3, scaled + capped, K-Means++, n_init = 10)

| Cluster              | Patients | Profile                                            | Observed mortality (post-hoc) |
| -------------------- | -------- | -------------------------------------------------- | ----------------------------- |
| Low-Risk / Stable    | 146      | ↑ sodium, normal creatinine                        | ≈ 18 %                        |
| Moderate-Risk        | 67       | ↑ CPK enzyme                                       | ≈ 27 %                        |
| High-Risk / Critical | 86       | ↓ ejection fraction, ↑ creatinine, ↓ sodium, older | ≈ 60 %                        |

χ² test of cluster vs. mortality: p ≈ 5·10⁻¹¹. K-Means found these risk strata **without ever seeing the outcome**.

---

## 2. Project structure

```text
medical-kmeans/
├── README.md
├── notebooks/
│   └── KMeans_Medical_Clustering.ipynb   # 9-section notebook, executed (outputs + plots saved)
├── backend/
│   ├── requirements.txt
│   ├── main.py                           # FastAPI app, CORS, in-memory state, all endpoints
│   ├── data/
│   │   ├── seed_data.py                  # downloads the UCI CSV; offline realistic generator fallback
│   │   └── heart_failure_clinical_records.csv
│   ├── core/
│   │   ├── kmeans_scratch.py             # KMeansScratch: NumPy K-Means / K-Means++ + history + predict_single
│   │   ├── preprocessing.py              # feature selection, leakage guard, IQR capping, z-score, PCA
│   │   ├── evaluation.py                 # elbow detection, silhouette (+ per-sample), DBI, CHI, K sweep
│   │   └── clinical_profiler.py          # clinical-unit centroids, radar values, risk / phenotype labels
│   ├── schemas/
│   │   └── models.py                     # Pydantic request / response models
│   └── tests/
│       └── test_backend.py               # automated verification checklist (31 tests)
└── frontend/
    ├── package.json · vite.config.js · tailwind.config.js · postcss.config.js · index.html
    └── src/
        ├── main.jsx · App.jsx · index.css     # entry point, shell + lazy tab routing, theme
        ├── api/client.js                      # Axios wrapper for the API
        ├── context/AppContext.jsx             # global state shared by the tabs (pipeline, K, model)
        ├── lib/kmeans.js                      # JS port of KMeansScratch (synthetic simulator mode)
        ├── lib/theme.js                       # colours + dark Plotly layout
        ├── components/
        │   ├── Header.jsx                     # title, dataset badge, active K, numbered tabs
        │   ├── MetricCard.jsx                 # glass KPI card, Card, Toggle, Segmented, Spinner
        │   ├── FormulaBox.jsx                 # KaTeX formula card (glows when active)
        │   └── Plot.jsx                       # Plotly.js React wrapper
        └── pages/
            ├── SimulatorTab.jsx               # Tab 1
            ├── DatasetLabTab.jsx              # Tab 2
            ├── EvaluationTab.jsx              # Tab 3
            ├── ClusterVizTab.jsx              # Tab 4
            └── PredictorTab.jsx               # Tab 5
```

### 2.1 Backend modules

- **`kmeans_scratch.py`**: `KMeansScratch(n_clusters, init, max_iter, tol, random_state, n_init)`. `fit()` records `history` entries `{iteration, centroids, labels, wcss, centroid_shift}`. `predict_single()` returns `assigned_cluster`, `distances_to_centroids`, and `confidence_score` $=\frac{1/d_{assigned}}{\sum_k 1/d_k}$.
- **`preprocessing.py`**: the `Preprocessor` class learns medians, Tukey fences, mean and std; it transforms the training data **and** new patients identically, and inverse-transforms centroids to clinical units. Columns are detected automatically for uploaded CSVs.
- **`evaluation.py`**: the K sweep (WCSS for K = 1..10; metrics and per-patient silhouettes for K = 2..10) and elbow detection.
- **`clinical_profiler.py`**: per-cluster count, %, centroid, mean ± std (original units), radar values normalised to the 5th–95th percentile, key biomarkers (↑/↓ in SD units), and the outcome rate. Labels are _Low / Moderate / High-Risk_ when `DEATH_EVENT` exists, otherwise _Phenotype A, B, C…_.

### 2.2 Frontend tabs

1. **How K-Means Works (Simulator):** a canvas with Voronoi regions, pulsing star centroids, dotted centroid trails, and separate Phase A / Phase B steps. Controls: `Initialize`, `Next Step`, `Auto Play/Pause`, `Reset`, and speed 0.5x/1x/2x; live WCSS chart and the active formula. _Synthetic 2D_ mode runs in the browser, and you can click to add patients or outliers. _Medical PCA 2D_ mode is computed by the backend in PCA space, so the regions shown are exact.
2. **Medical Data & Scaling:** upload a CSV, select features (leakage columns are locked), toggle StandardScaler and IQR capping, and compare unscaled vs scaled clusters side by side with the silhouette delta. Also shows feature ranges, the first 15 patients, and a correlation heatmap.
3. **Optimal K & Metrics:** the K = 2..10 sweep, a 2×2 grid of the 4 metric charts with the best K starred, an interactive silhouette knife plot, and **Use Optimal K in Clinical Dashboard**, which sets the global K and opens Tab 4.
4. **Clinical Clusters (2D/3D):** a Plotly PCA scatter (2D, or 3D you can rotate) with medical hover cards and explained variance. Profile cards show clinical units, ↑/↓ markers, and a post-hoc mortality bar with the _"Label NOT used during training"_ badge. Also includes a multi-cluster radar chart.
5. **Live Patient Predictor:** 3 presets (_Healthy/Stable_, _Moderate-Risk_, _Critical Heart Failure_), sliders with normal ranges, an animated risk badge with an explanation, a distance bar chart, and a mini PCA map with a pulsing white star for the new patient.

> **A note on the silhouette in Tab 2.** Unscaled K-Means gets a _higher_ silhouette in raw units (≈ 0.57) only because platelets dominate the distance, which collapses the problem to 1-D. Evaluated fairly in the standardised space, scaling roughly doubles the score (0.073 → 0.174). The UI shows both numbers.

---

## 3. API reference (`http://localhost:8000`, interactive docs at `/docs`)

| Method | Endpoint               | Body                                                                                                            | Returns                                                                                                                                                                                                                                    |
| ------ | ---------------------- | --------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| GET    | `/api/health`          | —                                                                                                               | `{status, active_dataset, rows, model_fitted}`                                                                                                                                                                                             |
| GET    | `/api/dataset/summary` | —                                                                                                               | `{name, rows, features, numeric_features, default_features, forbidden_features, summary_stats, correlation_matrix, preview_rows, feature_info, …}`                                                                                         |
| POST   | `/api/dataset/upload`  | multipart `file` (CSV ≤ 10 MB)                                                                                  | summary of the new dataset (numeric columns detected automatically)                                                                                                                                                                        |
| POST   | `/api/dataset/reset`   | —                                                                                                               | switch back to Heart Failure (helper endpoint)                                                                                                                                                                                             |
| POST   | `/api/kmeans/run`      | `{features, k, init_method, scale, clip_outliers, seed, n_init=10, space="features"\|"pca2d", set_active=true}` | `{iterations_count, converged, final_wcss, silhouette, silhouette_standardized, davies_bouldin, calinski_harabasz, pca_variance_ratio, pca_points_2d, pca_points_3d, pca_centroids_2d/3d, labels, history_2d, cluster_profiles, patients}` |
| POST   | `/api/kmeans/evaluate` | `{features, scale, clip_outliers, k_max=10, n_init=10}`                                                         | `{k_values, wcss_k_values, wcss, elbow_k, silhouette, davies_bouldin, calinski_harabasz, best_*_k, silhouette_samples_by_k}`                                                                                                               |
| POST   | `/api/kmeans/predict`  | `{patient_values: {age: 68, ejection_fraction: 25, …}}` (missing values are filled with the median)             | `{cluster_id, cluster_label, risk_level, color, distances, confidence, pca_coords_2d, clinical_interpretation, profile}`                                                                                                                   |

Validation: `k` must be between 2 and 10 (otherwise 422). Using `time` or `DEATH_EVENT` as a feature returns 400 (leakage). Unknown or non-numeric features return 400.

---

## 4. Installation & running (Windows / macOS / Linux)

Requirements: **Python ≥ 3.10** and **Node.js ≥ 18**.

```bash
# ---- Backend (terminal 1) ----
cd backend
python -m venv venv
# Windows:  venv\Scripts\activate        macOS/Linux:  source venv/bin/activate
pip install -r requirements.txt
python data/seed_data.py                  # downloads the UCI CSV (offline -> realistic generator)
uvicorn main:app --reload --port 8000     # http://localhost:8000/docs

# ---- Frontend (terminal 2) ----
cd frontend
npm install
npm run dev                               # http://localhost:5173
```

### Tests & notebook

```bash
cd backend
python -m pytest -v tests                 # 31 automated checks
cd ../notebooks
../backend/venv/Scripts/jupyter nbconvert --to notebook --execute --inplace KMeans_Medical_Clustering.ipynb
#   (macOS/Linux: ../backend/venv/bin/jupyter ...)
cd ../frontend && npm run build           # production build -> dist/
```

### Verification checklist (all checked)

- [x] `KMeansScratch` WCSS equals `sklearn.cluster.KMeans` WCSS (|Δ| < 1e-2; measured ≤ 5e-13 on scaled data, identical partitions) when both start from the same seeded centroids.
- [x] Toggling StandardScaler changes the clusters and the silhouette (fair score 0.073 → 0.174).
- [x] The simulator animates Phase A / Phase B and stops at convergence (synthetic and medical modes).
- [x] Tab 3 renders all 4 evaluation charts and the knife plot with no console errors.
- [x] Tab 4 renders 2D and rotatable 3D PCA; profile cards use clinical units.
- [x] Tab 5 updates the cluster, distance bars and pulsing star on every preset or slider change.
- [x] The notebook runs top to bottom with zero errors.

---

## 5. Limitations

K must be chosen in advance, and the metrics can disagree (on this data: Elbow → 4, Silhouette/CHI → 2). K-Means is sensitive to scale and outliers, assumes roughly spherical clusters, can stop in local minima (mitigated with K-Means++ and `n_init`), and suits continuous features only. The clusters are **descriptive phenotypes, not a diagnostic tool**.

**Dataset credit:** D. Chicco, G. Jurman, _"Machine learning can predict survival of patients with heart failure from serum creatinine and ejection fraction alone"_, BMC Medical Informatics and Decision Making 20, 16 (2020). UCI ML Repository, CC BY 4.0.

# Medical Patient Stratification Using K-Means Clustering

## Complete Technical Specification & Code Documentation (AI Agent Ready)

> **Purpose of this Document:** This document serves as the complete Software Requirements Specification (SRS), Machine Learning Pipeline blueprint, and Full-Stack Web Application architecture for an academic Machine Learning practical project. It is explicitly structured so that an AI coding assistant (such as **Antigravity** or **Claude**) can read it and generate the entire, bug-free codebase end-to-end.

---

## 1. Project Overview & Academic Scope

- **Course Context:** Machine Learning / Deep Learning Practical Project (Team of 8 Engineering/CS Students).
- **Selected Technique:** **K-Means Clustering** (Unsupervised Learning) — including both a **From-Scratch NumPy implementation** and a **Scikit-Learn production implementation** with **K-Means++** initialization.
- **Domain:** Healthcare / Medical Data Analysis (Unsupervised Patient Phenotyping & Clinical Risk Stratification).
- **Deliverables Built from this Spec:**
  1. **Academic ML Pipeline & Jupyter Notebook** (`notebooks/KMeans_Medical_Clustering.ipynb`) for clean code review, data science rigor, and clinical analysis.
  2. **Backend API (`FastAPI` + `Python`)** serving real K-Means computations, iteration-by-iteration history for animation, evaluation metrics, and live patient prediction.
  3. **Interactive Educational Web Application (`React` + `Vite` + `Tailwind CSS`)** designed both as a live clinical dashboard and as a visual teaching/demo tool for the project video presentation.

---

## 2. Medical Dataset Specification

### 2.1 Primary Recommended Dataset

- **Name:** **Heart Failure Clinical Records Dataset** (UCI Machine Learning Repository / Kaggle: `heart_failure_clinical_records_dataset.csv`).
- **Why This Dataset:**
  - Authentic clinical dataset (299 patients, 13 columns) with strong continuous biomarkers ideal for distance-based clustering.
  - Less frequently duplicated than Breast Cancer or Pima Diabetes, helping satisfy the "no duplicate datasets" rule.
  - Enables clinically meaningful unsupervised grouping (e.g., _Stable Low-Risk_, _Moderate Renal/Age Risk_, _High-Risk Cardiac Dysfunction_).
- **Clinical Features Used for Clustering (Unsupervised — target column excluded during training):**
  1. `age` (Years, continuous)
  2. `creatinine_phosphokinase` (CPK enzyme level in blood, $\text{mcg/L}$)
  3. `ejection_fraction` (Percentage of blood leaving the heart at each contraction, $\%$)
  4. `platelets` (Platelets in blood, $\text{kiloplatelets/mL}$)
  5. `serum_creatinine` (Level of serum creatinine in blood, $\text{mg/dL}$)
  6. `serum_sodium` (Level of serum sodium in blood, $\text{mEq/L}$)
  7. `time` (Follow-up period in days — **NOTE:** Must be excluded from clustering features to prevent data leakage; keep only for optional post-hoc clinical validation).
  - _Binary Clinical Indicators (used for post-hoc cluster profiling, or optionally toggled in UI):_ `anaemia`, `diabetes`, `high_blood_pressure`, `sex`, `smoking`.
  - _Ground-Truth Outcome (NEVER used during K-Means fitting; used ONLY for post-hoc clinical validation of risk rates per cluster):_ `DEATH_EVENT`.

### 2.2 Backup Datasets (Dataset-Agnostic Design)

In case another student team reserves the Heart Failure dataset, the backend and frontend **MUST** support uploading or switching to any tabular medical CSV dataset:

- **Backup 1:** _Maternal Health Risk Dataset_ (`Age`, `SystolicBP`, `DiastolicBP`, `BS`, `BodyTemp`, `HeartRate`).
- **Backup 2:** _Chronic Kidney Disease (CKD) Dataset_ (numeric lab panels: `age`, `bp`, `bgr`, `bu`, `sc`, `sod`, `pot`, `hemo`).
- **Fallback Auto-Generator:** If the CSV file is missing locally on first run, include a `backend/data/seed_data.py` script that downloads the official UCI Heart Failure CSV (or generates a realistic clinically-calibrated synthetic fallback dataset with identical columns and distributions so the app never crashes offline).

---

## 3. Mathematical & Algorithmic Specification

All implementations (both `kmeans_scratch.py` and UI formula panels) must adhere strictly to the following mathematical definitions:

### 3.1 Objective Function (WCSS / Inertia)

Given $N$ patient feature vectors $\{x_1, x_2, \dots, x_N\}$ where $x_i \in \mathbb{R}^d$, K-Means partitions them into $K$ disjoint clusters $C = \{C_1, C_2, \dots, C_K\}$ with centroids $\{\mu_1, \mu_2, \dots, \mu_K\}$ by minimizing the **Within-Cluster Sum of Squares (WCSS)**:

$$J = \sum_{k=1}^{K} \sum_{x_i \in C_k} \| x_i - \mu_k \|_2^2$$

### 3.2 Euclidean Distance Metric

The distance between patient $x_i$ and centroid $\mu_k$ is:

$$d(x_i, \mu_k) = \sqrt{\sum_{j=1}^{d} (x_{ij} - \mu_{kj})^2}$$

### 3.3 Feature Standardization (Critical Preprocessing Step)

Because `platelets` ($\approx 250{,}000$) and `serum_creatinine` ($\approx 1.2$) differ by five orders of magnitude, Z-score standardization is mandatory before computing Euclidean distance:

$$z_{ij} = \frac{x_{ij} - \bar{x}_j}{\sigma_j}$$

_(The web app must also allow toggling scaling OFF to visually demonstrate how unscaled features distort clusters.)_

### 3.4 Initialization Strategies

1. **Random Initialization:** Uniformly sample $K$ distinct data points as initial centroids.
2. **K-Means++ Initialization:**
   - Choose the first centroid $\mu_1$ uniformly at random from the data points.
   - For each remaining point $x$, compute $D(x)$, the shortest distance to any already-chosen centroid.
   - Select the next centroid with probability proportional to squared distance:
     $$P(x) = \frac{D(x)^2}{\sum_{x' \in X} D(x')^2}$$
   - Repeat until $K$ centroids are selected.

### 3.5 Lloyd's Iterative Algorithm

Repeat until convergence ($\max_k \|\mu_k^{(t)} - \mu_k^{(t-1)}\|_2 < \epsilon$ where $\epsilon = 10^{-4}$ or $t = t_{\max}$):

1. **Assignment Step:** Assign each patient $x_i$ to the nearest centroid:
   $$c_i^{(t)} = \arg\min_{k \in \{1, \dots, K\}} \| x_i - \mu_k^{(t-1)} \|_2^2$$
2. **Update Step:** Recompute each centroid as the arithmetic mean of points assigned to it:
   $$\mu_k^{(t)} = \frac{1}{|C_k^{(t)}|} \sum_{x_i \in C_k^{(t)}} x_i$$
   _(Edge-case rule: If a cluster becomes empty, re-initialize its centroid to the data point furthest from its currently assigned centroid.)_

### 3.6 Cluster Evaluation Metrics (Unsupervised)

1. **Elbow Method:** Plot WCSS ($J$) vs. $K \in [1, 10]$ and detect the knee/elbow point automatically using maximum perpendicular distance to the line connecting $(1, J_1)$ and $(10, J_{10})$.
2. **Silhouette Score** ($s \in [-1, 1]$, higher is better):
   $$s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))}$$
   where $a(i)$ is the mean intra-cluster distance and $b(i)$ is the mean nearest-cluster distance.
3. **Davies-Bouldin Index (DBI)** ($\ge 0$, lower is better): measures average similarity ratio of within-cluster scatter to between-cluster separation.
4. **Calinski-Harabasz Index (CHI)** (higher is better): ratio of between-cluster dispersion to within-cluster dispersion.

### 3.7 Dimensionality Reduction for Visualization

- Apply **Principal Component Analysis (PCA)** to project the standardized $d$-dimensional clinical features into 2D ($\text{PC}_1, \text{PC}_2$) and 3D ($\text{PC}_1, \text{PC}_2, \text{PC}_3$) spaces, returning the explained variance ratio for each component.

---

## 4. Complete Project Directory Structure

```text
medical-kmeans/
├── README.md                              # Setup, run instructions, team credits
├── notebooks/
│   └── KMeans_Medical_Clustering.ipynb    # Complete academic ML notebook
├── backend/
│   ├── requirements.txt                   # fastapi, uvicorn, numpy, pandas, scikit-learn, pydantic, python-multipart
│   ├── main.py                            # FastAPI app entry point + CORS setup
│   ├── data/
│   │   ├── heart_failure_clinical_records.csv
│   │   └── seed_data.py                   # Auto-downloader / realistic fallback generator
│   ├── core/
│   │   ├── kmeans_scratch.py              # Custom NumPy K-Means + K-Means++ with iteration history tracking
│   │   ├── preprocessing.py               # Cleaning, IQR outlier capping, StandardScaler, PCA
│   │   ├── evaluation.py                  # Elbow, Silhouette, DBI, CHI, per-sample silhouette values
│   │   └── clinical_profiler.py           # Auto-generates medical cluster labels & risk profiles
│   └── schemas/
│       └── models.py                      # Pydantic request/response schemas
└── frontend/
    ├── package.json                       # react, vite, tailwindcss, lucide-react, plotly.js-dist-min / recharts, framer-motion, axios
    ├── index.html
    ├── tailwind.config.js
    └── src/
        ├── App.jsx                        # Main shell, top navbar, medical theme, tab routing
        ├── api/
        │   └── client.js                  # Axios wrapper for FastAPI endpoints
        ├── components/
        │   ├── Header.jsx                 # Project title, dataset badge, active K indicator
        │   ├── MetricCard.jsx             # Glassmorphic KPI cards
        │   └── FormulaBox.jsx             # Clean math formula display cards
        └── pages/
            ├── SimulatorTab.jsx           # Tab 1: Interactive Step-by-Step K-Means Canvas Simulator
            ├── DatasetLabTab.jsx          # Tab 2: Medical Dataset Explorer + Scaling ON/OFF Proof
            ├── EvaluationTab.jsx          # Tab 3: Elbow Curve, Silhouette Plot, Metrics Table
            ├── ClusterVizTab.jsx          # Tab 4: 2D/3D PCA Scatter + Clinical Cluster Profiles (Radar/Bar)
            └── PredictorTab.jsx           # Tab 5: Live New Patient Risk Stratifier
```

---

## 5. Part A: Academic Jupyter Notebook Specification

Create `notebooks/KMeans_Medical_Clustering.ipynb` structured into **9 clean, well-commented sections** (using Markdown headers before each code block so students can explain every cell easily):

1. **Cell Group 1 — Problem Statement & Library Imports:** Import `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`.
2. **Cell Group 2 — Data Loading & Exploratory Data Analysis (EDA):** Display shape, `.info()`, `.describe()`, missing value check, distributions (histograms + boxplots), and correlation heatmap.
3. **Cell Group 3 — Data Preprocessing & Scaling Proof:**
   - Select the 6 core continuous clinical biomarkers (`age`, `creatinine_phosphokinase`, `ejection_fraction`, `platelets`, `serum_creatinine`, `serum_sodium`).
   - Handle extreme outliers using Winsorization / IQR clipping (explain why K-Means is sensitive to outliers due to squared Euclidean distance).
   - Apply `StandardScaler` and show side-by-side distribution before vs. after scaling.
4. **Cell Group 4 — K-Means Implemented From Scratch (Pure NumPy):**
   - Implement class `KMeansScratch(n_clusters, init='kmeans++', max_iter=100, tol=1e-4, random_state=42)`.
   - Store full history of centroids, labels, and WCSS at every iteration.
   - Plot WCSS convergence curve across iterations.
5. **Cell Group 5 — Verification Against Scikit-Learn:**
   - Run `sklearn.cluster.KMeans` with identical parameters and verify WCSS and cluster assignments match `KMeansScratch`.
6. **Cell Group 6 — Finding Optimal $K$ (Multi-Metric Evaluation):**
   - Loop $K \in \{2, 3, \dots, 10\}$.
   - Plot **Elbow Method (WCSS)**, **Silhouette Score**, **Davies-Bouldin Index**, and **Calinski-Harabasz Index** in a $2 \times 2$ dashboard.
   - Render a detailed Silhouette Diagram for the optimal $K$ (typically $K = 3$).
7. **Cell Group 7 — PCA 2D & 3D Cluster Visualization:**
   - Fit PCA (`n_components=2` and `n_components=3`), print explained variance, and plot colored clusters with prominent centroid markers.
8. **Cell Group 8 — Clinical Cluster Profiling & Medical Validation:**
   - Inverse-transform centroids back to original medical units ($\text{years}$, $\%$, $\text{mg/dL}$).
   - Print a clean comparison table of mean clinical values per cluster.
   - Cross-tabulate unsupervised clusters against `DEATH_EVENT` (post-hoc validation) to prove the clusters naturally separate high-risk vs. low-risk patient phenotypes!
9. **Cell Group 9 — Strengths, Limitations & Comparison:**
   - Show a visual comparison of **Random Init vs. K-Means++** (number of iterations & stability across 10 seeds).
   - Summarize limitations (sensitivity to outliers, spherical cluster assumption, needing $K$ in advance).

---

## 6. Part B: Backend API Specification (`FastAPI`)

Run on `http://localhost:8000` with CORS enabled for `http://localhost:5173`.

### 6.1 Core Module: `backend/core/kmeans_scratch.py`

Must implement `KMeansScratch`:

- `fit(X)` records a list `history` where each step contains:
  - `iteration`: `int`
  - `centroids`: `List[List[float]]`
  - `labels`: `List[int]`
  - `wcss`: `float`
  - `centroid_shift`: `float`
- Supports both `init="random"` and `init="kmeans++"` with configurable `random_state`.
- Includes a helper `predict_single(x_scaled)` returning:
  - `assigned_cluster`: `int`
  - `distances_to_centroids`: `List[float]`
  - `confidence_score`: `float` (normalized inverse-distance ratio).

### 6.2 API Endpoints

| Method | Endpoint               | Purpose                                                              | Request / Query Params                                                                                       | Response Payload                                                                                                                                                                                   |
| :----- | :--------------------- | :------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `GET`  | `/api/health`          | Health check                                                         | None                                                                                                         | `{ "status": "ok", "active_dataset": "..." }`                                                                                                                                                      |
| `GET`  | `/api/dataset/summary` | EDA stats, sample rows, correlations, feature ranges                 | None                                                                                                         | `{ "name", "rows", "features", "numeric_features", "summary_stats", "correlation_matrix", "preview_rows" }`                                                                                        |
| `POST` | `/api/dataset/upload`  | Upload custom medical CSV                                            | `multipart/form-data` (`file`)                                                                               | Auto-detects numeric columns and returns updated summary                                                                                                                                           |
| `POST` | `/api/kmeans/run`      | Run K-Means with full step-by-step history + PCA + clinical profiles | `{ "features": [...], "k": 3, "init_method": "kmeans++", "scale": true, "clip_outliers": true, "seed": 42 }` | `{ "iterations_count", "converged", "final_wcss", "silhouette", "davies_bouldin", "calinski_harabasz", "pca_variance_ratio", "pca_points_2d", "pca_points_3d", "history_2d", "cluster_profiles" }` |
| `POST` | `/api/kmeans/evaluate` | Sweep $K=2 \dots 10$ for Elbow & metrics                             | `{ "features": [...], "scale": true, "clip_outliers": true, "k_max": 10 }`                                   | `{ "k_values": [...], "wcss": [...], "elbow_k": 3, "silhouette": [...], "davies_bouldin": [...], "calinski_harabasz": [...], "silhouette_samples_by_k": {...} }`                                   |
| `POST` | `/api/kmeans/predict`  | Assign a new patient to a cluster using the currently fitted model   | `{ "patient_values": { "age": 68, "ejection_fraction": 25, ... } }`                                          | `{ "cluster_id", "cluster_label", "risk_level", "distances", "pca_coords_2d", "clinical_interpretation" }`                                                                                         |

### 6.3 Clinical Profiler (`backend/core/clinical_profiler.py`)

For each discovered cluster, automatically compute:

- Patient count & percentage of dataset.
- Mean and standard deviation of every feature in **original clinical units**.
- Normalized feature means ($[0, 1]$) for Radar Chart plotting.
- If `DEATH_EVENT` exists in the dataset (post-hoc validation only), compute observed mortality rate per cluster and assign an interpretable badge:
  - **Low-Risk / Stable Phenotype** (Green)
  - **Moderate-Risk Phenotype** (Amber)
  - **High-Risk / Critical Phenotype** (Red)
- If a custom uploaded dataset has no outcome column, rank clusters by average feature deviation and label them `Phenotype A`, `Phenotype B`, `Phenotype C`, etc.

---

## 7. Part C: Interactive Web Application Specification (`React` + `Tailwind`)

### 7.1 Visual Design & UX Theme

- **Theme:** Clean **Medical AI Command Center** (Dark Slate `#0F172A` background with subtle Glassmorphism cards `#1E293B/80`, Medical Cyan `#06B6D4`, Teal `#14B8A6`, Amber `#F59E0B`, and Coral Red `#F43F5E` for risk clusters).
- **Video-Friendly Layout:** Large readable fonts (minimum `14px` body, `24px+` headers), high-contrast charts, generous padding, and zero visual clutter so everything looks crisp when screen-recorded at `1080p`.
- **Persistent Top Navigation Bar:**
  - Logo + Title: **"MedCluster AI — K-Means Clinical Analytics"**
  - 5 clearly numbered navigation tabs matching the exact flow of the educational video:
    1. `1. How K-Means Works (Simulator)`
    2. `2. Medical Data & Scaling`
    3. `3. Optimal K & Metrics`
    4. `4. Clinical Clusters (2D/3D)`
    5. `5. Live Patient Predictor`

### 7.2 Detailed Tab-by-Tab Specification

#### Tab 1: Interactive Algorithm Simulator (`SimulatorTab.jsx`)

- **Purpose:** Visually teach how K-Means works step-by-step during the video!
- **Left Control Panel:**
  - Slider for $K$ (`2` to `6`, default `3`).
  - Radio toggle: **Initialization** (`Random` vs. `K-Means++`).
  - Mode toggle: **Synthetic 2D Demo** (clean visual blobs + clickable canvas to add custom patient points or outliers!) OR **Real Medical PCA 2D Data**.
  - Playback Controls: **`Initialize`**, **`Next Step (Assign / Update)`**, **`Auto Play / Pause`**, **`Reset`**.
  - Animation speed slider (`0.5x`, `1x`, `2x`).
- **Main Interactive Canvas (HTML5 Canvas or SVG):**
  - Displays all data points colored by current cluster assignment.
  - Displays subtle **Voronoi decision boundaries** (shaded background regions showing centroid territory).
  - Displays large pulsing **Centroid stars/crosshairs** with **dotted trails** showing the exact path each centroid traveled from Iteration 0 to Convergence!
  - Explicitly highlights the two sub-phases per iteration: **Phase A: Assignment (points change color + faint lines to nearest centroid)** $\rightarrow$ **Phase B: Update (centroids smoothly glide to cluster means)**.
- **Right Live Telemetry Panel:**
  - Current Iteration number & Status badge (`Initializing` / `Assigning` / `Updating` / `Converged!`).
  - Live **WCSS (Inertia)** counter + mini live line chart dropping with every iteration.
  - Live formula callout showing the active equation (Assignment equation during Phase A, Centroid Mean equation during Phase B).

#### Tab 2: Medical Data & Scaling Proof (`DatasetLabTab.jsx`)

- **Purpose:** Present the medical dataset and visually prove why preprocessing & feature scaling are essential for K-Means.
- **Top Bar:** Dataset info banner (`Heart Failure Clinical Records — 299 Patients`) + **`Upload Custom CSV`** button.
- **Interactive Feature Selector:** Checkboxes to choose which biomarkers feed into K-Means (default: the 6 core continuous features).
- **Preprocessing Controls (Hero Feature for the Video!):**
  - Toggle 1: **`StandardScaler (Z-Score)`** (ON / OFF).
  - Toggle 2: **`IQR Outlier Capping`** (ON / OFF).
  - **Live Side-by-Side Comparison View:** Shows feature ranges (e.g., `platelets: 25,100 - 850,000` vs `serum_creatinine: 0.5 - 9.4`) and a live 2D cluster preview comparing **Unscaled (distorted vertical stripes)** vs. **Scaled (clean balanced clinical clusters)** + live Silhouette score delta!
- **Data Explorer:** Interactive scrollable patient table (first 15 rows) + Feature Correlation Heatmap.

#### Tab 3: Optimal $K$ & Model Evaluation (`EvaluationTab.jsx`)

- **Purpose:** Explain how to scientifically choose $K$ and evaluate clustering without ground-truth labels.
- **Action Button:** **`Run Evaluation Sweep (K = 2 to 10)`**.
- **4 Interactive Charts (2x2 Grid):**
  1. **Elbow Method Chart (WCSS vs. $K$):** Highlights the detected optimal Elbow $K$ with an animated glowing marker and callout tooltip.
  2. **Silhouette Score vs. $K$:** Highlights peak Silhouette $K$.
  3. **Davies-Bouldin Index vs. $K$:** Notes _"Lower is Better"_ with green star on minimum.
  4. **Calinski-Harabasz Index vs. $K$:** Notes _"Higher is Better"_ with peak highlight.
- **Interactive Silhouette Knife Plot:** Dropdown to inspect the per-patient Silhouette width distribution for any $K$, with a dashed vertical line at the average score.
- **Apply Button:** **`Use Optimal K in Clinical Dashboard`** (syncs $K$ globally across Tabs 4 & 5).

#### Tab 4: 2D/3D Clinical Cluster Visualizer (`ClusterVizTab.jsx`)

- **Purpose:** Showcase the final medical clustering results and translate math into clinical insight.
- **Controls:** $K$ selector, Init method (`K-Means++` / `Random`), **`2D PCA` / `3D PCA`** view switcher.
- **Main Visualization (Plotly.js):**
  - Interactive **2D or rotatable 3D PCA Scatter Plot** of all 299 patients.
  - Distinct color per cluster + prominent Centroid markers.
  - Rich hover card on every dot: Patient ID, Cluster, Age, Ejection Fraction, Serum Creatinine, CPK, Sodium.
  - Displays PCA Explained Variance (e.g., `PC1: 28.4% | PC2: 21.1%`).
- **Clinical Profile Cards (Below Chart):**
  - One card per cluster displaying:
    - Cluster Name & Risk Badge (e.g., _Cluster 2 — High-Risk Cardiac/Renal_).
    - Patient count & `%` share.
    - Key distinguishing biomarkers (highlighted arrows $\uparrow$ / $\downarrow$ vs. dataset average).
    - Post-hoc Clinical Outcome Validation bar (observed `DEATH_EVENT` rate per cluster, with a clear disclaimer badge: _"Label NOT used during training — Post-hoc validation only"_).
- **Multi-Cluster Radar Chart:** Overlays all cluster centroids on one normalized radar chart (`Age`, `Ejection Fraction`, `Serum Creatinine`, `CPK`, `Platelets`, `Serum Sodium`) so viewers instantly see what makes each cluster medically unique.

#### Tab 5: Live Patient Risk Stratifier (`PredictorTab.jsx`)

- **Purpose:** Live interactive demo showing how a hospital doctor uses the trained K-Means model on a brand-new incoming patient.
- **Quick Medical Presets (1-Click Demo Buttons for Video!):**
  - **`Load Healthy/Stable Patient`** (e.g., Age 48, EF 55%, Creatinine 0.9, Sodium 139)
  - **`Load Moderate-Risk Patient`** (e.g., Age 65, EF 35%, Creatinine 1.6, Sodium 135)
  - **`Load Critical Heart Failure Patient`** (e.g., Age 78, EF 20%, Creatinine 3.8, Sodium 128)
- **Interactive Clinical Input Sliders:** Sliders + numeric inputs for each active feature with normal clinical reference ranges shown underneath each slider.
- **Live Prediction Output Panel:**
  - Animated Risk Cluster Badge & Clinical Summary.
  - **Distance Breakdown Bar Chart:** Shows exact Euclidean distance in standardized space from this patient to **every** cluster centroid (visually proving _"Assigned to Cluster X because its Euclidean distance is the smallest!"_).
  - **Mini 2D PCA Locator Map:** Shows existing clusters dimmed in the background and plots the **new patient as a pulsing white star** right inside their assigned cluster!

---

## 8. Setup, Run & Verification Checklist

### Local Run Commands

```bash
# 1. Start Backend (FastAPI)
cd backend
python -m venv venv
# Windows: venv\Scripts\activate  |  Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000

# 2. Start Frontend (React + Vite)
cd frontend
npm install
npm run dev
# Opens at http://localhost:5173
```

### Verification Checklist (Must Pass Before Recording Video)

- [ ] `KMeansScratch` in NumPy produces matching WCSS (within $10^{-2}$) to `sklearn.cluster.KMeans` with the same seed.
- [ ] Toggling `StandardScaler` OFF vs. ON in Tab 2 visibly changes cluster quality and Silhouette score.
- [ ] Step-by-step simulator in Tab 1 smoothly animates Phase A (Assign) and Phase B (Update) and stops cleanly at convergence.
- [ ] Tab 3 renders all 4 evaluation charts without console errors.
- [ ] Tab 4 rotates smoothly in 3D PCA mode and displays accurate clinical units (not scaled Z-scores) in the profile cards.
- [ ] Tab 5 updates the predicted cluster, distance bars, and pulsing PCA star immediately upon clicking any preset or dragging any slider.
- [ ] Jupyter Notebook (`KMeans_Medical_Clustering.ipynb`) runs top-to-bottom (`Restart & Run All`) with zero errors.

---

## 9. Ready-to-Paste Master Prompt for Antigravity / Claude

Copy and paste the following prompt along with this entire Markdown file into **Antigravity** or **Claude**:

> **Prompt:**
> Read the attached `kmeans_code_documentation.md` specification carefully and build the complete project end-to-end.
>
> 1. Create the full folder structure (`notebooks/`, `backend/`, `frontend/`, `README.md`).
> 2. Write the complete `backend/` using Python + FastAPI, including `kmeans_scratch.py` (pure NumPy K-Means & K-Means++ with iteration history), `preprocessing.py`, `evaluation.py`, `clinical_profiler.py`, and `seed_data.py` (with automatic UCI Heart Failure CSV download plus a realistic offline fallback generator).
> 3. Write the complete `frontend/` using React + Vite + Tailwind CSS + Plotly.js + Lucide icons implementing all 5 interactive tabs exactly as specified with a sleek dark medical-tech UI, responsive layout, smooth animations, and zero placeholder/mock data (connect all 5 tabs to the live FastAPI backend, with Tab 1 also supporting an interactive client-side 2D synthetic canvas mode).
> 4. Generate the complete `notebooks/KMeans_Medical_Clustering.ipynb` with all 9 sections, rich Matplotlib/Seaborn plots, and clear Markdown explanations.
> 5. Verify that all imports, CORS headers, API routes, and edge cases work cleanly, and provide exact commands to run both servers.

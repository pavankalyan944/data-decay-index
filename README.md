# Data Decay Index (DDI)

**A multi-dimensional score that measures when machine learning models stop being reliable as their data changes over time.**

Machine learning models are trained on yesterday's data but used on today's. When the incoming data changes, a model can silently become less accurate, and the true outcomes needed to notice often arrive weeks later. Standard drift checks (PSI, KS test) look only at the inputs and raise many alarms for harmless changes, which leads to alert fatigue.

DDI combines **five kinds of evidence** into one explainable 0-100 score, separates harmless change from change that really hurts the model, **diagnoses the type of decay** and recommends an action.

| | |
|---|---|
| **User** | Data Scientists and ML Engineers who maintain models in production |
| **Application** | Streamlit web app: setup, monitoring, scenario timeline, history (SQLite), results, report export |
| **Datasets** | 6 synthetic business profiles with 6 controlled change scenarios + the real ELEC2 electricity dataset |
| **Models** | Logistic / Linear Regression, Random Forest, Gradient Boosting (3 per task type) |
| **Tests** | 163 automated tests (pytest) |

---

## Table of contents
1. [How DDI works](#1-how-ddi-works)
2. [Datasets](#2-datasets)
3. [Installation](#3-installation-windows)
4. [Running the project](#4-running-the-project)
5. [Project structure](#5-project-structure)
6. [Results](#6-results)
7. [Limitations and future work](#7-limitations-and-future-work)
8. [References](#8-references)

---

## 1. How DDI works

### The five dimensions

| Dimension | Question | Method | Needs labels? |
|---|---|---|---|
| **D1** Distribution change | Have the input values changed? | PSI per feature (10 reference bins + a missing-value bin), KS test with Bonferroni correction, Wasserstein distance | No |
| **D2** Feature relevance change | Does the model still rely on the same features? | Permutation importance pattern, reference vs window (total variation distance) | Yes |
| **D3** Feature-target relationship change | Does the data still link inputs and target the same way? | Relative change in mutual information | Yes |
| **D4** Predictive performance degradation | Is the model actually worse? | Relative drop in ROC-AUC (classification) / rise in RMSE (regression) | Yes |
| **D5** Prediction uncertainty change | Is the model more unsure, or over-confident? | Prediction entropy (classification) / disagreement of 5 bootstrap model copies (regression), change in either direction | No |

### From raw measurements to one score

```mermaid
flowchart LR
    A[Reference data W0] -->|60%| B[Train 3 models]
    A -->|40%| C[Reference holdout]
    C --> D[Calibration:<br/>bootstrap no-change windows<br/>-> noise level per dimension]
    E[New window Wt] --> F[Measure D1-D5<br/>raw scores]
    B --> F
    C --> F
    F --> G[Normalise each to 0-100<br/>using noise level and severity anchor]
    D --> G
    G --> H[DDI = weighted average<br/>of AVAILABLE dimensions]
    H --> I[Level: STABLE / WATCH / ALERT]
    H --> J[Diagnosis + recommended action]
    H --> K[Explanation + history + report]
```

**1. Calibration.** Even when nothing changes, two samples of data are never identical. DDI resamples the reference holdout 30-50 times to create "no-change" windows and records the 95th percentile of every dimension: its **noise level**.

**2. Normalisation** (every dimension to 0-100):

$$S_i = 100 \times \mathrm{clip}\left(\frac{\text{raw}_i - \text{noise}_i}{\text{anchor}_i - \text{noise}_i},\ 0,\ 1\right)$$

| Dimension | Severity anchor (score 100) | Justification |
|---|---|---|
| D1 | mean PSI 0.25 | industry rule of thumb for a significant shift |
| D2 | 30% of importance moved | clearly different reliance on features |
| D3 | 100% change in information | total change equals all original information |
| D4 | 20% worse performance | twice the 10% "true decay" threshold |
| D5 | 30% change in uncertainty | clearly different model behaviour |

If a dimension's noise level is close to its anchor, the anchor is raised to 2 x noise so random noise can never score high.

**3. Composite score.** Only **available** dimensions count; their weights are re-scaled to add up to 1:

$$DDI_t = \sum_{i \in A_t} \frac{w_i}{\sum_{j \in A_t} w_j}\, S_{i,t}$$

An unavailable dimension (e.g. D4 before labels arrive) is **never treated as zero**. *Evidence coverage* reports the share of weight that was measured (100% with labels, 40% label-free).

**4. Levels:** below 25 = STABLE, 25-49 = WATCH, 50 or more = ALERT.

**5. Diagnosis** (rule-based, from the dimension pattern):

| Diagnosis | Pattern | Recommended action |
|---|---|---|
| Concept drift | performance high, inputs quiet, relationships (D2/D3) high | retrain on recent labelled data |
| Harmful data drift | performance high and inputs (D1) high | investigate shifted features, retrain |
| Data quality problem | 5% or more missing values in a feature | check the data pipeline first |
| Harmless drift | inputs or uncertainty changed, performance fine | keep monitoring |
| Unconfirmed drift | no labels yet, inputs or uncertainty changed | collect labels to confirm impact |
| Minor changes / Stable / No sign of decay yet | no severe dimension | watch / no action |

**Two modes:** *label-free* (D1 + D5) gives an early warning as soon as new data arrives; *full* (D1-D5) confirms the impact and diagnoses the cause once true outcomes are known.

---

## 2. Datasets

### Synthetic benchmark (generated by `ddi/data/`)
Six business profiles, each with a known true rule linking features to the target, so every change is controlled and documented.

| Profile | Task | Target |
|---|---|---|
| credit_default | classification | loan default within 12 months |
| customer_churn | classification | subscription cancelled |
| predictive_maintenance | classification | machine failure next shift |
| energy_consumption | regression | daily kWh of an office building |
| housing_value | regression | apartment value (k EUR) |
| delivery_time | regression | delivery time (hours) |

Six independent scenarios, each compared with the same reference period W0 over five monitoring windows W1-W5:

| Scenario | What changes |
|---|---|
| S1 Stable | nothing (sampling noise only) - control |
| S2 Gradual drift | two features move 0.6 std further every window, into a region where their true effect bends |
| S3 Sudden drift | the same features jump 2.5 std at W3 |
| S4 Concept drift | inputs unchanged, the true feature-target rule gradually changes |
| S5 Data-quality decay | +3% missing, +1% impossible values and extra noise per window |
| S6 Benign shift | other features move seasonally inside their normal range; effects cancel - should NOT be flagged |

- **Dataset URL (samples, data dictionary, scenario manifest):** [`sample_data/`](https://github.com/pavankalyan944/data-decay-index/tree/main/sample_data)
- `data_dictionary.csv` describes every column; `scenario_manifest.csv` records exactly what was changed in every profile/scenario/window (ground truth).
- Full-size data is re-created exactly from the seeds by the generator.

### Real-world dataset: ELEC2
New South Wales electricity market, 1996-1998, 45,312 half-hour records; predict whether the price goes UP or DOWN.
**URL:** https://www.openml.org/d/151 (Harries, 1999). Split in time order into a reference block and five monitoring windows. A local copy is saved to `sample_data/elec2_electricity.csv` on first use.

---

## 3. Installation (Windows)

Requirements: Python 3.10+, Git.

```powershell
git clone https://github.com/pavankalyan944/data-decay-index.git
cd data-decay-index
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell blocks the activation script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.
(macOS / Linux: `source .venv/bin/activate`.)

---

## 4. Running the project

All commands are run from the project folder with the virtual environment active.

| Task | Command | Time (approx.) |
|---|---|---|
| Run all tests | `python -m pytest -v` | 1-2 min |
| **Start the web app** | `streamlit run app/streamlit_app.py` | opens http://localhost:8501 |
| Export samples, dictionary, manifest, ELEC2 | `python -m ddi.data.export_samples` | < 1 min |
| Model health check | `python -m ddi.models.run_model_check` | 2 min |
| Dimension check | `python -m ddi.dimensions.run_dimension_check` | 2 min |
| Scoring check (DDI, diagnoses, example explanation) | `python -m ddi.scoring.run_scoring_check` | 3-4 min |
| Experiments - quick | `python -m ddi.experiments.experiment_runner --mode development --seeds 1` | 15-20 min |
| Experiments - final (report results) | `python -m ddi.experiments.experiment_runner --mode final --seeds 3` | ~2 h (resumable) |
| Analysis: tables + figures | `python -m ddi.experiments.analysis --mode final` | < 1 min |

All settings (row counts, seeds, models, weights, anchors, thresholds) are in **`config/experiment_config.yaml`**.

### App workflow
1. **Setup** - choose a benchmark profile, ELEC2, or upload your own CSV (demo files in `sample_data/demo_upload_*.csv`); models are trained or loaded.
2. **Monitor a window** - DDI, level, diagnosis, dimension scores, per-feature drift, explanation; toggle labels on/off.
3. **Scenario timeline** - all five windows of a scenario, full vs label-free DDI.
4. **History** - every run is stored in SQLite (`results/ddi_history.db`).
5. **Experiment results** - the report tables and figures.
6. **Report export** - HTML (printable to PDF) or Markdown report of the latest run.

---

## 5. Project structure

```
data-decay-index/
├── app/
│   └── streamlit_app.py          web application (presentation layer only)
├── config/
│   └── experiment_config.yaml    every setting in one place
├── ddi/
│   ├── config_loader.py
│   ├── app_service.py            logic behind the app (setup, monitoring, caching)
│   ├── data/                     profiles, scenarios, generator, ELEC2 loader, sample export
│   ├── models/                   model factory (pipelines), training, evaluation, storage
│   ├── dimensions/               D1-D5 + monitor (runs all five for a window)
│   ├── scoring/                  calibration, normalisation, DDI calculator, diagnosis, explanations
│   ├── experiments/              experiment runner, compared methods, analysis + figures
│   └── storage/                  SQLite history, report builder
├── tests/                        163 pytest tests, one file per section
├── sample_data/                  dataset samples, data dictionary, scenario manifest, ELEC2, demo uploads
├── results/
│   ├── tables/final/             report tables (CSV)
│   ├── figures/final/            report figures (PNG)
│   └── raw_runs/final/           every measured window (CSV)
├── requirements.txt
└── README.md
```

Design principles: all logic lives in the testable `ddi` package and the app only draws screens; one configuration file; every random step is seeded (fully reproducible); the reference period is split 60/40 so models are never evaluated on their training rows; calibration is cached per model and window size.

---

## 6. Results

Final run: 6 profiles x 3 seeds x 3 models x 6 scenarios x 5 windows = **1,620 synthetic windows** (20,000 reference rows, 10,000 rows per window) + **15 ELEC2 windows**.
Ground truth: a window is *truly decayed* when the model's real performance is at least **10% worse** than on normal data.

### Method comparison

| Method | Labels? | Detection rate | False-alarm rate | Alerts on harmless S1 + S6 | F1 |
|---|---|---|---|---|---|
| PSI baseline (any feature PSI >= 0.25) | No | 66% | 35% | 20% | 0.62 |
| KS-test baseline (any feature significant) | No | 70% | 47% | 41% | 0.60 |
| Uncertainty only (D5) | No | 47% | 12% | 0% | 0.57 |
| **DDI label-free (D1 + D5)** | No | 63% | **22%** | **0%** | **0.65** |
| Performance only (D4) | Yes | 98% | 0% | 0.2% | 0.99 |
| **DDI full (D1-D5, equal weights)** | Yes | 68% | **5%** | **0%** | 0.78 |

### Key findings
1. **Fewer false alarms than standard drift tests.** Label-free DDI raised no alerts on the stable and benign scenarios, where PSI alerted 20% and the KS test 41% of the time.
2. **Label-free monitoring cannot see concept drift.** On S4, PSI, KS and label-free DDI alert 0-3% of the time although 81% of those windows are truly decayed; full DDI detects it once labels arrive.
3. **DDI follows real decay.** Spearman correlation with the real performance drop: full DDI **0.89**, mean PSI 0.51.
4. **Diagnosis accuracy:** sudden drift 99%, gradual drift 88%, data quality 86%, concept drift 80%, harmless windows 100%.
5. **Ablation:** equal weights (pre-planned) F1 0.78; performance-weighted (D4 = 40%) F1 **0.91**; removing D4 lowers F1 to 0.63. Averaging dilutes single strong signals.
6. **Models decay differently:** e.g. Linear Regression's error grows far more than tree models' under data-quality decay; Logistic Regression becomes over-confident far outside the normal range (D5 falls while it is wrong).
7. **ELEC2 (real data):** full DDI alerts exactly in W2-W4 when the models really decay and stops in W5 when they recover; PSI and KS alert in all five windows for all three models.

### Figures

| | |
|---|---|
| ![DDI over windows](results/figures/final/fig1_ddi_over_windows.png) | ![Dimension heatmap](results/figures/final/fig2_dimension_heatmap.png) |
| ![Method comparison](results/figures/final/fig3_method_comparison.png) | ![ELEC2](results/figures/final/fig4_elec2_real_world.png) |
| ![Model comparison](results/figures/final/fig5_model_comparison.png) | ![Ablation](results/figures/final/fig6_ablation.png) |

All tables: [`results/tables/final/`](results/tables/final/).

---

## 7. Limitations and future work

**Limitations**
- Synthetic scenarios are controlled by design; only one real dataset (ELEC2) was evaluated.
- Equal weights dilute strong single signals (e.g. data-quality decay mainly visible in D1 and D4).
- Without labels, concept drift is invisible (a limitation of any label-free method).
- D5 uncertainty can mislead: some models become over-confident far outside the training range.
- D2 (permutation importance) is the slowest dimension; slow methods are capped at 2,000 rows per window.
- Diagnoses near the 50-point threshold are sensitive to small numerical differences.

**Future work**
- Performance-weighted DDI (F1 0.91 in the ablation) as default, validated on new data.
- More real-world datasets with known drift events; categorical feature support.
- Label-delay simulation and alerting on persistent (multi-window) signals.
- REST API (FastAPI), multi-user persistence (PostgreSQL), containerised deployment (Docker).

---

## 8. References

- Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M. and Bouchachia, A. (2014) 'A survey on concept drift adaptation', *ACM Computing Surveys*, 46(4), pp. 1-37.
- Harries, M. (1999) *SPLICE-2 comparative evaluation: Electricity pricing*. Technical report, University of New South Wales. Dataset: https://www.openml.org/d/151
- Lu, J., Liu, A., Dong, F., Gu, F., Gama, J. and Zhang, G. (2019) 'Learning under concept drift: A review', *IEEE Transactions on Knowledge and Data Engineering*, 31(12), pp. 2346-2363.
- Rabanser, S., Günnemann, S. and Lipton, Z. (2019) 'Failing loudly: An empirical study of methods for detecting dataset shift', *Advances in Neural Information Processing Systems*, 32.
- Pedregosa, F. et al. (2011) 'Scikit-learn: Machine learning in Python', *Journal of Machine Learning Research*, 12, pp. 2825-2830.

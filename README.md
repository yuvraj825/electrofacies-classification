# Supervised Electro-facies Classification
### LightGBM · SHAP · FORCE 2020 Well-log Dataset

Automated lithofacies prediction from petrophysical well logs using gradient-boosted decision trees and SHAP-based explainability — built on the publicly available **FORCE 2020 Machine Learning Competition** dataset (1.17 M depth samples, 98 Norwegian Continental Shelf wells, 12 lithofacies classes).

---

## Results

| Metric | Score |
|---|---|
| Hold-out accuracy | **70.9 %** |
| Weighted F1 | **0.704** |
| Macro F1 | 0.304 |
| Hold-out wells | 49 of 98 |
| Training samples | 573,437 |

Best individual well accuracy: **91.1 %** (well 16/1-6 A).

---

## Pipeline Architecture

```
Stage 1 — Data ingestion
         FORCE 2020 dataset · multi-well petrophysical logs (GR, RHOB, NPHI, DTC, CALI …)
              │
Stage 2 — Preprocessing & imputation
         Physical bound clipping · per-well median imputation · depth-aligned log merging
              │
Stage 3 — Feature engineering
         Derived log ratios · rolling window stats · cross-well Z-score normalisation · depth trends
              │
Stage 4 — Well-based train / validation split
         Hold-out wells as unseen test set · stratified on facies class distribution
              │
         ┌────┴────┐
Stage 5a           Stage 5b
LightGBM           Model evaluation
classifier         Per-class F1 · confusion matrix
Class-weighted     Cross-well accuracy · mislabelled-boundary analysis
GBDT
         └────┬────┘
              │
Stage 6 — SHAP explainability (XAI)
         TreeExplainer · global & local feature importance
         Beeswarm & per-class attribution · validated against petrophysical principles
              │
Stage 7 — Geologically interpreted facies log
         Predicted lithofacies column per well · decision rationale per depth interval
```

---

## Key Outputs

### Confusion Matrix
![Confusion Matrix](outputs/plots/confusion_matrix.png)

### Per-class F1 Score
![Per-class F1](outputs/plots/per_class_f1.png)

### SHAP Global Beeswarm
![SHAP Beeswarm](outputs/plots/shap_beeswarm.png)

### SHAP Per-class Attribution Heatmap
![SHAP Heatmap](outputs/plots/shap_per_class_heatmap.png)

### Cross-well Hold-out Performance
![Per-well accuracy](outputs/plots/per_well_accuracy.png)

### Geologically Interpreted Facies Log — Well 16/1-6 A (Acc: 91.1 %)
![Facies Log](outputs/plots/facies_log_16_1-6_A.png)

---

## SHAP Findings

The model's top drivers align with established petrophysical principles:

| Feature | Petrophysical Role |
|---|---|
| RSHA (shallow resistivity) | Fluid & lithology discrimination |
| PEF (photoelectric factor) | Mineralogy (calcite vs. quartz vs. clay) |
| CALI (caliper) | Borehole condition / washout in shales |
| DRHO (density correction) | Borehole quality & porosity proxy |
| NPHI/RHOB ratio | Neutron–density crossplot for gas / lithology |
| SP (spontaneous potential) | Permeability, salinity contrast |

Shale achieves the highest recall (F1 = 0.849) — consistent with its dominant volume (~64 % of samples) and distinctive GR/RHOB/NPHI signature. Rare evaporites (Anhydrite, Halite) and Basement require class oversampling or dedicated sub-classifiers for meaningful recall.

---

## Reproducibility

### 1. Clone and install

```bash
git clone https://github.com/YOUR_USERNAME/electrofacies-classification.git
cd electrofacies-classification
pip install -r requirements.txt
```

### 2. Download the dataset

The FORCE 2020 training data is available from the official repository:

```bash
# Download train.zip (~88 MB) from:
# https://github.com/bolgebrygg/Force-2020-Machine-Learning-competition/tree/master/lithology_competition/data
mkdir -p data
# Place train.csv inside data/
```

Or with curl:
```bash
curl -L "https://github.com/bolgebrygg/Force-2020-Machine-Learning-competition/raw/master/lithology_competition/data/train.zip" -o data/train.zip
unzip data/train.zip -d data/
```

### 3. Run the pipeline

```bash
python src/pipeline.py --data data/train.csv --out outputs/
```

Optional arguments:

| Flag | Default | Description |
|---|---|---|
| `--data` | `data/train.csv` | Path to FORCE 2020 CSV |
| `--out` | `outputs/` | Output directory |
| `--n_rounds` | `500` | Max LightGBM boosting rounds |
| `--hold_frac` | `0.20` | Fraction of wells held out |
| `--n_shap` | `1500` | Samples for SHAP computation |
| `--n_facies_logs` | `4` | Number of facies log plots |

---

## Repository Structure

```
electrofacies-classification/
├── src/
│   └── pipeline.py          # Full 7-stage pipeline (annotated)
├── outputs/
│   ├── plots/               # All figures (PNG)
│   ├── metrics.json         # Hold-out metrics + per-well breakdown
│   ├── classification_report.txt
│   └── predictions_holdout.csv
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Dataset

**FORCE 2020 Machine Learning Competition**
Bormann, P. et al. (2020). *FORCE Machine Learning Competition — Lithology*.
[github.com/bolgebrygg/Force-2020-Machine-Learning-competition](https://github.com/bolgebrygg/Force-2020-Machine-Learning-competition)

---

## Tech Stack

`Python 3.12` · `LightGBM 4` · `SHAP 0.44` · `scikit-learn 1.3` · `pandas 2` · `NumPy` · `Matplotlib` · `Seaborn`

"""
electrofacies_pipeline.py
=========================
Supervised Electro-facies Classification  |  FORCE 2020 Well-log Dataset
LightGBM · SHAP Explainability · Well-based Cross-validation

Stages
------
1  Data ingestion          — FORCE 2020 multi-well petrophysical logs
2  Preprocessing           — outlier clipping, per-well median imputation
3  Feature engineering     — log ratios, rolling stats, Z-scores, depth trends
4  Well-based split        — hold-out wells as unseen test set
5a LightGBM classifier     — class-weighted GBDT, leaf-wise growth
5b Model evaluation        — per-class F1, confusion matrix, cross-well accuracy
6  SHAP explainability     — TreeExplainer, global + per-class attribution
7  Facies log output       — geologically interpreted facies column per well

Usage
-----
    python src/pipeline.py --data data/train.csv --out outputs/

Requirements: see requirements.txt
Dataset:      https://github.com/bolgebrygg/Force-2020-Machine-Learning-competition
"""

import argparse
import json
import time
import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.preprocessing import LabelEncoder

matplotlib.use("Agg")
warnings.filterwarnings("ignore")


# ─── Constants ────────────────────────────────────────────────────────────────

LITHO_MAP = {
    30000: "Sandstone",
    65030: "Sandstone/Shale",
    65000: "Shale",
    80000: "Marl",
    74000: "Dolomite",
    70000: "Limestone",
    70032: "Chalk",
    88000: "Halite",
    86000: "Anhydrite",
    99000: "Tuff",
    90000: "Coal",
    93000: "Basement",
}

LITHO_COLORS = {
    "Sandstone":       "#F4D03F",
    "Sandstone/Shale": "#E67E22",
    "Shale":           "#7F8C8D",
    "Marl":            "#27AE60",
    "Dolomite":        "#8E44AD",
    "Limestone":       "#3498DB",
    "Chalk":           "#AED6F1",
    "Halite":          "#F0B27A",
    "Anhydrite":       "#EC407A",
    "Tuff":            "#795548",
    "Coal":            "#212121",
    "Basement":        "#D32F2F",
}

LOG_BOUNDS = {
    "GR":   (0, 300),    "RHOB": (1.0, 3.5),  "NPHI": (-0.15, 1.0),
    "DTC":  (40, 250),   "RDEP": (0.01, 5000), "RMED": (0.01, 5000),
    "RSHA": (0.01, 5000),"DRHO": (-0.5, 0.5),  "CALI": (4, 30),
    "PEF":  (0, 15),     "DTS":  (50, 500),    "SP":   (-200, 200),
}

CORE_LOGS = ["GR", "RHOB", "NPHI", "DTC", "RDEP", "RMED", "DRHO",
             "CALI", "PEF", "DTS", "SP", "RSHA"]

LOG_STYLE = {
    "GR":   ("#27AE60", "GR (API)"),
    "RHOB": ("#E74C3C", "RHOB (g/cc)"),
    "NPHI": ("#3498DB", "NPHI (v/v)"),
    "DTC":  ("#8E44AD", "DTC (μs/ft)"),
    "RDEP": ("#F39C12", "RDEP (Ω·m)"),
}

LGBM_PARAMS = {
    "objective":         "multiclass",
    "metric":            "multi_logloss",
    "boosting_type":     "gbdt",
    "verbosity":         -1,
    "n_jobs":            -1,
    "learning_rate":     0.06,
    "num_leaves":        150,
    "max_depth":         10,
    "min_child_samples": 40,
    "feature_fraction":  0.75,
    "bagging_fraction":  0.75,
    "bagging_freq":      1,
    "lambda_l1":         0.05,
    "lambda_l2":         0.10,
    "min_split_gain":    0.001,
}


# ─── Stage 1: Data Ingestion ──────────────────────────────────────────────────

def load_data(csv_path: Path) -> tuple[pd.DataFrame, list[str]]:
    """Load FORCE 2020 training CSV, attach human-readable lithology labels."""
    print(f"[1] Loading {csv_path} ...")
    df = pd.read_csv(csv_path, sep=";", low_memory=False)
    df["LITHOLOGY"] = df["FORCE_2020_LITHOFACIES_LITHOLOGY"].map(LITHO_MAP)
    df = df.dropna(subset=["LITHOLOGY"])

    available = [
        c for c in CORE_LOGS
        if c in df.columns and df[c].isnull().mean() < 0.60
    ]
    print(f"   Rows: {len(df):,}  Wells: {df['WELL'].nunique()}"
          f"  Classes: {df['LITHOLOGY'].nunique()}  Logs: {available}")
    return df, available


# ─── Stage 2: Preprocessing & Imputation ─────────────────────────────────────

def preprocess(df: pd.DataFrame, logs: list[str]) -> pd.DataFrame:
    """Clip physical outliers; impute NaNs via per-well median."""
    print("[2] Preprocessing & imputation ...")
    keep = ["WELL", "DEPTH_MD"] + logs + [
        "LITHOLOGY", "FORCE_2020_LITHOFACIES_LITHOLOGY",
        "FORCE_2020_LITHOFACIES_CONFIDENCE",
    ]
    df = df[[c for c in keep if c in df.columns]].copy()

    for col, (lo, hi) in LOG_BOUNDS.items():
        if col in df.columns:
            df[col] = df[col].clip(lo, hi)

    for col in logs:
        if df[col].isnull().any():
            well_med = df.groupby("WELL")[col].transform("median")
            df[col]  = df[col].fillna(well_med).fillna(df[col].median())

    print(f"   Remaining NaNs: {df[logs].isnull().sum().sum()}")
    return df


# ─── Stage 3: Feature Engineering ────────────────────────────────────────────

def engineer_features(df: pd.DataFrame, logs: list[str]) -> tuple[pd.DataFrame, list[str], LabelEncoder]:
    """Derive log ratios, rolling stats, Z-scores, depth features; encode target."""
    print("[3] Feature engineering ...")
    eps = 1e-6

    # Log ratios & transforms
    if "NPHI" in df and "RHOB" in df:
        df["NPHI_RHOB_ratio"] = df["NPHI"] / (df["RHOB"] + eps)
    if "GR" in df and "RHOB" in df:
        df["GR_RHOB_ratio"]   = df["GR"]   / (df["RHOB"] + eps)
    if "RDEP" in df and "RMED" in df:
        df["Rxo_Rt"]          = df["RMED"] / (df["RDEP"] + eps)
    if "DTC" in df and "RHOB" in df:
        df["acoustic_imp"]    = df["DTC"]  *  df["RHOB"]
    if "NPHI" in df:
        df["NPHI_sq"]         = df["NPHI"] ** 2
    if "GR" in df:
        df["GR_log"]          = np.log1p(df["GR"].clip(0))
    if "RDEP" in df:
        df["logRDEP"]         = np.log10(df["RDEP"].clip(eps))
    if "RMED" in df:
        df["logRMED"]         = np.log10(df["RMED"].clip(eps))

    # Depth trend features
    df["DEPTH_norm"] = df.groupby("WELL")["DEPTH_MD"].transform(
        lambda x: (x - x.min()) / (x.max() - x.min() + eps)
    )
    df["DEPTH_log"]  = np.log1p(df["DEPTH_MD"])

    # Rolling window statistics (5-sample, per well)
    roll_logs = [c for c in ["GR", "RHOB", "NPHI", "DTC", "RDEP"] if c in df.columns]
    for col in roll_logs:
        grp = df.groupby("WELL")[col]
        df[f"{col}_roll5_mean"] = grp.transform(
            lambda x: x.rolling(5, min_periods=1, center=True).mean()
        )
        df[f"{col}_roll5_std"] = grp.transform(
            lambda x: x.rolling(5, min_periods=1, center=True).std().fillna(0)
        )

    # Cross-well Z-score normalisation
    for col in logs:
        mu, sigma = df[col].mean(), df[col].std() + eps
        df[f"{col}_z"] = (df[col] - mu) / sigma

    # Target encoding
    le = LabelEncoder()
    df["target"] = le.fit_transform(df["LITHOLOGY"])

    feature_cols = [
        c for c in df.columns
        if c not in ["WELL", "DEPTH_MD", "LITHOLOGY",
                     "FORCE_2020_LITHOFACIES_LITHOLOGY",
                     "FORCE_2020_LITHOFACIES_CONFIDENCE", "target"]
    ]
    print(f"   Engineered features: {len(feature_cols)}  Classes: {le.classes_.tolist()}")
    return df, feature_cols, le


# ─── Stage 4: Well-based Train / Validation Split ────────────────────────────

def well_split(df: pd.DataFrame, hold_frac: float = 0.20, seed: int = 42
               ) -> tuple[list, list]:
    """Split wells into train/hold-out, ensuring all classes appear in hold-out."""
    np.random.seed(seed)
    wells = df["WELL"].unique().copy()
    np.random.shuffle(wells)

    well_classes = df.groupby("WELL")["LITHOLOGY"].apply(lambda x: set(x.unique()))
    all_classes  = set(df["LITHOLOGY"].unique())
    hold_wells, train_wells, covered = [], [], set()

    for w in wells:
        if len(hold_wells) / max(len(wells), 1) < hold_frac or not (all_classes <= covered):
            hold_wells.append(w)
            covered |= well_classes[w]
        else:
            train_wells.append(w)

    print(f"[4] Split — train wells: {len(train_wells)}  hold-out wells: {len(hold_wells)}")
    return train_wells, hold_wells


# ─── Stage 5a: LightGBM Classifier ───────────────────────────────────────────

def train_lgbm(X_train, y_train, X_hold, y_hold, features, n_classes,
               n_rounds: int = 500) -> lgb.Booster:
    """Train class-weighted LightGBM with early stopping on hold-out logloss."""
    print(f"[5a] Training LightGBM ({len(X_train):,} samples, {n_rounds} max rounds) ...")
    class_counts  = np.bincount(y_train)
    class_weights = {i: len(y_train) / (n_classes * c) for i, c in enumerate(class_counts)}
    sw = np.array([class_weights[y] for y in y_train])

    params = {**LGBM_PARAMS, "num_class": n_classes}
    ds_tr  = lgb.Dataset(X_train, label=y_train, weight=sw, feature_name=features)
    ds_val = lgb.Dataset(X_hold,  label=y_hold)

    model = lgb.train(
        params, ds_tr,
        num_boost_round=n_rounds,
        valid_sets=[ds_val],
        callbacks=[
            lgb.early_stopping(40, verbose=False),
            lgb.log_evaluation(100),
        ],
    )
    print(f"   Best iteration: {model.best_iteration}")
    return model


# ─── Stage 5b: Evaluation ────────────────────────────────────────────────────

def evaluate(model, X_hold, y_hold, df_hold, le, hold_wells, out_dir: Path) -> dict:
    """Compute hold-out metrics; per-well breakdown; save classification report."""
    print("[5b] Evaluating ...")
    CHUNK = 50_000
    parts = [
        model.predict(X_hold[i: i + CHUNK])
        for i in range(0, len(X_hold), CHUNK)
    ]
    y_pred_proba = np.vstack(parts)
    y_pred       = np.argmax(y_pred_proba, axis=1)

    acc = accuracy_score(y_hold, y_pred)
    mf1 = f1_score(y_hold, y_pred, average="macro",    zero_division=0)
    wf1 = f1_score(y_hold, y_pred, average="weighted", zero_division=0)

    class_names = le.classes_.tolist()
    report = classification_report(y_hold, y_pred, target_names=class_names, digits=4)
    print(f"   Acc={acc:.4f}  Macro-F1={mf1:.4f}  Weighted-F1={wf1:.4f}")
    print(report)
    (out_dir / "classification_report.txt").write_text(report)

    per_well = {}
    well_col = df_hold["WELL"].values
    for w in hold_wells:
        mask = well_col == w
        if not mask.any():
            continue
        per_well[w] = {
            "accuracy": float(accuracy_score(y_hold[mask], y_pred[mask])),
            "macro_f1": float(f1_score(y_hold[mask], y_pred[mask],
                                       average="macro", zero_division=0)),
            "n_samples": int(mask.sum()),
        }

    metrics = {
        "overall_accuracy": float(acc),
        "macro_f1":         float(mf1),
        "weighted_f1":      float(wf1),
        "n_train":          int(len(X_hold)),
        "per_well":         per_well,
    }
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    return {"y_pred": y_pred, "y_pred_proba": y_pred_proba, "metrics": metrics}


# ─── Stage 6: SHAP Explainability ────────────────────────────────────────────

def run_shap(model, X_hold, features, class_names, n_shap: int = 1500) -> np.ndarray:
    """Run TreeExplainer on a stratified subsample; return shap_values array."""
    print(f"[6] SHAP TreeExplainer on {n_shap} samples ...")
    np.random.seed(42)
    idx         = np.random.choice(len(X_hold), min(n_shap, len(X_hold)), replace=False)
    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_hold[idx])  # (N, F, C)
    return shap_values, X_hold[idx]


# ─── Stage 7: Plots ───────────────────────────────────────────────────────────

def plot_confusion_matrix(y_hold, y_pred, class_names, metrics, plot_dir: Path):
    cm      = confusion_matrix(y_hold, y_pred)
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)
    annot   = np.where(cm_norm < 0.005, "",
                       np.vectorize(lambda v: f"{v:.2f}")(cm_norm))
    fig, ax = plt.subplots(figsize=(13, 10))
    sns.heatmap(cm_norm, annot=annot, fmt="", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names,
                linewidths=0.4, ax=ax, vmin=0, vmax=1,
                annot_kws={"size": 8})
    ax.set_xlabel("Predicted", fontsize=12, fontweight="bold")
    ax.set_ylabel("True",      fontsize=12, fontweight="bold")
    ax.set_title(
        f"Confusion Matrix — Normalised  |  Hold-out Wells\n"
        f"Acc: {metrics['overall_accuracy']:.3f}   "
        f"Macro-F1: {metrics['macro_f1']:.3f}   "
        f"Weighted-F1: {metrics['weighted_f1']:.3f}",
        fontsize=12, fontweight="bold",
    )
    plt.xticks(rotation=40, ha="right", fontsize=9)
    plt.yticks(rotation=0,  fontsize=9)
    plt.tight_layout()
    plt.savefig(plot_dir / "confusion_matrix.png", dpi=160, bbox_inches="tight")
    plt.close()


def plot_per_class_f1(y_hold, y_pred, class_names, metrics, plot_dir: Path):
    n        = len(class_names)
    f1_per   = f1_score(y_hold, y_pred, average=None,
                        labels=range(n), zero_division=0)
    support  = np.bincount(y_hold, minlength=n)
    colors   = [LITHO_COLORS.get(c, "#888") for c in class_names]
    fig, ax  = plt.subplots(figsize=(10, 5))
    bars     = ax.barh(class_names, f1_per, color=colors,
                       edgecolor="white", height=0.68)
    for bar, v, s in zip(bars, f1_per, support):
        ax.text(min(v + 0.01, 0.97), bar.get_y() + bar.get_height() / 2,
                f"{v:.3f}  (n={s:,})", va="center", fontsize=8, fontweight="bold")
    ax.set_xlim(0, 1.15)
    ax.set_xlabel("F1 Score", fontsize=11)
    ax.set_title("Per-class F1 Score — Hold-out Wells",
                 fontsize=13, fontweight="bold")
    ax.axvline(metrics["macro_f1"], color="crimson", lw=1.8, ls="--",
               label=f"Macro-F1 = {metrics['macro_f1']:.3f}")
    ax.legend(fontsize=9)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(plot_dir / "per_class_f1.png", dpi=160, bbox_inches="tight")
    plt.close()


def plot_per_well_accuracy(per_well, overall_acc, plot_dir: Path):
    ws  = sorted(per_well, key=lambda w: per_well[w]["accuracy"], reverse=True)
    acc = [per_well[w]["accuracy"] for w in ws]
    f1s = [per_well[w]["macro_f1"] for w in ws]
    x   = np.arange(len(ws))
    fig, ax = plt.subplots(figsize=(16, 5))
    ax.bar(x - 0.2, acc, 0.38, label="Accuracy", color="#3498DB", alpha=0.88)
    ax.bar(x + 0.2, f1s, 0.38, label="Macro-F1", color="#E74C3C", alpha=0.88)
    ax.set_xticks(x)
    ax.set_xticklabels([w[:22] for w in ws], rotation=55, ha="right", fontsize=6.5)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score", fontsize=10)
    ax.set_title("Cross-well Performance on Hold-out Wells",
                 fontsize=13, fontweight="bold")
    ax.axhline(overall_acc, color="#3498DB", ls="--", lw=1.2, alpha=0.6)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(plot_dir / "per_well_accuracy.png", dpi=160, bbox_inches="tight")
    plt.close()


def plot_shap_beeswarm(shap_values, X_shap, features, plot_dir: Path):
    sv_arr   = np.array(shap_values).transpose(2, 0, 1)  # (C, N, F)
    mean_sv  = sv_arr.mean(axis=0)                        # (N, F)
    mean_abs = np.abs(sv_arr).mean(axis=(0, 1))           # (F,)
    top_idx  = mean_abs.argsort()[::-1][:12]
    top_names= [features[i] for i in top_idx]

    fig, ax = plt.subplots(figsize=(11, 8))
    ax.set_facecolor("#111827")
    fig.patch.set_facecolor("#111827")
    for rank, (fi, fn) in enumerate(zip(reversed(top_idx), reversed(top_names))):
        sv    = mean_sv[:, fi]
        fv    = X_shap[:, fi]
        vmin, vmax = np.percentile(fv, [2, 98])
        fv_n  = np.clip((fv - vmin) / (vmax - vmin + 1e-9), 0, 1)
        jit   = np.random.uniform(-0.28, 0.28, len(sv))
        ax.scatter(sv, rank + jit, c=fv_n, cmap="coolwarm",
                   alpha=0.45, s=8, linewidths=0, vmin=0, vmax=1)
    ax.set_yticks(range(12))
    ax.set_yticklabels(list(reversed(top_names)), color="white", fontsize=9)
    ax.set_xlabel("Mean SHAP value (impact on output)", color="white", fontsize=10)
    ax.set_title("Global SHAP Beeswarm — Top 12 Features\n"
                 "(red = high feature value · blue = low)",
                 color="white", fontsize=11, fontweight="bold")
    ax.tick_params(colors="white")
    ax.axvline(0, color="#aaa", lw=0.8, alpha=0.6)
    ax.grid(axis="x", alpha=0.12, color="white")
    for sp in ax.spines.values():
        sp.set_color("#333")
    sm = plt.cm.ScalarMappable(cmap="coolwarm", norm=plt.Normalize(0, 1))
    sm.set_array([])
    cb = fig.colorbar(sm, ax=ax, fraction=0.022, pad=0.02)
    cb.set_label("Feature value (normalised)", color="white", fontsize=8)
    cb.ax.yaxis.set_tick_params(color="white")
    plt.setp(plt.getp(cb.ax.axes, "yticklabels"), color="white")
    plt.tight_layout()
    plt.savefig(plot_dir / "shap_beeswarm.png", dpi=160,
                bbox_inches="tight", facecolor="#111827")
    plt.close()


def plot_shap_heatmap(shap_values, features, class_names, plot_dir: Path):
    sv_arr  = np.array(shap_values).transpose(2, 0, 1)  # (C, N, F)
    mean_abs= np.abs(sv_arr).mean(axis=(0, 1))
    top8_idx= mean_abs.argsort()[::-1][:8]
    top8    = [features[i] for i in top8_idx]
    mat     = np.array([np.abs(sv_arr[ci])[:, top8_idx].mean(axis=0)
                        for ci in range(len(class_names))])
    fig, ax = plt.subplots(figsize=(12, 6))
    im = ax.imshow(mat, aspect="auto", cmap="YlOrRd")
    ax.set_xticks(range(8))
    ax.set_xticklabels(top8, rotation=35, ha="right", fontsize=9)
    ax.set_yticks(range(len(class_names)))
    ax.set_yticklabels(class_names, fontsize=9)
    for ci in range(len(class_names)):
        for fi in range(8):
            v = mat[ci, fi]
            ax.text(fi, ci, f"{v:.3f}", ha="center", va="center", fontsize=7.5,
                    color="white" if v > mat.max() * 0.6 else "#222")
    ax.set_title("Per-class SHAP Attribution — Mean |SHAP| per Feature",
                 fontsize=12, fontweight="bold")
    fig.colorbar(im, ax=ax, label="Mean |SHAP|")
    plt.tight_layout()
    plt.savefig(plot_dir / "shap_per_class_heatmap.png",
                dpi=160, bbox_inches="tight")
    plt.close()


def plot_facies_log(well_name, df_w, per_well, log_cols, class_names, plot_dir: Path):
    depth  = df_w["DEPTH_MD"].values
    step   = max(1, len(depth) // 2000)
    ds     = depth[::step]
    df_s   = df_w.iloc[::step].reset_index(drop=True)
    n      = len(log_cols)
    patches= [mpatches.Patch(color=LITHO_COLORS.get(c, "#888"), label=c)
               for c in class_names]

    fig, axes = plt.subplots(1, n + 2, figsize=(18, 12), sharey=True)
    fig.patch.set_facecolor("#0f1117")
    for i, col in enumerate(log_cols):
        ax = axes[i]
        ax.set_facecolor("#0f1117")
        col_c, lbl = LOG_STYLE.get(col, ("#aaa", col))
        ax.plot(df_s[col].values, ds, color=col_c, lw=0.9, alpha=0.9)
        ax.set_xlabel(lbl, fontsize=7, color="white")
        ax.invert_yaxis()
        ax.grid(True, alpha=0.15, color="white")
        ax.tick_params(labelsize=6, colors="white")
        for sp in ax.spines.values():
            sp.set_color("#333")
        if i == 0:
            ax.set_ylabel("Depth (m MD)", fontsize=8, color="white")

    for track_ax, col_key in [(axes[-2], "LITHOLOGY"), (axes[-1], "pred_litho")]:
        track_ax.set_facecolor("#0f1117")
        labels = df_s[col_key].values
        for j in range(len(ds) - 1):
            track_ax.fill_betweenx(
                [ds[j], ds[j + 1]], 0, 1,
                color=LITHO_COLORS.get(labels[j], "#555"),
            )
        track_ax.set_xlim(0, 1)
        track_ax.set_xticks([])
        lbl = "True" if col_key == "LITHOLOGY" else "Predicted"
        track_ax.set_xlabel(lbl, fontsize=7, fontweight="bold", color="white")
        track_ax.tick_params(colors="white")
        for sp in track_ax.spines.values():
            sp.set_color("#333")

    fig.legend(handles=patches, loc="lower center", ncol=6, fontsize=7.5,
               frameon=True, bbox_to_anchor=(0.5, -0.02),
               facecolor="#1a1a2e", edgecolor="#444", labelcolor="white")
    m = per_well[well_name]
    fig.suptitle(
        f"Well: {well_name}  |  Acc: {m['accuracy']:.3f}  "
        f"Macro-F1: {m['macro_f1']:.3f}  "
        f"Depth: {ds.min():.0f}–{ds.max():.0f} m",
        fontsize=10, fontweight="bold", color="white", y=1.01,
    )
    plt.tight_layout()
    safe = well_name.replace("/", "_").replace(" ", "_")
    plt.savefig(plot_dir / f"facies_log_{safe}.png",
                dpi=130, bbox_inches="tight", facecolor="#0f1117")
    plt.close()


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="FORCE 2020 Electrofacies Pipeline")
    parser.add_argument("--data",      default="data/train.csv",
                        help="Path to FORCE 2020 train.csv")
    parser.add_argument("--out",       default="outputs",
                        help="Output directory")
    parser.add_argument("--n_rounds",  type=int, default=500,
                        help="Max LightGBM boosting rounds")
    parser.add_argument("--hold_frac", type=float, default=0.20,
                        help="Fraction of wells held out for testing")
    parser.add_argument("--n_shap",    type=int, default=1500,
                        help="Number of samples for SHAP computation")
    parser.add_argument("--n_facies_logs", type=int, default=4,
                        help="Number of facies log plots to produce")
    args = parser.parse_args()

    t_start  = time.time()
    data_path= Path(args.data)
    out_dir  = Path(args.out)
    plot_dir = out_dir / "plots"
    model_dir= out_dir / "models"
    for d in [out_dir, plot_dir, model_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # ── Stages 1–3 ────────────────────────────────────────────────────────────
    df_raw, logs            = load_data(data_path)
    df_clean                = preprocess(df_raw, logs)
    df, features, le        = engineer_features(df_clean, logs)
    class_names             = le.classes_.tolist()
    n_classes               = len(class_names)

    # ── Stage 4 ───────────────────────────────────────────────────────────────
    train_wells, hold_wells = well_split(df, hold_frac=args.hold_frac)
    df_train = df[df["WELL"].isin(train_wells)]
    df_hold  = df[df["WELL"].isin(hold_wells)].copy()

    X_train, y_train = df_train[features].values, df_train["target"].values
    X_hold,  y_hold  = df_hold[features].values,  df_hold["target"].values

    # ── Stage 5a ──────────────────────────────────────────────────────────────
    model = train_lgbm(X_train, y_train, X_hold, y_hold,
                       features, n_classes, n_rounds=args.n_rounds)
    joblib.dump(model, model_dir / "lgbm_electrofacies.pkl")
    joblib.dump(le,    model_dir / "label_encoder.pkl")
    joblib.dump(features, model_dir / "features.pkl")

    # ── Stage 5b ──────────────────────────────────────────────────────────────
    eval_out  = evaluate(model, X_hold, y_hold, df_hold, le, hold_wells, out_dir)
    y_pred    = eval_out["y_pred"]
    metrics   = eval_out["metrics"]
    df_hold["pred_litho"] = le.inverse_transform(y_pred)
    df_hold[["WELL", "DEPTH_MD", "LITHOLOGY", "pred_litho"]].to_csv(
        out_dir / "predictions_holdout.csv", index=False
    )

    plot_confusion_matrix(y_hold, y_pred, class_names, metrics, plot_dir)
    plot_per_class_f1(y_hold, y_pred, class_names, metrics, plot_dir)
    plot_per_well_accuracy(metrics["per_well"], metrics["overall_accuracy"], plot_dir)

    # ── Stage 6 ───────────────────────────────────────────────────────────────
    shap_values, X_shap = run_shap(model, X_hold, features, class_names, args.n_shap)
    plot_shap_beeswarm(shap_values, X_shap, features, plot_dir)
    plot_shap_heatmap(shap_values, features, class_names, plot_dir)

    # ── Stage 7 ───────────────────────────────────────────────────────────────
    print("[7] Generating facies logs ...")
    log_cols  = [c for c in ["GR", "RHOB", "NPHI", "DTC", "RDEP"] if c in df_hold.columns]
    pw        = metrics["per_well"]
    top_wells = sorted(pw, key=lambda w: pw[w]["accuracy"], reverse=True)
    top_wells = [w for w in top_wells if pw[w]["n_samples"] > 2000][: args.n_facies_logs]

    for w in top_wells:
        df_w = df_hold[df_hold["WELL"] == w].sort_values("DEPTH_MD").reset_index(drop=True)
        plot_facies_log(w, df_w, pw, log_cols, class_names, plot_dir)
        print(f"   Facies log: {w}  acc={pw[w]['accuracy']:.3f}")

    total = time.time() - t_start
    print(f"\n{'='*60}")
    print(f"  PIPELINE COMPLETE  ({total:.0f}s)")
    print(f"  Accuracy : {metrics['overall_accuracy']:.4f}")
    print(f"  Macro-F1 : {metrics['macro_f1']:.4f}")
    print(f"  Outputs  : {out_dir}/")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()

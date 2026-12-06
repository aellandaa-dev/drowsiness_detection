import argparse
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix, f1_score)
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight

from drowsy_common import FEATURE_COLS

RF_GRID = {"n_estimators": [200, 400], "max_depth": [None, 10, 20], "min_samples_leaf": [1, 3, 5]}
XGB_GRID = {"n_estimators": [200, 400], "max_depth": [6, 10, 14], "min_child_weight": [1, 3, 5]}


def make_rf(device, seed):
    """cpu  -> sklearn RandomForestClassifier
    cuda -> XGBoost mode Random Forest (XGBRFClassifier) di GPU NVIDIA"""
    if device == "cuda":
        try:
            from xgboost import XGBRFClassifier
        except ImportError:
            raise SystemExit("Untuk GPU, install dulu: pip install xgboost")
        return XGBRFClassifier(n_estimators=300, max_depth=12, subsample=0.8, colsample_bynode=0.8,
                               learning_rate=1.0, tree_method="hist", device="cuda", random_state=seed)
    return RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=seed)


def is_xgb(model):
    return model.__class__.__name__ == "XGBRFClassifier"


def fit_model(name, model, Xtr, ytr, gtr, tune):
    fit_kw = {"sample_weight": compute_sample_weight("balanced", ytr)} if is_xgb(model) else {}
    if tune and name == "RandomForest":
        gs = GridSearchCV(model, XGB_GRID if is_xgb(model) else RF_GRID,
                          cv=GroupKFold(n_splits=3), scoring="f1_macro")
        gs.fit(Xtr, ytr, groups=gtr, **fit_kw)
        print("    best params:", gs.best_params_)
        return gs.best_estimator_
    return clone(model).fit(Xtr, ytr, **fit_kw)


def cross_validate(name, model, X, y, groups, n_splits, tune):
    oof = np.zeros_like(y)
    accs, f1s = [], []
    for k, (tr, te) in enumerate(GroupKFold(n_splits=n_splits).split(X, y, groups), 1):
        t = time.time()
        m = fit_model(name, model, X[tr], y[tr], groups[tr], tune)
        fit_sec = time.time() - t
        oof[te] = m.predict(X[te])
        accs.append(accuracy_score(y[te], oof[te]))
        f1s.append(f1_score(y[te], oof[te], average="macro"))
        print(f"  [{name}] fold {k}/{n_splits}  (uji: {sorted(set(groups[te]))[:3]}...)  "
              f"acc={accs[-1]:.4f}  f1_macro={f1s[-1]:.4f}  waktu latih={fit_sec:.1f}s")
    return oof, accs, f1s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="features.csv")
    ap.add_argument("--out", default="results")
    ap.add_argument("--group-by", choices=["fold", "subject"], default="fold",
                    help="fold: pakai fold resmi dataset | subject: kelompokkan per subjek")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu",
                    help="cuda: Random Forest versi XGBoost di GPU NVIDIA (SVM/KNN tetap CPU)")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--drop", default="",
                    help="ablasi: fitur/kelompok yang dikeluarkan, pisah koma (awalan nama fitur), mis. --drop pitch  atau  --drop pitch,mar")
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.csv)
    drop = [t.strip() for t in args.drop.split(",") if t.strip()]
    feats = [c for c in FEATURE_COLS if not any(c.startswith(t) for t in drop)]
    if not feats:
        raise SystemExit("Semua fitur dikeluarkan, periksa nilai --drop.")
    if drop:
        print("Ablasi, fitur dikeluarkan:", [c for c in FEATURE_COLS if c not in feats])
    print(f"{len(feats)} fitur dipakai")
    X = df[feats].to_numpy()
    y = df["label"].to_numpy()
    groups = df[args.group_by].astype(str).to_numpy()
    n_groups = len(set(groups))
    if n_groups < 3:
        raise SystemExit(f"Hanya {n_groups} grup untuk '{args.group_by}'. Coba --group-by subject.")
    n_splits = min(args.folds, n_groups)
    names = ["alert", "drowsy"] if y.max() == 1 else ["alert", "low_vigilant", "drowsy"]
    print(f"{len(df)} window | {n_groups} grup ({args.group_by}) | kelas: {dict(zip(*np.unique(y, return_counts=True)))}")

    models = {"RandomForest": make_rf(args.device, args.seed)}
    print(f"Perangkat: {args.device} | model: {models['RandomForest'].__class__.__name__}")
    if args.compare:
        models["SVM"] = make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced"))
        models["KNN"] = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7))

    summary = []
    for name, model in models.items():
        print(f"\n=== {name} ===")
        oof, accs, f1s = cross_validate(name, model, X, y, groups, n_splits, args.tune)
        cm = confusion_matrix(y, oof)
        drowsy_recall = cm[-1, -1] / cm[-1].sum()
        summary.append(dict(model=name, acc_mean=np.mean(accs), acc_std=np.std(accs),
                            f1_macro_mean=np.mean(f1s), drowsy_recall=drowsy_recall))
        print(f"\nAkurasi {np.mean(accs):.4f} ± {np.std(accs):.4f}")
        print(classification_report(y, oof, target_names=names, digits=4))
        print("Confusion matrix:\n", cm)

        fig, ax = plt.subplots(figsize=(5, 4))
        ConfusionMatrixDisplay.from_predictions(y, oof, display_labels=names, ax=ax,
                                                cmap="Blues", values_format="d")
        ax.set_title(f"Confusion matrix - {name}")
        fig.tight_layout(); fig.savefig(out / f"confusion_matrix_{name}.png", dpi=200); plt.close(fig)

    pd.DataFrame(summary).to_csv(out / "cv_summary.csv", index=False)
    print("\n", pd.DataFrame(summary).round(4).to_string(index=False))

    # Model final (semua data) + feature importance
    final = fit_model("RandomForest", models["RandomForest"], X, y, groups, args.tune)
    imp = pd.Series(final.feature_importances_, index=feats).sort_values()
    imp.sort_values(ascending=False).to_csv(out / "feature_importance.csv", header=["importance"])
    fig, ax = plt.subplots(figsize=(6, 5))
    imp.plot.barh(ax=ax); ax.set_title("Feature importance (Random Forest)")
    fig.tight_layout(); fig.savefig(out / "feature_importance.png", dpi=200); plt.close(fig)

    if is_xgb(final):
        final.set_params(device="cpu")   # model disimpan portabel; inferensi real-time tidak butuh GPU
    joblib.dump({"model": final, "features": feats, "classes": names}, out / "rf_drowsiness.joblib")
    print(f"\nModel & hasil disimpan di: {out}/")


if __name__ == "__main__":
    main()

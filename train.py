"""Step 2: train, compare and save the models.

    python train.py          # train with the tuned settings already in results/best_params.json
    python train.py --tune   # search settings first
"""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from etd.features import FEATURE_NAMES, FEATURES, REQUESTED_GROUPS, build_features
from etd.models import (ANOMALY, BANDS, DEFAULT_PARAMS, MODEL_NAMES, SEARCH, SEED, SUPERVISED, USE_GROUPS,
                        best_f1_threshold, fit_model, metrics, raw_score, recall_threshold, use_group)
from etd.risk import risk_band, risk_score

ROOT = Path(__file__).parent
RES = ROOT / "results"
WORKERS = max(1, min(6, (joblib.cpu_count() or 2) - 2))      # leave the laptop responsive
MEDIUM_RECALL = 0.70                                          # Medium+High must catch 70% of theft on validation


def run_parallel(tasks):
    return Parallel(n_jobs=WORKERS)(tasks)


def cv_fold(name, params, X, y, tr, va, cols=None):
    X = X[cols] if cols else X
    s = raw_score(fit_model(name, params, X.iloc[tr], y[tr]), X.iloc[va])
    return roc_auc_score(y[va], s), average_precision_score(y[va], s)


def folds(X, y, k):
    return list(StratifiedKFold(k, shuffle=True, random_state=SEED).split(X, y))


def tune(X, y):
    jobs = [(m, p, f) for m in ("SVM", "Random Forest", "XGBoost", "Decision Tree", "Logistic Regression")
            for p in SEARCH[m] for f in folds(X, y, 3)]
    res = run_parallel(delayed(cv_fold)(m, p, X, y, *f) for m, p, f in jobs)
    t = pd.DataFrame([{"model": m, "params": json.dumps(p), "roc_auc": a, "pr_auc": b}
                      for (m, p, _), (a, b) in zip(jobs, res)])
    t = t.groupby(["model", "params"], as_index=False).mean().sort_values(["model", "pr_auc"], ascending=[True, False])
    t.to_csv(RES / "tuning.csv", index=False)
    best = {r.model: json.loads(r.params) for r in t.drop_duplicates("model").itertuples()}
    best[ANOMALY] = DEFAULT_PARAMS[ANOMALY]
    (RES / "best_params.json").write_text(json.dumps(best, indent=2))
    print(t.to_string(index=False))


def bootstrap(y, s, thr, n=500):
    rng, rows = np.random.default_rng(SEED), []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        m = metrics(y[i], s[i], thr)
        rows.append([m["roc_auc"], m["pr_auc"], m["f1"]])
    lo, hi = np.percentile(rows, [2.5, 97.5], axis=0)
    return {k: [float(a), float(b)] for k, a, b in zip(("roc_auc", "pr_auc", "f1"), lo, hi)}


def main():
    t0 = time.time()
    data = pd.read_parquet(ROOT / "data" / "monthly.parquet").set_index("CONS_NO")
    y_all = data.pop("FLAG")
    feats = build_features(data)
    X_all = feats[FEATURE_NAMES]

    # 60 / 20 / 20 split. Test is used once, at the end.
    ids = X_all.index.to_numpy(dtype=object)
    dev, test = train_test_split(ids, test_size=0.2, stratify=y_all, random_state=SEED)
    train, val = train_test_split(dev, test_size=0.25, stratify=y_all[dev], random_state=SEED)
    split = pd.Series("train", index=X_all.index)
    split[val], split[test] = "validation", "test"
    Xtr, Xva, Xte = X_all.loc[train], X_all.loc[val], X_all.loc[test]
    ytr, yva, yte = (y_all[i].to_numpy() for i in (train, val, test))
    cuts = np.quantile(Xtr.avg_kwh, [1 / 3, 2 / 3]).tolist()

    if "--tune" in sys.argv:
        tune(Xtr, ytr)
    params = json.loads((RES / "best_params.json").read_text()) if (RES / "best_params.json").exists() else DEFAULT_PARAMS

    # Cross-validation on the training set, and the ablation of the requested feature groups
    order = sorted(MODEL_NAMES, key=lambda m: m != "SVM")
    core = [c for c in FEATURE_NAMES if FEATURES[c][0] not in REQUESTED_GROUPS]
    sets = {"Core features only": core}
    for g in REQUESTED_GROUPS:
        sets[f"Core + {g.lower()}"] = core + [c for c in FEATURE_NAMES if FEATURES[c][0] == g]
    sets["All features"] = FEATURE_NAMES
    jobs = [(m, None, f) for m in order for f in folds(Xtr, ytr, 5)]
    jobs += [("XGBoost", k, f) for k in sets for f in folds(Xtr, ytr, 5)]
    res = run_parallel(delayed(cv_fold)(m, params[m], Xtr, ytr, *f, sets.get(k)) for m, k, f in jobs)
    cv = pd.DataFrame([{"model": m, "features": k or "", "roc_auc": a, "pr_auc": b} for (m, k, _), (a, b) in zip(jobs, res)])
    summary = cv.groupby(["model", "features"]).agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary = summary.reset_index()
    summary[summary.features == ""].drop(columns="features").to_csv(RES / "cross_validation.csv", index=False)
    summary[summary.features != ""].drop(columns="model").set_index("features").loc[list(sets)].to_csv(RES / "feature_ablation.csv")

    # Fit every model on the training set; thresholds come from validation; test is only measured
    fitted = dict(zip(order, run_parallel(delayed(fit_model)(m, params[m], Xtr, ytr) for m in order)))
    rows, group_rows, thresholds, preds = [], [], {}, pd.DataFrame({"y": yte}, index=test)
    g_test = np.asarray(use_group(Xte.avg_kwh, cuts))
    preds["use_group"] = g_test
    for name in MODEL_NAMES:
        s_va, s_te = raw_score(fitted[name], Xva), raw_score(fitted[name], Xte)
        # Isolation Forest never sees labels: flag the same share of consumers as the known theft rate.
        thr = float(np.quantile(raw_score(fitted[name], Xtr), 1 - ytr.mean())) if name == ANOMALY else best_f1_threshold(yva, s_va)
        thresholds[name] = thr
        rows.append({"model": name, "val_pr_auc": average_precision_score(yva, s_va), "threshold": thr, **metrics(yte, s_te, thr)})
        preds[name] = s_te
        for g in USE_GROUPS:
            k = g_test == g
            group_rows.append({"model": name, "use_group": g, "consumers": int(k.sum()), "theft_rate": yte[k].mean(),
                               **metrics(yte[k], s_te[k], thr)})
    comp = pd.DataFrame(rows)
    comp.to_csv(RES / "model_comparison.csv", index=False)
    pd.DataFrame(group_rows).to_csv(RES / "use_group_results.csv", index=False)

    # Final model = best supervised model on VALIDATION, never on test
    best = comp[comp.model.isin(SUPERVISED)].sort_values("val_pr_auc", ascending=False).model.iloc[0]
    model, t_high = fitted[best], thresholds[best]
    s_va, s_te = raw_score(model, Xva), preds[best].to_numpy()
    t_med = min(recall_threshold(yva, s_va, MEDIUM_RECALL), t_high)
    top = float(max(s_va.max(), t_high + 1e-6))
    preds["risk_score"], preds["risk_band"] = risk_score(s_te, t_med, t_high, top), risk_band(s_te, t_med, t_high)

    band = lambda d: d.groupby("risk_band").y.agg(consumers="size", theft="sum", theft_rate="mean").reindex(BANDS)
    bands = band(preds)
    bands["share_of_consumers"], bands["share_of_theft"] = bands.consumers / len(preds), bands.theft / preds.y.sum()
    bands.to_csv(RES / "risk_bands.csv")
    pd.concat({g: band(preds[preds.use_group == g]) for g in USE_GROUPS}, names=["use_group"]).to_csv(RES / "risk_bands_by_use_group.csv")

    # Which kinds of features matter: shuffle each group together, measure the loss on validation
    rng, base, imp = np.random.default_rng(SEED), average_precision_score(yva, s_va), {}
    for g in dict.fromkeys(v[0] for v in FEATURES.values()):
        cols, loss = [c for c in FEATURE_NAMES if FEATURES[c][0] == g], []
        for _ in range(10):
            Z = Xva.copy()
            Z[cols] = Xva[cols].to_numpy()[rng.permutation(len(Xva))]
            loss.append(base - average_precision_score(yva, raw_score(model, Z)))
        imp[g] = (np.mean(loss), np.std(loss))
    pd.DataFrame(imp, index=["pr_auc_loss", "std"]).T.rename_axis("feature_group").sort_values(
        "pr_auc_loss", ascending=False).to_csv(RES / "feature_group_importance.csv")

    # Is the amount of history on its own a giveaway? (It must not be a model input.)
    history = roc_auc_score(y_all, -feats.months_seen)
    info = {"best_model": best, "t_medium": t_med, "t_high": t_high, "use_cuts": cuts, "theft_rate": float(y_all.mean()),
            "n_train": len(train), "n_validation": len(val), "n_test": len(test),
            "test_ci95": bootstrap(yte, s_te, t_high), "history_length_auc": float(max(history, 1 - history)),
            "seconds": round(time.time() - t0)}
    (RES / "summary.json").write_text(json.dumps(info, indent=2))
    preds.rename_axis("consumer_id").to_csv(RES / "test_predictions.csv")
    joblib.dump({"model": model, "name": best, "t_medium": t_med, "t_high": t_high, "top": top, "use_cuts": cuts,
                 "features": FEATURE_NAMES}, ROOT / "models" / "model.joblib", compress=3)
    joblib.dump({k: fitted[k] for k in MODEL_NAMES}, ROOT / "models" / "all_models.joblib", compress=3)

    pd.set_option("display.width", 200)
    print(summary.round(4).to_string(index=False)); print(comp.round(3).to_string(index=False))
    print(bands.round(3)); print(pd.DataFrame(group_rows).round(3).to_string(index=False)); print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()

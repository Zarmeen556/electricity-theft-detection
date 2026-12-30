"""Step 3: draw all figures from the saved results, and write the sample file for the app."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from etd.features import build_features
from etd.models import ANOMALY, BANDS, MODEL_NAMES, USE_GROUPS

ROOT = Path(__file__).parent
RES, FIG = ROOT / "results", ROOT / "results" / "figures"
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
MODEL_COLOR = dict(zip(["XGBoost", "Random Forest", "SVM", "Logistic Regression", "Decision Tree", ANOMALY],
                       [BLUE, ORANGE, AQUA, "#f2a600", "#ee7fac", "#6a4ce2"]))
sns.set_theme(style="whitegrid", rc={
    "axes.edgecolor": "#c2c2c2", "grid.color": "#e7e7e7", "grid.linewidth": 0.8, "axes.labelcolor": "#666666",
    "xtick.color": "#666666", "ytick.color": "#666666", "text.color": "#191919", "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"], "legend.frameon": False})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", dpi=160)
    plt.close(fig)


def grouped(ax, df, colors, fmt="{:.2f}", label=True):
    """Thin grouped bars with a small gap; df rows = x groups, columns = series."""
    w = min(0.27, 0.8 / df.shape[1])
    for i, c in enumerate(df.columns):
        x = np.arange(len(df)) + (i - (df.shape[1] - 1) / 2) * w
        ax.bar(x, df[c], width=w * 0.9, color=colors[i], label=c)
        if label:
            for xx, v in zip(x, df[c]):
                ax.text(xx, v, fmt.format(v), ha="center", va="bottom", fontsize=8, color="#191919")
    ax.set_xticks(range(len(df)), df.index)
    ax.grid(axis="x", visible=False)
    if df.shape[1] > 1:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=df.shape[1])


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    data = pd.read_parquet(ROOT / "data" / "monthly.parquet").set_index("CONS_NO")
    y = data.pop("FLAG")
    f = build_features(data)
    cls = y.map({0: "Normal", 1: "Theft"})
    pred = pd.read_csv(RES / "test_predictions.csv", index_col=0)
    comp = pd.read_csv(RES / "model_comparison.csv").set_index("model")
    import json
    best = json.loads((RES / "summary.json").read_text())["best_model"]
    colors = [BLUE, ORANGE]

    # 1. consumption over time
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for c, col in zip(("Normal", "Theft"), colors):
        m = data[cls == c].median()
        ax.plot(range(len(m)), m, color=col, lw=2, label=c)
    ticks = range(0, data.shape[1], 3)
    ax.set_xticks(list(ticks), [data.columns[i] for i in ticks], rotation=45, ha="right")
    ax.set(title="Median monthly consumption", ylabel="kWh per month", ylim=(0, None)); ax.legend(ncol=2)
    save(fig, "consumption_over_time")

    # 2. summer vs winter
    t = f.groupby(cls)[["summer_kwh", "winter_kwh"]].median().set_axis(["Summer (Jun-Aug)", "Winter (Dec-Feb)"], axis=1)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    grouped(ax, t, [ORANGE, BLUE], "{:.0f}"); ax.set(title="Median summer and winter use", ylabel="kWh per month")
    save(fig, "summer_winter")

    # 3. warning signs
    t = pd.DataFrame({"At least one\nzero month": f.zero_months > 0, "At least one\nsudden drop (50%+)": f.sudden_drops > 0,
                      "3+ sudden\ndrops": f.sudden_drops >= 3, "Highest month 3x\nthe average or more": f.highest_to_avg >= 3,
                      "Last 6 months\n30%+ below earlier": f.recent_change <= -0.3}).groupby(cls).mean().T * 100
    fig, ax = plt.subplots(figsize=(8.5, 4))
    grouped(ax, t, colors, "{:.0f}%"); ax.legend(loc="upper right"); ax.set(title="Share of consumers showing each sign", ylabel="% of consumers")
    save(fig, "warning_signs")

    # 4. four real examples from the test set
    # Typical cases: the consumer closest to the middle score of each outcome, among those with a long history
    full = pred[data.loc[pred.index].notna().sum(axis=1) >= 30]
    outcome = {"Theft, rated High": (1, "High"), "Theft, missed (rated Low)": (1, "Low"),
               "Normal, false alarm (rated High)": (0, "High"), "Normal, rated Low": (0, "Low")}
    pick = {}
    for title, (label, level) in outcome.items():
        r = full[(full.y == label) & (full.risk_band == level)].risk_score
        pick[title] = (r - r.median()).abs().idxmin()
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.2))
    for ax, (title, cid) in zip(axes.flat, pick.items()):
        ax.plot(range(data.shape[1]), data.loc[cid], color=ORANGE if title.startswith("Theft") else BLUE, lw=2, marker="o", ms=3)
        ax.set_xticks([0, 12, 24], ["2014-01", "2015-01", "2016-01"]); ax.set_ylim(0, None)
        ax.set_title(f"{title}: {pred.risk_score[cid]:.0f}/100", fontsize=10); ax.set_ylabel("kWh")
    save(fig, "example_consumers")

    # 5. ROC and precision-recall
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.6))
    for m in comp.sort_values("roc_auc", ascending=False).index:
        style = dict(color=MODEL_COLOR[m], lw=2, ls="--" if m == ANOMALY else "-")
        fpr, tpr, _ = roc_curve(pred.y, pred[m]); a.plot(fpr, tpr, label=f"{m} ({comp.roc_auc[m]:.2f})", **style)
        p, r, _ = precision_recall_curve(pred.y, pred[m]); b.plot(r[p < 1], p[p < 1], label=f"{m} ({comp.pr_auc[m]:.2f})", **style)
    a.plot([0, 1], [0, 1], color=GREY, lw=1); b.axhline(pred.y.mean(), color=GREY, lw=1)
    a.set(title="ROC curve (AUC)", xlabel="False alarm rate", ylabel="Recall")
    b.set(title="Precision-recall curve (area)", xlabel="Recall", ylabel="Precision", ylim=(0, 1))
    a.legend(fontsize=8, loc="lower right"); b.legend(fontsize=8, loc="upper right")
    save(fig, "roc_pr_curves")

    # 6. model comparison
    t = comp.loc[MODEL_NAMES, ["precision", "recall", "f1"]].set_axis(["Precision", "Recall", "F1-score"], axis=1)
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    grouped(ax, t, [BLUE, ORANGE, AQUA]); ax.set(title="Precision, recall and F1 on the test set", ylabel="Score")
    save(fig, "model_comparison")

    # 7. confusion matrices
    fig, axes = plt.subplots(2, 3, figsize=(9.5, 6))
    for ax, m in zip(axes.flat, MODEL_NAMES):
        cm = confusion_matrix(pred.y, pred[m] >= comp.threshold[m])
        share = cm / cm.sum(1, keepdims=True)
        sns.heatmap(share, annot=np.array([[f"{n:,}\n{p:.0%}" for n, p in zip(*r)] for r in zip(cm, share)]), fmt="", cmap="Blues",
                    vmin=0, vmax=1, cbar=False, ax=ax, xticklabels=["Normal", "Suspicious"], yticklabels=["Normal", "Theft"])
        ax.set_title(m, fontsize=10); ax.set(xlabel="Predicted", ylabel="Actual")
    save(fig, "confusion_matrices")

    # 8. low / medium / high-use consumers
    g = pd.read_csv(RES / "use_group_results.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, m in zip(axes, (best, ANOMALY)):
        t = g[g.model == m].set_index("use_group").loc[USE_GROUPS, ["precision", "recall", "f1"]].set_axis(["Precision", "Recall", "F1-score"], axis=1)
        grouped(ax, t, [BLUE, ORANGE, AQUA]); ax.set_title(m)
    save(fig, "use_group_results")

    # 9. risk levels
    r = pd.read_csv(RES / "risk_bands.csv", index_col=0).loc[BANDS]
    fig, ax = plt.subplots(figsize=(6, 3.8))
    grouped(ax, r[["theft_rate"]] * 100, [BLUE], "{:.0f}%"); ax.set(title="Labelled theft in each risk level (test set)", ylabel="% of consumers")
    save(fig, "risk_levels")

    # 10. feature groups
    a_, i_ = pd.read_csv(RES / "feature_ablation.csv", index_col=0), pd.read_csv(RES / "feature_group_importance.csv", index_col=0)
    fig, (p1, p2) = plt.subplots(1, 2, figsize=(11, 4))
    v = a_.pr_auc_mean[::-1]
    p1.plot(v, range(len(v)), "o", color=BLUE, ms=9)
    for i, x in enumerate(v):
        p1.text(x, i + 0.2, f"{x:.3f}", ha="center", fontsize=8)
    p1.set_yticks(range(len(v)), v.index); p1.set_ylim(-0.5, len(v) - 0.3)
    p1.set(title="PR-AUC as feature groups are added", xlabel="Cross-validated PR-AUC")
    v = i_.pr_auc_loss[::-1]
    p2.barh(range(len(v)), v, xerr=i_["std"][::-1], height=0.5, color=BLUE, error_kw={"ecolor": "#666666", "lw": 1})
    p2.set_yticks(range(len(v)), v.index); p2.grid(axis="y", visible=False)
    p2.set(title="PR-AUC lost when a group is shuffled", xlabel="Loss on the validation set")
    save(fig, "feature_groups")

    # Sample file for the app: 400 random test consumers the model never trained on
    ids = pred.sample(400, random_state=1).index
    sample = data.loc[ids].round(3)
    sample.insert(0, "FLAG", y[ids])
    sample.rename_axis("consumer_id").to_csv(ROOT / "data" / "sample_consumers.csv")
    print("figures:", sorted(p.name for p in FIG.glob("*.png")), "| sample theft cases:", int(y[ids].sum()))


if __name__ == "__main__":
    main()

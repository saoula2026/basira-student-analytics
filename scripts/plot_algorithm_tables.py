"""Generate algorithm plots from committed Basira report tables.

Every number plotted comes from reports/tables/*.csv. Assertions pin the key
values cited in the Archify diagrams so a changed table fails loudly here
instead of silently producing a stale plot.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "reports" / "tables"
OUT = ROOT / "reports" / "figures" / "archify-algorithms"
OUT.mkdir(parents=True, exist_ok=True)

COLORS = {
    "logistic_regression": "#1e40af",
    "random_forest": "#0b7a58",
    "xgboost": "#b45309",
}
LABELS = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
}


def close(actual: float, expected: float, tol: float = 1e-3) -> bool:
    return abs(float(actual) - expected) <= tol


def finish(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=180)
    plt.close(fig)
    print(f"wrote {name}")


# --- 1. Locked-test metrics with bootstrap CIs -------------------------------
summary = pd.read_csv(TABLES / "phase2_model_summary.csv")
lr = summary.loc[summary["model"] == "logistic_regression"].iloc[0]
assert close(lr["macro_f1"], 0.891490), lr["macro_f1"]
assert close(lr["pr_auc"], 0.945186), lr["pr_auc"]

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
for ax, metric, low, high, title in [
    (axes[0], "macro_f1", "macro_f1_low", "macro_f1_high", "Test macro-F1 (95% bootstrap CI)"),
    (axes[1], "pr_auc", "pr_auc_low", "pr_auc_high", "Test PR-AUC (95% bootstrap CI)"),
]:
    y = np.arange(len(summary))
    vals = summary[metric].to_numpy()
    err = np.vstack([vals - summary[low].to_numpy(), summary[high].to_numpy() - vals])
    ax.barh(y, vals, color=[COLORS[m] for m in summary["model"]], edgecolor="white")
    ax.errorbar(vals, y, xerr=err, fmt="none", ecolor="#33475f", capsize=4, linewidth=1.2)
    for yi, v, hi in zip(y, vals, summary[high].to_numpy(), strict=True):
        ax.text(hi + 0.004, yi, f"{v:.3f}", va="center", fontsize=9)
    ax.set_yticks(y, [LABELS[m] for m in summary["model"]])
    ax.invert_yaxis()
    ax.set_xlim(0.82, 1.0)
    ax.set_title(title, fontsize=11)
    ax.grid(axis="x", alpha=0.25)
fig.suptitle(
    "Phase 2 locked test split — intervals overlap (phase2_model_summary.csv)", fontsize=12
)
finish(fig, "01_baselines_test_metrics.png")

# --- 2. Repeated-CV stability -------------------------------------------------
cv = pd.read_csv(TABLES / "phase2_cv_stability.csv")
cv_f1 = cv[cv["metric"] == "macro_f1"].set_index("model")
assert close(cv_f1.loc["logistic_regression", "mean"], 0.879319)
assert close(cv_f1.loc["logistic_regression", "std"], 0.015833)

fig, ax = plt.subplots(figsize=(8.5, 4.2))
models = list(LABELS)
means = [cv_f1.loc[m, "mean"] for m in models]
stds = [cv_f1.loc[m, "std"] for m in models]
ax.barh(models, means, color=[COLORS[m] for m in models], edgecolor="white")
ax.errorbar(means, range(3), xerr=stds, fmt="none", ecolor="#33475f", capsize=4, linewidth=1.2)
for i, (mu, sd) in enumerate(zip(means, stds, strict=True)):
    ax.text(mu + sd + 0.004, i, f"{mu:.3f} ± {sd:.3f}", va="center", fontsize=9)
ax.invert_yaxis()
ax.set_xlim(0.80, 0.92)
ax.set_xlabel("CV macro-F1 (mean ± std, 15 folds)")
ax.set_title("Repeated stratified CV stability (phase2_cv_stability.csv)")
ax.grid(axis="x", alpha=0.25)
finish(fig, "02_cv_stability.png")

# --- 3. Cost frontier ---------------------------------------------------------
costs = pd.read_csv(TABLES / "phase2_costs.csv")
cheapest = costs.loc[costs.groupby("ratio")["cost_per_1000"].idxmin()]
assert cheapest.set_index("ratio").loc[1, "model"] == "random_forest"
assert cheapest.set_index("ratio").loc[3, "model"] == "logistic_regression"

fig, ax = plt.subplots(figsize=(8.5, 4.6))
for model in LABELS:
    sub = costs[costs["model"] == model].sort_values("ratio")
    ax.plot(
        sub["ratio"],
        sub["cost_per_1000"],
        marker="o",
        linewidth=2.2,
        color=COLORS[model],
        label=LABELS[model],
    )
ax.set_xticks([1, 3, 5, 10], ["1:1", "3:1", "5:1", "10:1"])
ax.set_ylabel("Relative cost per 1,000 students (FP = 1)")
ax.set_xlabel("FN:FP cost ratio")
ax.set_title("Cost frontier — RF cheapest at 1:1, LR cheapest at ≥3:1 (phase2_costs.csv)")
ax.legend(frameon=False)
ax.grid(alpha=0.25)
finish(fig, "03_cost_frontier.png")

# --- 4. RQ3 size / fit frontier ----------------------------------------------
frontier = pd.read_csv(TABLES / "rq3_cost_frontier.csv")
base = frontier[frontier["variant"] == "baseline"].copy()
selected = base.loc[base["selected"] == True]  # noqa: E712
assert len(selected) == 1 and selected.iloc[0]["model"] == "logistic_regression"
assert close(selected.iloc[0]["cv_macro_f1_mean"], 0.879319)
assert int(selected.iloc[0]["model_size"]) == 235

fig, ax = plt.subplots(figsize=(8.5, 4.6))
for _, row in base.iterrows():
    ax.scatter(
        row["model_size"],
        row["fit_seconds"],
        s=170,
        color=COLORS[row["model"]],
        edgecolor="white",
        zorder=3,
    )
    ax.annotate(
        f"{LABELS[row['model']]}\n{int(row['model_size']):,} params · {row['fit_seconds']:.3f}s",
        (row["model_size"], row["fit_seconds"]),
        fontsize=9,
        xytext=(8, 8),
        textcoords="offset points",
    )
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Model size (parameters, log scale)")
ax.set_ylabel("Fit time (seconds, log scale)")
ax.set_title("RQ3 frontier: complexity buys no clear gain — LR selected (rq3_cost_frontier.csv)")
ax.grid(alpha=0.25, which="both")
finish(fig, "04_rq3_size_fit_frontier.png")

# --- 5. RQ1 outlier policies ---------------------------------------------------
rq1 = pd.read_csv(TABLES / "rq1_outliers.csv")
detector_labels = {
    "none": "No removal",
    "isolation_forest": "Isolation Forest",
    "pca_dbscan": "PCA + DBSCAN",
}
lr_none = rq1[(rq1["model"] == "logistic_regression") & (rq1["detector"] == "none")].iloc[0]
assert close(lr_none["macro_f1_mean"], 0.879319)

fig, ax = plt.subplots(figsize=(9.5, 4.6))
x = np.arange(3)
width = 0.26
for i, model in enumerate(LABELS):
    sub = rq1[rq1["model"] == model].set_index("detector").loc[list(detector_labels)]
    ax.bar(
        x + (i - 1) * width,
        sub["macro_f1_mean"],
        width,
        yerr=sub["macro_f1_std"],
        capsize=3,
        color=COLORS[model],
        edgecolor="white",
        label=LABELS[model],
        error_kw={"elinewidth": 1.1},
    )
ax.set_xticks(x, list(detector_labels.values()))
ax.set_ylim(0.84, 0.90)
ax.set_ylabel("CV macro-F1 (mean ± std)")
ax.set_title("RQ1: every outlier policy stays within fold noise (rq1_outliers.csv)")
ax.legend(frameon=False, ncol=3)
ax.grid(axis="y", alpha=0.25)
finish(fig, "05_rq1_outliers.png")

# --- 6. RQ2 transfer ------------------------------------------------------------
rq2 = pd.read_csv(TABLES / "rq2_transfer.csv")
primary = rq2[rq2["target_mode"] == "primary"].copy()
assert close(primary.set_index("scenario").loc["uci_to_oulad", "macro_f1"], 0.802443)
assert close(primary.set_index("scenario").loc["oulad_to_uci", "macro_f1"], 0.769890)

labels = []
for _, row in primary.iterrows():
    kind = "within" if row["source"] == row["target"] else "transfer"
    labels.append(f"{row['source']}→{row['target']}\n({kind})")
fig, ax = plt.subplots(figsize=(9.5, 4.6))
colors = [
    "#1e40af" if s == t else "#b45309"
    for s, t in zip(primary["source"], primary["target"], strict=True)
]
bars = ax.bar(labels, primary["macro_f1"], color=colors, edgecolor="white")
for bar, v in zip(bars, primary["macro_f1"], strict=True):
    ax.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", fontsize=9)
ax.set_ylim(0.70, 0.88)
ax.set_ylabel("Macro-F1 (primary target)")
ax.set_title("RQ2 transfer drops modestly; datasets never merged (rq2_transfer.csv)")
ax.grid(axis="y", alpha=0.25)
finish(fig, "06_rq2_transfer.png")

# --- 7. SHAP global importance (LR top 12) --------------------------------------
imp = pd.read_csv(TABLES / "rq4_shap_importance.csv")
lr_imp = imp[imp["model"] == "logistic_regression"].sort_values("rank").head(12)
assert close(lr_imp.iloc[0]["mean_abs_shap"], 2.696250)
assert lr_imp.iloc[0]["feature"] == "Curricular units 1st sem (approved)"

fig, ax = plt.subplots(figsize=(9.5, 5.2))
ax.barh(
    lr_imp["feature"],
    lr_imp["mean_abs_shap"],
    color=COLORS["logistic_regression"],
    edgecolor="white",
)
for i, v in enumerate(lr_imp["mean_abs_shap"]):
    ax.text(v + 0.05, i, f"{v:.3f}", va="center", fontsize=9)
ax.invert_yaxis()
ax.set_xlabel("Mean |SHAP| (signed one-hot sums per original feature)")
ax.set_title("RQ4 global SHAP — Logistic Regression top 12 (rq4_shap_importance.csv)")
ax.grid(axis="x", alpha=0.25)
finish(fig, "07_shap_importance_lr.png")

# --- 8. SHAP rank stability ------------------------------------------------------
stab = pd.read_csv(TABLES / "rq4_shap_stability.csv")
assert close(stab[(stab["model"] == "random_forest")]["spearman"].min(), 0.990656)

fig, ax = plt.subplots(figsize=(8.5, 4.4))
labels = [
    f"{LABELS[m]} {int(a)}↔{int(b)}"
    for m, a, b in zip(stab["model"], stab["seed_a"], stab["seed_b"], strict=True)
]
ax.barh(labels, stab["spearman"], color=[COLORS[m] for m in stab["model"]], edgecolor="white")
ax.set_xlim(0.97, 1.005)
ax.invert_yaxis()
ax.set_xlabel("Spearman rank correlation between refits")
ax.set_title("RQ4 stability: rankings survive refit seeds (rq4_shap_stability.csv)")
ax.grid(axis="x", alpha=0.25)
finish(fig, "08_shap_stability.png")

# --- 9. Fairness recall screen -----------------------------------------------------
fair = pd.read_csv(TABLES / "phase4_fairness.csv")
sch = fair[(fair["attribute"] == "Scholarship holder") & (fair["group"].astype(str) == "1")].iloc[0]
nonsch = fair[
    (fair["attribute"] == "Scholarship holder") & (fair["group"].astype(str) == "0")
].iloc[0]
assert close(sch["recall_pos"], 0.453704)
assert close(nonsch["recall_pos"], 0.847425)

plot_fair = fair[fair["attribute"] != "overall"].copy()
plot_fair["label"] = plot_fair["attribute"] + " = " + plot_fair["group"].astype(str)
fig, ax = plt.subplots(figsize=(9.5, 4.8))
colors = [
    "#b42318" if (a == "Scholarship holder" and str(g) == "1") else "#1e40af"
    for a, g in zip(plot_fair["attribute"], plot_fair["group"], strict=True)
]
bars = ax.barh(plot_fair["label"], plot_fair["recall_pos"], color=colors, edgecolor="white")
for bar, v in zip(bars, plot_fair["recall_pos"], strict=True):
    ax.text(v + 0.015, bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center", fontsize=9)
overall_recall = float(fair.loc[fair["attribute"] == "overall", "recall_pos"].iloc[0])
ax.axvline(
    overall_recall,
    color="#0b7a58",
    linestyle="--",
    linewidth=1.4,
    label=f"Overall recall {overall_recall:.3f}",
)
ax.set_xlim(0, 1.02)
ax.set_xlabel("Dropout recall (train OOF, threshold 0.5)")
ax.set_title("Fairness screen: scholarship-holder recall gap flagged (phase4_fairness.csv)")
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.16), ncol=1)
ax.grid(axis="x", alpha=0.25)
finish(fig, "09_fairness_recall.png")

print("ALL TABLE ASSERTIONS PASSED")

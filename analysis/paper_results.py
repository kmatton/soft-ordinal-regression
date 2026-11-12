"""Compute the tables, significance tests and figures of the paper from a set of training runs.

Input: hydra run directories written by ``src/run_experiment.py`` (``--run-dirs``). Each run directory holds the
run config, the split ids (``splits.json``) and the test-set predictions of the model selected on validation
MAE (UW) (``predictions/best-MAE_soft-model-test.csv``). Alternatively, ``--export-dir`` reads per-run JSON files
exported from Weights & Biases (one file per run with keys ``config``, ``summary`` and ``predictions``).

Procedure (Appendix B.5): for every method and test fold, the raw outputs of the three seeds are averaged and
the ensembled outputs are scored with ``src/eval_metrics2.EvalMetrics``. Tables report mean +- std over
the five folds.

Outputs (``results/`` by default):
    per_fold_metrics.csv         all metrics for every (method, fold)
    table2.md, table3.md, table4.md, table_aurc.md   the paper's tables (markdown)
    significance.md              Appendix C paired t-tests
    figures/*.png                confusion matrices (Fig. 3/7), calibration (Fig. 4), risk-coverage (Fig. 5/8),
                                 MAE-vs-ECE trade-off (Fig. 9)
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from scipy import stats

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
from eval_metrics2 import EvalMetrics  # noqa: E402

# wandb experiment names -> names used in the paper
METHOD_NAMES = {
    "mc-hard": "CE",
    "mc-soft": "CE-Soft",
    "ordinal-hard-corn-gn": "CORN",
    "sord-absolute": "SORD-AE",
    "sord-squared": "SORD-SE",
    "ordinal-coral-hard": "CORAL",
    "ordinal-coral-soft": "CORAL-Soft",
    "ordinal-hard": "OR-CNN",
    "ordinal-soft": "OR-Soft",
}
# experiments that were run but are not reported in the paper (experimental soft-CORN variants, per-task CORN)
EXTRA_METHODS = {"ordinal-soft-corn": "soft-CORN (unpublished)", "ordinal-hard-corn": "CORN (per-task norm.)",
                 "ordinal-soft-corn-gn": "soft-CORN gn (unpublished)"}
PAPER_ORDER = ["CE", "CE-Soft", "CORN", "SORD-AE", "SORD-SE", "CORAL", "CORAL-Soft", "OR-CNN", "OR-Soft"]
FOLD_FILES = ["test_set_list.json", "test_set_list_fold_1.json", "test_set_list_fold_2.json",
              "test_set_list_fold_3.json", "test_set_list_fold_4.json"]


def flags_from_name(name):
    """Interpret the raw outputs / targets of an experiment from its name (as the original notebooks did)."""
    return dict(ordinal="ordinal" in name, soft="soft" in name, sord="sord" in name, corn="corn" in name)


def soft_label_matrix(label_df, subject_ids):
    rater_cols = [c for c in label_df.columns if c.startswith("rater")]
    out = np.zeros((len(subject_ids), 4), dtype=np.float32)
    for i, sid in enumerate(subject_ids):
        for r in label_df.loc[sid, rater_cols].values:
            out[i, int(r)] += 1
        out[i] /= out[i].sum()
    return out


# ----------------------------------------------------------------------------------------------------------
# Loading runs
# ----------------------------------------------------------------------------------------------------------

def load_wandb_export(export_dir, prefix="best-MAE_soft"):
    runs = []
    for fn in sorted(glob.glob(os.path.join(export_dir, "*.json"))):
        if os.path.basename(fn) == "index.json":
            continue
        rec = json.load(open(fn))
        cfg = rec["config"]
        table = rec["predictions"].get(f"{prefix}/test")
        if table is None or "data" not in table:
            print(f"warning: no {prefix} test predictions for run {rec['meta']['run_id']} ({rec['meta']['run_name']}); skipping")
            continue
        preds = np.array([row[0] for row in table["data"]], dtype=np.float64)
        labels = np.array([row[1] for row in table["data"]], dtype=np.float64)
        confs = np.array([row[2] for row in table["data"]], dtype=np.float64)
        runs.append(dict(
            experiment=cfg["experiment"]["name"], seed=cfg["seed"], fold=cfg["dataset"]["test_id_file"],
            run_id=rec["meta"]["run_id"], test_ids=rec["summary"].get("test_ids"),
            preds=preds, labels=labels, confidences=confs,
            val_summary={k: v for k, v in rec["summary"].items() if k.startswith(f"{prefix.replace('best-', '')}_select_")},
        ))
    return runs


def load_run_dirs(run_dirs, prefix="best-MAE_soft"):
    """Load runs produced by ``src/run_experiment.py`` (hydra run directories)."""
    from omegaconf import OmegaConf
    runs = []
    for d in run_dirs:
        cfg = OmegaConf.load(os.path.join(d, ".hydra", "config.yaml"))
        df = pd.read_csv(os.path.join(d, "predictions", f"{prefix}-model-test.csv"))
        splits = json.load(open(os.path.join(d, "splits.json")))
        out_cols = sorted([c for c in df.columns if c.startswith("output_")], key=lambda c: int(c.split("_")[1]))
        lab_cols = sorted([c for c in df.columns if c.startswith("label_")], key=lambda c: int(c.split("_")[1]))
        labels = df[lab_cols].values
        if labels.shape[1] == 1:
            labels = labels[:, 0]
        runs.append(dict(
            experiment=cfg.experiment.name, seed=cfg.seed, fold=cfg.dataset.test_id_file, run_id=os.path.basename(d.rstrip("/")),
            test_ids=splits["test_ids"], preds=df[out_cols].values.astype(np.float64), labels=labels.astype(np.float64),
            confidences=df["confidence"].values.astype(np.float64), val_summary={},
        ))
    return runs


# ----------------------------------------------------------------------------------------------------------
# Scoring
# ----------------------------------------------------------------------------------------------------------

def score_fold(experiment, preds, labels, confidences, soft_labels, device):
    f = flags_from_name(experiment)
    m = EvalMetrics(3 if f["ordinal"] else 4, device, len(labels), len(labels), f["soft"], f["ordinal"], f["sord"], f["corn"])
    preds_t = torch.tensor(preds, dtype=torch.float32).to(device)
    labels_t = torch.tensor(labels).to(device)
    if not f["ordinal"] and not f["soft"] and not f["sord"]:
        labels_t = labels_t.long()
    else:
        labels_t = labels_t.float()
    m.compute_metrics_batch(preds_t, labels_t, torch.tensor(confidences, dtype=torch.float32).to(device),
                            torch.tensor(soft_labels, dtype=torch.float32).to(device), 0)
    m.compute_metrics_epoch()
    return m.metrics


def compute_aurc(risks):
    """Area under the risk-coverage curve with coverage on the x axis (trapezoidal rule), as in the notebook."""
    risks = np.asarray(risks, dtype=np.float64)
    coverage = np.arange(1, len(risks) + 1) / len(risks)
    return float(np.trapz(risks, coverage))


def evaluate(runs, label_df, label_dir, device, methods=None):
    df_runs = pd.DataFrame([{k: r[k] for k in ["experiment", "seed", "fold", "run_id"]} for r in runs])
    if methods is not None:
        df_runs = df_runs[df_runs.experiment.isin(methods)]
    rows, extras = [], {}
    for (exp, fold), grp in df_runs.groupby(["experiment", "fold"]):
        grp_runs = [r for r in runs if r["experiment"] == exp and r["fold"] == fold]
        if len(grp_runs) != 3:
            print(f"note: {exp} / {fold}: {len(grp_runs)} seeds")
        # ensemble = mean of the raw outputs over seeds (Appendix B.5)
        preds = np.mean([r["preds"] for r in grp_runs], axis=0)
        labels, confs = grp_runs[0]["labels"], grp_runs[0]["confidences"]
        test_ids = json.load(open(os.path.join(label_dir, fold)))
        if grp_runs[0]["test_ids"] is not None:
            assert list(grp_runs[0]["test_ids"]) == list(test_ids), f"test ids differ from split file for {exp} {fold}"
        soft = soft_label_matrix(label_df, test_ids)
        m = score_fold(exp, preds, labels, confs, soft, device)
        row = {"experiment": exp, "method": METHOD_NAMES.get(exp, EXTRA_METHODS.get(exp, exp)), "fold": fold, "n_seeds": len(grp_runs)}
        for k in ["MAE", "MAE_soft", "RMSE", "RMSE_soft", "accuracy", "accuracy_soft", "accuracy_any", "QWK", "QWK_soft", "F1", "F1_soft",
                  "cross_entropy", "cross_entropy_hard", "brier_score", "brier_score_soft", "TVD", "wasserstein1", "ece",
                  "coverage_error", "coverage_error_soft", "AUC", "Spearman", "Spearman_soft"]:
            v = m[k]
            row[k] = float(v.item() if isinstance(v, torch.Tensor) else v)
        row["AURC"] = compute_aurc(m["uw_risks"])
        rows.append(row)
        extras[(exp, fold)] = dict(CM_soft=m["CM_soft"].cpu().numpy(), CM=m["CM"].cpu().numpy(),
                                   calibration={k: v.cpu().numpy() for k, v in m["calibration_results"][0].items()},
                                   uw_risks=np.asarray(m["uw_risks"]), preds=preds, labels=labels, confs=confs, soft=soft)
    return pd.DataFrame(rows), extras


# ----------------------------------------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------------------------------------

def fmt_table(per_fold, columns, lower_is_better, order=PAPER_ORDER, decimals=2):
    agg = per_fold.groupby("method")[list(columns)].agg(["mean", "std"])
    methods = [m for m in order if m in agg.index] + [m for m in agg.index if m not in order]
    lines = ["| Method | " + " | ".join(columns.values()) + " |", "|---|" + "---|" * len(columns)]
    best = {}
    for c in columns:
        means = agg.loc[methods, (c, "mean")]
        ranked = means.sort_values(ascending=lower_is_better[c])
        best[c] = (ranked.index[0], ranked.index[1] if len(ranked) > 1 else None)
    for m in methods:
        cells = []
        for c in columns:
            mean, std = agg.loc[m, (c, "mean")], agg.loc[m, (c, "std")]
            cell = f"{mean:.{decimals}f} ± {std:.{decimals}f}"
            if m == best[c][0]:
                cell = f"**{cell}**"
            elif m == best[c][1]:
                cell = f"_{cell}_"
            cells.append(cell)
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def paired_test(per_fold, exp1, exp2, metric, alternative):
    a = per_fold[per_fold.experiment == exp1].sort_values("fold")[metric].values
    b = per_fold[per_fold.experiment == exp2].sort_values("fold")[metric].values
    return stats.ttest_rel(a, b, alternative=alternative)


def write_significance(per_fold, out_path):
    lines = ["# Paired one-sided t-tests across the five folds (Appendix C)", ""]
    tests = [
        ("Does CORN outperform OR-Soft? QWK (UW)", "ordinal-hard-corn-gn", "ordinal-soft", "QWK_soft", "greater"),
        ("Does CORN outperform OR-Soft? MAE (UW)", "ordinal-hard-corn-gn", "ordinal-soft", "MAE_soft", "less"),
        ("Does CORN outperform OR-Soft? Accuracy (UW)", "ordinal-hard-corn-gn", "ordinal-soft", "accuracy_soft", "greater"),
        ("Does OR-Soft have lower ECE than CORN?", "ordinal-hard-corn-gn", "ordinal-soft", "ece", "greater"),
        ("Does CE-Soft have lower ECE than CE?", "mc-hard", "mc-soft", "ece", "greater"),
        ("Does OR-Soft have lower ECE than OR-CNN?", "ordinal-hard", "ordinal-soft", "ece", "greater"),
        ("Does CORAL-Soft have lower ECE than CORAL?", "ordinal-coral-hard", "ordinal-coral-soft", "ece", "greater"),
    ]
    lines += ["| Hypothesis | method 1 | method 2 | metric | alternative | t | p |", "|---|---|---|---|---|---|---|"]
    for title, e1, e2, metric, alt in tests:
        if e1 in per_fold.experiment.values and e2 in per_fold.experiment.values:
            r = paired_test(per_fold, e1, e2, metric, alt)
            lines.append(f"| {title} | {METHOD_NAMES[e1]} | {METHOD_NAMES[e2]} | {metric} | {alt} | {r.statistic:.3f} | {r.pvalue:.4f} |")
    # pooled hard-vs-soft ECE test (all hard/soft pairs)
    pairs = [("mc-hard", "mc-soft"), ("ordinal-hard", "ordinal-soft"), ("ordinal-coral-hard", "ordinal-coral-soft")]
    a, b = [], []
    for e1, e2 in pairs:
        if e1 in per_fold.experiment.values and e2 in per_fold.experiment.values:
            a += per_fold[per_fold.experiment == e1].sort_values("fold")["ece"].tolist()
            b += per_fold[per_fold.experiment == e2].sort_values("fold")["ece"].tolist()
    if a:
        r = stats.ttest_rel(a, b, alternative="greater")
        lines.append(f"| Pooled: hard-label ECE > soft-label ECE (CE, OR-CNN, CORAL pairs) | hard | soft | ece | greater | {r.statistic:.3f} | {r.pvalue:.4f} |")
    open(out_path, "w").write("\n".join(lines) + "\n")


# ----------------------------------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------------------------------

def make_figures(per_fold, extras, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(out_dir, exist_ok=True)
    classes = ["Normal", "Mild", "Moderate", "Severe"]
    folds = FOLD_FILES

    def cm_stats(exp):
        cms = []
        for fold in folds:
            cm = extras[(exp, fold)]["CM_soft"]
            cms.append(cm / cm.sum(axis=1, keepdims=True))
        cms = np.stack(cms)
        return cms.mean(0), cms.std(0)

    # Figure 3 / 7: confusion matrices CE-Soft vs OR-Soft (row-normalised, uncertainty-weighted counts)
    exps = [e for e in ["mc-soft", "ordinal-soft"] if (e, folds[0]) in extras]
    if exps:
        fig, axes = plt.subplots(1, len(exps), figsize=(5.2 * len(exps), 4.6), squeeze=False)
        for ax, exp in zip(axes[0], exps):
            mean, std = cm_stats(exp)
            ax.imshow(mean, cmap="Blues", vmin=0, vmax=1)
            for i in range(4):
                for j in range(4):
                    ax.text(j, i, f"{mean[i, j]:.2f}\n±{std[i, j]:.2f}", ha="center", va="center", fontsize=9,
                            color="white" if mean[i, j] > 0.6 else "black")
            ax.set_xticks(range(4)); ax.set_xticklabels(classes, rotation=30)
            ax.set_yticks(range(4)); ax.set_yticklabels(classes)
            ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(METHOD_NAMES[exp])
        fig.tight_layout(); fig.savefig(os.path.join(out_dir, "confusion_matrices.png"), dpi=200); plt.close(fig)

    # Figure 4: calibration curves, hard vs soft variants (bins pooled over folds)
    pairs = [("mc-hard", "mc-soft", "-"), ("ordinal-hard", "ordinal-soft", "--")]
    fig, (ax, axd) = plt.subplots(2, 1, figsize=(6, 7.5), gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1, label="Perfect calibration")
    for e_hard, e_soft, ls in pairs:
        for exp, color in [(e_hard, "tab:blue"), (e_soft, "tab:orange")]:
            if (exp, folds[0]) not in extras:
                continue
            curves = [extras[(exp, f)]["calibration"] for f in folds]
            x = curves[0]["bin_centers"]
            y = np.nanmean(np.stack([c["bin_true"] for c in curves]), axis=0)
            cnt = np.sum(np.stack([c["bin_count"] for c in curves]), axis=0)
            ax.plot(x, y, ls, color=color, lw=2, label=METHOD_NAMES[exp])
            axd.plot(x, cnt / cnt.sum(), ls, marker="o", color=color, lw=1.5)
    ax.set_ylabel("True probability"); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.grid(alpha=.3); ax.legend(frameon=False)
    axd.set_xlabel("Predicted probability"); axd.set_ylabel("Density"); axd.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "calibration_curves.png"), dpi=200); plt.close(fig)

    # Figure 5 / 8: risk-coverage curves (combined over folds, and per fold) for OR-Soft, OR-CNN, CORN
    rc_methods = [e for e in ["ordinal-soft", "ordinal-hard", "ordinal-hard-corn-gn"] if (e, folds[0]) in extras]
    if rc_methods:
        device = torch.device("cpu")
        fig, ax = plt.subplots(figsize=(6, 4.5))
        for exp in rc_methods:
            parts = [extras[(exp, f)] for f in folds]
            m = score_fold(exp, np.concatenate([p["preds"] for p in parts]), np.concatenate([p["labels"] for p in parts]),
                           np.concatenate([p["confs"] for p in parts]), np.concatenate([p["soft"] for p in parts]), device)
            risks = np.asarray(m["uw_risks"])
            ax.plot(np.arange(1, len(risks) + 1) / len(risks), risks, lw=2, label=METHOD_NAMES[exp])
        ax.set_xlabel("Coverage"); ax.set_ylabel("Risk: 1 - Accuracy (UW)"); ax.grid(alpha=.3); ax.legend(frameon=False)
        fig.tight_layout(); fig.savefig(os.path.join(out_dir, "risk_coverage_combined.png"), dpi=200); plt.close(fig)
        fig, axes = plt.subplots(1, 5, figsize=(20, 3.8), sharey=True)
        for ax, fold in zip(axes, folds):
            for exp in rc_methods:
                risks = extras[(exp, fold)]["uw_risks"]
                ax.plot(np.arange(1, len(risks) + 1) / len(risks), risks, lw=2, label=METHOD_NAMES[exp])
            ax.set_title(fold.replace(".json", "")); ax.set_xlabel("Coverage"); ax.grid(alpha=.3)
        axes[0].set_ylabel("Risk: 1 - Accuracy (UW)"); axes[0].legend(frameon=False)
        fig.tight_layout(); fig.savefig(os.path.join(out_dir, "risk_coverage_per_fold.png"), dpi=200); plt.close(fig)

    # Figure 9: predictive performance vs calibration trade-off
    g = per_fold[per_fold.method.isin(PAPER_ORDER)].groupby("method")[["MAE_soft", "ece"]].mean()
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for method, row in g.iterrows():
        ax.scatter(row["MAE_soft"], row["ece"], s=50)
        ax.annotate(method, (row["MAE_soft"], row["ece"]), textcoords="offset points", xytext=(5, 4), fontsize=9)
    ax.set_xlabel("MAE (UW)"); ax.set_ylabel("ECE"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "mae_vs_ece_tradeoff.png"), dpi=200); plt.close(fig)


# ----------------------------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-dir", help="directory of per-run JSON files exported from Weights & Biases (alternative to --run-dirs)")
    ap.add_argument("--run-dirs", nargs="*", help="hydra run directories written by src/run_experiment.py")
    ap.add_argument("--label-dir", default=os.path.join(REPO_ROOT, "data"))
    ap.add_argument("--out", default=os.path.join(REPO_ROOT, "results"))
    ap.add_argument("--prefix", default="best-MAE_soft", help="model-selection prefix of the prediction tables")
    ap.add_argument("--include-extra", action="store_true", help="also score experiments not reported in the paper")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    label_df = pd.read_csv(os.path.join(args.label_dir, "label_df.csv"), index_col=0)
    if not args.run_dirs and not args.export_dir:
        ap.error("pass --run-dirs or --export-dir")
    runs = load_run_dirs(args.run_dirs, args.prefix) if args.run_dirs else load_wandb_export(args.export_dir, args.prefix)
    print(f"loaded {len(runs)} runs")
    # score every experiment found when reading local run dirs or when asked; otherwise only the paper's methods
    methods = None if (args.include_extra or args.run_dirs) else list(METHOD_NAMES)
    per_fold, extras = evaluate(runs, label_df, args.label_dir, device, methods=methods)
    if per_fold.empty:
        raise SystemExit("no runs to score (check --export-dir / --run-dirs and the experiment names)")
    os.makedirs(args.out, exist_ok=True)
    per_fold.to_csv(os.path.join(args.out, "per_fold_metrics.csv"), index=False)

    lower = {"MAE_soft": True, "QWK_soft": False, "accuracy_soft": False, "accuracy_any": False, "ece": True, "AURC": True,
             "cross_entropy": True, "brier_score_soft": True, "coverage_error": True, "AUC": False, "Spearman": False}
    t2 = fmt_table(per_fold, {"MAE_soft": "MAE (UW)", "QWK_soft": "QWK (UW)", "accuracy_soft": "Accuracy (UW)",
                              "accuracy_any": "Accuracy (AR)", "ece": "ECE", "AURC": "AURC"}, lower)
    t3 = fmt_table(per_fold, {"cross_entropy": "Cross Entropy", "brier_score_soft": "Brier Score"}, lower)
    t4 = fmt_table(per_fold, {"coverage_error": "Coverage Error", "AUC": "AUC", "Spearman": "Spearman rho"}, lower)
    header = "Mean ± std over the five test folds; ensemble of three seeds per fold; model selected on validation MAE (UW). Best in bold, second best in italics.\n\n"
    open(os.path.join(args.out, "table2.md"), "w").write("# Table 2: predictive performance and uncertainty estimation\n\n" + header + t2)
    open(os.path.join(args.out, "table3.md"), "w").write("# Table 3: distance between predicted and true label distributions\n\n" + header + t3)
    open(os.path.join(args.out, "table4.md"), "w").write("# Table 4: additional predictive performance metrics\n\n" + header + t4)
    write_significance(per_fold, os.path.join(args.out, "significance.md"))
    print(t2); print(t3); print(t4); print(open(os.path.join(args.out, "significance.md")).read())
    if not args.no_figures and all((e, f) in extras for e in ["mc-soft", "ordinal-soft"] for f in FOLD_FILES):
        make_figures(per_fold, extras, os.path.join(args.out, "figures"))
    elif not args.no_figures:
        print("figures skipped: they need mc-soft and ordinal-soft runs for all five folds")
    print(f"wrote results to {args.out}")


if __name__ == "__main__":
    main()

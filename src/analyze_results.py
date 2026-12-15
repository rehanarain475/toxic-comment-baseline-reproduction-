"""Aggregate baseline vs improved results, comparison tables and figures."""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RES = sys.argv[1] if len(sys.argv) > 1 else "results/comparison"
FIG = sys.argv[2] if len(sys.argv) > 2 else "figures/comparison"
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
BASE, IMP, GREY = "#e07b28", "#2f6db5", "#8a8a8a"
NAMES = {"lstm_sampled": "LSTM (2,000 sample)", "bilstm_sampled": "BiLSTM (2,000 sample)",
         "lstm_full": "LSTM (full data)", "bilstm_full": "BiLSTM (full data)"}
METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc"]
MNAME = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1-score", "roc_auc": "ROC-AUC"}

rows = []
for f in glob.glob(os.path.join(RES, "*_results.json")):
    r = json.load(open(f))
    row = {"experiment": r["experiment"], "variant": r["variant"], "seed": r["seed"],
           "epochs_run": r["epochs_run"], "epoch_used": r["epoch_used"], "train_time_min": r["train_time_sec"] / 60,
           "sec_per_epoch": r["sec_per_epoch"], "params_trainable": r["params_trainable"],
           "train_acc": r["train"]["accuracy"], "val_acc": r["val"]["accuracy"], "val_loss_used": r["val_loss_at_used"]}
    for m in METRICS:
        row[m] = r["test"][m]
    row["gap"] = row["train_acc"] - row["accuracy"]
    rows.append(row)
runs = pd.DataFrame(rows).sort_values(["experiment", "variant", "seed"])
runs.to_csv(os.path.join(RES, "all_runs.csv"), index=False)

# ---- aggregated (mean, std over seeds) ----
cols = ["train_acc", "val_acc", *METRICS, "gap", "epochs_run", "epoch_used", "train_time_min", "sec_per_epoch", "params_trainable"]
agg = runs.groupby(["experiment", "variant"])[cols].agg(["mean", "std", "count"])
agg.to_csv(os.path.join(RES, "aggregated.csv"))


def cmp_table(exp):
    out = []
    for key, label in [("accuracy", "Test accuracy"), ("precision", "Precision"), ("recall", "Recall"),
                       ("f1", "F1-score"), ("roc_auc", "ROC-AUC"), ("train_acc", "Train accuracy"),
                       ("gap", "Train-test accuracy gap"), ("epochs_run", "Epochs trained"),
                       ("train_time_min", "Training time (min)")]:
        b = agg.loc[(exp, "baseline"), (key, "mean")]; i = agg.loc[(exp, "improved"), (key, "mean")]
        bs = agg.loc[(exp, "baseline"), (key, "std")]; is_ = agg.loc[(exp, "improved"), (key, "std")]
        nb = int(agg.loc[(exp, "baseline"), (key, "count")]); ni = int(agg.loc[(exp, "improved"), (key, "count")])
        out.append({"metric": label, "key": key, "baseline": b, "baseline_std": bs if nb > 1 else np.nan,
                    "improved": i, "improved_std": is_ if ni > 1 else np.nan, "change": i - b,
                    "n_seeds_baseline": nb, "n_seeds_improved": ni})
    return pd.DataFrame(out)


tables = {e: cmp_table(e) for e in NAMES if (e, "improved") in agg.index and (e, "baseline") in agg.index}
for e, t in tables.items():
    t.to_csv(os.path.join(RES, f"comparison_{e}.csv"), index=False)

# ---- figures ----
def curves(exp, seed=42):
    hb = pd.read_csv(os.path.join(RES, f"baseline_{exp}_seed{seed}_history.csv"))
    hi = pd.read_csv(os.path.join(RES, f"improved_{exp}_seed{seed}_history.csv"))
    ri = json.load(open(os.path.join(RES, f"improved_{exp}_seed{seed}_results.json")))
    return hb, hi, ri["epoch_used"]


for setting in ("sampled", "full"):
    exps = [f"lstm_{setting}", f"bilstm_{setting}"]
    if not all(os.path.exists(os.path.join(RES, f"improved_{e}_seed42_history.csv")) for e in exps):
        continue
    fig, ax = plt.subplots(2, 2, figsize=(10, 6.2))
    for r, exp in enumerate(exps):
        hb, hi, used = curves(exp)
        for c, (m, lab) in enumerate([("accuracy", "Accuracy"), ("loss", "Loss")]):
            a = ax[r, c]
            a.plot(hb.epoch + 1, hb[m], color=BASE, ls="--", lw=1, label="Baseline train")
            a.plot(hb.epoch + 1, hb[f"val_{m}"], color=BASE, lw=1.5, label="Baseline val")
            a.plot(hi.epoch + 1, hi[m], color=IMP, ls="--", lw=1, label="Improved train")
            a.plot(hi.epoch + 1, hi[f"val_{m}"], color=IMP, lw=1.8, label="Improved val")
            a.axvline(used, color=GREY, ls=":", lw=1)
            a.set_title(f"{NAMES[exp]}: {lab.lower()}", fontsize=10)
            a.set_xlabel("Epoch"); a.set_ylabel(lab)
            if setting == "sampled":
                a.set_xscale("log")
            if r == 0 and c == 1:
                a.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"curves_{setting}_baseline_vs_improved.png"))
    plt.close(fig)

# metric bars
exps = list(tables)
fig, axes = plt.subplots(1, len(exps), figsize=(3.4 * len(exps), 3.4), sharey=True)
for a, exp in zip(np.atleast_1d(axes), exps):
    t = tables[exp].set_index("key").loc[METRICS]
    x = np.arange(len(METRICS)); w = 0.38
    a.bar(x - w / 2, t.baseline * 100, w, yerr=(t.baseline_std * 100).fillna(0), color=BASE, label="Baseline", capsize=2)
    a.bar(x + w / 2, t.improved * 100, w, yerr=(t.improved_std * 100).fillna(0), color=IMP, label="Improved", capsize=2)
    a.set_xticks(x, [MNAME[m] for m in METRICS], rotation=35, ha="right", fontsize=8)
    a.set_title(NAMES[exp], fontsize=9.5)
    a.set_ylim(60, 100)
axes[0].set_ylabel("Test score (%)"); axes[0].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "test_metrics_bars.png")); plt.close(fig)

# gap + time
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
x = np.arange(len(exps)); w = 0.38
for k, (key, lab, scale) in enumerate([("gap", "Train-test accuracy gap (points)", 100), ("train_time_min", "Training time (minutes)", 1)]):
    b = [tables[e].set_index("key").loc[key, "baseline"] * scale for e in exps]
    i = [tables[e].set_index("key").loc[key, "improved"] * scale for e in exps]
    ax[k].bar(x - w / 2, b, w, color=BASE, label="Baseline"); ax[k].bar(x + w / 2, i, w, color=IMP, label="Improved")
    for xi, (bv, iv) in enumerate(zip(b, i)):
        ax[k].text(xi - w / 2, bv, f"{bv:.1f}", ha="center", va="bottom", fontsize=7.5)
        ax[k].text(xi + w / 2, iv, f"{iv:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax[k].set_xticks(x, [NAMES[e].replace(" (", "\n(") for e in exps], fontsize=7.5)
    ax[k].set_title(lab, fontsize=10)
ax[0].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "gap_and_time.png")); plt.close(fig)


# improved architecture diagram
from matplotlib.patches import FancyBboxPatch
fig, ax = plt.subplots(figsize=(10, 2.6)); ax.set_xlim(0, 10); ax.set_ylim(0, 2.6); ax.axis("off")
boxes = [("Raw comment", "text", False), ("Cleaning +\ntokenizer", "same as baseline\n80 tokens", False),
         ("GloVe 300-d", "frozen\n(same as baseline)", False), ("LSTM / BiLSTM\n128 units", "NEW: input dropout 0.2\nNEW: L2 1e-4", True),
         ("Dropout 0.5", "NEW layer", True), ("Dense(1)\nsigmoid", "NEW: L2 1e-4", True)]
w_, gap_ = 1.45, 0.2
for k, (t, s, new) in enumerate(boxes):
    x0 = 0.1 + k * (w_ + gap_)
    ax.add_patch(FancyBboxPatch((x0, 1.2), w_, 1.0, boxstyle="round,pad=0.03", fc=IMP if new else GREY, ec="none"))
    ax.text(x0 + w_ / 2, 1.7, t, ha="center", va="center", color="white", fontsize=9, weight="bold")
    ax.text(x0 + w_ / 2, 0.75, s, ha="center", va="center", fontsize=7.8, color="#333")
    if k < len(boxes) - 1:
        ax.annotate("", xy=(x0 + w_ + gap_ - 0.02, 1.7), xytext=(x0 + w_ + 0.02, 1.7), arrowprops=dict(arrowstyle="->", color=GREY, lw=1.5))
ax.text(5, 0.15, "Training: EarlyStopping(monitor = val_loss, patience = 5 small / 3 full, restore best weights)  ·  NEW",
        ha="center", fontsize=8.5, color=IMP, weight="bold")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "architecture_improved.png")); plt.close(fig)

for e, t in tables.items():
    print("\n==", e)
    print(t[["metric", "baseline", "baseline_std", "improved", "improved_std", "change", "n_seeds_baseline", "n_seeds_improved"]].round(4).to_string(index=False))

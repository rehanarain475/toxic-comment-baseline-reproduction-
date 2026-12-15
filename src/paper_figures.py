"""Research paper figures: plain black/grey style, IEEE column width (3.45 in)."""
import json, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np, pandas as pd

OUT = "figures/paper"; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "Carlito", "font.size": 8, "axes.linewidth": 0.6, "lines.linewidth": 1.0,
                     "xtick.major.width": 0.5, "ytick.major.width": 0.5, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})
CW = 3.45
K, G = "black", "0.55"

# Fig 1: vertical pipeline / architecture
fig, ax = plt.subplots(figsize=(CW, 3.9)); ax.set_xlim(0, 10); ax.set_ylim(0, 11.5); ax.axis("off")
steps = [("Raw comment (Jigsaw)", "", False), ("Text cleaning + stop-word removal", "lower case; remove URLs, IPs, punctuation, digits", False),
         ("Tokenizer + padding", "top 50,000 words, length 80", False), ("GloVe embedding (300-d, frozen)", "", False),
         ("LSTM(128) / BiLSTM(128)", "improved: input dropout 0.2, L2 = 1e-4", True),
         ("Dropout(0.5)", "improved only", True), ("Dense(1) + sigmoid", "improved: L2 = 1e-4;  Toxic if p >= 0.5", True)]
y = 10.6
for i, (t, s, new) in enumerate(steps):
    ax.add_patch(Rectangle((1.2, y - 0.55), 7.6, 1.05, fill=False, ec=K, lw=0.8, ls=(0, (3, 2)) if new else "-"))
    ax.text(5, y + (0.13 if s else 0), t, ha="center", va="center", fontsize=8.5)
    if s: ax.text(5, y - 0.27, s, ha="center", va="center", fontsize=6.8, color="0.25")
    if i < len(steps) - 1:
        ax.annotate("", xy=(5, y - 0.95), xytext=(5, y - 0.57), arrowprops=dict(arrowstyle="-|>", color=K, lw=0.7, mutation_scale=8))
    y -= 1.5
ax.text(5, 0.12, "Dashed = added in the improved model.  Training of the improved model\nuses early stopping on validation loss (restore best weights).",
        ha="center", va="bottom", fontsize=6.8)
fig.savefig(f"{OUT}/fig1_pipeline.png", bbox_inches="tight", facecolor="white"); plt.close(fig)

# Fig 2: class distribution
ds = json.load(open("results/baseline/dataset_stats.json"))
lc = ds["label_counts"]; b = ds["binary_counts"]
fig, ax = plt.subplots(1, 2, figsize=(CW, 1.55), gridspec_kw={"width_ratios": [1, 1.7]})
ax[0].bar(["Non-toxic", "Toxic"], [b["non_toxic"], b["toxic"]], color=["white", G], edgecolor=K, lw=0.6, width=0.6)
for i, v in enumerate([b["non_toxic"], b["toxic"]]): ax[0].text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=6.5)
ax[0].set_ylim(0, 165000); ax[0].set_title("(a) Binary label", fontsize=7.5); ax[0].tick_params(labelsize=6.5)
ax[0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, p: f"{int(x/1000)}k"))
names = list(lc)[::-1]
ax[1].barh(names, [lc[n] for n in names], color="white", edgecolor=K, lw=0.6, height=0.6)
for i, n in enumerate(names): ax[1].text(lc[n], i, f" {lc[n]:,}", va="center", fontsize=6.3)
ax[1].set_xlim(0, 20000); ax[1].set_title("(b) Original six labels", fontsize=7.5); ax[1].tick_params(labelsize=6.3)
ax[1].xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, p: f"{int(x/1000)}k"))
fig.tight_layout(pad=0.3); fig.savefig(f"{OUT}/fig2_classes.png", facecolor="white"); plt.close(fig)

# Fig 3: curves baseline vs improved (LSTM, sample and full)
R = "results/comparison"
fig, ax = plt.subplots(2, 2, figsize=(CW, 2.9))
for r, (exp, lab) in enumerate([("lstm_sampled", "2,000-comment sample"), ("lstm_full", "full data")]):
    hb = pd.read_csv(f"{R}/baseline_{exp}_seed42_history.csv"); hi = pd.read_csv(f"{R}/improved_{exp}_seed42_history.csv")
    used = json.load(open(f"{R}/improved_{exp}_seed42_results.json"))["epoch_used"]
    for c, m in enumerate(["accuracy", "loss"]):
        a = ax[r, c]
        a.plot(hb.epoch + 1, hb[m], color=G, ls="--", lw=0.8, label="Baseline train")
        a.plot(hb.epoch + 1, hb[f"val_{m}"], color=G, lw=1.2, label="Baseline val")
        a.plot(hi.epoch + 1, hi[m], color=K, ls="--", lw=0.8, label="Improved train")
        a.plot(hi.epoch + 1, hi[f"val_{m}"], color=K, lw=1.3, label="Improved val")
        a.axvline(used, color=K, ls=":", lw=0.6)
        if exp == "lstm_sampled": a.set_xscale("log")
        a.set_title(f"({'abcd'[2*r+c]}) {'Sample' if r == 0 else 'Full data'}: {m}", fontsize=7); a.tick_params(labelsize=6)
        a.set_xlabel("Epoch" + (" (log scale)" if exp == "lstm_sampled" else ""), fontsize=6.5)
ax[0, 1].legend(fontsize=5.8, loc="upper left")
fig.tight_layout(pad=0.3, h_pad=0.6); fig.savefig(f"{OUT}/fig3_curves.png", facecolor="white"); plt.close(fig)

# Fig 4: F1 and ROC-AUC bars
names = {"lstm_sampled": "LSTM\nsample", "bilstm_sampled": "BiLSTM\nsample", "lstm_full": "LSTM\nfull", "bilstm_full": "BiLSTM\nfull"}
fig, ax = plt.subplots(1, 2, figsize=(CW, 1.6))
for k, (key, lab, lo, hi_) in enumerate([("f1", "(a) F1-score (%)", 70, 90), ("roc_auc", "(b) ROC-AUC (%)", 88, 98)]):
    bv, iv, bs, is_ = [], [], [], []
    for e in names:
        t = pd.read_csv(f"{R}/comparison_{e}.csv").set_index("key").loc[key]
        bv.append(t.baseline * 100); iv.append(t.improved * 100)
        bs.append(0 if pd.isna(t.baseline_std) else t.baseline_std * 100); is_.append(0 if pd.isna(t.improved_std) else t.improved_std * 100)
    x = np.arange(4); w = 0.38
    ax[k].bar(x - w/2, bv, w, yerr=bs, color="white", edgecolor=K, lw=0.6, capsize=1.5, error_kw={"lw": 0.5}, label="Baseline")
    ax[k].bar(x + w/2, iv, w, yerr=is_, color=G, edgecolor=K, lw=0.6, capsize=1.5, error_kw={"lw": 0.5}, label="Improved")
    ax[k].set_xticks(x, list(names.values()), fontsize=5.8); ax[k].set_ylim(lo, hi_); ax[k].set_title(lab, fontsize=7); ax[k].tick_params(labelsize=6)
ax[0].legend(fontsize=6, loc="upper right")
fig.tight_layout(pad=0.3); fig.savefig(f"{OUT}/fig4_bars.png", facecolor="white"); plt.close(fig)

# Fig 5: confusion matrices, full LSTM
ea = json.load(open("results/error_analysis/error_analysis.json"))
fig, ax = plt.subplots(1, 2, figsize=(CW, 1.6))
for a, (v, lab) in zip(ax, [("baseline", "(a) Baseline LSTM"), ("improved", "(b) Improved LSTM")]):
    cm = np.array(ea["lstm_full"][v]["at_0.5"]["cm"])
    a.imshow(np.zeros_like(cm), cmap="Greys", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            a.add_patch(Rectangle((j - .5, i - .5), 1, 1, fill=(i == j), fc="0.88", ec=K, lw=0.6))
            a.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=7.5)
    a.set_xticks([0, 1], ["Non-toxic", "Toxic"], fontsize=6); a.set_yticks([0, 1], ["Non-toxic", "Toxic"], fontsize=6)
    a.set_xlabel("Predicted", fontsize=6.5); a.set_ylabel("Actual", fontsize=6.5); a.set_title(lab, fontsize=7)
    for s in a.spines.values(): s.set_visible(False)
fig.tight_layout(pad=0.3); fig.savefig(f"{OUT}/fig5_confusion.png", facecolor="white"); plt.close(fig)

# Fig 6: precision / recall vs threshold, improved LSTM full (test set; chosen threshold from validation)
from sklearn.metrics import precision_score, recall_score, f1_score
y = np.load("results/error_analysis/y_test_full.npy")
fig, ax = plt.subplots(figsize=(CW, 1.7))
for v, ls_, col in [("improved", "-", K), ("baseline", "--", G)]:
    p = np.load(f"results/error_analysis/probs_{v}_lstm_full.npy"); th = np.arange(0.05, 0.96, 0.025)
    ax.plot(th, [f1_score(y, p >= t) * 100 for t in th], color=col, ls=ls_, lw=1.1, label=f"{v.capitalize()} F1")
ax.axvline(0.5, color=G, ls=":", lw=0.7); ax.text(0.51, 66, "default 0.5", fontsize=6)
t_imp = ea["lstm_full"]["improved"]["at_val_best"]["threshold"]
ax.axvline(t_imp, color=K, ls=":", lw=0.7); ax.text(t_imp + 0.01, 62, f"chosen on val\n({t_imp:.2f})", fontsize=6)
ax.set_xlabel("Decision threshold", fontsize=6.5); ax.set_ylabel("Test F1 (%)", fontsize=6.5); ax.tick_params(labelsize=6)
ax.set_ylim(55, 82); ax.legend(fontsize=6, loc="lower center")
fig.tight_layout(pad=0.3); fig.savefig(f"{OUT}/fig6_threshold.png", facecolor="white"); plt.close(fig)
print("done")

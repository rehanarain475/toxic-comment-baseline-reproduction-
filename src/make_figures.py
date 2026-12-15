"""Dataset visualisations, training curves, confusion matrices and summary tables."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import toxic_baseline as tb

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150})
BLUE, ORANGE, GREY = "#2f6db5", "#e07b28", "#8a8a8a"
NAMES = {"lstm_full": "LSTM (no sampling)", "bilstm_full": "BiLSTM (no sampling)",
         "lstm_sampled": "LSTM (sampled 2,000)", "bilstm_sampled": "BiLSTM (sampled 2,000)"}


def dataset_figures(data_path, fig_dir, res_dir):
    df = tb.load_jigsaw(data_path)
    stats = {"n_comments": len(df),
             "label_counts": {l: int(df[l].sum()) for l in tb.LABELS},
             "binary_counts": {"non_toxic": int((df.label == 0).sum()),
                               "toxic": int((df.label == 1).sum())}}
    df["clean"] = df.comment_text.map(tb.clean_text)
    raw_len = df.comment_text.str.split().str.len()
    clean_len = df.clean.str.split().str.len()
    stats["raw_tokens_median"] = float(raw_len.median())
    stats["clean_tokens_median"] = float(clean_len.median())
    stats["clean_tokens_p90"] = float(clean_len.quantile(0.9))
    stats["pct_longer_than_80_clean"] = float((clean_len > 80).mean() * 100)
    stats["examples"] = [{"raw": df.comment_text.iloc[i][:160], "clean": df.clean.iloc[i][:160]}
                         for i in (0, 6)]
    with open(os.path.join(res_dir, "dataset_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    b = stats["binary_counts"]
    ax[0].bar(["Non-Toxic", "Toxic"], [b["non_toxic"], b["toxic"]], color=[BLUE, ORANGE])
    for i, v in enumerate([b["non_toxic"], b["toxic"]]):
        ax[0].text(i, v, f"{v:,}\n({v / len(df) * 100:.1f}%)", ha="center", va="bottom", fontsize=9)
    ax[0].set_title("Binary label (paper's task)")
    ax[0].set_ylim(0, b["non_toxic"] * 1.2)
    lc = stats["label_counts"]
    ax[1].barh(list(lc)[::-1], list(lc.values())[::-1], color=GREY)
    for i, v in enumerate(list(lc.values())[::-1]):
        ax[1].text(v, i, f" {v:,}", va="center", fontsize=9)
    ax[1].set_title("Original six labels")
    ax[1].set_xlim(0, max(lc.values()) * 1.25)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "class_distribution.png"))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.hist(clean_len.clip(upper=300), bins=60, color=BLUE)
    ax.axvline(80, color=ORANGE, ls="--", lw=1.5)
    ax.text(84, ax.get_ylim()[1] * 0.85, f"max_len = 80\n({stats['pct_longer_than_80_clean']:.1f}% truncated)",
            color=ORANGE, fontsize=9)
    ax.set_xlabel("Tokens per comment after cleaning (clipped at 300)")
    ax.set_ylabel("Comments")
    ax.set_title("Comment length distribution")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "length_distribution.png"))
    plt.close(fig)
    return stats


def curve_figures(res_dir, fig_dir):
    for exp, name in NAMES.items():
        p = os.path.join(res_dir, f"{exp}_history.csv")
        if not os.path.exists(p):
            continue
        h = pd.read_csv(p)
        e = h.epoch + 1
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
        ax[0].plot(e, h.accuracy, color=BLUE, label="Training")
        ax[0].plot(e, h.val_accuracy, color=ORANGE, label="Validation")
        ax[0].set_title(f"{name}: accuracy"); ax[0].set_xlabel("Epoch"); ax[0].legend(frameon=False)
        ax[1].plot(e, h.loss, color=BLUE, label="Training")
        ax[1].plot(e, h.val_loss, color=ORANGE, label="Validation")
        ax[1].set_title(f"{name}: loss"); ax[1].set_xlabel("Epoch"); ax[1].legend(frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, f"curves_{exp}.png"))
        plt.close(fig)


def confusion_figure(res_dir, fig_dir):
    exps = [e for e in NAMES if os.path.exists(os.path.join(res_dir, f"{e}_results.json"))]
    fig, axes = plt.subplots(1, len(exps), figsize=(3.2 * len(exps), 3))
    for ax, exp in zip(np.atleast_1d(axes), exps):
        cm = np.array(json.load(open(os.path.join(res_dir, f"{exp}_results.json")))["test"]["confusion_matrix"])
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["Non-Toxic", "Toxic"]); ax.set_yticks([0, 1], ["Non-Toxic", "Toxic"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(NAMES[exp], fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "confusion_matrices.png"))
    plt.close(fig)


def summary_table(res_dir):
    rows = []
    for exp, name in NAMES.items():
        p = os.path.join(res_dir, f"{exp}_results.json")
        if not os.path.exists(p):
            continue
        r = json.load(open(p))
        t = r["test"]
        rows.append({"Experiment": name, "Epochs": r["epochs"], "Batch": r["batch_size"],
                     "Train acc": r["final_train_acc"], "Val acc": r["final_val_acc"],
                     "Gap (train-val)": r["final_train_acc"] - r["final_val_acc"],
                     "Test acc": t["accuracy"], "Precision": t["precision"], "Recall": t["recall"],
                     "F1": t["f1"], "ROC-AUC": t["roc_auc"],
                     "Train time (min)": r["train_time_sec"] / 60})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(res_dir, "summary.csv"), index=False)
    with open(os.path.join(res_dir, "summary.md"), "w") as f:
        f.write(df.to_markdown(index=False, floatfmt=".4f"))
    return df


if __name__ == "__main__":
    data, res, figs = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(figs, exist_ok=True)
    if not os.path.exists(os.path.join(res, "dataset_stats.json")):
        dataset_figures(data, figs, res)
    curve_figures(res, figs)
    confusion_figure(res, figs)
    print(summary_table(res))


def combined_curves(res_dir, fig_dir):
    """2x2 figure per data setting: (LSTM, BiLSTM) x (accuracy, loss)."""
    for setting in ("sampled", "full"):
        exps = [f"lstm_{setting}", f"bilstm_{setting}"]
        if not all(os.path.exists(os.path.join(res_dir, f"{e}_history.csv")) for e in exps):
            continue
        fig, ax = plt.subplots(2, 2, figsize=(10, 6))
        for r, exp in enumerate(exps):
            h = pd.read_csv(os.path.join(res_dir, f"{exp}_history.csv")); e = h.epoch + 1
            for c, (m, lab) in enumerate([("accuracy", "Accuracy"), ("loss", "Loss")]):
                ax[r, c].plot(e, h[m], color=BLUE, label="Training")
                ax[r, c].plot(e, h[f"val_{m}"], color=ORANGE, label="Validation")
                ax[r, c].set_title(f"{NAMES[exp]}: {lab.lower()}", fontsize=10)
                ax[r, c].set_xlabel("Epoch"); ax[r, c].set_ylabel(lab)
                ax[r, c].legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, f"curves_{setting}_combined.png"))
        plt.close(fig)


def architecture_figure(fig_dir):
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(10, 2.3))
    ax.set_xlim(0, 10); ax.set_ylim(0, 2.3); ax.axis("off")
    boxes = [("Raw comment", "text"), ("Cleaning +\nstop-word removal", "lower-case, no URLs,\npunctuation, digits"),
             ("Tokenizer +\npadding", "top 50k words\nlength 80"),
             ("GloVe embedding", "300-d, frozen\n(80 x 300)"),
             ("LSTM(128) or\nBiLSTM(128x2)", "last hidden state"),
             ("Dense(1)\nsigmoid", "P(toxic)\n>= 0.5 -> Toxic")]
    w, gap = 1.45, 0.2
    for i, (t, s) in enumerate(boxes):
        x = 0.1 + i * (w + gap)
        col = ORANGE if i == 4 else BLUE
        ax.add_patch(FancyBboxPatch((x, 1.0), w, 1.0, boxstyle="round,pad=0.03", fc=col, ec="none", alpha=0.9))
        ax.text(x + w / 2, 1.5, t, ha="center", va="center", color="white", fontsize=9, weight="bold")
        ax.text(x + w / 2, 0.55, s, ha="center", va="center", fontsize=8, color="#333")
        if i < len(boxes) - 1:
            ax.annotate("", xy=(x + w + gap - 0.02, 1.5), xytext=(x + w + 0.02, 1.5),
                        arrowprops=dict(arrowstyle="->", color=GREY, lw=1.5))
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "architecture.png"))
    plt.close(fig)

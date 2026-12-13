"""Append the Assignment 03 section to README.md (run after analyze_a3.py)."""
import os
import sys

import pandas as pd

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
RES = os.path.join(ROOT, "results_a3")
NAMES = {"lstm_sampled": "LSTM, 2,000 sample (3 seeds)", "bilstm_sampled": "BiLSTM, 2,000 sample (3 seeds)",
         "lstm_full": "LSTM, full data (seed 42)", "bilstm_full": "BiLSTM, full data (seed 42)"}


def fmt(v, s, key):
    if key == "epochs_run":
        return f"{v:.1f}"
    out = f"{v * 100:.2f}"
    return out + (f" ± {s * 100:.1f}" if pd.notna(s) else "")


blocks = []
for e, name in NAMES.items():
    t = pd.read_csv(os.path.join(RES, f"comparison_{e}.csv")).set_index("key")
    rows = []
    for k in ["accuracy", "precision", "recall", "f1", "roc_auc", "train_acc", "gap", "epochs_run"]:
        r = t.loc[k]
        ch = f"{r.change:+.1f}" if k == "epochs_run" else f"{r.change * 100:+.2f}"
        rows.append(f"| {r.metric} | {fmt(r.baseline, r.baseline_std, k)} | {fmt(r.improved, r.improved_std, k)} | {ch} |")
    blocks.append(f"**{name}** (test set, %)\n\n| Metric | Baseline | Improved | Change |\n|---|---|---|---|\n" + "\n".join(rows))

section = f"""

---

# Assignment 03: Proposed Improvement and Experimental Comparison

**Improvement:** Dropout + L2 regularisation + Early stopping, added to the Assignment 02 baseline to reduce overfitting.
Everything else is unchanged: data, splits (seed 42), preprocessing, GloVe, LSTM size, optimizer, batch size and max epochs.

| Part | Baseline (A2) | Improved (A3) |
|---|---|---|
| Dropout | none | 0.2 on LSTM inputs + Dropout(0.5) before the output layer |
| L2 regularisation | none | 1e-4 on LSTM kernel and output layer |
| Early stopping | none (200 / 15 epochs) | monitor val_loss, patience 5 (sample) / 3 (full), restore best weights |

Code: `src/toxic_improved.py` (imports the unchanged `src/toxic_baseline.py`).

## Run the Assignment 03 experiments

```bash
bash run_a3.sh                     # improved runs (3 seeds on the sample, seed 42 on full data) + baseline seeds 7 and 123
python src/import_a2_baseline.py data/train.csv data/glove.6B.300d.txt results results_a3   # A2 baseline (seed 42) in A3 format
python src/analyze_a3.py results_a3 figures_a3   # tables + figures
```

Single run example:

```bash
python src/toxic_improved.py --exp lstm_sampled --variant improved --seed 42 --data data/train.csv --glove data/glove.6B.300d.txt
```

## Live demo (about 2 minutes on a laptop CPU)

Open **`Live_Demo_Baseline_vs_Improved.ipynb`** and choose *Run All*. It trains the baseline and the improved LSTM on the 2,000-comment sample, plots both training curves, prints the test comparison and lets you type your own comments.
It is self-contained: the 2,000-comment sample (`live_demo/jigsaw_sample_2000.csv`, from the CC0 Jigsaw dataset) and the matching GloVe vectors (`live_demo/glove_300d_subset.txt.gz`, 10k words from GloVe 6B 300d, PDDL licence) are included, so the full dataset and GloVe are not needed.
On Colab, uncomment the `git clone` lines in the first cell.

## Results

{chr(10).join(blocks)}

![Sample curves](figures_a3/curves_sampled_baseline_vs_improved.png)
![Full curves](figures_a3/curves_full_baseline_vs_improved.png)
![Test metrics](figures_a3/test_metrics_bars.png)
![Gap and time](figures_a3/gap_and_time.png)

**Summary:** the improvement reduced overfitting in every setting (smaller train-test gap, flat validation loss), raised ROC-AUC everywhere and cut training from 200 epochs to about 10. On the small sample, accuracy and F1 changed by less than the seed-to-seed spread. On the full data, precision rose a lot but recall fell, because the regularised model is more careful at the 0.5 threshold.

All per-run results: `results_a3/all_runs.csv`, `results_a3/*_results.json`. Report: `report/DL_Assignment_3_Report.pdf`.

## References (Assignment 03)
* N. Srivastava et al., "Dropout: A Simple Way to Prevent Neural Networks from Overfitting," JMLR 15, 2014
* L. Prechelt, "Early Stopping — But When?," Neural Networks: Tricks of the Trade, 1998
* A. Krogh and J. Hertz, "A Simple Weight Decay Can Improve Generalization," NeurIPS 1992
"""
readme = open(os.path.join(ROOT, "README.md")).read()
marker = "\n\n---\n\n# Assignment 03"
if marker in readme:
    readme = readme[:readme.index(marker)]
readme = readme.replace("# Toxic Comment Classification: Baseline Reproduction (Assignment 02)",
                        "# Toxic Comment Classification: Baseline Reproduction (A2) and Improvement (A3)")
open(os.path.join(ROOT, "README.md"), "w").write(readme + section)
print("README updated")

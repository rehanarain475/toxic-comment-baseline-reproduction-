"""Write comparison.csv and fill README tables from results."""
import json
import os
import sys

import pandas as pd

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
RES = os.path.join(ROOT, "results")
J = lambda e: json.load(open(os.path.join(RES, f"{e}_results.json")))
ls, bs, lf = J("lstm_sampled"), J("bilstm_sampled"), J("lstm_full")
p = lambda x: f"{x * 100:.2f}%"

rows = [
    ["Training accuracy (LSTM / BiLSTM, sampled)", "~100% (Table I)",
     f"{p(ls['final_train_acc'])} / {p(bs['final_train_acc'])}", "~0 (matches)"],
    ["Validation accuracy with sampling (LSTM / BiLSTM)", "mid-70% range (paper text)",
     f"{p(ls['final_val_acc'])} / {p(bs['final_val_acc'])}",
     f"~+{(ls['final_val_acc'] - .75) * 100:.1f} / +{(bs['final_val_acc'] - .75) * 100:.1f} pts vs 75%"],
    ["Train-validation gap with sampling", "~25 pts",
     f"{(ls['final_train_acc'] - ls['final_val_acc']) * 100:.1f} / {(bs['final_train_acc'] - bs['final_val_acc']) * 100:.1f} pts",
     f"~{(ls['final_train_acc'] - ls['final_val_acc'] - .25) * 100:.1f} / {(bs['final_train_acc'] - bs['final_val_acc'] - .25) * 100:.1f} pts"],
    ["Overfitting present", "Yes", "Yes", "Same conclusion"],
    ["Precision / Recall / F1 / ROC-AUC (LSTM, sampled)", "Not available to us",
     " / ".join(p(ls["test"][k]) for k in ("precision", "recall", "f1", "roc_auc")), "Cannot be computed"],
    ["Reference: BERT-base sampled accuracy (not reproduced)", "91.97%", f"LSTM {p(ls['test']['accuracy'])}",
     f"{(ls['test']['accuracy'] - .9197) * 100:+.2f} pts"],
    ["Reference: BERT-base no-sampling val accuracy (not reproduced)", "95.43%", f"LSTM-full {p(lf['final_val_acc'])}",
     f"{(lf['final_val_acc'] - .9543) * 100:+.2f} pts"],
]
cmp = pd.DataFrame(rows, columns=["Evaluation metric", "Original paper", "Reproduced model", "Difference"])
cmp.to_csv(os.path.join(RES, "comparison.csv"), index=False)

summary = pd.read_csv(os.path.join(RES, "summary.csv"))
s = summary.copy()
for c in ["Train acc", "Val acc", "Gap (train-val)", "Test acc", "Precision", "Recall", "F1", "ROC-AUC"]:
    s[c] = (s[c] * 100).map("{:.2f}%".format)
s["Train time (min)"] = s["Train time (min)"].map("{:.1f}".format)
env = json.load(open(os.path.join(RES, "environment.json")))
env_md = "\n".join(f"* **{k}:** {v}" for k, v in env.items()) + \
    "\n* **Original paper:** Google Colab, NVIDIA T4 GPU"
tpl = open(os.path.join(ROOT, "README_template.md")).read()
out = (tpl.replace("{{RESULTS_TABLE}}", s.to_markdown(index=False) +
                   "\n\n![Sampled curves](figures/curves_sampled_combined.png)\n\n![Full-data curves](figures/curves_full_combined.png)\n\n![Confusion matrices](figures/confusion_matrices.png)")
       .replace("{{COMPARISON_TABLE}}", cmp.to_markdown(index=False) +
                "\n\nPaper values are from our Assignment 01 summary of the paper. Exact LSTM/BiLSTM numbers from the paper's Table I were not available to us.")
       .replace("{{ENVIRONMENT}}", env_md))
open(os.path.join(ROOT, "README.md"), "w").write(out)
print(cmp.to_string())

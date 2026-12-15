"""Error analysis on the full-data test set (seed 42 models).
1) confusion matrices, 2) recall for short vs long comments (80-token cut-off),
3) decision threshold chosen on the VALIDATION set (max F1), applied once to the test set."""
import json, os, sys
import numpy as np, tensorflow as tf
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score, confusion_matrix
sys.path.insert(0, os.path.dirname(__file__))
import toxic_baseline as tb, toxic_improved as ti

data, glove, out = sys.argv[1:4]
cfg = dict(tb.CONFIG)
res = {}
for exp in ["lstm_full", "bilstm_full"]:
    spec = tb.EXPERIMENTS[exp]
    df = tb.load_jigsaw(data); df["clean"] = df.comment_text.map(tb.clean_text)
    tr, va, te = tb.make_splits(df, cfg)
    tok = tb.Tokenizer(num_words=cfg["max_words"]).fit_on_texts(tr.clean)
    Xva = tb.pad(tok.texts_to_sequences(va.clean), 80); Xte = tb.pad(tok.texts_to_sequences(te.clean), 80)
    yva, yte = va.label.values, te.label.values
    length = te.clean.str.split().str.len().values
    models = {"baseline": f"results/baseline/{exp}.keras", "improved": f"results/comparison/improved_{exp}_seed42.keras"}
    res[exp] = {}
    for v, p in models.items():
        m = tf.keras.models.load_model(p, compile=False)
        pva = m.predict(Xva, batch_size=2048, verbose=0).ravel(); pte = m.predict(Xte, batch_size=2048, verbose=0).ravel()
        ths = np.arange(0.05, 0.96, 0.01)
        f1s = [f1_score(yva, pva >= t) for t in ths]
        t_best = float(ths[int(np.argmax(f1s))])
        def mets(th):
            yh = pte >= th
            return {"threshold": th, "accuracy": accuracy_score(yte, yh), "precision": precision_score(yte, yh),
                    "recall": recall_score(yte, yh), "f1": f1_score(yte, yh), "cm": confusion_matrix(yte, yh).tolist()}
        long_ = length > 80
        yh = pte >= 0.5
        res[exp][v] = {"at_0.5": mets(0.5), "at_val_best": mets(t_best),
                       "recall_short": recall_score(yte[~long_], yh[~long_]), "recall_long": recall_score(yte[long_], yh[long_]),
                       "n_toxic_short": int(yte[~long_].sum()), "n_toxic_long": int(yte[long_].sum()),
                       "mean_prob_toxic": float(pte[yte == 1].mean()), "mean_prob_nontoxic": float(pte[yte == 0].mean())}
        if exp == "lstm_full":
            np.save(os.path.join(out, f"probs_{v}_{exp}.npy"), pte)
    if exp == "lstm_full":
        np.save(os.path.join(out, "y_test_full.npy"), yte)
json.dump(res, open(os.path.join(out, "error_analysis.json"), "w"), indent=2)
for e in res:
    for v in res[e]:
        r = res[e][v]
        print(e, v, "thr", round(r["at_val_best"]["threshold"], 2), "F1@0.5", round(r["at_0.5"]["f1"], 4), "F1@best", round(r["at_val_best"]["f1"], 4),
              "R@best", round(r["at_val_best"]["recall"], 4), "P@best", round(r["at_val_best"]["precision"], 4),
              "recall short/long", round(r["recall_short"], 3), round(r["recall_long"], 3), r["n_toxic_short"], r["n_toxic_long"],
              "meanp", round(r["mean_prob_toxic"], 3), round(r["mean_prob_nontoxic"], 3))

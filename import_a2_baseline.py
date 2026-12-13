"""Convert the Assignment 02 baseline runs (seed 42) into the Assignment 03 result format.
The saved A2 models are re-evaluated on train / val / test with the identical data pipeline."""
import json, os, sys
import pandas as pd
import tensorflow as tf
sys.path.insert(0, os.path.dirname(__file__))
import toxic_baseline as tb, toxic_improved as ti

data, glove, a2, out = sys.argv[1:5]
for exp in ["lstm_sampled", "bilstm_sampled", "lstm_full", "bilstm_full"]:
    cfg = dict(tb.CONFIG)
    spec, (Xtr, Xva, Xte), (ytr, yva, yte), emb, cov, tok = ti.prepare(exp, data, glove, cfg)
    m = tf.keras.models.load_model(os.path.join(a2, f"{exp}.keras"))
    r2 = json.load(open(os.path.join(a2, f"{exp}_results.json")))
    h = pd.read_csv(os.path.join(a2, f"{exp}_history.csv"))
    h.to_csv(os.path.join(out, f"baseline_{exp}_seed42_history.csv"), index=False)
    u = len(h) - 1
    r = {"tag": f"baseline_{exp}_seed42", "experiment": exp, "variant": "baseline", "seed": 42, **spec,
         "batch_size": r2["batch_size"], "max_epochs": r2["epochs"], "epochs_run": len(h), "epoch_used": len(h),
         "train_time_sec": r2["train_time_sec"], "sec_per_epoch": r2["train_time_sec"] / len(h),
         "n_train": len(ytr), "n_val": len(yva), "n_test": len(yte), "vocab_size": int(emb.shape[0]),
         "glove_coverage": cov, "params_total": r2["params_total"], "params_trainable": r2["params_trainable"],
         "train_acc_at_used": float(h.accuracy.iloc[u]), "val_acc_at_used": float(h.val_accuracy.iloc[u]),
         "train_loss_at_used": float(h.loss.iloc[u]), "val_loss_at_used": float(h.val_loss.iloc[u]),
         "min_val_loss": float(h.val_loss.min()),
         "train": tb.evaluate(m, Xtr, ytr), "val": tb.evaluate(m, Xva, yva), "test": tb.evaluate(m, Xte, yte),
         "config": r2["config"], "improvement": None, "source": "Assignment 02 run"}
    assert abs(r["test"]["accuracy"] - r2["test"]["accuracy"]) < 1e-9, "A2 test result not reproduced"
    json.dump(r, open(os.path.join(out, f"{r['tag']}_results.json"), "w"), indent=2)
    print(exp, "ok", round(r["test"]["accuracy"], 4))

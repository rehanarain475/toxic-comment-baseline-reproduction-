"""
Assignment 03: proposed improvement for the reproduced LSTM / BiLSTM baseline.

Improvement (from Assignment 01): Dropout + L2 regularisation + Early stopping.
Everything else (data, cleaning, tokenizer, GloVe, 80-token sequences, 70/30
split with seed 42, LSTM size, optimizer, batch size, max epochs) is the same as
the Assignment 02 baseline in toxic_baseline.py and is imported from it.

Usage:
    python src/toxic_improved.py --exp lstm_sampled --variant improved --seed 42
    python src/toxic_improved.py --exp bilstm_full  --variant improved --seed 42 --epochs 15
    python src/toxic_improved.py --exp lstm_sampled --variant baseline --seed 7
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

import toxic_baseline as tb

# Improvement settings. Chosen before the experiments from common values,
# NOT tuned on the test set.
IMPROVED = {
    "lstm_input_dropout": 0.2,   # dropout on the inputs of the LSTM gates
    "dense_dropout": 0.5,        # dropout on the LSTM output, before the classifier
    "l2": 1e-4,                  # L2 penalty on LSTM kernel + output layer weights
    "early_stopping_monitor": "val_loss",
    "patience_sampled": 5,       # epochs without val_loss improvement before stopping
    "patience_full": 3,
    "restore_best_weights": True,
}


def build_improved(kind, embedding_matrix, cfg, imp=IMPROVED):
    import tensorflow as tf
    from tensorflow.keras import layers, regularizers
    reg = regularizers.l2(imp["l2"])
    inp = layers.Input(shape=(cfg["max_len"],), name="token_ids")
    x = layers.Embedding(embedding_matrix.shape[0], cfg["embedding_dim"],
                         embeddings_initializer=tf.keras.initializers.Constant(embedding_matrix),
                         trainable=cfg["trainable_embedding"], name="glove_300d")(inp)
    lstm = layers.LSTM(cfg["lstm_units"], dropout=imp["lstm_input_dropout"],
                       kernel_regularizer=reg, name="lstm")
    x = lstm(x) if kind == "lstm" else layers.Bidirectional(lstm, name="bilstm")(x)
    x = layers.Dropout(imp["dense_dropout"], name="dropout")(x)
    out = layers.Dense(1, activation="sigmoid", kernel_regularizer=reg, name="toxic_prob")(x)
    model = tf.keras.Model(inp, out, name=f"{kind}_improved")
    model.compile(optimizer=tf.keras.optimizers.Adam(cfg["learning_rate"]),
                  loss=cfg["loss"], metrics=["accuracy"])
    return model


def prepare(exp, data_path, glove_path, cfg):
    """Identical data pipeline to Assignment 02 (data seed is always 42)."""
    spec = tb.EXPERIMENTS[exp]
    df = tb.load_jigsaw(data_path)
    if spec["sampled"]:
        df = tb.downsample(df, cfg["sample_size"], cfg["seed"])
    df["clean"] = df.comment_text.map(tb.clean_text)
    tr, va, te = tb.make_splits(df, cfg)
    tok = tb.Tokenizer(num_words=cfg["max_words"]).fit_on_texts(tr.clean)
    num_words = min(cfg["max_words"], len(tok.word_index) + 1)
    X = [tb.pad(tok.texts_to_sequences(d.clean), cfg["max_len"]) for d in (tr, va, te)]
    y = [d.label.values for d in (tr, va, te)]
    emb, cov = tb.load_glove(glove_path, tok.word_index, num_words, cfg["embedding_dim"])
    return spec, X, y, emb, cov, tok


def run(exp, variant, seed, data_path, glove_path, out_dir, epochs=None):
    import tensorflow as tf
    cfg = dict(tb.CONFIG)
    if epochs is not None:
        cfg["epochs"] = epochs
    os.makedirs(out_dir, exist_ok=True)
    spec, (Xtr, Xva, Xte), (ytr, yva, yte), emb, cov, tok = prepare(exp, data_path, glove_path, cfg)

    tb.set_seed(seed)  # model seed: weight init, dropout masks, batch shuffling
    model = build_improved(spec["model"], emb, cfg) if variant == "improved" else tb.build_model(spec["model"], emb, cfg)

    tag = f"{variant}_{exp}_seed{seed}"
    hist_path = os.path.join(out_dir, f"{tag}_history.csv")
    callbacks = [tf.keras.callbacks.CSVLogger(hist_path)]
    if variant == "improved":
        patience = IMPROVED["patience_sampled"] if spec["sampled"] else IMPROVED["patience_full"]
        es = tf.keras.callbacks.EarlyStopping(monitor=IMPROVED["early_stopping_monitor"], patience=patience,
                                              restore_best_weights=IMPROVED["restore_best_weights"])
        callbacks.append(es)
    bs = cfg["batch_size_sampled"] if spec["sampled"] else cfg["batch_size_full"]
    t0 = time.time()
    model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=cfg["epochs"], batch_size=bs,
              callbacks=callbacks, verbose=2)
    train_time = time.time() - t0
    model.save(os.path.join(out_dir, f"{tag}.keras"), include_optimizer=False)

    hist = pd.read_csv(hist_path)
    best = int(hist.val_loss.idxmin())  # epoch whose weights are kept (improved model)
    used = best if variant == "improved" else len(hist) - 1
    result = {
        "tag": tag, "experiment": exp, "variant": variant, "seed": seed, **spec,
        "batch_size": bs, "max_epochs": cfg["epochs"], "epochs_run": len(hist),
        "epoch_used": used + 1, "train_time_sec": train_time,
        "sec_per_epoch": train_time / len(hist),
        "n_train": len(ytr), "n_val": len(yva), "n_test": len(yte),
        "vocab_size": int(emb.shape[0]), "glove_coverage": cov,
        "params_total": int(model.count_params()),
        "params_trainable": int(sum(np.prod(w.shape) for w in model.trainable_weights)),
        "train_acc_at_used": float(hist.accuracy.iloc[used]),
        "val_acc_at_used": float(hist.val_accuracy.iloc[used]),
        "train_loss_at_used": float(hist.loss.iloc[used]),
        "val_loss_at_used": float(hist.val_loss.iloc[used]),
        "min_val_loss": float(hist.val_loss.min()),
        "train": tb.evaluate(model, Xtr, ytr),   # dropout off at evaluation
        "val": tb.evaluate(model, Xva, yva),
        "test": tb.evaluate(model, Xte, yte),
        "config": cfg, "improvement": IMPROVED if variant == "improved" else None,
    }
    with open(os.path.join(out_dir, f"{tag}_results.json"), "w") as f:
        json.dump(result, f, indent=2)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=list(tb.EXPERIMENTS))
    ap.add_argument("--variant", default="improved", choices=["baseline", "improved"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data", default="data/train.csv")
    ap.add_argument("--glove", default="data/glove.6B.300d.txt")
    ap.add_argument("--out", default="results_a3")
    ap.add_argument("--epochs", type=int, default=None)
    a = ap.parse_args()
    r = run(a.exp, a.variant, a.seed, a.data, a.glove, a.out, a.epochs)
    print(json.dumps({k: r[k] for k in ("tag", "epochs_run", "epoch_used", "train_time_sec")}, indent=2))
    print("TEST:", json.dumps({k: v for k, v in r["test"].items() if k != "confusion_matrix"}, indent=2))

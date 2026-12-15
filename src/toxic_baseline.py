"""
Reproduction of the LSTM / BiLSTM baseline from:
M. Jeanice and A. Chowanda, "Deep Learning Algorithms Exploration to Model Toxic
Comment Classification," ICERA 2025, IEEE, pp. 587-592.
doi: 10.1109/ICERA66156.2025.11087336

Pipeline (as described in the paper):
raw comment -> cleaning -> stop-word / punctuation handling -> tokenization
-> GloVe 6B 300d embedding -> padding / truncation (80 tokens) -> LSTM / BiLSTM
-> sigmoid output (Toxic / Non-Toxic)

Usage (CLI):
    python src/toxic_baseline.py --exp lstm_full   --epochs 200
    python src/toxic_baseline.py --exp bilstm_sampled --epochs 200
"""
import argparse
import gzip
import json
import os
import random
import re
import time
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]

# ----------------------------------------------------------------------------
# Configuration (paper values where reported, documented assumptions otherwise)
# ----------------------------------------------------------------------------
CONFIG = {
    "seed": 42,
    "max_len": 80,             # paper: sequence length 80
    "embedding_dim": 300,      # paper: GloVe.6B.300d
    "max_words": 50000,        # ASSUMPTION: vocabulary cap (not reported)
    "test_size": 0.30,         # paper: 70 / 30 train / test split
    "val_size_of_train": 0.10, # ASSUMPTION: 10% of train held out for curves
    "lstm_units": 128,         # ASSUMPTION: not reported
    "optimizer": "adam",       # ASSUMPTION: not reported
    "learning_rate": 1e-3,     # ASSUMPTION: Adam default
    "loss": "binary_crossentropy",
    "batch_size_full": 256,    # ASSUMPTION / compute constraint
    "batch_size_sampled": 32,  # ASSUMPTION: Keras default
    "epochs": 200,             # paper: 200 epochs for LSTM / BiLSTM
    "sample_size": 2000,       # paper: downsampling to 2,000 samples
    "trainable_embedding": False,  # GloVe used as frozen pretrained weights
    "dropout": 0.0,            # baseline: no regularisation (added in the improved model)
}

EXPERIMENTS = {
    "lstm_full":      {"model": "lstm",   "sampled": False},
    "bilstm_full":    {"model": "bilstm", "sampled": False},
    "lstm_sampled":   {"model": "lstm",   "sampled": True},
    "bilstm_sampled": {"model": "bilstm", "sampled": True},
}


def set_seed(seed):
    import tensorflow as tf
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_jigsaw(path):
    """Load Kaggle train.csv (or train.csv.zip) and build the binary label."""
    df = pd.read_csv(path)
    df["label"] = (df[LABELS].sum(axis=1) > 0).astype(int)
    return df


_url = re.compile(r"https?://\S+|www\.\S+")
_ip = re.compile(r"\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}")
_non_alpha = re.compile(r"[^a-z\s]")
_spaces = re.compile(r"\s+")
STOP_WORDS = set(ENGLISH_STOP_WORDS)


def clean_text(text):
    """Lower-case, strip URLs / IPs / punctuation / digits, remove stop words."""
    t = str(text).lower()
    t = _url.sub(" ", t)
    t = _ip.sub(" ", t)
    t = t.replace("\n", " ")
    t = _non_alpha.sub(" ", t)
    words = [w for w in _spaces.sub(" ", t).strip().split(" ")
             if w and w not in STOP_WORDS]
    return " ".join(words)


class Tokenizer:
    """Minimal re-implementation of keras.preprocessing.text.Tokenizer
    (removed in Keras 3). Index 1 = most frequent word, 0 = padding."""

    def __init__(self, num_words=None):
        self.num_words = num_words
        self.word_index = {}

    def fit_on_texts(self, texts):
        counts = Counter(w for t in texts for w in t.split())
        ranked = [w for w, _ in counts.most_common()]
        self.word_index = {w: i + 1 for i, w in enumerate(ranked)}
        return self

    def texts_to_sequences(self, texts):
        limit = self.num_words
        out = []
        for t in texts:
            seq = []
            for w in t.split():
                i = self.word_index.get(w)
                if i is not None and (limit is None or i < limit):
                    seq.append(i)
            out.append(seq)
        return out


def pad(seqs, max_len):
    """Keras pad_sequences defaults: padding='pre', truncating='pre'."""
    X = np.zeros((len(seqs), max_len), dtype=np.int32)
    for i, s in enumerate(seqs):
        s = s[-max_len:]
        if s:
            X[i, -len(s):] = s
    return X


def downsample(df, n, seed):
    """Balanced downsampling to n comments (n/2 toxic, n/2 non-toxic)."""
    half = n // 2
    tox = df[df.label == 1].sample(half, random_state=seed)
    non = df[df.label == 0].sample(half, random_state=seed)
    return pd.concat([tox, non]).sample(frac=1, random_state=seed).reset_index(drop=True)


def make_splits(df, cfg):
    """70/30 stratified train/test; 10% of train kept as validation."""
    tr, te = train_test_split(df, test_size=cfg["test_size"],
                              stratify=df.label, random_state=cfg["seed"])
    tr, va = train_test_split(tr, test_size=cfg["val_size_of_train"],
                              stratify=tr.label, random_state=cfg["seed"])
    return tr.reset_index(drop=True), va.reset_index(drop=True), te.reset_index(drop=True)


def load_glove(path, word_index, num_words, dim=300):
    """Build embedding matrix from GloVe (plain .txt, .txt.gz or gensim .gz)."""
    opener = gzip.open if path.endswith(".gz") else open
    matrix = np.zeros((num_words, dim), dtype=np.float32)
    wanted = {w: i for w, i in word_index.items() if i < num_words}
    found = 0
    with opener(path, "rt", encoding="utf8") as f:
        for line in f:
            parts = line.rstrip().split(" ")
            if len(parts) != dim + 1:      # skips the word2vec header line
                continue
            i = wanted.get(parts[0])
            if i is not None:
                matrix[i] = np.asarray(parts[1:], dtype=np.float32)
                found += 1
    coverage = found / max(1, len(wanted))
    return matrix, coverage


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
def build_model(kind, embedding_matrix, cfg):
    import tensorflow as tf
    from tensorflow.keras import layers
    inp = layers.Input(shape=(cfg["max_len"],), name="token_ids")
    x = layers.Embedding(embedding_matrix.shape[0], cfg["embedding_dim"],
                         embeddings_initializer=tf.keras.initializers.Constant(embedding_matrix),
                         trainable=cfg["trainable_embedding"], name="glove_300d")(inp)
    if kind == "lstm":
        x = layers.LSTM(cfg["lstm_units"], name="lstm")(x)
    else:
        x = layers.Bidirectional(layers.LSTM(cfg["lstm_units"]), name="bilstm")(x)
    out = layers.Dense(1, activation="sigmoid", name="toxic_prob")(x)
    model = tf.keras.Model(inp, out, name=f"{kind}_baseline")
    model.compile(optimizer=tf.keras.optimizers.Adam(cfg["learning_rate"]),
                  loss=cfg["loss"], metrics=["accuracy"])
    return model


def evaluate(model, X, y):
    p = model.predict(X, batch_size=1024, verbose=0).ravel()
    yhat = (p >= 0.5).astype(int)
    return {
        "accuracy": accuracy_score(y, yhat),
        "precision": precision_score(y, yhat, zero_division=0),
        "recall": recall_score(y, yhat, zero_division=0),
        "f1": f1_score(y, yhat, zero_division=0),
        "roc_auc": roc_auc_score(y, p),
        "confusion_matrix": confusion_matrix(y, yhat).tolist(),
    }


# ----------------------------------------------------------------------------
# Experiment runner
# ----------------------------------------------------------------------------
def run(exp, data_path, glove_path, out_dir, epochs=None, cfg=None):
    import tensorflow as tf
    cfg = dict(cfg or CONFIG)
    if epochs is not None:
        cfg["epochs"] = epochs
    spec = EXPERIMENTS[exp]
    set_seed(cfg["seed"])
    os.makedirs(out_dir, exist_ok=True)

    df = load_jigsaw(data_path)
    if spec["sampled"]:
        df = downsample(df, cfg["sample_size"], cfg["seed"])
    df["clean"] = df.comment_text.map(clean_text)
    tr, va, te = make_splits(df, cfg)

    tok = Tokenizer(num_words=cfg["max_words"]).fit_on_texts(tr.clean)  # fit on train only
    num_words = min(cfg["max_words"], len(tok.word_index) + 1)
    Xtr, Xva, Xte = (pad(tok.texts_to_sequences(d.clean), cfg["max_len"]) for d in (tr, va, te))
    ytr, yva, yte = tr.label.values, va.label.values, te.label.values

    emb, coverage = load_glove(glove_path, tok.word_index, num_words, cfg["embedding_dim"])
    model = build_model(spec["model"], emb, cfg)

    bs = cfg["batch_size_sampled"] if spec["sampled"] else cfg["batch_size_full"]
    logger = tf.keras.callbacks.CSVLogger(os.path.join(out_dir, f"{exp}_history.csv"))
    t0 = time.time()
    model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=cfg["epochs"],
              batch_size=bs, callbacks=[logger], verbose=2)
    train_time = time.time() - t0

    model.save(os.path.join(out_dir, f"{exp}.keras"))
    hist = pd.read_csv(os.path.join(out_dir, f"{exp}_history.csv"))
    result = {
        "experiment": exp, **spec, "batch_size": bs, "epochs": cfg["epochs"],
        "n_train": len(tr), "n_val": len(va), "n_test": len(te),
        "vocab_size": num_words, "glove_coverage": coverage,
        "params_total": int(model.count_params()),
        "params_trainable": int(sum(np.prod(w.shape) for w in model.trainable_weights)),
        "train_time_sec": train_time,
        "final_train_acc": float(hist.accuracy.iloc[-1]),
        "final_val_acc": float(hist.val_accuracy.iloc[-1]),
        "final_train_loss": float(hist.loss.iloc[-1]),
        "final_val_loss": float(hist.val_loss.iloc[-1]),
        "best_val_acc": float(hist.val_accuracy.max()),
        "best_val_epoch": int(hist.val_accuracy.idxmax()) + 1,
        "min_val_loss_epoch": int(hist.val_loss.idxmin()) + 1,
        "train": evaluate(model, Xtr, ytr),
        "test": evaluate(model, Xte, yte),
        "config": cfg,
    }
    with open(os.path.join(out_dir, f"{exp}_results.json"), "w") as f:
        json.dump(result, f, indent=2)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=list(EXPERIMENTS))
    ap.add_argument("--data", default="data/train.csv")
    ap.add_argument("--glove", default="data/glove.6B.300d.txt")
    ap.add_argument("--out", default="results/baseline")
    ap.add_argument("--epochs", type=int, default=None)
    a = ap.parse_args()
    r = run(a.exp, a.data, a.glove, a.out, a.epochs)
    print(json.dumps({k: r[k] for k in ("experiment", "train_time_sec", "final_train_acc",
                                        "final_val_acc")}, indent=2))
    print("TEST:", json.dumps(r["test"], indent=2))

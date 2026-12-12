# Toxic Comment Classification: Baseline Reproduction (Assignment 02)

Reproduction of the **GloVe + LSTM / BiLSTM baseline** from:

> M. Jeanice and A. Chowanda, "Deep Learning Algorithms Exploration to Model Toxic Comment Classification," in *2025 4th International Conference on Electronics Representation and Algorithm (ICERA)*, IEEE, 2025, pp. 587–592. doi: [10.1109/ICERA66156.2025.11087336](https://doi.org/10.1109/ICERA66156.2025.11087336)

**Course:** Deep Learning, BSCS 7A, Bahria University Islamabad (H-11), submitted to Ms. Nabeela Bibi
**Group:** Muhammad Rehan (01-134232-251), Malik Farhan Saleem (01-134232-248)

This baseline will be used in Assignment 03 to test the proposed fix (dropout + L2 + early stopping) for the overfitting seen in the paper's LSTM/BiLSTM models.

## Repository structure

```
├── DL_A2_Baseline_Reproduction.ipynb   # step-by-step notebook (Colab ready)
├── src/
│   ├── toxic_baseline.py               # data, preprocessing, model, training, evaluation
│   └── make_figures.py                 # dataset plots, curves, confusion matrices, tables
├── results/                            # *_results.json, *_history.csv, summary.csv, comparison.csv
├── figures/                            # all plots used in the report
├── report/                             # technical report (PDF + DOCX)
├── requirements.txt
└── README.md
```

## 1. Setup

```bash
git clone <this-repo-url>
cd toxic-comment-baseline-reproduction
pip install -r requirements.txt
```

## 2. Dataset (not included in the repo)

**Jigsaw Toxic Comment Classification Challenge** (Kaggle). 159,571 Wikipedia talk-page comments with six labels. The data is CC0; the comment text is under Wikipedia's CC-SA-3.0.

* Official source: https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge/data (you must join the competition first)
* Unmodified copy that we used (no competition join needed): https://www.kaggle.com/datasets/julian3833/jigsaw-toxic-comment-classification-challenge

```bash
mkdir -p data
kaggle competitions download -c jigsaw-toxic-comment-classification-challenge -f train.csv.zip -p data
unzip data/train.csv.zip -d data
```

We checked our copy against the official numbers: 159,571 rows, toxic = 15,294, severe_toxic = 1,595, obscene = 8,449, threat = 478, insult = 7,877, identity_hate = 1,405.

**GloVe 6B 300d** (Stanford NLP): https://nlp.stanford.edu/projects/glove/

```bash
wget https://nlp.stanford.edu/data/glove.6B.zip -O data/glove.6B.zip
unzip data/glove.6B.zip glove.6B.300d.txt -d data
```

The loader also accepts gensim's `glove-wiki-gigaword-300.gz`, which holds the same vectors. That is the copy we used.

## 3. Reproduce the experiments

```bash
# 2,000-sample (balanced) experiments, 200 epochs as in the paper
python src/toxic_baseline.py --exp lstm_sampled   --data data/train.csv --glove data/glove.6B.300d.txt --epochs 200
python src/toxic_baseline.py --exp bilstm_sampled --data data/train.csv --glove data/glove.6B.300d.txt --epochs 200
# full-data experiments (paper: 200 epochs; we ran 15 on CPU)
python src/toxic_baseline.py --exp lstm_full      --data data/train.csv --glove data/glove.6B.300d.txt --epochs 200
python src/toxic_baseline.py --exp bilstm_full    --data data/train.csv --glove data/glove.6B.300d.txt --epochs 200
# figures and summary table
python src/make_figures.py data/train.csv results figures
```

Or open `DL_A2_Baseline_Reproduction.ipynb` in Google Colab, set `RUN_TRAINING = True` and run all cells.

## 4. Model configuration

| Setting | Value | Source |
|---|---|---|
| Task | Binary (Toxic if any of the 6 labels = 1) | Paper |
| Split | 70% train / 30% test, stratified, seed 42 (10% of train kept for validation) | Paper (70/30); validation hold-out is our choice |
| Cleaning | lower-case, remove URLs / IPs / punctuation / digits, remove English stop words | Paper (steps), our implementation |
| Tokenizer | Keras-style word index fitted on the training split, top 50,000 words | Paper (Keras Tokenizer); vocab cap assumed |
| Sequence length | 80 tokens (pre-padding / pre-truncation, Keras defaults) | Paper |
| Embedding | GloVe 6B 300d, frozen | Paper (GloVe 300d); frozen assumed |
| Recurrent layer | LSTM(128) or Bidirectional(LSTM(128)) | Assumed (units not reported) |
| Output | Dense(1, sigmoid) | Assumed |
| Loss / optimizer | Binary cross-entropy / Adam, lr = 1e-3 | Assumed |
| Batch size | 32 (sampled) / 256 (full data) | Assumed |
| Epochs | 200 (sampled) / 15 (full data, CPU limit) | Paper says 200 |
| Regularisation | None (baseline) | Matches the paper's overfitting behaviour |
| Sampling | Balanced downsample to 2,000 comments (1,000 per class) | Paper (2,000); balancing assumed |

## 5. Results (held-out 30% test split)

| Experiment             |   Epochs |   Batch | Train acc   | Val acc   | Gap (train-val)   | Test acc   | Precision   | Recall   | F1     | ROC-AUC   |   Train time (min) |
|:-----------------------|---------:|--------:|:------------|:----------|:------------------|:-----------|:------------|:---------|:-------|:----------|-------------------:|
| LSTM (no sampling)     |       15 |     256 | 99.69%      | 95.23%    | 4.46%             | 95.38%     | 78.50%      | 75.14%   | 76.78% | 95.90%    |               16.5 |
| BiLSTM (no sampling)   |       15 |     256 | 99.71%      | 95.08%    | 4.63%             | 95.17%     | 76.63%      | 75.60%   | 76.11% | 95.98%    |               32.2 |
| LSTM (sampled 2,000)   |      200 |      32 | 100.00%     | 83.57%    | 16.43%            | 85.33%     | 85.10%      | 85.67%   | 85.38% | 92.34%    |                5.3 |
| BiLSTM (sampled 2,000) |      200 |      32 | 100.00%     | 82.86%    | 17.14%            | 84.83%     | 85.42%      | 84.00%   | 84.71% | 91.78%    |                7.9 |

![Sampled curves](figures/curves_sampled_combined.png)

![Full-data curves](figures/curves_full_combined.png)

![Confusion matrices](figures/confusion_matrices.png)

## 6. Original paper vs reproduction

| Evaluation metric                                              | Original paper             | Reproduced model                  | Difference              |
|:---------------------------------------------------------------|:---------------------------|:----------------------------------|:------------------------|
| Training accuracy (LSTM / BiLSTM, sampled)                     | ~100% (Table I)            | 100.00% / 100.00%                 | ~0 (matches)            |
| Validation accuracy with sampling (LSTM / BiLSTM)              | mid-70% range (paper text) | 83.57% / 82.86%                   | ~+8.6 / +7.9 pts vs 75% |
| Train-validation gap with sampling                             | ~25 pts                    | 16.4 / 17.1 pts                   | ~-8.6 / -7.9 pts        |
| Overfitting present                                            | Yes                        | Yes                               | Same conclusion         |
| Precision / Recall / F1 / ROC-AUC (LSTM, sampled)              | Not available to us        | 85.10% / 85.67% / 85.38% / 92.34% | Cannot be computed      |
| Reference: BERT-base sampled accuracy (not reproduced)         | 91.97%                     | LSTM 85.33%                       | -6.64 pts               |
| Reference: BERT-base no-sampling val accuracy (not reproduced) | 95.43%                     | LSTM-full 95.23%                  | -0.20 pts               |

Paper values are from our Assignment 01 summary of the paper. Exact LSTM/BiLSTM numbers from the paper's Table I were not available to us.

## 7. Environment

* **cpu:** Intel Xeon @ 2.30 GHz
* **cores:** 2
* **ram_gb:** 7
* **os:** Linux (cloud workspace)
* **python:** 3.13.18
* **tensorflow:** 2.22.0
* **keras:** 3.16.0
* **sklearn:** 1.9.1
* **pandas:** 3.0.5
* **numpy:** 2.5.3
* **Original paper:** Google Colab, NVIDIA T4 GPU

## 8. Citation and credits

* Paper: Jeanice & Chowanda (2025), doi:10.1109/ICERA66156.2025.11087336
* Dataset: Jigsaw / Conversation AI, Toxic Comment Classification Challenge, Kaggle (2018)
* Embeddings: J. Pennington, R. Socher, C. Manning, "GloVe: Global Vectors for Word Representation," EMNLP 2014
* Frameworks: TensorFlow / Keras, scikit-learn

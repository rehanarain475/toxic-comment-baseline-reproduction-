# Regularising a GloVe-LSTM Baseline for Toxic Comment Classification (A2 to A4)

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

**LSTM, 2,000 sample (3 seeds)** (test set, %)

| Metric | Baseline | Improved | Change |
|---|---|---|---|
| Test accuracy | 84.78 ± 0.5 | 85.22 ± 1.3 | +0.44 |
| Precision | 85.41 ± 2.0 | 83.69 ± 2.9 | -1.72 |
| Recall | 84.00 ± 3.5 | 87.67 ± 2.7 | +3.67 |
| F1-score | 84.64 ± 0.9 | 85.58 ± 1.1 | +0.94 |
| ROC-AUC | 91.91 ± 0.9 | 93.30 ± 0.3 | +1.40 |
| Train accuracy | 99.95 ± 0.1 | 94.39 ± 2.0 | -5.56 |
| Train-test accuracy gap | 15.17 ± 0.5 | 9.17 ± 2.1 | -6.00 |
| Epochs trained | 200.0 | 11.3 | -188.7 |
**BiLSTM, 2,000 sample (3 seeds)** (test set, %)

| Metric | Baseline | Improved | Change |
|---|---|---|---|
| Test accuracy | 84.11 ± 0.8 | 84.89 ± 0.9 | +0.78 |
| Precision | 84.66 ± 1.2 | 85.63 ± 4.6 | +0.97 |
| Recall | 83.33 ± 0.7 | 84.33 ± 5.0 | +1.00 |
| F1-score | 83.99 ± 0.7 | 84.80 ± 0.6 | +0.81 |
| ROC-AUC | 91.47 ± 0.3 | 92.55 ± 0.4 | +1.08 |
| Train accuracy | 100.00 ± 0.0 | 95.82 ± 1.3 | -4.18 |
| Train-test accuracy gap | 15.89 ± 0.8 | 10.93 ± 2.2 | -4.96 |
| Epochs trained | 200.0 | 11.7 | -188.3 |
**LSTM, full data (seed 42)** (test set, %)

| Metric | Baseline | Improved | Change |
|---|---|---|---|
| Test accuracy | 95.38 | 95.80 | +0.42 |
| Precision | 78.50 | 90.46 | +11.96 |
| Recall | 75.14 | 65.63 | -9.51 |
| F1-score | 76.78 | 76.07 | -0.71 |
| ROC-AUC | 95.90 | 96.76 | +0.85 |
| Train accuracy | 99.76 | 96.11 | -3.64 |
| Train-test accuracy gap | 4.38 | 0.31 | -4.06 |
| Epochs trained | 15.0 | 8.0 | -7.0 |
**BiLSTM, full data (seed 42)** (test set, %)

| Metric | Baseline | Improved | Change |
|---|---|---|---|
| Test accuracy | 95.17 | 95.92 | +0.75 |
| Precision | 76.63 | 88.61 | +11.98 |
| Recall | 75.60 | 68.73 | -6.86 |
| F1-score | 76.11 | 77.42 | +1.31 |
| ROC-AUC | 95.98 | 96.79 | +0.81 |
| Train accuracy | 99.67 | 96.41 | -3.27 |
| Train-test accuracy gap | 4.50 | 0.48 | -4.02 |
| Epochs trained | 15.0 | 10.0 | -5.0 |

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


---

# Assignment 04: Final Research Paper and Presentation

| File | What it is |
|---|---|
| `report/DL_Assignment_4_Research_Paper.pdf` | Final research paper (IEEE two-column) |
| `report/DL_Assignment_4_Research_Paper.docx` | Editable version of the paper |
| `report/DL_Assignment_4_Presentation.pptx` | Presentation slides (14 slides, speaker notes included) |
| `figures_a4/` | Paper figures |
| `results_a4/error_analysis.json` | Error analysis: confusion matrices, threshold chosen on validation, recall on short vs long comments |

Reproduce the Assignment 04 analysis and figures (needs the A2 and A3 saved models):

```bash
python src/error_analysis_a4.py data/train.csv data/glove.6B.300d.txt results_a4
python src/figures_a4.py
```

**Main extra finding (A4 error analysis):** the improved models rank comments better but are less confident, so the default 0.5 threshold lowers recall. With the threshold chosen on the validation set, the improved LSTM reaches test F1 78.5% (baseline 77.0%) and the improved BiLSTM 78.7% (baseline 76.1%). All models miss more toxic comments that are longer than the 80-token limit.

## Dataset and software attribution
* Jigsaw/Conversation AI, *Toxic Comment Classification Challenge*, Kaggle 2018 (CC0; comment text under Wikipedia CC-SA 3.0)
* GloVe 6B 300d, Pennington et al., EMNLP 2014 (Stanford NLP, PDDL)
* TensorFlow / Keras, scikit-learn, pandas, NumPy, Matplotlib

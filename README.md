# Toxic Comment Classification: Reproducing and Regularising a GloVe–LSTM Baseline

Deep Learning course project, BSCS 7A, Department of Computer Science, Bahria University Islamabad (H-11).
**Authors:** Muhammad Rehan, Malik Farhan Saleem

This project reproduces the GloVe + LSTM / BiLSTM toxic comment classifier from

> M. Jeanice and A. Chowanda, "Deep Learning Algorithms Exploration to Model Toxic Comment Classification," *ICERA 2025*, IEEE, pp. 587–592. doi: [10.1109/ICERA66156.2025.11087336](https://doi.org/10.1109/ICERA66156.2025.11087336)

It confirms the paper's overfitting problem, then fixes it with **dropout, L2 regularisation and early stopping**. A controlled comparison over multiple seeds and an error analysis follow.

## Project structure

```
├── notebooks/
│   ├── baseline_reproduction.ipynb           # step-by-step baseline pipeline and results
│   └── live_demo_baseline_vs_improved.ipynb  # trains both models live in about 2 minutes
├── src/
│   ├── toxic_baseline.py        # data loading, cleaning, tokenizer, GloVe, baseline model, training, evaluation
│   ├── toxic_improved.py        # improved model (dropout + L2 + early stopping), multi-seed runner
│   ├── import_baseline_runs.py  # re-evaluates saved baseline models in the comparison format
│   ├── analyze_results.py       # baseline vs improved tables and figures
│   ├── error_analysis.py        # confusion matrices, validation-tuned threshold, long vs short comments
│   ├── make_figures.py          # dataset plots and baseline curves
│   └── paper_figures.py         # figures used in the research paper
├── scripts/
│   ├── run_baseline.sh          # all baseline experiments
│   └── run_improvement.sh       # all improved-model experiments + extra baseline seeds
├── demo_data/                   # 2,000-comment sample + matching GloVe subset (for the live demo)
├── results/
│   ├── baseline/                # baseline metrics, histories, dataset statistics, environment
│   ├── comparison/              # every baseline/improved run (JSON + history CSV), summary tables
│   └── error_analysis/          # error analysis outputs
├── figures/
│   ├── baseline/                # dataset and baseline figures
│   ├── comparison/              # baseline vs improved figures, model architecture
│   └── paper/                   # figures in the research paper
├── docs/
│   ├── research_paper.pdf / .docx   # final research paper (IEEE format)
│   ├── presentation.pptx            # presentation slides
│   └── reports/                     # technical reports for the baseline and improvement stages
├── requirements.txt
└── README.md
```

## Setup

```bash
git clone https://github.com/rehanarain475/toxic-comment-baseline-reproduction-.git
cd toxic-comment-baseline-reproduction-
pip install -r requirements.txt
```

## Data (not included, except the small demo sample)

* **Jigsaw Toxic Comment Classification Challenge** (Kaggle, 159,571 comments): https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge/data. Put `train.csv` in `data/`. An unmodified copy that doesn't require joining the competition: https://www.kaggle.com/datasets/julian3833/jigsaw-toxic-comment-classification-challenge
* **GloVe 6B 300d** (Stanford NLP): https://nlp.stanford.edu/projects/glove/. Put `glove.6B.300d.txt` in `data/`.

## Quick live demo (no downloads needed)

Open `notebooks/live_demo_baseline_vs_improved.ipynb` and choose **Run All**. It trains the baseline and the improved LSTM on the included 2,000-comment sample (about 2 minutes on a laptop CPU), plots both learning curves, prints the test comparison, and lets you type your own comments.

## Reproduce all experiments

```bash
bash scripts/run_baseline.sh                       # baseline: 2,000 sample (200 epochs) + full data (15 epochs)
bash scripts/run_improvement.sh                    # improved model (3 seeds on the sample) + extra baseline seeds
python src/import_baseline_runs.py data/train.csv data/glove.6B.300d.txt results/baseline results/comparison
python src/analyze_results.py results/comparison figures/comparison
python src/error_analysis.py data/train.csv data/glove.6B.300d.txt results/error_analysis
python src/paper_figures.py
```

## Method

| Setting | Baseline | Improved |
|---|---|---|
| Text pipeline | lower-case, remove URLs/IPs/punctuation/digits/stop words, top 50k words, 80 tokens | same |
| Embedding | GloVe 6B 300-d, frozen | same |
| Model | LSTM(128) or BiLSTM(128 × 2) → Dense(1, sigmoid) | same + input dropout 0.2 + Dropout(0.5) + L2 1e-4 |
| Training | Adam 0.001, batch 32 / 256, 200 / 15 epochs | same max epochs + early stopping (val_loss, patience 5 / 3, best weights) |
| Split | 70/30 stratified (seed 42), 10% of train for validation | same |

## Results (test set, %)

**Balanced 2,000-comment sample** (mean ± std over seeds 42, 7, 123)

| Metric | LSTM base | LSTM improved | BiLSTM base | BiLSTM improved |
|---|---|---|---|---|
| Accuracy | 84.78 ± 0.5 | 85.22 ± 1.3 | 84.11 ± 0.8 | 84.89 ± 0.9 |
| Precision | 85.41 ± 2.0 | 83.69 ± 2.9 | 84.66 ± 1.2 | 85.63 ± 4.6 |
| Recall | 84.00 ± 3.5 | 87.67 ± 2.7 | 83.33 ± 0.7 | 84.33 ± 5.0 |
| F1 | 84.64 ± 0.9 | 85.58 ± 1.1 | 83.99 ± 0.7 | 84.80 ± 0.6 |
| ROC-AUC | 91.91 ± 0.9 | 93.30 ± 0.3 | 91.47 ± 0.3 | 92.55 ± 0.4 |
| Train–test gap | 15.17 ± 0.5 | 9.17 ± 2.1 | 15.89 ± 0.8 | 10.93 ± 2.2 |

**Full dataset** (seed 42)

| Metric | LSTM base | LSTM improved | BiLSTM base | BiLSTM improved |
|---|---|---|---|---|
| Accuracy | 95.38 | 95.80 | 95.17 | 95.92 |
| Precision | 78.50 | 90.46 | 76.63 | 88.61 |
| Recall | 75.14 | 65.63 | 75.60 | 68.73 |
| F1 | 76.78 | 76.07 | 76.11 | 77.42 |
| ROC-AUC | 95.90 | 96.76 | 95.98 | 96.79 |
| Train–test gap | 4.38 | 0.31 | 4.50 | 0.48 |

**Error analysis:** with the decision threshold chosen on the validation set, the improved models reach test F1 of 78.5% (LSTM) and 78.7% (BiLSTM). The baselines reach 77.0% and 76.1% under the same procedure. Toxic comments longer than 80 tokens are missed more often by all models.

![Learning curves](figures/comparison/curves_sampled_baseline_vs_improved.png)
![Test metrics](figures/comparison/test_metrics_bars.png)

**Summary:** the improvement reduces overfitting in every setting, raises ROC-AUC everywhere, and stops training after about 10 epochs instead of 200. At the default 0.5 threshold it trades recall for precision on the full data.

## Environment

Python 3.13, TensorFlow-CPU 2.22, Keras 3.16, scikit-learn 1.9, on a 2-vCPU Intel Xeon with 7 GB RAM and no GPU. The original paper used Google Colab with an NVIDIA T4 GPU.

## Attribution

* Dataset: Jigsaw / Conversation AI, *Toxic Comment Classification Challenge*, Kaggle 2018 (CC0; comment text under Wikipedia CC-SA 3.0)
* Embeddings: J. Pennington, R. Socher, C. Manning, "GloVe: Global Vectors for Word Representation," EMNLP 2014 (PDDL)
* Regularisation: Srivastava et al., "Dropout," JMLR 2014; Krogh & Hertz, NeurIPS 1992; Prechelt, "Early Stopping — But When?," 1998
* Frameworks: TensorFlow / Keras, scikit-learn, pandas, NumPy, Matplotlib

The full reference list is in `docs/research_paper.pdf`.

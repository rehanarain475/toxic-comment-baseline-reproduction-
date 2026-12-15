set -x
# Baseline experiments (run from the repo root)
D=${D:-data/train.csv}; G=${G:-data/glove.6B.300d.txt}
mkdir -p results/baseline logs
for e in lstm_sampled bilstm_sampled; do python3 src/toxic_baseline.py --exp $e --data $D --glove $G --out results/baseline --epochs 200 > logs/$e.log 2>&1; done
for e in lstm_full bilstm_full; do python3 src/toxic_baseline.py --exp $e --data $D --glove $G --out results/baseline --epochs 15 > logs/$e.log 2>&1; done
echo ALLDONE > logs/done.txt

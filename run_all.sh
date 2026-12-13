set -x
D=/home/claude/data/train.csv; G=/home/claude/data/glove300.gz
for e in lstm_sampled bilstm_sampled; do python3 src/toxic_baseline.py --exp $e --data $D --glove $G --out results --epochs 200 > logs/$e.log 2>&1; done
for e in lstm_full bilstm_full; do python3 src/toxic_baseline.py --exp $e --data $D --glove $G --out results --epochs 15 > logs/$e.log 2>&1; done
echo ALLDONE > logs/done.txt

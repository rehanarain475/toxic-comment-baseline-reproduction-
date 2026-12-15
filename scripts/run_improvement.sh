mkdir -p logs
# Improved model experiments + extra baseline seeds (run from the repo root)
D=${D:-data/train.csv}; G=${G:-data/glove.6B.300d.txt}
run() { python3 src/toxic_improved.py --data $D --glove $G --out results/comparison "$@" > logs/$(echo "$@" | tr ' -' '__').log 2>&1; }
for s in 42 7 123; do run --exp lstm_sampled --variant improved --seed $s --epochs 200; done
for s in 42 7 123; do run --exp bilstm_sampled --variant improved --seed $s --epochs 200; done
run --exp lstm_full --variant improved --seed 42 --epochs 15
run --exp bilstm_full --variant improved --seed 42 --epochs 15
for s in 7 123; do run --exp lstm_sampled --variant baseline --seed $s --epochs 200; done
for s in 7 123; do run --exp bilstm_sampled --variant baseline --seed $s --epochs 200; done
echo ALLDONE

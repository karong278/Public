#!/usr/bin/env bash
set -u
cd "C:/Users/lenovo/Desktop/test/大三/机器学习/理论/大作业/ReChorus/src" || exit 1
PY="../../.venv/Scripts/python.exe"
LOG="C:/Users/lenovo/Desktop/test/大三/机器学习/理论/大作业/run_remaining_20261211.log"

run() {
  local name="$1"; shift
  echo "==================== $name ====================" >> "$LOG"
  echo "$name start: $(date '+%F %T')" >> "$LOG"
  "$PY" "$@" >> "$LOG" 2>&1
  echo "$name exit: $?  end: $(date '+%F %T')" >> "$LOG"
}

run "SASRec_ML1M" main.py --model_name SASRec --dataset ML_1MTOPK --path ../data/ --gpu 0 --num_workers 0 --emb_size 64 --num_layers 1 --num_heads 1 --lr 1e-4 --l2 1e-6 --history_max 20 --epoch 20 --early_stop 0 --batch_size 256 --eval_batch_size 256
run "GRU4Rec_Grocery" main.py --model_name GRU4Rec --dataset Grocery_and_Gourmet_Food --path ../data/ --gpu 0 --num_workers 0 --emb_size 64 --hidden_size 100 --lr 1e-3 --l2 1e-4 --history_max 20 --epoch 20 --early_stop 0 --batch_size 256 --eval_batch_size 256
run "GRU4Rec_ML1M" main.py --model_name GRU4Rec --dataset ML_1MTOPK --path ../data/ --gpu 0 --num_workers 0 --emb_size 64 --hidden_size 100 --lr 1e-3 --l2 1e-4 --history_max 20 --epoch 20 --early_stop 0 --batch_size 256 --eval_batch_size 256
run "ADRec_ML1M" main.py --model_name ADRec --dataset ML_1MTOPK --path ../data/ --gpu 0 --num_workers 0 --epoch 20 --early_stop 0 --batch_size 256 --eval_batch_size 256 --history_max 20 --emb_size 64 --diffusion_steps 32 --lr 1e-3 --l2 1e-5

echo "==================== ALL DONE ====================" >> "$LOG"

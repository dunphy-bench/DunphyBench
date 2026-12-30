#!/usr/bin/env bash
# MeMento training. Every stage can be run alone, in this order (scripts/memento_pipeline.sh runs them all):
#   bash scripts/memento.sh features [gpu]        step-token caches, relevance labels and QA of the collected training sessions
#   bash scripts/memento.sh stage1 [gpu]          select: preference-conditioned selector, step relevance + attention alignment
#   bash scripts/memento.sh stage2 [gpu]          select: memory-probing QA through the frozen backbone (selector refinement)
#   bash scripts/memento.sh oracle                evidence-state targets from simulator truth -> $MEMENTO_WORK/features/oracle.json
#   bash scripts/memento.sh extract <i/n> [gpu]   integrate: house readings by the frozen backbone, shard i of n -> $MEMENTO_WORK/readings
#   bash scripts/memento.sh adapter [gpu]         organize: evidence-state adapter + calibration offsets -> results/memento_train/adapter
# Ablations of Fig. 7 (after the stages above):
#   bash scripts/memento.sh writer [gpu]          LoRA text writer on the same targets -> results/memento_train/writer_lora
#   bash scripts/memento.sh gist-extract <i/n> [gpu]   requirement-free readings -> $MEMENTO_WORK/gist
#   bash scripts/memento.sh gist [gpu]            task-agnostic gist adapter -> results/memento_train/gist_adapter
#   bash scripts/memento.sh student-data <i/n> [gpu]   student inputs from the same examples -> $MEMENTO_WORK/student
#   bash scripts/memento.sh student [gpu]         student network (no VLM reading) -> results/memento_train/student
# Needs: collected sessions in results/memento_collect (scripts/run_experiment.py ... collect), a vLLM replica of the backbone on
# :8510 for the keyword step, and the model env's python in MEMENTO_PY (default: python). Logs: results/memento_train/<stage>.log.
set -euo pipefail
R=$(cd "$(dirname "$0")/.." && pwd)
PY=${MEMENTO_PY:-python}
TAG=${MEMENTO_TAG:-}                 # another backbone (MEMENTO_BACKBONE): its own caches and results
WORK=${MEMENTO_WORK:-$R/work/memento$TAG}
FEAT=$WORK/features
TRAIN=$R/results/memento_train$TAG
VPORT=$((8510 + ${MEMENTO_PORT_OFFSET:-0}))
SEL=$TRAIN/stage2_full/compressor.pt
mkdir -p "$TRAIN"
export MEMENTO_WORK=$WORK
run() {  # run <gpu> <log> <module> <args...>
  local gpu=$1 log=$2 mod=$3; shift 3
  echo "[$(date -u +%FT%TZ)] GPU $gpu: $mod $*" | tee -a "$log"
  (cd "$R" && env CUDA_VISIBLE_DEVICES=$gpu PYTHONPATH="$R/src" "$PY" -u -m "$mod" "$@") 2>&1 | tee -a "$log"
}
case ${1:-help} in
  features) run "${2:-0}" "$TRAIN/features.log" memento.build_features --roots "$R/results/memento_collect$TAG" \
                --data-dir "$R/data/train" --out "$FEAT" --api-base http://127.0.0.1:$VPORT/v1 ;;
  stage1)   run "${2:-0}" "$TRAIN/stage1.log" memento.train_selector --features "$FEAT" --out "$TRAIN/stage1_full" --epochs 8 --batch 64 ;;
  stage2)   run "${2:-0}" "$TRAIN/stage2.log" memento.train_selector_qa --features "$FEAT" --data-dir "$R/data/train" \
                --init "$TRAIN/stage1_full/compressor.pt" --out "$TRAIN/stage2_full" ;;
  oracle)   run "" "$TRAIN/oracle.log" memento.oracle --features "$FEAT" ;;
  extract)  run "${3:-0}" "$TRAIN/extract_${2//\//of}.log" memento.integrate --features "$FEAT" --checkpoint "$SEL" \
                --out "$WORK/readings" --shard "${2:-0/1}" ;;
  adapter)  run "${2:-0}" "$TRAIN/adapter.log" memento.train_adapter --data "$WORK/readings" --out "$TRAIN/adapter" ;;
  writer)   run "${2:-0}" "$TRAIN/writer.log" memento.baselines.lora_writer --data "$WORK/readings" --out "$TRAIN/writer_lora" \
                --micro-batch 1 --accum 16 ;;
  gist-extract) run "${3:-0}" "$TRAIN/gist_extract_${2//\//of}.log" memento.integrate --features "$FEAT" --checkpoint "$SEL" \
                --out "$WORK/gist" --shard "${2:-0/1}" --gist ;;
  gist)     run "${2:-0}" "$TRAIN/gist.log" memento.baselines.gist --data "$WORK/gist" --out "$TRAIN/gist_adapter" ;;
  student-data) run "${3:-0}" "$TRAIN/student_data_${2//\//of}.log" memento.baselines.student_data --readings "$WORK/readings" \
                --out "$WORK/student" --adapter "$TRAIN/adapter/adapter.pt" --shard "${2:-0/1}" ;;
  student)  run "${2:-0}" "$TRAIN/student.log" memento.baselines.student --data "$WORK/student" --out "$TRAIN/student" ;;
  *) sed -n '2,16p' "$0" ;;
esac

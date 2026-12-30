#!/usr/bin/env bash
# Memory services of the MeMento experiments, one replica per GPU in tmux. Replica i runs on GPU ${GPUS[i]}, listens on
# <base port> + i (SERVICES in scripts/run_experiment.py) and uses the policy's vLLM replica i (port 8510 + i) for keywords.
#   bash scripts/memento_services.sh start <config> [gpus, default 0]
#   bash scripts/memento_services.sh stop|status <config> [gpus]
#   bash scripts/memento_services.sh load-lora [gpus]   load results/memento_train/writer_lora/lora as 'srwriter' into each vLLM replica
# Configs: memento (also serves memento_no_revisit, oracle_states and vlm_judgment_words through per-session options),
# text_records, text_summary, no_memory, rag, gist, soft_tokens, record_writer, student. Checkpoints: scripts/memento.sh.
set -eu
R=$(cd "$(dirname "$0")/.." && pwd)
PY=${MEMENTO_PY:-python}          # model env (torch + transformers)
CPY=${DUNPHY_PY:-python}          # eval env (CPU; for the retrieval service)
TAG=${MEMENTO_TAG:-}; OFF=${MEMENTO_PORT_OFFSET:-0}   # another backbone: own results, ports OFF higher
T=$R/results/memento_train$TAG
SEL=$T/stage2_full/compressor.pt
LOGS=$R/results/memento_services$TAG; mkdir -p "$LOGS"
# tmux starts commands in its server's environment, so the backbone settings go into the command itself
BENV="MEMENTO_BACKBONE=${MEMENTO_BACKBONE:-Qwen/Qwen3.8-27B} MEMENTO_TAG=$TAG MEMENTO_PORT_OFFSET=$OFF${MEMENTO_WORK:+ MEMENTO_WORK=$MEMENTO_WORK}"
CMD=${1:-help}
if [ "$CMD" = load-lora ]; then
  IFS=, read -ra GPUS <<< "${2:-0}"
  for i in "${!GPUS[@]}"; do
    curl -s -m 120 -X POST "http://127.0.0.1:$((8510 + OFF + i))/v1/load_lora_adapter" -H 'Content-Type: application/json' \
      -d "{\"lora_name\": \"srwriter\", \"lora_path\": \"$T/writer_lora/lora\"}"; echo
  done
  exit 0
fi
CFG=${2:-}
IFS=, read -ra GPUS <<< "${3:-0}"
SR="memento.memento_service --compressor $SEL"
case $CFG in
  memento)       BASE=8700; MOD="$SR --adapter $T/adapter/adapter.pt" ;;
  record_writer) BASE=8710; MOD="$SR --no-extractor --writer-model srwriter --no-explore-legend" ;;
  gist)          BASE=8730; MOD="$SR --gist-adapter $T/gist_adapter/adapter.pt --no-explore-legend" ;;
  student)       BASE=8760; MOD="$SR --student $T/student/student.pt" ;;
  rag)           BASE=8720; MOD="memento.baselines.rag" ;;
  text_records)  BASE=8620; MOD="memento.baselines.service --checkpoint $SEL --memory-format structured --writer records" ;;
  text_summary)  BASE=8630; MOD="memento.baselines.service --checkpoint $SEL --memory-format structured --writer summary" ;;
  no_memory)     BASE=8680; MOD="memento.baselines.service --checkpoint $SEL --memory-format structured --writer none" ;;
  soft_tokens)   BASE=8601; MOD="memento.baselines.service --checkpoint $SEL --memory-format soft" ;;
  *) sed -n '2,8p' "$0"; exit 1 ;;
esac
for i in "${!GPUS[@]}"; do
  g=${GPUS[i]}; port=$((BASE + OFF + i)); vport=$((8510 + OFF + i)); name=memsvc${TAG}_${CFG}_$i
  case $CMD in
    start)
      tmux has-session -t "=$name" 2>/dev/null && { echo "$name already running"; continue; }
      if [ "$CFG" = rag ]; then   # CPU service in the eval env
        cmd="$CPY -u -m $MOD --port $port"
      else
        extra="--keyword-api-base http://127.0.0.1:$vport/v1"
        [ "$CFG" = record_writer ] && extra="$extra --writer-api-base http://127.0.0.1:$vport/v1"
        cmd="env CUDA_VISIBLE_DEVICES=$g $PY -u -m $MOD --port $port $extra"
      fi
      tmux new-session -d -s "$name" "cd $R && env $BENV PYTHONPATH=$R/src $cmd 2>&1 | tee -a $LOGS/${CFG}_$i.log"
      echo "started $name on GPU $g :$port" ;;
    stop)   tmux kill-session -t "=$name" 2>/dev/null && echo "stopped $name" || true ;;
    status) printf "%-28s :%s  " "$name" "$port"; curl -s -m 3 "http://127.0.0.1:$port/health" | cut -c1-160 || echo -n down; echo ;;
    *) sed -n '2,8p' "$0"; exit 1 ;;
  esac
done

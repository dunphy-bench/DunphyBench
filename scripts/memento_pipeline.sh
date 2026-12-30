#!/usr/bin/env bash
# One backbone's MeMento training, end to end, after its trajectory collection (scripts/run_experiment.py ... collect):
# features -> selector (stage 1, stage 2) -> oracle targets -> house readings (sharded over EXTRACT_GPUS) -> adapter.
# Each stage is scripts/memento.sh; completed stages are skipped when resuming.
#   TRAIN_GPU=0 EXTRACT_GPUS=0,1 bash scripts/memento_pipeline.sh
# Needs the backbone's vLLM replica (port 8510 + MEMENTO_PORT_OFFSET) for the keyword step of `features`.
set -eu
R=$(cd "$(dirname "$0")/.." && pwd)
TAG=${MEMENTO_TAG:-}
WORK=${MEMENTO_WORK:-$R/work/memento$TAG}
TRAIN=$R/results/memento_train$TAG
TG=${TRAIN_GPU:?TRAIN_GPU}
IFS=, read -ra XG <<< "${EXTRACT_GPUS:-$TG}"
log() { echo "[$(date -u +%FT%TZ)] [${MEMENTO_BACKBONE:-Qwen/Qwen3.8-27B}] $*" | tee -a "$TRAIN/pipeline.log"; }
mkdir -p "$TRAIN" "$WORK/features" "$WORK/readings"
# Invalidate before launching a replacement so an interrupted run leaves no stale markers.
invalidate_readings() {
  rm -f "$TRAIN/adapter/.complete"
  if [ -e "$WORK/readings/.complete" ] || compgen -G "$WORK/readings/*.pt" >/dev/null; then
    local archive
    archive=$(mktemp -d "$WORK/readings.previous.XXXXXXXX")
    mv "$WORK/readings" "$archive/readings"
    mkdir -p "$WORK/readings"
    log "previous readings saved in $archive/readings"
  fi
}
stage() {  # stage <name> <completion marker> <required output or empty> [args...]
  local name=$1 marker=$2 output=$3; shift 3
  if [ -f "$marker" ] && { [ -z "$output" ] || [ -s "$output" ]; }; then
    log "$name: already done ($marker)"
    return
  fi
  case "$name" in
    features) rm -f "$TRAIN/stage1_full/.complete" "$WORK/features/.complete_oracle" ;;
    stage1) rm -f "$TRAIN/stage2_full/.complete" ;;
    stage2|oracle) invalidate_readings ;;
  esac
  rm -f "$marker"
  log "$name: start"
  bash "$R/scripts/memento.sh" "$name" "$@" || { log "$name: FAILED (exit $?)"; exit 1; }
  [ -z "$output" ] || [ -s "$output" ] || { log "$name: FAILED (no $output)"; exit 1; }
  touch "$marker"
  log "$name: done"
}
stage features "$WORK/features/.complete" "" "$TG"
stage stage1 "$TRAIN/stage1_full/.complete" "$TRAIN/stage1_full/compressor.pt" "$TG"
if [ "$TRAIN/stage1_full/compressor.pt" -nt "$TRAIN/stage2_full/.complete" ]; then
  rm -f "$TRAIN/stage2_full/.complete"
fi
stage stage2 "$TRAIN/stage2_full/.complete" "$TRAIN/stage2_full/compressor.pt" "$TG"
stage oracle "$WORK/features/.complete_oracle" ""
if [ -e "$WORK/readings/.complete" ] && [ "$TRAIN/stage2_full/compressor.pt" -nt "$WORK/readings/.complete" ]; then
  invalidate_readings
fi
if [ ! -e "$WORK/readings/.complete" ]; then
  rm -f "$TRAIN/adapter/.complete"
  log "house readings: ${#XG[@]} shards on GPUs ${XG[*]}"
  pids=()
  for i in "${!XG[@]}"; do bash "$R/scripts/memento.sh" extract "$i/${#XG[@]}" "${XG[i]}" > "$TRAIN/extract_shard$i.out" 2>&1 & pids+=($!); done
  ok=1; for p in "${pids[@]}"; do wait "$p" || ok=0; done
  [ $ok = 1 ] || { log "house readings: FAILED (see $TRAIN/extract_shard*.out)"; exit 1; }
  touch "$WORK/readings/.complete"; log "house readings: done"
fi
stage adapter "$TRAIN/adapter/.complete" "$TRAIN/adapter/adapter.pt" "$TG"
log "training complete"

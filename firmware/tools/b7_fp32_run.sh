#!/usr/bin/env bash
# B7: FP32 model of the specified DS-TCN on ESP32-S3 (float reference kernels) — latency, arena, flash; outputs vs PC TFLite.
# Run: nohup bash firmware/tools/b5_run.sh > reports/board/B7_run.log 2>&1 &
set -u
ROOT="$HOME/Desktop/PARKINSON"; cd "$ROOT" || exit 1
R="$ROOT/reports/board"; P="$ROOT/firmware/b5_a16"; mkdir -p "$R"
PORT=$(ls /dev/ttyACM* /dev/ttyUSB* 2>/dev/null | head -1); PORT="${PORT:-/dev/ttyACM0}"
echo "[B7] start $(date -Iseconds) port=$PORT"
export PYTHONPATH="$ROOT/firmware/.pydeps:${PYTHONPATH:-}"
MODEL="reports/board/fp32_dstcn.tflite"
INPUTS="reports/p56z0/models/bench_inputs_PD_vs_HC_raw.npy"
.venv/bin/python firmware/tools/tflite_to_c_raw.py --model "$MODEL" --inputs "$INPUTS" --n 50 --out "$P/main/generated" \
  > "$R/B7_gen.log" 2>&1 || { echo "[B7] gen failed"; tail -20 "$R/B7_gen.log"; exit 1; }
cp "$P/main/generated/model_info.json" "$R/B7_model_info.json"
. "$HOME/esp/esp-idf/export.sh" >/dev/null
for MODE in nn; do
  cd "$P"
  if [ "$MODE" = ansi ]; then B=(-B build_ansi -D SDKCONFIG=sdkconfig.ansi -D "SDKCONFIG_DEFAULTS=sdkconfig.defaults;sdkconfig.defaults.ansi"); else B=(-B build); fi
  echo "[B7] build $MODE"
  idf.py "${B[@]}" build > "$R/B7_${MODE}_build.log" 2>&1 || { echo "[B7] build $MODE FAILED"; tail -40 "$R/B7_${MODE}_build.log"; cd "$ROOT"; continue; }
  idf.py "${B[@]}" size > "$R/B7_${MODE}_size.txt" 2>&1 || true
  idf.py "${B[@]}" -p "$PORT" flash > "$R/B7_${MODE}_flash.log" 2>&1 || { echo "[B7] flash $MODE FAILED"; tail -20 "$R/B7_${MODE}_flash.log"; cd "$ROOT"; continue; }
  cd "$ROOT"
  .venv/bin/python firmware/tools/check_b5.py --port "$PORT" --out "$R/B7_${MODE}" --timeout 900 | tail -30
done
{ echo "# B7 SUMMARY — FP32 model $MODEL"; date -Iseconds
  for MODE in nn; do echo "## $MODE"; grep -E "#(model_bytes|bitexact|latency_us|esp_nn|in_type|ERR)" "$R/B7_${MODE}.log" 2>/dev/null
    grep -E "Total image size" "$R/B7_${MODE}_size.txt" 2>/dev/null; done; } > "$R/B7_SUMMARY.txt"
cat "$R/B7_SUMMARY.txt"
echo "[B7] done $(date -Iseconds)"

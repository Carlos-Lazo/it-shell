#!/usr/bin/env bash
# ==============================================================================
# Script para evaluar selección estructurada + Bubblewrap en cluster CPU (24 núcleos)
# Ejecuta piloto (--limit 12) o benchmark completo (122 consultas) para
# qwen2.5:1.5b y qwen2.5-coder:1.5b.
# ==============================================================================
set -euo pipefail

MODE="${1:-pilot}"          # pilot | full
MODEL_ARG="${2:-both}"      # both | qwen2.5:1.5b | qwen2.5-coder:1.5b
THREADS="${THREADS:-24}"
WORKERS="${WORKERS:-1}"
OLLAMA_NUM_THREAD="${OLLAMA_NUM_THREAD:-$((THREADS / WORKERS))}"
OLLAMA_URL="${OLLAMA_URL:-http://localhost:11434}"
MODEL_TIMEOUT="${MODEL_TIMEOUT:-120}"
CANDIDATE_COUNT="${CANDIDATE_COUNT:-5}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT_DIR"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export OMP_NUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS"
export OPENBLAS_NUM_THREADS="$THREADS"
export VECLIB_MAXIMUM_THREADS="$THREADS"
export NUMEXPR_NUM_THREADS="$THREADS"
export TOKENIZERS_PARALLELISM=true
export PYTHONPATH="$ROOT_DIR"

# Localizar intérprete de Python
if [ -n "${PYTHON_BIN:-}" ] && [ -x "$PYTHON_BIN" ]; then
    PY="$PYTHON_BIN"
elif [ -x "$ROOT_DIR/dataset_builder/indexer/.venv/bin/python" ]; then
    PY="$ROOT_DIR/dataset_builder/indexer/.venv/bin/python"
elif [ -x "$ROOT_DIR/.venv/bin/python" ]; then
    PY="$ROOT_DIR/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
    PY="$(command -v python3)"
else
    echo "ERROR: No se encontró un intérprete de Python válido." >&2
    exit 1
fi

case "$MODE" in
    pilot)
        LIMIT_ARGS=(--limit 12)
        SUFFIX="pilot"
        ;;
    full)
        LIMIT_ARGS=()
        SUFFIX="evaluation"
        ;;
    *)
        echo "Uso: $0 [pilot|full] [both|qwen2.5:1.5b|qwen2.5-coder:1.5b]" >&2
        exit 1
        ;;
esac

case "$MODEL_ARG" in
    both)
        MODELS=("qwen2.5:1.5b" "qwen2.5-coder:1.5b")
        ;;
    qwen2.5:1.5b|qwen2.5-coder:1.5b)
        MODELS=("$MODEL_ARG")
        ;;
    *)
        echo "Modelo no soportado: $MODEL_ARG (use both, qwen2.5:1.5b o qwen2.5-coder:1.5b)" >&2
        exit 1
        ;;
esac

echo "===================================================================="
echo " Evaluación Estructurada en Cluster CPU"
echo "===================================================================="
echo " Directorio raíz:    $ROOT_DIR"
echo " Intérprete Python:  $PY"
echo " Modo:               $MODE"
echo " Hilos CPU:          $THREADS"
echo " Workers:            $WORKERS"
echo " Ollama num_thread:  $OLLAMA_NUM_THREAD"
echo " Ollama URL:         $OLLAMA_URL"
echo " Timeout por query:  ${MODEL_TIMEOUT}s"
echo "===================================================================="

for MODEL in "${MODELS[@]}"; do
    if [ "$MODEL" = "qwen2.5:1.5b" ]; then
        TAG="structured_qwen_1_5b"
    else
        TAG="structured_coder_1_5b"
    fi

    OUT_JSON="evaluation/capacity/${TAG}_${SUFFIX}.json"
    if [ "$MODE" = "full" ]; then
        OUT_MD="evaluation/capacity/${TAG}_report.md"
    else
        OUT_MD="evaluation/capacity/${TAG}_pilot.md"
    fi

    echo ""
    echo ">>> Ejecutando modelo: $MODEL ($MODE)..."
    START_TS=$(date +%s)
    "$PY" evaluation/evaluate_react_pipeline.py \
        --model "$MODEL" \
        --ollama-url "$OLLAMA_URL" \
        --model-timeout "$MODEL_TIMEOUT" \
        --threads "$THREADS" \
        --num-thread "$OLLAMA_NUM_THREAD" \
        --workers "$WORKERS" \
        --candidate-count "$CANDIDATE_COUNT" \
        "${LIMIT_ARGS[@]}" \
        --output "$OUT_JSON" \
        --markdown-output "$OUT_MD"
    END_TS=$(date +%s)
    echo "✓ Modelo $MODEL completado en $((END_TS - START_TS))s -> $OUT_MD"
done

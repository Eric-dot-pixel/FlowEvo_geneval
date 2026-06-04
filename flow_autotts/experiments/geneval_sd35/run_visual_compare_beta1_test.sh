#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
WORKSPACE_ROOT="$(cd "${REPO_ROOT}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-${REPO_ROOT}/.venv/bin/python}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "[geneval-visual-compare-beta1] python interpreter not found or not executable: ${PYTHON_BIN}" >&2
  exit 2
fi

BEST_ROUND_ID="${BEST_ROUND_ID:-r0004_20260531_142758_1d88512a}"
HISTORY_ROOT="${HISTORY_ROOT:-${REPO_ROOT}/logs/flow_autotts/geneval_sd35/history_geneval_autotts_b64_bestof4_baseline_20260531_142758}"
BEST_CONTROLLER_PATH="${BEST_CONTROLLER_PATH:-${HISTORY_ROOT}/${BEST_ROUND_ID}/flow_autotts/controllers/optimal.py}"

FLOW_TTS_DATASET="${FLOW_TTS_DATASET:-${WORKSPACE_ROOT}/flow_grpo/dataset/geneval}"
FLOW_TTS_SPLIT="${FLOW_TTS_SPLIT:-test}"
FLOW_TTS_SAMPLE_SIZE="${FLOW_TTS_SAMPLE_SIZE:-2212}"
FLOW_TTS_SAMPLE_SEED="${FLOW_TTS_SAMPLE_SEED:-42}"
FLOW_TTS_BETA="${FLOW_TTS_BETA:-1.0}"
FLOW_TTS_BUDGET="${FLOW_TTS_BUDGET:-64}"
FLOW_TTS_BASELINE_TOTAL_NFE="${FLOW_TTS_BASELINE_TOTAL_NFE:-64}"
FLOW_TTS_CONTROLLER_NUM_STEPS="${FLOW_TTS_CONTROLLER_NUM_STEPS:-10}"
FLOW_TTS_MODEL="${FLOW_TTS_MODEL:-${REPO_ROOT}/SD_3.5_med}"
FLOW_TTS_GENEVAL_URL="${FLOW_TTS_GENEVAL_URL:-http://127.0.0.1:18085}"
FLOW_TTS_DTYPE="${FLOW_TTS_DTYPE:-bfloat16}"
FLOW_TTS_SCORE_DTYPE="${FLOW_TTS_SCORE_DTYPE:-float32}"
FLOW_TTS_RESOLUTION="${FLOW_TTS_RESOLUTION:-512}"
FLOW_TTS_GUIDANCE_SCALE="${FLOW_TTS_GUIDANCE_SCALE:-4.5}"
FLOW_TTS_NOISE_LEVEL="${FLOW_TTS_NOISE_LEVEL:-0.7}"
FLOW_TTS_SDE_TYPE="${FLOW_TTS_SDE_TYPE:-sde}"
FLOW_TTS_EVAL_DEVICES="${FLOW_TTS_EVAL_DEVICES:-cuda:0 cuda:1 cuda:2 cuda:3}"
FLOW_TTS_EVAL_TEXT_ENCODER_DEVICES="${FLOW_TTS_EVAL_TEXT_ENCODER_DEVICES:-${FLOW_TTS_EVAL_DEVICES}}"
FLOW_TTS_EVAL_SCORE_DEVICES="${FLOW_TTS_EVAL_SCORE_DEVICES:-${FLOW_TTS_EVAL_DEVICES}}"

RESULT_TAG="${RESULT_TAG:-${BEST_ROUND_ID}_beta1_visual_compare_test}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/logs/flow_autotts/geneval_sd35/${RESULT_TAG}}"
IMAGE_ROOT="${IMAGE_ROOT:-${OUTPUT_DIR}/samples}"
SHARD_OUTPUT_DIR="${SHARD_OUTPUT_DIR:-${OUTPUT_DIR}/shards}"
WORKFLOW_LOG_DIR="${WORKFLOW_LOG_DIR:-${OUTPUT_DIR}/workflow_logs}"

TARGET_CONTROLLER="${REPO_ROOT}/flow_autotts/controllers/optimal.py"
BACKUP_CONTROLLER="${WORKFLOW_LOG_DIR}/optimal.py.backup"
BOOTSTRAP_LOG="${WORKFLOW_LOG_DIR}/visual_compare.bootstrap.log"
STDOUT_LOG="${WORKFLOW_LOG_DIR}/visual_compare.stdout.log"
STDERR_LOG="${WORKFLOW_LOG_DIR}/visual_compare.stderr.log"
ENV_LOG="${WORKFLOW_LOG_DIR}/visual_compare.env.log"

mkdir -p "${WORKFLOW_LOG_DIR}" "${OUTPUT_DIR}" "${IMAGE_ROOT}" "${SHARD_OUTPUT_DIR}"
exec >> "${BOOTSTRAP_LOG}" 2>&1

if [[ ! -f "${BEST_CONTROLLER_PATH}" ]]; then
  echo "[geneval-visual-compare-beta1] best controller not found: ${BEST_CONTROLLER_PATH}" >&2
  exit 2
fi

if [[ ! -f "${TARGET_CONTROLLER}" ]]; then
  echo "[geneval-visual-compare-beta1] target controller not found: ${TARGET_CONTROLLER}" >&2
  exit 2
fi

cleanup() {
  if [[ -f "${BACKUP_CONTROLLER}" ]]; then
    cp "${BACKUP_CONTROLLER}" "${TARGET_CONTROLLER}"
  fi
}
trap cleanup EXIT

cp "${TARGET_CONTROLLER}" "${BACKUP_CONTROLLER}"
cp "${BEST_CONTROLLER_PATH}" "${TARGET_CONTROLLER}"

{
  echo "[geneval-visual-compare-beta1] REPO_ROOT=${REPO_ROOT}"
  echo "[geneval-visual-compare-beta1] PYTHON_BIN=${PYTHON_BIN}"
  echo "[geneval-visual-compare-beta1] BEST_ROUND_ID=${BEST_ROUND_ID}"
  echo "[geneval-visual-compare-beta1] BEST_CONTROLLER_PATH=${BEST_CONTROLLER_PATH}"
  echo "[geneval-visual-compare-beta1] OUTPUT_DIR=${OUTPUT_DIR}"
  echo "[geneval-visual-compare-beta1] IMAGE_ROOT=${IMAGE_ROOT}"
  echo "[geneval-visual-compare-beta1] SHARD_OUTPUT_DIR=${SHARD_OUTPUT_DIR}"
  echo "[geneval-visual-compare-beta1] FLOW_TTS_DATASET=${FLOW_TTS_DATASET}"
  echo "[geneval-visual-compare-beta1] FLOW_TTS_SPLIT=${FLOW_TTS_SPLIT}"
  echo "[geneval-visual-compare-beta1] FLOW_TTS_SAMPLE_SIZE=${FLOW_TTS_SAMPLE_SIZE}"
  echo "[geneval-visual-compare-beta1] FLOW_TTS_SAMPLE_SEED=${FLOW_TTS_SAMPLE_SEED}"
  echo "[geneval-visual-compare-beta1] FLOW_TTS_BETA=${FLOW_TTS_BETA}"
  echo "[geneval-visual-compare-beta1] FLOW_TTS_BUDGET=${FLOW_TTS_BUDGET}"
  echo "[geneval-visual-compare-beta1] FLOW_TTS_BASELINE_TOTAL_NFE=${FLOW_TTS_BASELINE_TOTAL_NFE}"
  echo "[geneval-visual-compare-beta1] FLOW_TTS_CONTROLLER_NUM_STEPS=${FLOW_TTS_CONTROLLER_NUM_STEPS}"
  echo "[geneval-visual-compare-beta1] FLOW_TTS_EVAL_DEVICES=${FLOW_TTS_EVAL_DEVICES}"
  echo "[geneval-visual-compare-beta1] FLOW_TTS_GENEVAL_URL=${FLOW_TTS_GENEVAL_URL}"
  echo "[geneval-visual-compare-beta1] STDOUT_LOG=${STDOUT_LOG}"
  echo "[geneval-visual-compare-beta1] STDERR_LOG=${STDERR_LOG}"
} > "${ENV_LOG}"

cd "${REPO_ROOT}"
"${PYTHON_BIN}" -m flow_autotts.experiments.geneval_sd35.visual_compare_beta1 \
  --devices "${FLOW_TTS_EVAL_DEVICES}" \
  --text-encoder-devices "${FLOW_TTS_EVAL_TEXT_ENCODER_DEVICES}" \
  --score-devices "${FLOW_TTS_EVAL_SCORE_DEVICES}" \
  --shard-output-dir "${SHARD_OUTPUT_DIR}" \
  --dataset "${FLOW_TTS_DATASET}" \
  --split "${FLOW_TTS_SPLIT}" \
  --sample-size "${FLOW_TTS_SAMPLE_SIZE}" \
  --sample-seed "${FLOW_TTS_SAMPLE_SEED}" \
  --beta "${FLOW_TTS_BETA}" \
  --budget "${FLOW_TTS_BUDGET}" \
  --baseline-total-nfe "${FLOW_TTS_BASELINE_TOTAL_NFE}" \
  --controller-num-steps "${FLOW_TTS_CONTROLLER_NUM_STEPS}" \
  --output-dir "${OUTPUT_DIR}" \
  --image-root "${IMAGE_ROOT}" \
  --model "${FLOW_TTS_MODEL}" \
  --geneval-url "${FLOW_TTS_GENEVAL_URL}" \
  --dtype "${FLOW_TTS_DTYPE}" \
  --score-dtype "${FLOW_TTS_SCORE_DTYPE}" \
  --resolution "${FLOW_TTS_RESOLUTION}" \
  --guidance-scale "${FLOW_TTS_GUIDANCE_SCALE}" \
  --noise-level "${FLOW_TTS_NOISE_LEVEL}" \
  --sde-type "${FLOW_TTS_SDE_TYPE}" \
  > "${STDOUT_LOG}" 2> "${STDERR_LOG}"

#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
WORKSPACE_ROOT="$(cd "${REPO_ROOT}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-${REPO_ROOT}/.venv/bin/python}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "[geneval-bestof4-ode-b64-train-test] python interpreter not found or not executable: ${PYTHON_BIN}" >&2
  exit 2
fi

FLOW_TTS_SAMPLE_SEED="${FLOW_TTS_SAMPLE_SEED:-42}"
FLOW_TTS_BUDGET="${FLOW_TTS_BUDGET:-64}"
FLOW_TTS_BETAS="${FLOW_TTS_BETAS:-0 0.25 0.5 0.75 1.0}"
FLOW_TTS_TARGET_NFES="${FLOW_TTS_TARGET_NFES:-8 20 36 48 64}"
FLOW_TTS_RESOLUTION="${FLOW_TTS_RESOLUTION:-512}"
FLOW_TTS_GUIDANCE_SCALE="${FLOW_TTS_GUIDANCE_SCALE:-4.5}"
FLOW_TTS_NOISE_LEVEL="${FLOW_TTS_NOISE_LEVEL:-0.7}"
FLOW_TTS_SDE_TYPE="${FLOW_TTS_SDE_TYPE:-sde}"
FLOW_TTS_DATASET="${FLOW_TTS_DATASET:-${WORKSPACE_ROOT}/flow_grpo/dataset/geneval}"
FLOW_TTS_MODEL="${FLOW_TTS_MODEL:-${REPO_ROOT}/SD_3.5_med}"
FLOW_TTS_GENEVAL_URL="${FLOW_TTS_GENEVAL_URL:-http://127.0.0.1:18085}"
FLOW_TTS_DTYPE="${FLOW_TTS_DTYPE:-bfloat16}"
FLOW_TTS_SCORE_DTYPE="${FLOW_TTS_SCORE_DTYPE:-float32}"
FLOW_TTS_EVAL_DEVICES="${FLOW_TTS_EVAL_DEVICES:-cuda:0 cuda:1 cuda:2 cuda:3}"
FLOW_TTS_EVAL_TEXT_ENCODER_DEVICES="${FLOW_TTS_EVAL_TEXT_ENCODER_DEVICES:-${FLOW_TTS_EVAL_DEVICES}}"
FLOW_TTS_EVAL_SCORE_DEVICES="${FLOW_TTS_EVAL_SCORE_DEVICES:-${FLOW_TTS_EVAL_DEVICES}}"

TRAIN_SIZE="${FLOW_TTS_TRAIN_SAMPLE_SIZE:-500}"
TEST_SIZE="${FLOW_TTS_TEST_SAMPLE_SIZE:-2212}"

TRAIN_SOURCE_ROOT="${TRAIN_SOURCE_ROOT:-${REPO_ROOT}/logs/flow_autotts/geneval_sd35/train_bestof4_ode_b64}"
TRAIN_OUTPUT_DIR="${TRAIN_OUTPUT_DIR:-${REPO_ROOT}/logs/flow_autotts/geneval_sd35/train_bestof4_ode_b64_compact_baseline}"
TEST_SOURCE_ROOT="${TEST_SOURCE_ROOT:-${REPO_ROOT}/logs/flow_autotts/geneval_sd35/test_bestof4_ode_b64}"
TEST_OUTPUT_DIR="${TEST_OUTPUT_DIR:-${REPO_ROOT}/logs/flow_autotts/geneval_sd35/test_bestof4_ode_b64_compact_baseline}"

cd "${REPO_ROOT}"
"${PYTHON_BIN}" -m flow_autotts.experiments.geneval_sd35.bestof4_ode_baseline \
  --repo-root "${REPO_ROOT}" \
  --dataset "${FLOW_TTS_DATASET}" \
  --split train \
  --sample-size "${TRAIN_SIZE}" \
  --sample-seed "${FLOW_TTS_SAMPLE_SEED}" \
  --budget "${FLOW_TTS_BUDGET}" \
  --devices "${FLOW_TTS_EVAL_DEVICES}" \
  --text-encoder-devices "${FLOW_TTS_EVAL_TEXT_ENCODER_DEVICES}" \
  --score-devices "${FLOW_TTS_EVAL_SCORE_DEVICES}" \
  --betas ${FLOW_TTS_BETAS} \
  --target-nfes ${FLOW_TTS_TARGET_NFES} \
  --source-root "${TRAIN_SOURCE_ROOT}" \
  --output-dir "${TRAIN_OUTPUT_DIR}" \
  --model "${FLOW_TTS_MODEL}" \
  --geneval-url "${FLOW_TTS_GENEVAL_URL}" \
  --dtype "${FLOW_TTS_DTYPE}" \
  --score-dtype "${FLOW_TTS_SCORE_DTYPE}" \
  --resolution "${FLOW_TTS_RESOLUTION}" \
  --guidance-scale "${FLOW_TTS_GUIDANCE_SCALE}" \
  --noise-level "${FLOW_TTS_NOISE_LEVEL}" \
  --sde-type "${FLOW_TTS_SDE_TYPE}"

"${PYTHON_BIN}" -m flow_autotts.experiments.geneval_sd35.bestof4_ode_baseline \
  --repo-root "${REPO_ROOT}" \
  --dataset "${FLOW_TTS_DATASET}" \
  --split test \
  --sample-size "${TEST_SIZE}" \
  --sample-seed "${FLOW_TTS_SAMPLE_SEED}" \
  --budget "${FLOW_TTS_BUDGET}" \
  --devices "${FLOW_TTS_EVAL_DEVICES}" \
  --text-encoder-devices "${FLOW_TTS_EVAL_TEXT_ENCODER_DEVICES}" \
  --score-devices "${FLOW_TTS_EVAL_SCORE_DEVICES}" \
  --betas ${FLOW_TTS_BETAS} \
  --target-nfes ${FLOW_TTS_TARGET_NFES} \
  --source-root "${TEST_SOURCE_ROOT}" \
  --output-dir "${TEST_OUTPUT_DIR}" \
  --model "${FLOW_TTS_MODEL}" \
  --geneval-url "${FLOW_TTS_GENEVAL_URL}" \
  --dtype "${FLOW_TTS_DTYPE}" \
  --score-dtype "${FLOW_TTS_SCORE_DTYPE}" \
  --resolution "${FLOW_TTS_RESOLUTION}" \
  --guidance-scale "${FLOW_TTS_GUIDANCE_SCALE}" \
  --noise-level "${FLOW_TTS_NOISE_LEVEL}" \
  --sde-type "${FLOW_TTS_SDE_TYPE}"

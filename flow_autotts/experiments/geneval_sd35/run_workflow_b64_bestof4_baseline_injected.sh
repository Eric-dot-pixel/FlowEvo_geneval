#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
WORKSPACE_ROOT="$(cd "${REPO_ROOT}/.." && pwd)"

BASELINE_DIR_DEFAULT="${REPO_ROOT}/logs/flow_autotts/geneval_sd35/train_bestof4_ode_b64_compact_baseline"
BASELINE_DIR="${FLOW_TTS_BASELINE_DIR:-${BASELINE_DIR_DEFAULT}}"
BASELINE_SUMMARY="${FLOW_TTS_BASELINE_SUMMARY:-${BASELINE_DIR}/aggregate_summary.json}"

RESULT_TAG="${FLOW_TTS_RESULT_TAG:-geneval_autotts_b64_bestof4_baseline_$(date +%Y%m%d_%H%M%S)}"
RESULT_DIR_DEFAULT="${REPO_ROOT}/logs/flow_autotts/geneval_sd35/${RESULT_TAG}"
HISTORY_DIR_DEFAULT="logs/flow_autotts/geneval_sd35/history_${RESULT_TAG}"
CODEX_LOG_PARENT_DEFAULT="${REPO_ROOT}/logs/flow_autotts/geneval_sd35/codex_logs_${RESULT_TAG}"
WORKFLOW_LOG_DIR_DEFAULT="${REPO_ROOT}/logs/flow_autotts/geneval_sd35/${RESULT_TAG}/workflow_logs"
WORKFLOW_LOG_DIR="${WORKFLOW_LOG_DIR:-${WORKFLOW_LOG_DIR_DEFAULT}}"

mkdir -p "${WORKFLOW_LOG_DIR}"
WORKFLOW_RUN_TS="$(date -u +%Y%m%d_%H%M%S)"
WORKFLOW_BOOTSTRAP_LOG="${WORKFLOW_LOG_DIR}/workflow_${WORKFLOW_RUN_TS}.bootstrap.log"
WORKFLOW_STDOUT_LOG="${WORKFLOW_LOG_DIR}/workflow_${WORKFLOW_RUN_TS}.stdout.log"
WORKFLOW_STDERR_LOG="${WORKFLOW_LOG_DIR}/workflow_${WORKFLOW_RUN_TS}.stderr.log"
WORKFLOW_ENV_LOG="${WORKFLOW_LOG_DIR}/workflow_${WORKFLOW_RUN_TS}.env.log"
exec >> "${WORKFLOW_BOOTSTRAP_LOG}" 2>&1

export FLOW_TTS_DATASET="${FLOW_TTS_DATASET:-${WORKSPACE_ROOT}/flow_grpo/dataset/geneval}"
export FLOW_TTS_GENEVAL_URL="${FLOW_TTS_GENEVAL_URL:-http://127.0.0.1:18085}"
export FLOW_TTS_SPLIT="${FLOW_TTS_SPLIT:-train}"
export FLOW_TTS_SAMPLE_SIZE="${FLOW_TTS_SAMPLE_SIZE:-500}"
export FLOW_TTS_SAMPLE_SEED="${FLOW_TTS_SAMPLE_SEED:-42}"
export FLOW_TTS_BUDGET="${FLOW_TTS_BUDGET:-64}"
export FLOW_TTS_BETAS="${FLOW_TTS_BETAS:-0 0.25 0.5 0.75 1.0}"
export FLOW_TTS_PROMPT_PROFILE="${FLOW_TTS_PROMPT_PROFILE:-autotts}"
export FLOW_TTS_EVAL_DEVICES="${FLOW_TTS_EVAL_DEVICES:-cuda:0 cuda:1 cuda:2 cuda:3}"
export FLOW_TTS_EVAL_TEXT_ENCODER_DEVICES="${FLOW_TTS_EVAL_TEXT_ENCODER_DEVICES:-${FLOW_TTS_EVAL_DEVICES}}"
export FLOW_TTS_EVAL_SCORE_DEVICES="${FLOW_TTS_EVAL_SCORE_DEVICES:-${FLOW_TTS_EVAL_DEVICES}}"
export FLOW_TTS_SHARD_OUTPUT_DIR="${FLOW_TTS_SHARD_OUTPUT_DIR:-${RESULT_DIR_DEFAULT}/shards}"

export WORKFLOW_RESULT_DIR="${WORKFLOW_RESULT_DIR:-${RESULT_DIR_DEFAULT}}"
export WORKFLOW_HISTORY_DIR="${WORKFLOW_HISTORY_DIR:-${HISTORY_DIR_DEFAULT}}"
export WORKFLOW_CODEX_LOG_PARENT="${WORKFLOW_CODEX_LOG_PARENT:-${CODEX_LOG_PARENT_DEFAULT}}"
export WORKFLOW_BASELINE_SUMMARY="${WORKFLOW_BASELINE_SUMMARY:-${BASELINE_SUMMARY}}"
export FLOW_TTS_BASELINE_SUMMARY="${FLOW_TTS_BASELINE_SUMMARY:-${BASELINE_SUMMARY}}"
export WORKFLOW_CONTEXT_PROMOTED_ONLY="${WORKFLOW_CONTEXT_PROMOTED_ONLY:-1}"
export WORKFLOW_ROUNDS="${WORKFLOW_ROUNDS:-5}"
export WORKFLOW_EXPERIMENT="${WORKFLOW_EXPERIMENT:-geneval_sd35}"

if [[ ! -f "${WORKFLOW_BASELINE_SUMMARY}" ]]; then
  echo "[flow_autotts geneval workflow b64] missing baseline summary: ${WORKFLOW_BASELINE_SUMMARY}" >&2
  exit 2
fi

echo "[flow_autotts geneval workflow b64] WORKFLOW_BASELINE_SUMMARY=${WORKFLOW_BASELINE_SUMMARY}"
echo "[flow_autotts geneval workflow b64] WORKFLOW_RESULT_DIR=${WORKFLOW_RESULT_DIR}"
echo "[flow_autotts geneval workflow b64] WORKFLOW_HISTORY_DIR=${WORKFLOW_HISTORY_DIR}"
echo "[flow_autotts geneval workflow b64] WORKFLOW_CODEX_LOG_PARENT=${WORKFLOW_CODEX_LOG_PARENT}"
echo "[flow_autotts geneval workflow b64] FLOW_TTS_DATASET=${FLOW_TTS_DATASET}"
echo "[flow_autotts geneval workflow b64] FLOW_TTS_SPLIT=${FLOW_TTS_SPLIT}"
echo "[flow_autotts geneval workflow b64] FLOW_TTS_SAMPLE_SIZE=${FLOW_TTS_SAMPLE_SIZE}"
echo "[flow_autotts geneval workflow b64] FLOW_TTS_EVAL_DEVICES=${FLOW_TTS_EVAL_DEVICES}"
echo "[flow_autotts geneval workflow b64] FLOW_TTS_SHARD_OUTPUT_DIR=${FLOW_TTS_SHARD_OUTPUT_DIR}"
echo "[flow_autotts geneval workflow b64] WORKFLOW_BOOTSTRAP_LOG=${WORKFLOW_BOOTSTRAP_LOG}"
echo "[flow_autotts geneval workflow b64] WORKFLOW_STDOUT_LOG=${WORKFLOW_STDOUT_LOG}"
echo "[flow_autotts geneval workflow b64] WORKFLOW_STDERR_LOG=${WORKFLOW_STDERR_LOG}"

{
  echo "[flow_autotts geneval workflow b64] REPO_ROOT=${REPO_ROOT}"
  echo "[flow_autotts geneval workflow b64] RESULT_TAG=${RESULT_TAG}"
  echo "[flow_autotts geneval workflow b64] WORKFLOW_BASELINE_SUMMARY=${WORKFLOW_BASELINE_SUMMARY}"
  echo "[flow_autotts geneval workflow b64] WORKFLOW_RESULT_DIR=${WORKFLOW_RESULT_DIR}"
  echo "[flow_autotts geneval workflow b64] WORKFLOW_HISTORY_DIR=${WORKFLOW_HISTORY_DIR}"
  echo "[flow_autotts geneval workflow b64] WORKFLOW_CODEX_LOG_PARENT=${WORKFLOW_CODEX_LOG_PARENT}"
  echo "[flow_autotts geneval workflow b64] WORKFLOW_EXPERIMENT=${WORKFLOW_EXPERIMENT}"
  echo "[flow_autotts geneval workflow b64] FLOW_TTS_DATASET=${FLOW_TTS_DATASET}"
  echo "[flow_autotts geneval workflow b64] FLOW_TTS_GENEVAL_URL=${FLOW_TTS_GENEVAL_URL}"
  echo "[flow_autotts geneval workflow b64] FLOW_TTS_SPLIT=${FLOW_TTS_SPLIT}"
  echo "[flow_autotts geneval workflow b64] FLOW_TTS_SAMPLE_SIZE=${FLOW_TTS_SAMPLE_SIZE}"
  echo "[flow_autotts geneval workflow b64] FLOW_TTS_SAMPLE_SEED=${FLOW_TTS_SAMPLE_SEED}"
  echo "[flow_autotts geneval workflow b64] FLOW_TTS_BUDGET=${FLOW_TTS_BUDGET}"
  echo "[flow_autotts geneval workflow b64] FLOW_TTS_BETAS=${FLOW_TTS_BETAS}"
  echo "[flow_autotts geneval workflow b64] FLOW_TTS_EVAL_DEVICES=${FLOW_TTS_EVAL_DEVICES}"
  echo "[flow_autotts geneval workflow b64] FLOW_TTS_SHARD_OUTPUT_DIR=${FLOW_TTS_SHARD_OUTPUT_DIR}"
  echo "[flow_autotts geneval workflow b64] WORKFLOW_BOOTSTRAP_LOG=${WORKFLOW_BOOTSTRAP_LOG}"
  echo "[flow_autotts geneval workflow b64] WORKFLOW_STDOUT_LOG=${WORKFLOW_STDOUT_LOG}"
  echo "[flow_autotts geneval workflow b64] WORKFLOW_STDERR_LOG=${WORKFLOW_STDERR_LOG}"
} > "${WORKFLOW_ENV_LOG}"

"${SCRIPT_DIR}/run_workflow.sh" > "${WORKFLOW_STDOUT_LOG}" 2> "${WORKFLOW_STDERR_LOG}"

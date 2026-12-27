#!/usr/bin/env bash
#
# 一键启动 AgenticRL 训练。
#
# 当前项目里的 AgenticRL 具体实现是：
#   verl GRPO + custom AgentLoop + 本项目 tool runtime + verifier/LLM judge reward。
#
# 默认用途：
#   - 从 SFT 后的 模型开始。
#   - 使用 RL parquet 数据在线 rollout。
#   - rollout_n 默认为 4。
#   - 每条 rollout 都落 trajectory、score、token_trace、sandbox_final_state。
#   - 默认开启训练/推理不一致处理：rollout logprob + sequence-level TIS。
#
# 常用覆盖方式：
#   MODEL=models/my_sft_model_hf \
#   ROLLOUT_N=4 \
#   TOTAL_STEPS=auto \
#   bash scripts/run_agenticrl_stage.sh
#
# 额外 verl override 可以直接追加在脚本参数后：
#   bash scripts/run_agenticrl_stage.sh actor_rollout_ref.actor.optim.lr=5e-7 trainer.save_freq=10

set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Python 环境。默认使用单独的 verl 环境。
PYTHON="${PYTHON:-$ROOT/.venv-verl/bin/python}"

# 留空时由 Python 启动器读取 SFT 成功导出后更新的 models/latest_sft.txt。
MODEL="${MODEL:-}"

# 分布式规模。默认 1 节点 x 4 GPU；多节点时可改成 NNODES=8 N_GPUS_PER_NODE=8。
NNODES="${NNODES:-1}"
N_GPUS_PER_NODE="${N_GPUS_PER_NODE:-4}"

# 训练和调参只使用 RL 池，独立验收集不参与训练过程。
TRAIN_FILE="${TRAIN_FILE:-data/rl/v2/train.parquet}"
VAL_FILE="${VAL_FILE:-data/rl/v2/val.parquet}"

# 运行名。也会作为 VERL_RUN_ID，决定 rollout artifact 目录名。
RUN_TS="$(date +%Y%m%d_%H%M%S)"
RUN_NAME="${RUN_NAME:-agenticrl_stage_${RUN_TS}}"
export VERL_RUN_ID="${VERL_RUN_ID:-$RUN_NAME}"

# checkpoint 输出目录。默认带 timestamp，避免覆盖已有产物。
SAVE_PATH="${SAVE_PATH:-checkpoints/grpo/${RUN_NAME}}"

# 可选：把最终 GRPO actor checkpoint merge 成 HuggingFace 模型。
MERGE_HF="${MERGE_HF:-0}"
MERGED_MODEL_DIR="${MERGED_MODEL_DIR:-models/${RUN_NAME}_hf}"

# W&B project；.env 里已有 WANDB_PROJECT 时会优先使用。
PROJECT="${PROJECT:-${WANDB_PROJECT:-industrial_posttrain_training}}"
LOGGER="${LOGGER:-console,wandb}"

# 上限作用于切分后的 parquet；分区较小时不补齐，-1 可使用完整分区。
TRAIN_MAX_SAMPLES="${TRAIN_MAX_SAMPLES:-2048}"
VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:-192}"
SEED="${SEED:-42}"

# 默认让 verl 按实际 dataloader 长度训练一个 epoch。
TOTAL_STEPS="${TOTAL_STEPS:-auto}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-1}"
MODEL_DTYPE="${MODEL_DTYPE:-bfloat16}"
LR="${LR:-1e-6}"
KL_LOSS_COEF="${KL_LOSS_COEF:-0.001}"

# 每题同组采样数。静态 FSDP 下全局 batch 乘 K 需要能按 GPU 数均分。
ROLLOUT_N="${ROLLOUT_N:-4}"
ROLLOUT_TEMPERATURE="${ROLLOUT_TEMPERATURE:-1.0}"
ROLLOUT_TP_SIZE="${ROLLOUT_TP_SIZE:-1}"
VAL_N="${VAL_N:-1}"
VAL_DO_SAMPLE="${VAL_DO_SAMPLE:-false}"
VAL_TEMPERATURE="${VAL_TEMPERATURE:-0.0}"

TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-8}"
VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-32}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-$TRAIN_BATCH_SIZE}"
PPO_MICRO_BATCH_SIZE="${PPO_MICRO_BATCH_SIZE:-1}"
PPO_EPOCHS="${PPO_EPOCHS:-1}"
LOG_PROB_MICRO_BATCH_SIZE="${LOG_PROB_MICRO_BATCH_SIZE:-1}"

# prompt + response 最大长度。两者之和会作为 vLLM max_model_len。
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-12288}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-4096}"

# TP=1 时每个 vLLM 实例加载完整 8B 权重，按实际卡和上下文长度调整显存比例。
ROLLOUT_GPU_MEMORY_UTILIZATION="${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.5}"

# AgentLoop worker 数。单卡先用 1，避免 LLM judge / tool runtime 并发过高。
AGENT_WORKERS="${AGENT_WORKERS:-1}"

# validation 和 checkpoint 频率。
# VAL_BEFORE_TRAIN=true 会先跑一次训练前验证，方便做 before/after 对比。
TEST_FREQ="${TEST_FREQ:-64}"
SAVE_FREQ="${SAVE_FREQ:-128}"
VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-true}"
RESUME_MODE="${RESUME_MODE:-disable}"

# 训练/推理不一致处理。
# rollout 由 vLLM 生成，训练侧由 FSDP/PyTorch 计算 logprob，两条路径可能有偏差。
# 默认开启 rollout_correction：保存 rollout logprob，并做 sequence-level truncated IS。
ROLLOUT_CORRECTION="${ROLLOUT_CORRECTION:-1}"
ROLLOUT_IS="${ROLLOUT_IS:-sequence}"
ROLLOUT_IS_THRESHOLD="${ROLLOUT_IS_THRESHOLD:-2.0}"
ROLLOUT_IS_BATCH_NORMALIZE="${ROLLOUT_IS_BATCH_NORMALIZE:-false}"
ROLLOUT_BYPASS_MODE="${ROLLOUT_BYPASS_MODE:-false}"

# dry-run 只打印最终命令，不启动训练。
DRY_RUN="${DRY_RUN:-0}"

# 实时日志。脚本会尽量用 pseudo-TTY 保留 tqdm 进度条，再 tee 到日志文件。
LOG_DIR="${LOG_DIR:-runs/train_logs}"
LOG_FILE="${LOG_FILE:-${LOG_DIR}/${RUN_NAME}.log}"

export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
export WANDB_MODE="${WANDB_MODE:-online}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

ensure_python() {
  if [[ "$PYTHON" == */* ]]; then
    [[ -x "$PYTHON" ]] && return 0
  elif command -v "$PYTHON" >/dev/null 2>&1; then
    return 0
  fi
  echo "[agenticrl] Python not found or not executable: $PYTHON" >&2
  exit 1
}

abs_path() {
  local path="$1"
  if [[ "$path" == /* ]]; then
    printf '%s\n' "$path"
  else
    printf '%s/%s\n' "$ROOT" "$path"
  fi
}

run_and_log() {
  mkdir -p "$(dirname "$LOG_FILE")"
  echo "[agenticrl] log_file=$LOG_FILE"
  echo "[agenticrl] command=$*" | tee -a "$LOG_FILE"

  set +e
  if command -v script >/dev/null 2>&1; then
    # script 提供 pseudo-TTY，让 verl 的 Training Progress tqdm 保持实时显示。
    local quoted
    printf -v quoted '%q ' "$@"
    script -qefc "$quoted" /dev/null 2>&1 | tee -a "$LOG_FILE"
    local status=${PIPESTATUS[0]}
    set -e
    return "$status"
  fi

  "$@" 2>&1 | tee -a "$LOG_FILE"
  local status=${PIPESTATUS[0]}
  set -e
  return "$status"
}

print_config() {
  cat <<EOF | tee -a "$LOG_FILE"
[agenticrl] config
  ROOT=$ROOT
  PYTHON=$PYTHON
  MODEL=${MODEL:-models/latest_sft.txt (SFT export)}
  NNODES=$NNODES
  N_GPUS_PER_NODE=$N_GPUS_PER_NODE
  TRAIN_FILE=$TRAIN_FILE
  VAL_FILE=$VAL_FILE
  RUN_NAME=$RUN_NAME
  VERL_RUN_ID=$VERL_RUN_ID
  SAVE_PATH=$SAVE_PATH
  MERGE_HF=$MERGE_HF
  MERGED_MODEL_DIR=$MERGED_MODEL_DIR
  PROJECT=$PROJECT
  LOGGER=$LOGGER
  TRAIN_MAX_SAMPLES=$TRAIN_MAX_SAMPLES
  VAL_MAX_SAMPLES=$VAL_MAX_SAMPLES
  TOTAL_STEPS=$TOTAL_STEPS
  TOTAL_EPOCHS=$TOTAL_EPOCHS
  SEED=$SEED
  MODEL_DTYPE=$MODEL_DTYPE
  LR=$LR
  KL_LOSS_COEF=$KL_LOSS_COEF
  ROLLOUT_N=$ROLLOUT_N
  ROLLOUT_TEMPERATURE=$ROLLOUT_TEMPERATURE
  ROLLOUT_TP_SIZE=$ROLLOUT_TP_SIZE
  VAL_N=$VAL_N
  VAL_DO_SAMPLE=$VAL_DO_SAMPLE
  VAL_TEMPERATURE=$VAL_TEMPERATURE
  TRAIN_BATCH_SIZE=$TRAIN_BATCH_SIZE
  VAL_BATCH_SIZE=$VAL_BATCH_SIZE
  PPO_MINI_BATCH_SIZE=$PPO_MINI_BATCH_SIZE
  PPO_MICRO_BATCH_SIZE=$PPO_MICRO_BATCH_SIZE
  PPO_EPOCHS=$PPO_EPOCHS
  LOG_PROB_MICRO_BATCH_SIZE=$LOG_PROB_MICRO_BATCH_SIZE
  MAX_PROMPT_LENGTH=$MAX_PROMPT_LENGTH
  MAX_RESPONSE_LENGTH=$MAX_RESPONSE_LENGTH
  ROLLOUT_GPU_MEMORY_UTILIZATION=$ROLLOUT_GPU_MEMORY_UTILIZATION
  AGENT_WORKERS=$AGENT_WORKERS
  TEST_FREQ=$TEST_FREQ
  SAVE_FREQ=$SAVE_FREQ
  VAL_BEFORE_TRAIN=$VAL_BEFORE_TRAIN
  RESUME_MODE=$RESUME_MODE
  ROLLOUT_CORRECTION=$ROLLOUT_CORRECTION
  ROLLOUT_IS=$ROLLOUT_IS
  ROLLOUT_IS_THRESHOLD=$ROLLOUT_IS_THRESHOLD
  ROLLOUT_IS_BATCH_NORMALIZE=$ROLLOUT_IS_BATCH_NORMALIZE
  ROLLOUT_BYPASS_MODE=$ROLLOUT_BYPASS_MODE
  DRY_RUN=$DRY_RUN
EOF
}

ensure_python
mkdir -p "$LOG_DIR"
print_config

cmd=(
  # 这里先进入本项目 Python 启动器；scripts/train_grpo_verl.py 再拼出 verl.trainer.main_ppo 命令。
  # 这样一键脚本只管环境变量/日志/后处理，Python 启动器集中维护 verl overrides。
  "$PYTHON" "scripts/train_grpo_verl.py"
  --model "$MODEL"
  --train-file "$TRAIN_FILE"
  --val-file "$VAL_FILE"
  --save-path "$SAVE_PATH"
  --experiment "$RUN_NAME"
  --project "$PROJECT"
  --train-max-samples "$TRAIN_MAX_SAMPLES"
  --val-max-samples "$VAL_MAX_SAMPLES"
  --seed "$SEED"
  --total-epochs "$TOTAL_EPOCHS"
  --model-dtype "$MODEL_DTYPE"
  --lr "$LR"
  --kl-loss-coef "$KL_LOSS_COEF"
  --train-batch-size "$TRAIN_BATCH_SIZE"
  --val-batch-size "$VAL_BATCH_SIZE"
  --ppo-mini-batch-size "$PPO_MINI_BATCH_SIZE"
  --ppo-micro-batch-size "$PPO_MICRO_BATCH_SIZE"
  --ppo-epochs "$PPO_EPOCHS"
  --log-prob-micro-batch-size "$LOG_PROB_MICRO_BATCH_SIZE"
  --max-prompt-length "$MAX_PROMPT_LENGTH"
  --max-response-length "$MAX_RESPONSE_LENGTH"
  --rollout-n "$ROLLOUT_N"
  --rollout-temperature "$ROLLOUT_TEMPERATURE"
  --rollout-tp-size "$ROLLOUT_TP_SIZE"
  --val-n "$VAL_N"
  --val-do-sample "$VAL_DO_SAMPLE"
  --val-temperature "$VAL_TEMPERATURE"
  --rollout-correction "$ROLLOUT_CORRECTION"
  --rollout-is "$ROLLOUT_IS"
  --rollout-is-threshold "$ROLLOUT_IS_THRESHOLD"
  --rollout-is-batch-normalize "$ROLLOUT_IS_BATCH_NORMALIZE"
  --rollout-bypass-mode "$ROLLOUT_BYPASS_MODE"
  --rollout-gpu-memory-utilization "$ROLLOUT_GPU_MEMORY_UTILIZATION"
  --agent-workers "$AGENT_WORKERS"
  --test-freq "$TEST_FREQ"
  --save-freq "$SAVE_FREQ"
  --val-before-train "$VAL_BEFORE_TRAIN"
  --resume-mode "$RESUME_MODE"
  --logger "$LOGGER"
  --nnodes "$NNODES"
  --n-gpus-per-node "$N_GPUS_PER_NODE"
)

if [[ "$TOTAL_STEPS" != "auto" ]]; then
  cmd+=(--total-training-steps "$TOTAL_STEPS")
fi

if [[ "$DRY_RUN" == "1" ]]; then
  cmd+=(--dry-run)
fi

# 允许调用方追加任意 verl/Hydra override。
# 例如：bash scripts/run_agenticrl_stage.sh actor_rollout_ref.actor.optim.lr=5e-7
cmd+=("$@")

# run_and_log 会尽量用 pseudo-TTY 保留 verl Training Progress tqdm，并同步写日志文件。
run_and_log "${cmd[@]}"
train_status=$?
if [[ "$train_status" -ne 0 ]]; then
  echo "[agenticrl] training failed: exit_code=$train_status" | tee -a "$LOG_FILE"
  exit "$train_status"
fi

if [[ "$DRY_RUN" == "1" ]]; then
  echo "[agenticrl] dry-run finished; no checkpoint, rollout, or merge was produced." | tee -a "$LOG_FILE"
  exit 0
fi

save_abs="$(abs_path "$SAVE_PATH")"
latest_file="$save_abs/latest_checkpointed_iteration.txt"
if [[ -f "$latest_file" ]]; then
  final_step="$(tr -d '[:space:]' < "$latest_file")"
else
  final_step="$TOTAL_STEPS"
fi
final_ckpt="$save_abs/global_step_${final_step}"

if [[ ! -d "$final_ckpt" ]]; then
  echo "[agenticrl] final checkpoint not found: $final_ckpt" | tee -a "$LOG_FILE"
  exit 1
fi

echo "[agenticrl] final_checkpoint=$final_ckpt" | tee -a "$LOG_FILE"
echo "[agenticrl] rollout_dir=$ROOT/data/rollouts_verl/$VERL_RUN_ID" | tee -a "$LOG_FILE"

# 生成本地 rollout 分数汇总，便于训练后直接看每条 rollout 的 reward。
rollout_dir="data/rollouts_verl/$VERL_RUN_ID"
summary_dir="data/evals/${RUN_NAME}"
if [[ -f "$rollout_dir/scores.jsonl" ]]; then
  summary_cmd=(
    # 训练后从 rollout_dir/scores.jsonl 生成本地汇总，便于查看每条 rollout 的 reward 分布。
    "$PYTHON" "scripts/summarize_runs.py"
    --kind verl
    --input "$rollout_dir"
    --out "$summary_dir"
  )
  run_and_log "${summary_cmd[@]}"
  echo "[agenticrl] summary_dir=$ROOT/$summary_dir" | tee -a "$LOG_FILE"
else
  echo "[agenticrl] scores.jsonl not found; skip summary: $ROOT/$rollout_dir/scores.jsonl" | tee -a "$LOG_FILE"
fi

if [[ "$MERGE_HF" == "1" ]]; then
  actor_ckpt="$final_ckpt/actor"
  if [[ ! -d "$actor_ckpt" ]]; then
    echo "[agenticrl] actor checkpoint not found for merge: $actor_ckpt" | tee -a "$LOG_FILE"
    exit 1
  fi
  merged_abs="$(abs_path "$MERGED_MODEL_DIR")"
  merge_cmd=(
    # GRPO checkpoint 的 actor 子目录才是需要 merge 的策略模型。
    "$PYTHON" -m verl.model_merger merge
    --backend fsdp
    --local_dir "$actor_ckpt"
    --target_dir "$merged_abs"
  )
  run_and_log "${merge_cmd[@]}"
  merge_status=$?
  if [[ "$merge_status" -ne 0 ]]; then
    echo "[agenticrl] merge failed: exit_code=$merge_status" | tee -a "$LOG_FILE"
    exit "$merge_status"
  fi
  echo "[agenticrl] merged_hf_model=$merged_abs" | tee -a "$LOG_FILE"
fi

echo "[agenticrl] done" | tee -a "$LOG_FILE"

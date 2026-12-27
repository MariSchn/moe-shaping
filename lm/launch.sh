#!/bin/bash
#
# Usage: ./launch.sh [steps] [nodes]
#   steps   training iterations            (default 1000)
#   nodes   number of nodes, 4 GPUs each   (default 1)
#
# Examples:
#   ./launch.sh 50

set -euo pipefail

WORKDIR=${WORKDIR:-/users/smarian/projects/moe-shaping/lm}
[ -f "$WORKDIR/config.sh" ] && source "$WORKDIR/config.sh"

# ---- Cluster ----
PARTITION=${PARTITION:-normal}

# ---- Training ----
STEPS=${1:-1000}
NODES=${2:-1}
MBS=${MBS:-4}
GBS=${GBS:-256}
SEQ_LEN=${SEQ_LEN:-4096}
SEED=${SEED:-42}

# One of: [none, discounted_ucb, aux_loss, seq_aux_loss, global_aux_loss, sinkhorn, and quantile_balancing]
ROUTER_LOAD_BALANCING_TYPE=${ROUTER_LOAD_BALANCING_TYPE:-none}

BIAS_UPDATE_RATE=${BIAS_UPDATE_RATE:-0}
BIAS_UPDATE_SCHEDULE=${BIAS_UPDATE_SCHEDULE:-constant}
BIAS_WARMUP_ITERS=${BIAS_WARMUP_ITERS:-$(( STEPS / 10 ))}
ROUTER_SCORE=${ROUTER_SCORE:-softmax}
UCB_WEIGHT=${UCB_WEIGHT:-0.1}
UCB_DISCOUNT=${UCB_DISCOUNT:-0.99}

# ---- Model ----
NUM_LAYERS=${NUM_LAYERS:-32}
HIDDEN=${HIDDEN:-4096}
FFN=${FFN:-448}
HEADS=${HEADS:-16}
HEAD_DIM=${HEAD_DIM:-128}
KV_HEADS=${KV_HEADS:-4}
NUM_EXPERTS=${NUM_EXPERTS:-16}
TOPK=${TOPK:-2}

# ---- Schedule / eval ----
LR=${LR:-3e-4}
EVAL_INTERVAL=${EVAL_INTERVAL:-200}
EVAL_ITERS=${EVAL_ITERS:-10}
# Warmup scales with run length; the scheduler requires warmup < train_iters,
# so clamp it for short/smoke runs (e.g. STEPS=50 -> 5).
LR_WARMUP_ITERS=${LR_WARMUP_ITERS:-$(( STEPS / 10 ))}
[ "$LR_WARMUP_ITERS" -ge "$STEPS" ] && LR_WARMUP_ITERS=$(( STEPS / 2 ))
TIME=${TIME:-07:30:00}

# ---- W&B ----
NAME=${NAME:-moe-${STEPS}s-${NODES}n}
TAGS=${TAGS:-}
JOB_NAME="${NAME}-seed${SEED}"

################ W&B block ################
WANDB_BLOCK='
# f
if [ -n "$WANDB_API_KEY" ]; then
    echo "[$(date)] WANDB enabled."
    TRAINING_CMD="$TRAINING_CMD \
        --wandb-save-dir $LOG_DIR \
        --wandb-project $PROJECT_NAME \
        --wandb-exp-name $EXP_NAME"
    export WANDB_RUN_GROUP=$RUN_GROUP
    export WANDB_TAGS=$RUN_TAGS
    export WANDB_NOTES="SLURM job $SLURM_JOB_ID"
    export WANDB_RUN_ID=$(tr -dc a-z0-9 < /dev/urandom | head -c 8)
else
    export WANDB_MODE=disabled
    echo "[$(date)] WANDB disabled."
fi'

################ Generate script ################
mkdir -p logs

SCRIPT="logs/${JOB_NAME}.sbatch"

cat > "$SCRIPT" << 'HEADER'
#!/bin/bash
HEADER

PARTITION_DIRECTIVE=""
[ -n "$PARTITION" ] && PARTITION_DIRECTIVE="#SBATCH --partition=${PARTITION}"

cat >> "$SCRIPT" << SBATCH_DIRECTIVES
#SBATCH --account=${SBATCH_ACCOUNT}
${PARTITION_DIRECTIVE}
#SBATCH --time=${TIME}
#SBATCH --job-name=${JOB_NAME}
#SBATCH --output=logs/%x-%j.log
#SBATCH --error=logs/%x-%j.log
#SBATCH --nodes=${NODES}
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=288
#SBATCH --mem=460000
#SBATCH --no-requeue
SBATCH_DIRECTIVES

cat >> "$SCRIPT" << 'BODY_HEAD'

echo "START TIME: \$(date)"

################ Configs ################
BODY_HEAD

cat >> "$SCRIPT" << BODY_WORKDIR
WORKDIR=${WORKDIR}
MEGATRON_LM_DIR=\$WORKDIR/Megatron-LM
DATA_PREFIX=/capstor/store/cscs/swissai/infra01/datasets/nvidia/Nemotron-ClimbMix/climbmix_small_megatron/climbmix_small
DATASET_CACHE_DIR=/iopsstor/scratch/cscs/\$USER/moe-shaping/cache
BODY_WORKDIR

cat >> "$SCRIPT" << CONFIGS

# Training config
MBS=${MBS}
GBS=${GBS}
SEQ_LEN=${SEQ_LEN}
TRAINING_STEPS=${STEPS}
SEED=${SEED}

# Logging
PROJECT_NAME=${WANDB_PROJECT}
EXP_NAME=${NAME},seed=${SEED}
RUN_GROUP=${NAME}
RUN_TAGS=LLM${TAGS:+,${TAGS}}
LOG_DIR=/iopsstor/scratch/cscs/\$USER/moe-shaping/\$PROJECT_NAME/${JOB_NAME}-\$SLURM_JOB_ID
TENSORBOARD_DIR=\$LOG_DIR/tensorboard
CONFIGS

cat >> "$SCRIPT" << 'SETUP'

#########################################

mkdir -p logs $LOG_DIR $TENSORBOARD_DIR $DATASET_CACHE_DIR

cd "$MEGATRON_LM_DIR" || exit 1
flock .git-lock bash -ec '
    git checkout -- .
    git clean -fdq -e .git-lock
    for patch in "$1"/patches/*.patch; do
        git apply "$patch"
    done
' bash "$WORKDIR" || exit 1
export PYTHONPATH=$MEGATRON_LM_DIR:$PYTHONPATH
export CUDA_DEVICE_MAX_CONNECTIONS=1
export TORCH_NCCL_AVOID_RECORD_STREAMS=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export TRITON_CACHE_DIR=/iopsstor/scratch/cscs/$USER/moe-shaping/.triton_cache
export TORCHINDUCTOR_CACHE_DIR=/iopsstor/scratch/cscs/$USER/moe-shaping/.inductor_cache
export OMP_NUM_THREADS=$((SLURM_CPUS_PER_TASK/SLURM_GPUS_PER_NODE))
MASTER_ADDR=$(hostname)
MASTER_PORT=25678

TRANSFORMER_ENGINE_ARGS=(
    --transformer-impl transformer_engine
    --use-precision-aware-optimizer
    --main-grads-dtype bf16
)

SETUP

cat >> "$SCRIPT" << MODEL
NETWORK_SIZE_ARGS=(
    --num-layers ${NUM_LAYERS}
    --hidden-size ${HIDDEN}
    --num-attention-heads ${HEADS}
    --kv-channels ${HEAD_DIM}
    --group-query-attention
    --num-query-groups ${KV_HEADS}
    --max-position-embeddings \$SEQ_LEN
    --position-embedding-type rope
    --normalization RMSNorm
    --norm-epsilon 1e-5
    --add-qkv-bias
    --disable-bias-linear
    --swiglu
    --untie-embeddings-and-output-weights
    --seq-length \$SEQ_LEN
)

MOE_ARGS=(
    --num-experts ${NUM_EXPERTS}
    --moe-ffn-hidden-size ${FFN}
    --moe-router-topk ${TOPK}
    --moe-router-score-function ${ROUTER_SCORE}
    --moe-router-load-balancing-type ${ROUTER_LOAD_BALANCING_TYPE}
    --moe-aux-loss-coeff 0.0
    --moe-router-ucb-weight ${UCB_WEIGHT}
    --moe-router-ucb-discount ${UCB_DISCOUNT}
    $( [ "$BIAS_UPDATE_RATE" != 0 ] && echo "--moe-router-enable-expert-bias --moe-router-bias-update-rate ${BIAS_UPDATE_RATE} --moe-router-bias-update-schedule ${BIAS_UPDATE_SCHEDULE}" )
    $( [ "$BIAS_UPDATE_SCHEDULE" = cosine ] && echo "--moe-router-bias-warmup-iters ${BIAS_WARMUP_ITERS}" )
    --moe-input-jitter-eps 0.01
)
MODEL

cat >> "$SCRIPT" << TRAINING

TRAINING_ARGS=(
    --micro-batch-size \$MBS
    --global-batch-size \$GBS
    --train-iters \$TRAINING_STEPS
    ${EXIT_DURATION_IN_MINS:+--exit-duration-in-mins ${EXIT_DURATION_IN_MINS}}
    --log-interval 1
    --eval-interval ${EVAL_INTERVAL}
    --eval-iters ${EVAL_ITERS}
    --cross-entropy-loss-fusion
    --optimizer adam
    --dataloader-type single
    --no-check-for-nan-in-loss-and-grad
    --manual-gc
    --manual-gc-interval 50
)

REGULARIZATION_ARGS=(
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --weight-decay 0.1
    --clip-grad 1.0
    --adam-beta1 0.9
    --adam-beta2 0.95
)

LEARNING_RATE_ARGS=(
    --lr ${LR}
    --lr-decay-style constant
    --lr-warmup-iters ${LR_WARMUP_ITERS}
)
TRAINING

cat >> "$SCRIPT" << 'REST'

INITIALIZATION_ARGS=(
    --seed $SEED
    --init-method-std 0.02
)

MIXED_PRECISION_ARGS=(
    --bf16
)

DISTRIBUTED_ARGS=(
    --tensor-model-parallel-size 1
    --pipeline-model-parallel-size 1
    --use-distributed-optimizer
    --overlap-grad-reduce
    --overlap-param-gather
)

LOGGING_ARGS=(
    --log-throughput
    --log-progress
    --tensorboard-dir $TENSORBOARD_DIR
    --log-timers-to-tensorboard
    --log-memory-to-tensorboard
    --expert-load-file $LOG_DIR/expert_load.jsonl
)

TOKENIZER_ARGS=(
    --tokenizer-type GPT2BPETokenizer
    --vocab-file $WORKDIR/data/gpt2-vocab.json
    --merge-file $WORKDIR/data/gpt2-merges.txt
)

DATA_ARGS=(
    --data-path $DATA_PREFIX
    --data-cache-path $DATASET_CACHE_DIR
    --split 99,1,0
    --num-workers 1
)

TORCHRUN_ARGS=(
    --nproc-per-node $SLURM_GPUS_PER_NODE
    --nnodes $SLURM_NNODES
    --rdzv_endpoint $MASTER_ADDR:$MASTER_PORT
    --rdzv_backend c10d
    --max_restarts 0
    --tee 3
)

TRAINING_CMD="torchrun ${TORCHRUN_ARGS[@]} $MEGATRON_LM_DIR/pretrain_gpt.py \
    ${TRANSFORMER_ENGINE_ARGS[@]} \
    ${NETWORK_SIZE_ARGS[@]} \
    ${MOE_ARGS[@]} \
    ${TRAINING_ARGS[@]} \
    ${REGULARIZATION_ARGS[@]} \
    ${LEARNING_RATE_ARGS[@]} \
    ${INITIALIZATION_ARGS[@]} \
    ${MIXED_PRECISION_ARGS[@]} \
    ${DISTRIBUTED_ARGS[@]} \
    ${LOGGING_ARGS[@]} \
    ${TOKENIZER_ARGS[@]} \
    ${DATA_ARGS[@]}"

REST

cat >> "$SCRIPT" << 'WANDB_PLACEHOLDER'
WANDB_PLACEHOLDER

# Replace placeholder with actual W&B block
sed -i '/^WANDB_PLACEHOLDER$/d' "$SCRIPT"
cat >> "$SCRIPT" << WANDB_INSERT
${WANDB_BLOCK}
WANDB_INSERT

cat >> "$SCRIPT" << 'FOOTER'

echo "CMD: $TRAINING_CMD"
srun -lu --mpi=pmix --network=disable_rdzv_get --environment=alps3 --cpus-per-task $SLURM_CPUS_PER_TASK --wait 60 bash -c "numactl --membind=0-3 $TRAINING_CMD"

# The toy's end-of-run plots, logged to the same W&B run.
[ -f $LOG_DIR/expert_load.jsonl ] && uv run --project $WORKDIR/.. python $WORKDIR/log_plots.py $LOG_DIR/expert_load.jsonl $LOG_DIR

echo "END TIME: $(date)"
FOOTER

chmod +x "$SCRIPT"

echo "Generated: $SCRIPT"
sbatch "$SCRIPT"

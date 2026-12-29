#!/bin/bash
# R3 -- re-test a checkpoint TRAINED with the monitor (T10), monitor off and on.  Phase 1, T10f.
#
#   sbatch sbatch/r3_eval_trained.sbatch <map> <run_name> <oracle|embedding> [arm1,arm2,...]
#   sbatch sbatch/r3_eval_trained.sbatch 16x16_room_v1 brave-river-201 oracle
#   sbatch sbatch/r3_eval_trained.sbatch 16x16_room_v1 calm-lake-205 embedding
#   (<run_name> = the wandb name of the r2_train_monitor run; <monitor> = what it trained with)
#
# WHAT THIS IS FOR
# ----------------
# T10's own final test (end of each r2 log) is "trained with the monitor, evaluated with it".
# That mixes two effects: a changed POLICY, and replanning during the test. This adds only
# what the training run can't measure itself, on the full 1,000-pair test set at noise 0.25,
# as T9 did for the T0 checkpoints. Default arms:
#
#   oracle-trained:     open_loop
#   embedding-trained:  open_loop, embA_refit, oracle_w0_d1
#
#   open_loop     monitor off. Against T0's open loop (EVIDENCE.md 12.3, open-loop row): did
#                 training with the monitor change the policy itself? (plan length = the T10
#                 prediction)
#   embA_refit    online-style head REFITTED on this checkpoint's best actor
#                 (fit_target_head.py --z_source encoder, noise 0.25 like training): the same
#                 signal as in training (encoder z, margin in m1 units), matched to the actor
#                 actually evaluated. The "with" number for embedding runs.
#   oracle_w0_d1  diagnostic (never a baseline): would a perfect slip detector help THIS policy?
#
# NOT run by default, because the training run's own final test already is that measurement:
#   oracle-trained + oracle_w0_d1   = its own test (same monitor, best actor, same test set)
#   embedding-trained + embA_final  = its own test (best actor + the final online head)
# Both stay available through the 4th argument, e.g. as a repeat sample.
# Guards w0/d1 and margin 1 (= 1 x m1) as in training (r2_train_monitor.sbatch).
#
# HOW TO READ THE RESULT
# ----------------------
# Per map, two seeds as a pair, next to T0 and T9 (EVIDENCE.md 12.3) -> 12.4.
#   open_loop vs T0's open loop    the policy effect (plan length first, then SGF/PER, ASR)
#   "with" vs open_loop            the replanning effect on the trained policy. "With" =
#                                  the r2 log's own final test (oracle runs) or embA_refit
#                                  (embedding runs)
#   oracle arms: false alarms must be 0
# The summary table at the end has one row per arm (stochastic pass), as in r1.
#
#SBATCH --partition=main
#SBATCH --time=0-12:00:00
#SBATCH --job-name=r3_eval_trained
#SBATCH --output=sbatch/logs/r3_eval_trained-%J.out
#SBATCH --gpus=gtx_1080:1
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4

module load anaconda
source activate gps_env

# eval keeps Config's torch_deterministic=True; on CUDA that needs this (see r1, job 25832196).
export CUBLAS_WORKSPACE_CONFIG=:4096:8

MAP="$1"
RUN_NAME="$2"
TRAINED="$3"
ONLY="$4"
NOISE=0.25
DECODER_CKPT="generative/models/dense_autoencoder/gptVAE_l1_h2_e8_in10_lat16_var1_ep5000_seed42.pt"

if [ -z "${MAP}" ] || [ -z "${RUN_NAME}" ] || [ -z "${TRAINED}" ]; then
    echo "usage: sbatch $0 <map> <run_name> <oracle|embedding> [arms]"
    exit 1
fi

RUN="runs/SimpleGrid-v0__gps_simplegrid_levels__${RUN_NAME}"
for f in "${RUN}/actor" "${RUN}/critic"; do
    [ -f "${f}" ] || { echo "ERROR: missing ${f}"; exit 1; }
done

# Shape/split flags = the training run's (r2_train_monitor.sbatch), or nothing loads.
SHAPE=(
    --run_dir "${RUN}"
    --obstacle_map "${MAP}"
    --initialize_decoder_from_pretrained --no-train_decoder_end_to_end
    --decoder_model_path "${DECODER_CKPT}"
    --decoder_n_layer 1 --decoder_n_head 2 --decoder_n_embd 8
    --n_proto_plan_candidates 1
    --start_level 1 --max_level 14
    --train_dataset_size 100 --train_eval_dataset_size 100
    --val_dataset_size 100 --test_dataset_size 1000
)
# GPU flags only when a GPU was allocated: sbatch/r3_eval_trained_cpu.sbatch runs this same
# script on the CPU partition, so evaluations don't take GPU slots from training.
if [ -n "${CUDA_VISIBLE_DEVICES}" ] && command -v nvidia-smi >/dev/null 2>&1; then
    DEVICE=(--cuda --decoder_use_cuda_graph)
else
    DEVICE=()
fi
BASE=("${DEVICE[@]}" --random_action_prob "${NOISE}" "${SHAPE[@]}")
EMB=(--replan_monitor embedding_a --replan_warmup 0 --replan_debounce 1 --replan_margin 1)

declare -A ARMS
ARMS[open_loop]="--replan_monitor off"
ARMS[oracle_w0_d1]="--replan_monitor oracle_slip --replan_warmup 0 --replan_debounce 1 --replan_margin 0"
ARMS[embA_refit]="${EMB[*]} --online_head_path ${RUN}/target_head_refit.pt"
ARMS[embA_final]="${EMB[*]} --online_head_path ${RUN}/target_head_online.pt"
case "${TRAINED}" in
    oracle)    ORDER=(open_loop) ;;
    embedding) ORDER=(open_loop embA_refit oracle_w0_d1) ;;
    *) echo "ERROR: <monitor> must be oracle or embedding, got '${TRAINED}'"; exit 1 ;;
esac

if [ -n "${ONLY}" ]; then
    KEEP=()
    for NAME in ${ONLY//,/ }; do
        [ -n "${ARMS[${NAME}]+x}" ] || { echo "ERROR: unknown arm '${NAME}'. Arms: ${!ARMS[*]}"; exit 1; }
        KEEP+=("${NAME}")
    done
    ORDER=("${KEEP[@]}")
fi

echo "=== R3: map=${MAP}  run=${RUN_NAME}  trained_with=${TRAINED}  noise=${NOISE}  arms=${ORDER[*]}  device=${DEVICE[0]:-cpu}  commit=$(git rev-parse --short HEAD) ==="

START=$(date +%s)

# Refit the online-style head on the best actor, if an arm needs it and it isn't there yet.
if [[ " ${ORDER[*]} " == *" embA_refit "* ]] && [ ! -f "${RUN}/target_head_refit.pt" ]; then
    echo
    echo "=== REFIT online-style head (fit_target_head.py --z_source encoder) ==="
    poetry run python -u fit_target_head.py "${SHAPE[@]}" ${DEVICE[0]} \
        --z_source encoder --collect_random_action_prob "${NOISE}" \
        --out_path "${RUN}/target_head_refit.pt" \
        || { echo "ERROR: refit failed"; exit 1; }
fi
if [[ " ${ORDER[*]} " == *" embA_final "* ]] && [ ! -f "${RUN}/target_head_online.pt" ]; then
    echo "ERROR: ${RUN}/target_head_online.pt missing (saved at the end of an embedding_a training run)"
    exit 1
fi

for NAME in "${ORDER[@]}"; do
    echo
    echo "=== ARM ${NAME}: ${ARMS[${NAME}]} ==="
    # shellcheck disable=SC2086  -- ARMS values are deliberately word-split into flags
    poetry run python -u eval_checkpoint.py "${BASE[@]}" ${ARMS[${NAME}]}
    echo "=== END ARM ${NAME} (exit $?) ==="
done
END=$(date +%s)

echo
echo "=== R3 SUMMARY: ${MAP} ${RUN_NAME} (trained with ${TRAINED}), noise ${NOISE} (stochastic pass) ==="
LOG="sbatch/logs/r3_eval_trained-${SLURM_JOB_ID}.out"
printf "%-14s %7s %8s %7s %8s %9s %8s %8s\n" arm ASR SGF PER plan_len replans/f FA/f slips
for NAME in "${ORDER[@]}"; do
    awk -v arm="${NAME}" '
        $0 ~ "^=== ARM "arm":" {on=1; next}
        on && /^=== END ARM/ {on=0}
        on && /^test dataset with critic mean / {
            v=$NF
            if ($0 ~ / mean success:/) asr=v
            else if ($0 ~ / mean num decoder generations:/) sgf=v
            else if ($0 ~ / mean agent step ratio/) per=v
            else if ($0 ~ / mean num valid actions in sequences per episode:/) pl=v
            else if ($0 ~ / mean replans per finished episode:/) rf=v
            else if ($0 ~ / mean false alarms per finished episode:/) ff=v
            else if ($0 ~ / mean slips per episode:/) sl=v
        }
        END {printf "%-14s %7s %8s %7s %8s %9s %8s %8s\n", arm, asr, sgf, per, pl, rf, ff, sl}
    ' "${LOG}"
done

echo "WALL_CLOCK_SECONDS=$((END - START))"
echo "WALL_CLOCK_HOURS=$(awk "BEGIN {printf \"%.2f\", ($END - $START)/3600}")"

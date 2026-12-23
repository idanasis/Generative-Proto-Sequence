#!/bin/bash
# R1 -- eval-time closed loop on a T0 checkpoint.  Phase 1, task T9.
#
#   sbatch sbatch/r1_eval_monitor.sbatch <map> <run_name> [arm1,arm2,...]
#   sbatch sbatch/r1_eval_monitor.sbatch 16x16_room_v1 astral-salad-154
#   sbatch sbatch/r1_eval_monitor.sbatch 16x16_room_v1 astral-salad-154 embA_m2_w0_d1,embA_m2_w2_d2
#   (optional 3rd argument: run only these arms, e.g. to finish a cancelled job)
#
# GPU: the evaluation runs with --cuda --decoder_use_cuda_graph. The first submission ran on
# CPU inside a GPU job and the cluster's low-utilisation watchdog cancelled it after ~3 h
# (0% GPU). Keep --cuda.
#
#   T0 checkpoints (EVIDENCE.md 12.1, on main):
#     16x16_room_v1           astral-salad-154      still-glitter-156
#     16x16_obstacles_v1_25p  divine-leaf-153       genial-armadillo-155
#
# WHAT THIS IS FOR
# ----------------
# The first Phase 1 result: does replanning mid-plan help a policy that was TRAINED open loop?
# No retraining -- the T0 actor/critic and the frozen decoder are loaded as they are, and only
# the evaluation decides when a plan is cut (generative/replanning/monitor.py). The method is
# the plan doc's Phase 1, Option A: phi = Actor.embed (T5), target g_hat from the T6 head on the
# decoder, replan when d_t = ||phi(s_t) - g_hat|| exceeds d_0 + m, with warm-up and debounce.
#
# ARMS (one job runs all ten, sequentially, same checkpoint, full test set)
# ----
#   open_loop        --replan_monitor off. Must reproduce T0's test numbers within noise
#                    (eval noise is unseeded, see closed-loop-integration.md -- so "within
#                    noise", never bit-for-bit).
#   every_k1         replan after every action: the most robust, most expensive reference.
#   embA_m{1,2}_w{0,2}_d{1,2}
#                    embedding_a with margin m = m1 or 2*m1 (m1 = this checkpoint's 1-step
#                    embedding distance, read from its T7 summary), warm-up 0 or 2,
#                    debounce 1 or 2. The plan doc's default is w2/d2 -- but plans here are
#                    ~3.3 actions, and w2/d2 can only cut plans of >= 4 actions, after action 3
#                    (T8 first run: 0.21 replans/ep against ~9 slips/ep). w0/d1 is the only
#                    setting with a real window.
# No oracle arm by default: the oracle is a diagnostic only (PHASE1_TASKS.md dev notes).
#   oracle_w0_d1     OPT-IN only (name it in the 3rd argument; not in the default 10). Cuts on
#                    the env's true slip flag. Asks whether a CORRECT detector would help at
#                    eval time (EVIDENCE.md 12.3). Not a baseline; its FA count must be 0.
#
# WHY THE CONFIGURATION IS FIXED
# ------------------------------
#   noise 0.25          T0 trained and tested at 0.25; the open-loop arm has to reproduce it.
#   1,000 test pairs    the full T0 test set. 100 pairs has an ASR floor of 0.094 and a
#                       per-arm SE of ~0.05 -- the earlier 100-pair runs were wiring checks.
#   shape/split flags   must match T0's training run, or the state dicts don't load and the
#                       test set isn't the one T0 was held out on.
# Prerequisites (already on disk for the four T0 checkpoints):
#   runs/<run>/target_head.pt          T6 (fit_target_head.py)
#   runs/<run>/bfs_check/summary.txt   T7 (bfs_check.py), for m1
#
# HOW TO READ THE RESULT
# ----------------------
# Judge on SGF and PER, not ASR (EVIDENCE.md 12.1: their seed spread is 10-100x below their
# effect; ASR's floor 0.094 is close to the whole noise headroom). Report ASR as "not degraded".
#   SGF  = "mean num decoder generations"   (lower = fewer decisions)
#   PER  = "mean agent step ratio ..."      (higher = more direct paths)
#   replans / false alarms "per finished episode" are on the same episodes as SGF.
#   false-alarm share = false alarms / replans (replans with no slip since the plan started).
#   plan length = "mean num valid actions in sequences per episode" (T10 prediction:
#   about unchanged here, since the actor is frozen).
# Always report a map's two seeds as a pair, never one (obstacles_25p seeds differ by 0.088 ASR).
# T7b found the signal near chance at detecting slips (AUC ~0.5), so the expected headline is
# "fires mostly on noise when the guards allow it to fire at all". That is a result: record it.
# The summary table at the end of the log has one row per arm (stochastic pass).

#SBATCH --partition=main
#SBATCH --time=1-00:00:00
#SBATCH --job-name=r1_eval_monitor
#SBATCH --output=sbatch/logs/r1_eval_monitor-%J.out
#SBATCH --gpus=gtx_1080:1
#SBATCH --mem=8G
#SBATCH --cpus-per-task=4

module load anaconda
source activate gps_env

# eval_checkpoint.py keeps Config's torch_deterministic=True (as the CPU arms of the first
# submission ran). On CUDA, deterministic cuBLAS then requires this, or every arm dies at its
# first matmul (job 25832196-99: RuntimeError ... CUBLAS_WORKSPACE_CONFIG).
export CUBLAS_WORKSPACE_CONFIG=:4096:8

MAP="$1"
RUN_NAME="$2"
ONLY="$3"
NOISE=0.25

if [ -z "${MAP}" ] || [ -z "${RUN_NAME}" ]; then
    echo "usage: sbatch $0 <map> <run_name>     e.g. sbatch $0 16x16_room_v1 astral-salad-154"
    exit 1
fi

RUN="runs/SimpleGrid-v0__gps_simplegrid_levels__${RUN_NAME}"
HEAD="${RUN}/target_head.pt"
SUMMARY="${RUN}/bfs_check/summary.txt"
for f in "${RUN}/actor" "${RUN}/critic" "${HEAD}" "${SUMMARY}"; do
    if [ ! -f "${f}" ]; then
        echo "ERROR: missing ${f}"
        exit 1
    fi
done

M1=$(awk '/\(m1\)/{print $7}' "${SUMMARY}")
if [ -z "${M1}" ]; then
    echo "ERROR: could not read m1 from ${SUMMARY}"
    exit 1
fi
M2=$(awk -v m="${M1}" 'BEGIN {printf "%.6f", 2 * m}')

BASE=(
    --cuda --decoder_use_cuda_graph
    --run_dir "${RUN}"
    --obstacle_map "${MAP}"
    --random_action_prob "${NOISE}"
    --initialize_decoder_from_pretrained --no-train_decoder_end_to_end
    --decoder_model_path generative/models/dense_autoencoder/gptVAE_l1_h2_e8_in10_lat16_var1_ep5000_seed42.pt
    --decoder_n_layer 1 --decoder_n_head 2 --decoder_n_embd 8
    --n_proto_plan_candidates 1
    --start_level 1 --max_level 14
    --train_dataset_size 100 --train_eval_dataset_size 100
    --val_dataset_size 100 --test_dataset_size 1000
)
EMB=(--replan_monitor embedding_a --target_head_path "${HEAD}")

declare -A ARMS
ORDER=(open_loop every_k1)
ARMS[open_loop]="--replan_monitor off"
ARMS[every_k1]="--replan_monitor every_k --replan_every_k 1"
ARMS[oracle_w0_d1]="--replan_monitor oracle_slip --replan_warmup 0 --replan_debounce 1 --replan_margin 0"   # opt-in, not in ORDER
for M in 1 2; do
    [ "${M}" = 1 ] && MV="${M1}" || MV="${M2}"
    for W in 0 2; do
        for D in 1 2; do
            NAME="embA_m${M}_w${W}_d${D}"
            ORDER+=("${NAME}")
            ARMS[${NAME}]="${EMB[*]} --replan_margin ${MV} --replan_warmup ${W} --replan_debounce ${D}"
        done
    done
done

if [ -n "${ONLY}" ]; then
    KEEP=()
    for NAME in ${ONLY//,/ }; do
        if [ -z "${ARMS[${NAME}]+x}" ]; then
            echo "ERROR: unknown arm '${NAME}'. Arms: ${ORDER[*]} oracle_w0_d1"
            exit 1
        fi
        KEEP+=("${NAME}")
    done
    ORDER=("${KEEP[@]}")
fi

echo "=== R1: map=${MAP}  run=${RUN_NAME}  noise=${NOISE}  m1=${M1}  m2=${M2}  arms=${#ORDER[@]}  commit=$(git rev-parse --short HEAD) ==="

START=$(date +%s)
for NAME in "${ORDER[@]}"; do
    echo
    echo "=== ARM ${NAME}: ${ARMS[${NAME}]} ==="
    # shellcheck disable=SC2086  -- ARMS values are deliberately word-split into flags
    poetry run python -u eval_checkpoint.py "${BASE[@]}" ${ARMS[${NAME}]}
    echo "=== END ARM ${NAME} (exit $?) ==="
done
END=$(date +%s)

# One row per arm, stochastic pass ("test dataset with critic mean ...").
echo
echo "=== R1 SUMMARY: ${MAP} ${RUN_NAME}, noise ${NOISE}, m1=${M1} (stochastic pass) ==="
LOG="sbatch/logs/r1_eval_monitor-${SLURM_JOB_ID}.out"
printf "%-16s %7s %8s %7s %8s %8s %8s %8s\n" arm ASR SGF PER plan_len replans/f FA/f slips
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
        END {printf "%-16s %7s %8s %7s %8s %8s %8s %8s\n", arm, asr, sgf, per, pl, rf, ff, sl}
    ' "${LOG}"
done

echo "WALL_CLOCK_SECONDS=$((END - START))"
echo "WALL_CLOCK_HOURS=$(awk "BEGIN {printf \"%.2f\", ($END - $START)/3600}")"

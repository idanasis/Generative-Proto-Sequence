#!/bin/bash
# R2 -- train WITH the replanning monitor on.  Phase 1, task T10 (T10c/T10e).
#
#   sbatch sbatch/r2_train_monitor.sbatch <map> <monitor>
#   sbatch sbatch/r2_train_monitor.sbatch 16x16_room_v1 oracle
#   sbatch sbatch/r2_train_monitor.sbatch 16x16_obstacles_v1_25p oracle
#   (submit each twice: two independent seeds per cell)
#
#   <monitor>   oracle     replan right after every real slip (env's true flag). DIAGNOSTIC
#                          upper bound, not a baseline (PHASE1_TASKS.md dev notes; this second
#                          use was approved 2026-12-23).
#               embedding  Option A, embedding_a, with the ONLINE target head (T10d,
#                          generative/replanning/online_head.py): trained alongside the actor,
#                          one MSE step per replay batch; z = VAE encoder mean of the plan;
#                          margin 1 = one step's distance in phi (running m1). The monitor is
#                          silent for the head's first 2,000 updates.
#
# WHAT THIS IS FOR
# ----------------
# T9 (EVIDENCE.md 12.3): no detector -- not even the oracle -- raises ASR when it is switched
# on only at TEST time on a policy trained open loop. What is left for closed loop to change
# is the POLICY. This run trains the actor/critic with the monitor cutting plans during
# training rollouts (T10a), with cut plans stored as only the actions that ran (T10b).
#
# Prediction under test (PHASE1_TASKS.md T10, recorded before any number): mean plan length
# RISES when trained with a working monitor -- without mid-plan correction long open-loop plans
# are a liability, so the T0 actor buys safety with short plans (3.15-3.33 here).
#
# WHY THE CONFIGURATION IS FIXED
# ------------------------------
# Identical to T0 (sbatch/r0_openloop_noise.sbatch -- read its header for each reason):
# frozen pretrained 1/2/8 decoder, noise 0.25, actor lr 1e-4, levels 1-14, 100 pairs,
# 1M steps, 1,000 test pairs, --no-torch_deterministic. The ONLY change is the monitor, so
# every difference from T0's numbers (EVIDENCE.md 12.1) is the monitor's.
# Guards: warm-up 0 / debounce 1 -- the only setting with a window on ~3-action plans (T8:
# w2/d2 fired 0.21/ep against ~9 slips). Margin 0 for the oracle (one slip is enough).
# The same --replan_monitor flag also applies to this run's val/train/test evals, so the
# final test numbers are "trained with, evaluated with". T10f re-tests each checkpoint with
# the monitor OFF (eval_checkpoint.py) to separate a changed policy from changed evaluation.
#
# HOW TO READ THE RESULT
# ----------------------
# Next to T0 (12.1) and T9's oracle arm (12.3), per map, two seeds as a pair:
#   plan length  "mean num valid actions in sequences per episode"  (the prediction; seed
#                spread 0.013-0.026, far finer than ASR)
#   SGF / PER    judged first (EVIDENCE.md 12.1)
#   ASR          noise floor 0.094 at 100 pairs; 1,000 test pairs -> SE ~0.016
#   replans / false alarms per finished episode (oracle: FA must be 0)
# Training curves: charts/episodic_replans (new), charts/episodic_slips.
# Runtime: replanning adds generations (T9 oracle: SGF +1.8 of ~11.5), so expect somewhat
# longer than T0's wall clock. If "best val step" is within ~10% of 1M, the run was cut short.
#
#SBATCH --partition=main
#SBATCH --time=1-00:00:00
#SBATCH --job-name=r2_train_monitor
#SBATCH --output=sbatch/logs/r2_train_monitor-%J.out
#SBATCH --gpus=gtx_1080:1
#SBATCH --mem=24G
#SBATCH --cpus-per-task=4

module load anaconda
source activate gps_env

MAP="$1"
MONITOR="$2"
NOISE=0.25
ACTOR_LR=1e-4

DECODER_CKPT="generative/models/dense_autoencoder/gptVAE_l1_h2_e8_in10_lat16_var1_ep5000_seed42.pt"

if [ -z "${MAP}" ] || [ -z "${MONITOR}" ]; then
    echo "usage: sbatch $0 <map> <oracle|embedding>    e.g. sbatch $0 16x16_room_v1 oracle"
    exit 1
fi

case "${MONITOR}" in
    oracle)
        MONITOR_FLAGS=(--replan_monitor oracle_slip --replan_warmup 0 --replan_debounce 1 --replan_margin 0)
        ;;
    embedding)
        # Online head (T10d): why online and not fitted once -- the actor trains from scratch,
        # so phi moves and a once-fitted head goes stale. Margin 1 x m1 = T9's m1 arm (the
        # only margin that fired at a useful rate with w0/d1).
        MONITOR_FLAGS=(--replan_monitor embedding_a --replan_warmup 0 --replan_debounce 1 --replan_margin 1)
        ;;
    *)
        echo "ERROR: monitor must be 'oracle' or 'embedding', got '${MONITOR}'"
        exit 1
        ;;
esac

if [ ! -f "${DECODER_CKPT}" ]; then
    echo "ERROR: decoder checkpoint not found: ${DECODER_CKPT}"
    exit 1
fi

echo "=== R2: map=${MAP}  monitor=${MONITOR} (${MONITOR_FLAGS[*]})  random_action_prob=${NOISE}  actor_lr=${ACTOR_LR}  train_pairs=100  total_steps=1000000  decoder=1L/2H/8E frozen  levels=1-14  commit=$(git rev-parse --short HEAD) ==="

START=$(date +%s)

poetry run python gps_simplegrid_levels.py \
    --cuda \
    --track \
    --no-torch_deterministic \
    --obstacle_map "${MAP}" \
    --random_action_prob "${NOISE}" \
    --train_dataset_size 100 \
    --train_eval_dataset_size 100 \
    --val_dataset_size 100 \
    --test_dataset_size 1000 \
    --initialize_decoder_from_pretrained \
    --no-train_decoder_end_to_end \
    --decoder_model_path "${DECODER_CKPT}" \
    --decoder_use_cuda_graph \
    --eval_test_dataset_during_training_freq -1 \
    --total_timesteps 1000000 \
    --total_steps_e 15000 \
    --n_proto_plan_candidates 1 \
    --min_qf_value -20.0 \
    --max_qf_value 1.0 \
    --decoder_n_layer 1 \
    --decoder_n_head 2 \
    --decoder_n_embd 8 \
    --start_level 1 \
    --max_level 14 \
    --sequence_length_weight 0.002 \
    --min_lengths_per_head 4 \
    --max_lengths_per_head 10 \
    --actor_learning_rate "${ACTOR_LR}" \
    --slurm_job_id "${SLURM_JOB_ID}" \
    "${MONITOR_FLAGS[@]}"

END=$(date +%s)
echo "WALL_CLOCK_SECONDS=$((END - START))"
echo "WALL_CLOCK_HOURS=$(awk "BEGIN {printf \"%.2f\", ($END - $START)/3600}")"

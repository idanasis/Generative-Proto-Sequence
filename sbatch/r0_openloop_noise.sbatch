#!/bin/bash
# R0 -- open-loop reference runs under action noise.  Phase 1, task T0.
#
#   sbatch sbatch/r0_openloop_noise.sbatch <map> <random_action_prob>
#   sbatch sbatch/r0_openloop_noise.sbatch 16x16_room_v1 0.25
#
# WHAT THIS IS FOR
# ----------------
# The baseline every Phase 1 number is measured against, and the checkpoints the end-state
# monitor is evaluated on (T9). "Open loop" = the agent commits to a generated sequence and
# executes it in full, which is what GPS does today. The monitor will be allowed to cut a
# plan short; this is what it has to beat.
#
# Noise is the point. With deterministic dynamics the agent ends up exactly where its plan
# said it would, so an end-state monitor has nothing to detect. `random_action_prob` replaces
# each action with a uniformly random one with that probability, which is the paper's own
# "random actions" setup (sec. 5.3, Appendix C.2).
#
# WHY THE CONFIGURATION IS FIXED
# ------------------------------
# Everything below is pinned because it was settled by the baseline comparison, and varying
# it here would confound the noise result. See CLAUDE.md and EVIDENCE.md 11.
#
#   frozen pretrained decoder   end-to-end training pins plan length to EXACTLY 3.000 on
#                               every map and every state (4 architecture levers failed to
#                               unpin it). A pretrained decoder emits 3.35-3.47 and varies.
#                               Adaptive replanning is not measurable from the e2e config.
#                               EVIDENCE.md 11.3, 11.9.
#   1 layer / 2 heads / 8 embd  1,192 params. The historical 2/4/32 is 26,688 -- 10.8x the
#                               MLP it replaces -- and overfits. EVIDENCE.md 11.1.
#   actor_learning_rate 1e-4    NOT 1e-3. Two reasons. (a) The 1e-3 result (0.198 -> 0.836)
#                               is confined to the paper's regime -- frozen, room_v1, levels
#                               20-30, 1.5M. At levels 1-14 it REVERSES: jobs 25665098-101
#                               put the MLP at 0.636 -> 0.327 and 0.399 -> 0.277 with the GPT
#                               unmoved. (b) More decisive: the noise-0 cells listed below,
#                               which this is measured against, were run at 1e-4. Using 1e-3
#                               would confound the cost of noise with the cost of the
#                               learning rate. EVIDENCE.md 11.10.
#   levels 1-14, 100 pairs      matches RESULTS.md Table 8, so the noise-0 cells there are
#   1M steps                    directly comparable.
#
# ** THE lr QUESTION IS SETTLED FOR THIS CELL (2026-12-19). ** It was open when this script
# was written. Four runs at levels 1-14 closed it: 1e-3 hurts the MLP and does nothing for
# the GPT. Pass a 3rd argument only to run a deliberate different-lr arm, and record that
# you did -- the default is what the reference cells used.
#
# HOW TO READ THE RESULT
# ----------------------
# Record test ASR / SGF / PER in EVIDENCE.md 12.1, and note the checkpoint directory
# (runs/<run_name>/) -- T9 loads these.
#
# The number that decides whether Phase 1 can show anything is HOW MUCH THE NOISE COSTS.
# Frozen 1/2/8 at noise 0, lr 1e-4, levels 1-14, 100 pairs:
#
#     16x16_room_v1          0.827 / 0.792   (jobs 24545029, 24659562)
#     16x16_obstacles_v1_25p 0.715           (job 24659564)
#
# If noise costs less than ~0.03 ASR, there is no headroom for a replanning mechanism to
# recover and the noise level is too low -- raise it and re-run. For calibration, the paper
# at 25% random actions reports 16x16_rooms falling 0.91 -> 0.32 and 16x16_obstacles_25%
# 0.48 -> 0.16 (Appendix C.2, Table 6) -- but at ITS level range of 20-30, not our 1-14, so
# expect a smaller drop here. 0.16 would be too low to measure anything; aim for a baseline
# somewhere around 0.4-0.6.
#
# TWO SEEDS PER CELL. j1-family runs hardcode --no-torch_deterministic, so submitting this
# twice with identical arguments gives two independent samples. The noise floor at 100 pairs
# is 0.094 (EVIDENCE.md 11.5) -- a one-seed noise result means nothing.
#
#SBATCH --partition=main
#SBATCH --time=1-00:00:00
#SBATCH --job-name=r0_openloop
#SBATCH --output=sbatch/logs/r0_openloop-%J.out
#SBATCH --gpus=gtx_1080:1
#SBATCH --mem=24G
#SBATCH --cpus-per-task=4

module load anaconda
source activate gps_env

MAP="$1"
NOISE="$2"
# 3rd arg: override the learning rate. The 1e-4 default matches the noise-0 reference cells.
ACTOR_LR="${3:-1e-4}"

DECODER_CKPT="generative/models/dense_autoencoder/gptVAE_l1_h2_e8_in10_lat16_var1_ep5000_seed42.pt"

if [ -z "${MAP}" ] || [ -z "${NOISE}" ]; then
    echo "ERROR: pass the map and the noise level, e.g."
    echo "  sbatch $0 16x16_room_v1 0.25"
    exit 1
fi

if [ ! -f "${DECODER_CKPT}" ]; then
    echo "ERROR: decoder checkpoint not found: ${DECODER_CKPT}"
    echo "       Pretrain it first (8 min, CPU, no GPU slot):"
    echo "         sbatch sbatch/p1_pretrain_decoder.sbatch 5000 1 2 8"
    exit 1
fi

echo "=== R0: map=${MAP}  random_action_prob=${NOISE}  actor_lr=${ACTOR_LR}  train_pairs=100  total_steps=1000000  decoder=1L/2H/8E  pretrained=${DECODER_CKPT}  freeze=1  levels=1-14 ==="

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
    --slurm_job_id "${SLURM_JOB_ID}"

END=$(date +%s)
echo "WALL_CLOCK_SECONDS=$((END - START))"
echo "WALL_CLOCK_HOURS=$(awk "BEGIN {printf \"%.2f\", ($END - $START)/3600}")"

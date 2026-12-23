#!/bin/bash
# R_FLAGOFF -- "flags off = identical to main", checked on ONE node. Phase 1 setup.
#
#   sbatch sbatch/r_flagoff_check.sbatch <dir_A> <dir_B> [extra flags for B...]
#
#   Same-code repeatability (does a seeded run repeat at all?):
#     sbatch sbatch/r_flagoff_check.sbatch ~/gps-ref ~/gps-ref
#   A Phase 1 change with its flags off, against the untouched base:
#     sbatch sbatch/r_flagoff_check.sbatch ~/gps-ref ~/Generative-Proto-Sequence
#
# WHY ONE JOB
# -----------
# Two identical seeded CPU runs on different node types (ise-cpu-intl-15 vs ise-cpu256-31,
# jobs 25668855/56) matched through exploration and split at global_step 1346 -- a few
# hundred steps after learning starts (1000). Seeding of the env, dataset and exploration is
# therefore fine; the learning path differs. Prime suspect: floating-point differences
# between CPU types, compounding through gradient updates. Running A and B back to back in
# one job puts both on the same hardware, so a difference can only come from the code.
#
# <dir_A> is normally a git worktree at 11f00f7 (this branch's base = main's Python):
#     git worktree add ~/gps-ref 11f00f7
#
# HOW TO READ IT
# --------------
# The job ends with either "IDENTICAL" or the first differing training/eval lines.
#   A == A identical    -> seeded runs repeat on one node; the hardware explains 25668855/56.
#   A == A different    -> an unseeded random source in the learning path -- a real bug,
#                          fix before trusting any flag-off check.
#   A vs B identical    -> the change is invisible with its flags off. The check passes.
#   A vs B different    -> the change leaks into the flags-off path. Look at the first line.
#
# NOISE IS 0, deliberately. eval_model builds a fresh env per evaluation and resets it with
# no seed (gps_simplegrid_levels.py:519, :535), so under random_action_prob > 0 every eval
# draws unseeded noise -- and the eval's sampled decoding then leaves the global torch RNG in
# a run-dependent state, so training diverges from the first eval on. Measured: same code,
# same node (job 25677278), split at global_step 5019, right after the step-5000 val eval.
# At noise 0 the env never draws, so the run is reproducible on one node. Noise paths are
# covered by their own checks (T1's slip-rate check), not by this one.
#
# Config: room_v1, random_action_prob 0, frozen pretrained 1/2/8,
# actor_lr 1e-3, seed 123, deterministic, 20/20/20/50 pairs, 12k steps (3k exploration).
# Short on purpose; it covers training rollouts, both buffer writes, val evals and the final
# test eval (where the cycle stop runs). CPU only, no GPU slot.

#SBATCH --partition=main
#SBATCH --time=0-12:00:00
#SBATCH --job-name=r_flagoff
#SBATCH --output=sbatch/logs/r_flagoff-%J.out
#SBATCH --mem=24G
#SBATCH --cpus-per-task=4

module load anaconda
source activate gps_env

DIR_A="$1"
DIR_B="$2"
shift 2 || true
EXTRA_B=("$@")

if [ -z "${DIR_A}" ] || [ -z "${DIR_B}" ]; then
    echo "usage: sbatch $0 <dir_A> <dir_B> [extra flags for B...]"
    exit 1
fi

# The decoder checkpoint is untracked, so read it from the main clone in both runs.
CKPT="${HOME}/Generative-Proto-Sequence/generative/models/dense_autoencoder/gptVAE_l1_h2_e8_in10_lat16_var1_ep5000_seed42.pt"
OUT="${HOME}/Generative-Proto-Sequence/sbatch/logs/r_flagoff-${SLURM_JOB_ID}"

ARGS=(
    --seed 123 --torch_deterministic
    --obstacle_map 16x16_room_v1 --random_action_prob 0
    --initialize_decoder_from_pretrained --no-train_decoder_end_to_end
    --decoder_model_path "${CKPT}"
    --decoder_n_layer 1 --decoder_n_head 2 --decoder_n_embd 8
    --actor_learning_rate 1e-3 --start_level 1 --max_level 14
    --sequence_length_weight 0.002 --min_lengths_per_head 4 --max_lengths_per_head 10
    --n_proto_plan_candidates 1 --min_qf_value -20.0 --max_qf_value 1.0
    --train_dataset_size 20 --train_eval_dataset_size 20
    --val_dataset_size 20 --test_dataset_size 50
    --total_timesteps 12000 --total_steps_e 3000
    --eval_test_dataset_during_training_freq -1
)

echo "=== R_FLAGOFF: node=$(hostname)  A=${DIR_A} ($(git -C "${DIR_A}" rev-parse --short HEAD))  B=${DIR_B} ($(git -C "${DIR_B}" rev-parse --short HEAD))  extra_B=${EXTRA_B[*]} ==="
grep -m1 "model name" /proc/cpuinfo

(cd "${DIR_A}" && python gps_simplegrid_levels.py "${ARGS[@]}") > "${OUT}-A.log" 2>&1
(cd "${DIR_B}" && python gps_simplegrid_levels.py "${ARGS[@]}" "${EXTRA_B[@]}") > "${OUT}-B.log" 2>&1

# Compare what the run reports, not how long it took or what the run was named.
# Timing lines ("average inference time per decision (successful episodes only): ... seconds")
# also match "success" and differ on every run -- job 25788465 was flagged DIFFERENT on them
# alone. Drop anything that reports time.
norm() {
    grep -E "^global_step|successful=|success|reward" "$1" \
        | grep -viE "time|seconds" \
        | sed -E 's#runs/[^ ]+#runs/X#g'
}
norm "${OUT}-A.log" > "${OUT}-A.cmp"
norm "${OUT}-B.log" > "${OUT}-B.cmp"
echo "compared lines: A=$(wc -l < "${OUT}-A.cmp")  B=$(wc -l < "${OUT}-B.cmp")"
if cmp -s "${OUT}-A.cmp" "${OUT}-B.cmp" && [ -s "${OUT}-A.cmp" ]; then
    echo "IDENTICAL"
else
    echo "DIFFERENT -- first differing lines:"
    diff "${OUT}-A.cmp" "${OUT}-B.cmp" | head -n 6
fi
tail -n 3 "${OUT}-A.log" "${OUT}-B.log"

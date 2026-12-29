#!/bin/bash
# R3 on the CPU partition: the same evaluation as r3_eval_trained.sbatch (same arguments, same
# log name, same summary table), without taking one of the 2 per-user GPU slots that the T10
# training runs need. Slower per arm (T9's CPU arms: roughly 20 min each at 1,000 pairs).
#
#   sbatch sbatch/r3_eval_trained_cpu.sbatch <map> <run_name> <oracle|embedding> [arms]
#
# The #SBATCH lines inside r3_eval_trained.sbatch are ignored here (it runs as a plain bash
# script); r3 sees that no GPU was allocated and drops --cuda.
#
#SBATCH --partition=cpu
#SBATCH --time=0-12:00:00
#SBATCH --job-name=r3_eval_trained
#SBATCH --output=sbatch/logs/r3_eval_trained-%J.out
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4

exec bash sbatch/r3_eval_trained.sbatch "$@"

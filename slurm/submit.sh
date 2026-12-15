#!/bin/bash
# Submit the pipeline as a dependency chain, from the project directory on the cluster login node:
#
#   bash slurm/submit.sh                    # prepare -> e0 -> smoke
#   bash slurm/submit.sh --with-baselines   # ... -> full baselines (several GPU-hours)
#
# Each job starts only if the previous one succeeded (afterok); if E0 fails, nothing
# after it runs. GPU=<type> (as listed by `sinfo -o "%P %G"`) requests a GPU type; the default
# is any GPU in the partition. PARTITION=<name> overrides the default partition (general);
# ACCOUNT=<charge account> adds -A if your allocation needs one.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs

PARTITION="${PARTITION:-general}"
extra=()
[ -n "${ACCOUNT:-}" ] && extra+=(-A "$ACCOUNT")
gpu=(--gres="gpu:${GPU:+${GPU}:}1")
extra+=(-p "$PARTITION")

j1=$(sbatch --parsable "${extra[@]}" slurm/prepare.sbatch)
j2=$(sbatch --parsable "${extra[@]}" "${gpu[@]}" --dependency=afterok:"$j1" slurm/e0.sbatch)
j3=$(sbatch --parsable "${extra[@]}" "${gpu[@]}" --dependency=afterok:"$j2" slurm/smoke.sbatch)
echo "prepare $j1 -> e0 $j2 -> smoke $j3"
if [ "${1:-}" = "--with-baselines" ]; then
    j4=$(sbatch --parsable "${extra[@]}" "${gpu[@]}" --dependency=afterok:"$j3" slurm/baselines.sbatch)
    echo "-> baselines $j4"
fi
echo "watch: squeue -u \$USER ; logs in logs/, results in results/"

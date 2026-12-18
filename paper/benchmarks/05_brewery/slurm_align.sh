#!/bin/bash
#SBATCH --job-name=brewery_aln
#SBATCH --array=1-75%25
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=7-00:00:00
# Realign one (reference, library) line of align_jobs.tsv (task i = i-th non-comment line) with
# align_one.sh: whole libraries to hs37d5, hg38 and t2tv2 for the full-depth brewery calls and
# the brewery-trained baselines. Submit from paper/benchmarks/05_brewery with the environment of
# paper/env.example.sh exported (and $BAM_MAP for the placeholder BAMs); see submit.sh.
# Skips a job whose output already exists. Add --output, partition and account options as
# your cluster needs.
set -euo pipefail
HERE=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
IFS=$'\t' read -r ref lib bam nreads ss < <(grep -v '^#' "$HERE/align_jobs.tsv" \
  | "${PY:-python3}" "$HERE/../render_spec.py" /dev/stdin | sed -n "${SLURM_ARRAY_TASK_ID}p")
echo "$(date) task $SLURM_ARRAY_TASK_ID: $ref $lib ($nreads reads)"
exec "$HERE/align_one.sh" "$ref" "$lib" "$bam" "$ss" "${SLURM_CPUS_PER_TASK:-16}"

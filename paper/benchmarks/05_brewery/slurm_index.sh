#!/bin/bash
#SBATCH --job-name=brewery_index
#SBATCH --array=1-3
#SBATCH --cpus-per-task=1
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
# Build the brewery index of one reference (1 = hs37d5, 2 = hg38 no-alt, 3 = T2T v2) with
# setup_brewery.sh. Submit from paper/benchmarks/05_brewery with the environment of
# paper/env.example.sh exported (sbatch passes it on); see submit.sh. Add --output, partition
# and account options as your cluster needs.
set -euo pipefail
HERE=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
REFS=(hs37d5 hg38 t2tv2)
exec "$HERE/setup_brewery.sh" index "${REFS[$((SLURM_ARRAY_TASK_ID-1))]}"

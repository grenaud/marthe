#!/bin/bash
# Submit the three index jobs, then the 75 whole-library alignment jobs once all indexes are
# built. Run from anywhere after sourcing your copy of paper/env.example.sh (the environment is
# exported to the jobs). Add your partition/account to the sbatch lines if your cluster needs them.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$HERE"
idx=$(sbatch --parsable --export=ALL slurm_index.sh)
aln=$(sbatch --parsable --export=ALL --dependency=afterok:$idx slurm_align.sh)
echo "index array: $idx   alignment array: $aln"

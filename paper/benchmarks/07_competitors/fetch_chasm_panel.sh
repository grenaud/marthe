#!/bin/bash
# The empirical count table of ChASM (external panel, protocol "dsLibrary UDG half 2015"), from
# the repository of Rohrlach et al. (https://github.com/BenRohrlach/ChASM_RAnalyses), at the
# commit used in the paper. bench/common.py reads
#   ${MARTHE_PROJECT}/third_party/ChASM_RAnalyses/ChASM_empirical.tsv
#
#   fetch_chasm_panel.sh
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/../common.sh"
COMMIT=59fcbd6c5900359da3a09253879bd043a23afa08
D=$MARTHE_PROJECT/third_party/ChASM_RAnalyses
mkdir -p "$(dirname "$D")"
[ -d "$D/.git" ] || git clone https://github.com/BenRohrlach/ChASM_RAnalyses "$D"
cd "$D" && git checkout -q "$COMMIT"
ls -la "$D/ChASM_empirical.tsv"

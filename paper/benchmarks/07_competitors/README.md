# Competing methods

The benchmark compares marthe with ChASM, KaryoRxRy, Rx and Ry on identical read draws. The
harness runs them itself (`bench/methods.py`); this folder only sets up what it needs.

| method | implementation used by the harness | setup |
|---|---|---|
| ChASM (cohort and external panel, `ChASM`, `ChASM_ext`) | the R package RChASM 1.0.1 (CRAN), called by `bench/chasm.py` through `bench/chasm_runner.R` | `Rscript install_chasm.R` (R library `$BENCH_R_LIBS`); `fetch_chasm_panel.sh` (the external panel `ChASM_empirical.tsv` of the ChASM analyses repository) |
| KaryoRxRy, Rx, Ry | Python re-implementations of the original decision rules in `bench/competitors/rxry.py` (Anastasiadou et al. 2024; Mittnik et al. 2016; Skoglund et al. 2013) | none; `bench/competitors/verify_equiv.sh` checks them against the original scripts if those are placed in `$MARTHE_PROJECT/third_party/{karyorxry,mittnik_rx,skoglund_ry}` |

`KaryoRxRy_cal` (full_v1 only) is KaryoRxRy with its windows and R21 cut rescaled to each
dataset's euploids (see `bench/README.md`).
ChASM's cohort design needs several libraries per karyotype and is therefore run only in
full_v1; the downsampled empirical samples (realds, present-day cell lines) use the external
panel only.

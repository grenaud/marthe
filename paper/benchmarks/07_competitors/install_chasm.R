# Install RChASM (CRAN; version 1.0.1 in the paper) and its dependencies into the R library that
# bench/chasm.py uses: $BENCH_R_LIBS, default $MARTHE_PROJECT/third_party/Rlib (see
# paper/env.example.sh). Deriv is installed as version 4.2.0 from the CRAN archive (in the paper's
# R installation the current CRAN Deriv was reported "not available", which blocked RChASM).
# One build thread.
#
#   Rscript install_chasm.R
lib <- Sys.getenv("BENCH_R_LIBS")
if (lib == "") {
  proj <- Sys.getenv("MARTHE_PROJECT")
  if (proj == "") stop("set BENCH_R_LIBS or MARTHE_PROJECT (paper/env.example.sh)")
  lib <- file.path(proj, "third_party", "Rlib")
}
dir.create(lib, recursive = TRUE, showWarnings = FALSE)
.libPaths(c(lib, .libPaths()))
options(repos = c(CRAN = "https://cloud.r-project.org"), Ncpus = 1)
Sys.setenv(MAKEFLAGS = "-j1")
install.packages("https://cran.r-project.org/src/contrib/Archive/Deriv/Deriv_4.2.0.tar.gz",
                 repos = NULL, type = "source", lib = lib)
install.packages(c("RChASM", "extraDistr"), lib = lib,
                 dependencies = c("Depends", "Imports", "LinkingTo"))
print(requireNamespace("RChASM"))
print(packageVersion("RChASM", lib.loc = lib))

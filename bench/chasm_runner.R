# ChASM cohort runner for the marthe benchmark.
#
#   Rscript chasm_runner.R IN.tsv OUT.tsv
#
# IN.tsv: one row per (run, sample) with columns run, fit_min_reads, sample, protocol,
#         chr1..chr22, X, Y (counts as produced by CHASM_input.sh).
# For every run id, RChASM::runChASM() is called on that run's rows (the cohort) with
# min_reads = fit_min_reads (Dirichlet-estimation filter), max_reads = 1e9,
# p_contamination = 0.01 (default), minSamplesPerProtocol = 30 (default), show_plot = FALSE.
# OUT.tsv: one row per (run, sample): the columns of runChASM()$karyotypes (sample, protocol,
# unusual, flags, autosomal_call, sca_call, C_call, autosomal_total, sca_total,
# automsomal_maxP (sic), sca_maxP) + the posteriors of every class (Posterior_N/13/18/21 from
# karyotypes.auto; Posterior_XX/XY/XXY/X/XXX/XYY, Posterior_cont, Gamma from karyotypes.sca)
# + run, error (NA, or the message when runChASM failed for that run).
lib <- Sys.getenv("BENCH_R_LIBS", "")
if (nzchar(lib)) .libPaths(c(lib, .libPaths()))
suppressMessages({
  library(RChASM)
  library(readr)
  library(dplyr)
})
pdf(NULL)
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2) stop("usage: chasm_runner.R IN.tsv OUT.tsv")
d <- readr::read_tsv(args[1], show_col_types = FALSE,
                     col_types = readr::cols(run = "c", sample = "c", protocol = "c",
                                             .default = "d"))
cnt_cols <- c(paste0("chr", 1:22), "X", "Y")
out <- list()
for (rid in unique(d$run)) {
  x <- d[d$run == rid, ]
  mr <- as.integer(x$fit_min_reads[1])
  inp <- x %>% dplyr::select(sample, protocol, dplyr::all_of(cnt_cols))
  res <- tryCatch({
    r <- suppressWarnings(suppressMessages(
      runChASM(inp, min_reads = mr, max_reads = max(1e9, mr), show_plot = FALSE)))
    k <- r$karyotypes
    a <- r$karyotypes.auto %>%
      dplyr::select(sample, Posterior_N, Posterior_13, Posterior_18, Posterior_21)
    s <- r$karyotypes.sca %>%
      dplyr::select(sample, Posterior_XX, Posterior_XY, Posterior_XXY, Posterior_X,
                    Posterior_XXX, Posterior_XYY, Posterior_cont, Gamma)
    k %>% dplyr::left_join(a, by = "sample") %>% dplyr::left_join(s, by = "sample") %>%
      dplyr::mutate(run = rid, error = NA_character_) %>% as.data.frame()
  }, error = function(e) {
    data.frame(run = rid, sample = x$sample,
               error = gsub("[\t\n]", " ", conditionMessage(e)), stringsAsFactors = FALSE)
  })
  out[[length(out) + 1]] <- res
}
all <- dplyr::bind_rows(out)
readr::write_tsv(all, args[2], na = "NA")

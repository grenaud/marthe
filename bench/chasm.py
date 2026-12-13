"""ChASM (RChASM) cohort runs for the benchmark.

ChASM is cohort-based: the Dirichlet parameters are estimated from the cohort it is run on
(per protocol), then every sample of the cohort is called.  Two designs (run_bench.py):

* ``cohort`` (per dataset and depth N): a panel of euploid replicates of the same dataset /
  protocol (``panel_per_sex`` XX + ``panel_per_sex`` XY draws, default 50 + 50) is run alone
  (run 0: the euploid panel draws are evaluated there) and then with the test draws added in
  batches of ``batch`` (default 10, i.e. <= ~10 % aneuploid per run).  The estimation filter
  min_reads is ChASM's 6e4 when the median panel total reaches it, else half the median panel
  total (ChASM refuses to estimate below its min_reads; the value is recorded as a flag).
* ``external``: the shotgun rows of ChASM_empirical.tsv (GRCh37; optionally one protocol) are
  the panel, the test draws are added in batches with the panel's protocol label, min_reads
  6e4 (default): records a panel/protocol mismatch (flag ``external_panel``).

Every sample's call is the raw MAP call of both analyses (autosomal x sex-chromosomal);
``confident`` = both maxP >= 0.95 (summary_calls' minPosterior); total < 6e4 (summary_calls'
minTotal) and ChASM's ``unusual`` / contamination diagnostics are flags.
"""
import csv
import os
import subprocess

import numpy as np

import common as C

RUNNER = os.path.join(C.BENCH, "chasm_runner.R")
COLS = ["chr%d" % i for i in range(1, 23)] + ["X", "Y"]
DEFAULT_MIN_READS = 60000


def fit_min_reads(panel_totals):
    """Estimation filter for a cohort whose panel draws have these ChASM totals."""
    med = float(np.median(panel_totals)) if len(panel_totals) else 0.0
    if med >= DEFAULT_MIN_READS:
        return DEFAULT_MIN_READS
    return max(1, int(0.5 * med))


def load_external_panel(protocol=None, path=C.CHASM_EMPIRICAL):
    """[(sample, counts24)] of the shotgun rows of ChASM_empirical.tsv (one protocol if given)."""
    out = []
    with open(path) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r["source"] != "shotgun" or (protocol and r["protocol"] != protocol):
                continue
            out.append(("ext:" + r["sample"], np.array([int(float(r[c])) for c in COLS])))
    if not out:
        raise ValueError("no shotgun rows%s in %s" % (" for protocol %r" % protocol if protocol else "", path))
    return out


def r_env(tmpdir, r_libs=C.R_LIBS):
    """Environment of an Rscript call: RChASM library, one thread, R's session temporary
    directory (tempdir(), from TMPDIR) under ``tmpdir`` -- never /tmp -- and HOME / XDG / R user
    directories under ``tmpdir``/home, so that R writes nothing into the user's home (created
    here).  The user's ~/.Renviron and ~/.Rprofile are not read (R_ENVIRON_USER,
    R_PROFILE_USER = /dev/null)."""
    tmpdir = os.path.abspath(tmpdir)
    home = os.path.join(tmpdir, "home")       # R never writes into the user's home
    for d in (tmpdir, home, os.path.join(home, ".cache"), os.path.join(home, ".config")):
        os.makedirs(d, exist_ok=True)
    return dict(os.environ, BENCH_R_LIBS=r_libs, R_LIBS_USER=r_libs, OMP_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", TMPDIR=tmpdir, TMP=tmpdir,
                TEMP=tmpdir, HOME=home, XDG_CACHE_HOME=os.path.join(home, ".cache"),
                XDG_CONFIG_HOME=os.path.join(home, ".config"),
                XDG_DATA_HOME=os.path.join(home, ".local", "share"),
                R_USER_CACHE_DIR=os.path.join(home, ".cache"),
                R_USER_CONFIG_DIR=os.path.join(home, ".config"),
                R_USER_DATA_DIR=os.path.join(home, ".local", "share"), R_HISTFILE=os.devnull,
                R_ENVIRON_USER=os.devnull, R_PROFILE_USER=os.devnull)


def run_cohorts(runs, workdir, rscript=C.RSCRIPT, r_libs=C.R_LIBS):
    """runs: list of dict(run=id, fit_min_reads=int, rows=[(sample, protocol, counts24)]).
    One Rscript call for all runs.  Returns {(run, sample): {column: string}}."""
    workdir = os.path.abspath(workdir)        # R runs with cwd=workdir: relative paths break
    os.makedirs(workdir, exist_ok=True)
    inp, out = os.path.join(workdir, "chasm_in.tsv"), os.path.join(workdir, "chasm_out.tsv")
    with open(inp, "w") as fh:
        fh.write("\t".join(["run", "fit_min_reads", "sample", "protocol"] + COLS) + "\n")
        for r in runs:
            for s, p, c in r["rows"]:
                fh.write("\t".join([str(r["run"]), str(int(r["fit_min_reads"])), s, p]
                                   + [str(int(v)) for v in c]) + "\n")
    env = r_env(os.path.join(workdir, "rtmp"), r_libs)
    p = subprocess.run([rscript, RUNNER, inp, out], cwd=workdir, env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    if p.returncode != 0:
        raise RuntimeError("chasm_runner.R failed (%d): %s" % (p.returncode, p.stderr[-2000:]))
    res = {}
    with open(out) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            res[(r["run"], r["sample"])] = r
    return res

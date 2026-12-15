#!/home/ctools/bin/python3
"""Evidence sidecar (the marthe_evid format of run_bench.py) for saved counts of real libraries.

    evid_cli.py --bundle BUNDLE -o OUT.evid.npz [--baseline FILE | --no-baseline | --baseline-dir DIR]
                [--truth SAMPLE=LABEL ...] [--dataset NAME] [-- CALL_OPTIONS ...] COUNTS [COUNTS ...]

COUNTS: files written by ``marthe.py call --save-counts`` (*.counts.npz) with this bundle.  Each
library goes through the code path of ``marthe.py call --from-counts`` (marthe.setup_model with
the call options, marthe.infer_counts, as the benchmark's marthe adapter: methods.Marthe), with
the evidence split of the inference.  The call options start with the legacy prior options
(marthe.LEGACY_PRIOR_ARGS, as method marthe_evid): the sidecar holds the inference under the
reference policy D of rescore.py (with the priors of this code: since 2026-12-15 an M/F
condition at incidence x P(sex)), not under the current CLI default prior (SX10_wnoY1,1,0.3,0);
sidecars made before that fix stay valid for rescore.py, which rebuilds every prior with the
current code and incidences (its --incidences); the sidecar can then be re-scored with
``rescore.py --real OUT.evid.npz`` (SAFETY (b) of the criterion) or as a normal EVID input.
Draw identifiers: dataset (--dataset, default 'real'), source = case = the sample name stored
in the counts file, N = its fragments, rep = 0, seed = 0, truth = --truth label (harness labels,
e.g. XY, XX+T21) or NA.  --baseline / --no-baseline: as for call (default: the bundle's
<bundle>.baseline.npz if it exists).  --baseline-dir DIR: every library with its own baseline
DIR/<sample>.baseline.npz (e.g. leave-one-out baselines learned without that library: the
bundle's default baseline was learned on the real libraries themselves, which makes their
euploid check, SAFETY (b), optimistic).  Further call options (e.g. --no-screen, --sex-prior equal)
follow ``--``.  The sidecar also holds every karyotype's lowest / highest X and Y copy number
over the model bins (cond_X_lo, cond_X_hi, cond_Y_lo, cond_Y_hi; from the dosage matrix), which
rescore.py uses for 'has a Y' (wnoY policies) and the X aneuploidies (SX policies).  Truncated-read tables missing next to the bundle are computed and written there
(or into --cache).
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402,F401  (sys.path for marthe / marthelib)
import methods as Me  # noqa: E402
import run_bench as RB  # noqa: E402


def evidence_records(m, paths, extra_args, truths, dataset="real", baseline_dir=None):
    """(records for run_bench.write_evidence, condition table) of saved counts files through
    the marthe adapter ``m`` (methods.Marthe) with call options ``extra_args`` (plus
    ``--baseline <baseline_dir>/<sample>.baseline.npz`` per library with ``baseline_dir``)."""
    from marthelib import fragments
    recs = []
    for path in paths:
        sc, meta = fragments.load_counts(path, m.bundle)
        name = meta["sample"]
        if sc.trunc_R is not None and np.any(sc.strata >= m.bundle.n_complete):
            m.prepare_truncated(sc.trunc_R)
        truth = truths.get(name)
        args = tuple(extra_args)
        if baseline_dir:
            bl = os.path.join(baseline_dir, name + ".baseline.npz")
            if not os.path.exists(bl):
                raise SystemExit("evid_cli.py: no baseline %s for sample %s" % (bl, name))
            args += ("--baseline", bl)
        res = m.run_counts(sc, truth, args, method="marthe_evid", evidence=True)
        ev = res.pop("_evidence", None)
        base = dict(dataset=dataset, source=name, transform="identity", gc="none", case=name,
                    truth=truth or "NA", N=int(sc.N), rep=0, seed=0, n_pool=None)
        recs.append(RB.evid_record(RB.finish_row(base, res, truth or "NA"), ev))
    table = dict(m.condition_table(tuple(extra_args)))
    table.update(sex_copy_table(m.setup_for(tuple(extra_args))[1]))
    return recs, table


def sex_copy_table(S):
    """Per karyotype, the lowest and highest copy number of X and of Y over the model's bins
    of that chromosome (from the dosage matrix S.D: copies = 2 x dosage): cond_X_lo, cond_X_hi,
    cond_Y_lo, cond_Y_hi (rescore.py: 'has a Y' = cond_Y_hi > 0; X aneuploidies).  -1 when the
    model has no bin of that chromosome."""
    chrom = np.asarray(S.bins["chrom"]).astype(str)
    D = np.asarray(S.D)
    out = {}
    for c in ("X", "Y"):
        on = chrom == c
        cop = np.rint(2.0 * D[:, on]).astype(np.int64)
        out["cond_%s_lo" % c] = cop.min(axis=1) if on.any() else np.full(D.shape[0], -1)
        out["cond_%s_hi" % c] = cop.max(axis=1) if on.any() else np.full(D.shape[0], -1)
    return out


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("counts", nargs="+", help="saved counts files (*.counts.npz)")
    ap.add_argument("--bundle", required=True)
    ap.add_argument("-o", "--out", required=True, help="sidecar path (*.evid.npz)")
    ap.add_argument("--ref", default=None)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--config", default=None)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--baseline", default=None)
    g.add_argument("--no-baseline", action="store_true")
    g.add_argument("--baseline-dir", default=None, metavar="DIR",
                   help="per library DIR/<sample>.baseline.npz (e.g. leave-one-out baselines)")
    ap.add_argument("--truth", action="append", default=[], metavar="SAMPLE=LABEL")
    ap.add_argument("--dataset", default="real")
    a = ap.parse_args(argv)
    if not a.out.endswith(".evid.npz"):
        ap.error("-o must end with .evid.npz")
    truths = {}
    for t in a.truth:
        k, _, v = t.partition("=")
        if not k or not v:
            ap.error("--truth %r: expected SAMPLE=LABEL" % t)
        truths[k] = v
    call_args = RB.legacy_prior_args() + list(extra)
    if a.no_baseline:
        call_args.append("--no-baseline")
    elif a.baseline:
        call_args += ["--baseline", a.baseline]
    m = Me.Marthe(a.bundle, a.ref, a.cache, call_args, a.config)
    recs, table = evidence_records(m, a.counts, call_args, truths, a.dataset, a.baseline_dir)
    d = os.path.dirname(os.path.abspath(a.out))
    os.makedirs(d, exist_ok=True)
    RB.write_evidence(a.out, recs, table, call_args + (["--baseline-dir", a.baseline_dir]
                                                      if a.baseline_dir else []))
    for r in recs:
        row = r["row"]
        print("%s\t%s\t%s\t%.4g\tN=%d\t%s" % (row["source"], row["call"], row["raw_call"],
                                             row["posterior_of_call"], row["N"], r["status"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())

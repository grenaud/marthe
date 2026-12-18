#!/usr/bin/env python3
"""A bench.tsv whose marthe rows are re-scored from the evidence sidecars under the corrected
priors (prior fix of 2026-12-15), the other methods' rows unchanged.

    bench_priorfix.py BENCH_TSV EVID [EVID ...] -o OUT_BENCH_TSV [--policy S1_weq]
                      [--replace marthe marthe_evid ...] [--as marthe] [--drop marthe_nobl ...]

The manuscript analysis (paper/analysis/analysis.py competitor_rows) reads the marthe
rows of a full benchmark's bench.tsv as "marthe (legacy prior)" at N >= 1e3: the bwa full_v1
'marthe' rows and the brewery full 'marthe_evid' rows (relabeled 'marthe' by
paper/analysis/prepare_inputs.py).  Both were inferred under the PRE-FIX legacy prior,
so they are replaced here by the re-scoring of the same draws (bench/rescore.py rescore_sidecar,
policy --policy, default the legacy policy S1_weq with the corrected priors and the current
config's incidences), matched on (dataset, case, N, rep), and relabeled --as (default: keep each
row's method).  Every replaced row must have a re-scored draw (and the re-scored draws must all
be used), else the script fails.  --drop: methods left out (default marthe_nobl,
marthe_noscreen: pre-fix inferences that cannot be re-scored; the analysis does not use them).
--partial (smoke tests only): rows of the replaced methods without a re-scored draw are dropped
instead of failing.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.environ.get("MARTHE_CODE") or os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")), "bench"))
import rescore as RS      # noqa: E402
import run_bench as RB    # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("bench")
    ap.add_argument("evid", nargs="+")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--policy", default=RS.LEGACY_NAME)
    ap.add_argument("--replace", nargs="+", default=["marthe", "marthe_evid"])
    ap.add_argument("--as", dest="as_method", default=None)
    ap.add_argument("--drop", nargs="*", default=["marthe_nobl", "marthe_noscreen"])
    ap.add_argument("--partial", action="store_true", help="smoke tests: drop unmatched rows")
    a = ap.parse_args(argv)
    if os.path.abspath(a.out) == os.path.abspath(a.bench):
        ap.error("-o must not be the input bench.tsv")
    pol = RS.Policy(a.policy)
    new = {}
    for p in RS.find_sidecars(a.evid):
        for r in RS.rescore_sidecar(RB.read_evidence(p), pol):
            new[(r["dataset"], r["case"], int(r["N"]), int(r["rep"]))] = r
    rows, used, n_rep, n_drop = [], set(), 0, 0
    for r in RB.read_rows(a.bench):
        if r["method"] in a.drop:
            n_drop += 1
            continue
        if r["method"] in a.replace:
            key = (r["dataset"], r["case"], int(r["N"]), int(r["rep"]))
            if key not in new and a.partial:
                n_drop += 1
                continue
            if key not in new:
                raise SystemExit("no re-scored draw for %s row %s" % (r["method"], key))
            if key in used:
                raise SystemExit("two %s rows for draw %s" % (a.replace, key))
            used.add(key)
            x = dict(new[key])
            x["method"] = a.as_method or r["method"]
            # draw identifiers and pool from the original row (the re-scored ones are the same
            # draw: checked on seed)
            if str(x.get("seed")) != r["seed"]:
                raise SystemExit("seed mismatch for draw %s: %s vs %s" % (key, x.get("seed"),
                                                                          r["seed"]))
            rows.append(x)
            n_rep += 1
        else:
            rows.append(r)
    unused = set(new) - used
    if unused:
        raise SystemExit("%d re-scored draws without a row to replace, e.g. %s"
                         % (len(unused), sorted(unused)[:3]))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    RB.write_rows(a.out, rows, RB.COLUMNS)
    print("%s: %d rows (%d %s rows replaced by %s re-scored with corrected priors, %d dropped: %s)"
          % (a.out, len(rows), n_rep, "/".join(a.replace), pol.name, n_drop, ",".join(a.drop)))
    return 0


if __name__ == "__main__":
    sys.exit(main())

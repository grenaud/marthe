#!/usr/bin/env python3
"""Per-draw tables of marthe_evid sidecars re-scored under a prior policy (regression to the prior).

Rescoring after the prior fix (paper/rerun/run_all.sh).  The sidecars were inferred under the
PRE-FIX legacy prior D (M/F conditions at their incidence, 1q21.1 deletion at 4.6e-8);
bench/rescore.py rebuilds every policy prior with the corrected per-sex scaling and the current
config's incidences, so the reference policy S1_weq no longer reproduces the stored posteriors.
The stored-posterior check of the reference policy is therefore applied only to draws whose
rescored log prior equals the stored one (none for pre-fix sidecars; the count is printed), and
--compare-bench mismatches are reported but expected (exit status 0 unless --strict-compare).

    draws.py --policy SX10_wnoY1,1,0.3,0 -o draws_new.tsv EVID_DIR ...
    draws.py --policy S1_weq            -o draws_legacy.tsv EVID_DIR ...
             [--metrics-out M.tsv] [--compare-metrics RESCORE_METRICS.tsv ...]
             [--compare-bench BENCH.tsv ...]

Every draw of every sidecar (bench/rescore.py's policy definitions: rescore.policy_log_prior,
rescore.policy_marginal; posterior = normalized exp(log prior + marginal), MAP = argmax, harness
label of the MAP karyotype as methods.marthe_label_stats).  Draws without fragments
(status no_fragments) have no likelihood: the CLI makes no call (call NA), and the posterior
equals the prior, so their posterior/prior columns are filled from the prior (KL = TV = 0,
log BF = 0); status tells them apart.  Draws with an insufficient pool are NA throughout.

Checks: --compare-metrics: report.py metrics of the re-scored rows (as rescore.py builds them)
against the rows of method marthe@<policy> of rescore.py's metrics.tsv (formatted %.4g, the
format rescore.py writes); --compare-bench: call / raw_call / confident / posterior_of_call /
posterior_truth (%.6g, run_bench format) against the marthe_evid rows of a bench.tsv (only for
the legacy policy D = S1_weq, under which marthe_evid runs).  Also checks that the D re-scoring
reproduces the stored posterior of every sidecar draw.
"""
import argparse
import os
import sys

import numpy as np
from scipy.special import logsumexp

# bench/ of the repository: $MARTHE_CODE, else three levels above this file (paper/rerun/scripts)
CODE_BENCH = os.path.join(os.environ.get("MARTHE_CODE") or os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")), "bench")
sys.path.insert(0, CODE_BENCH)
import common as C  # noqa: E402
import methods as Me  # noqa: E402
import report as Rp  # noqa: E402
import rescore as RS  # noqa: E402
import run_bench as RB  # noqa: E402

COLS = ["dataset", "source", "transform", "gc", "case", "truth", "N", "rep", "seed", "n_pool",
        "status", "n_used", "policy", "call", "raw_call", "correct", "correct_sex",
        "posterior_of_call", "posterior_truth", "confident",
        "p_female", "prior_female", "euploid_true_sex", "posterior_euploid",
        "prior_truth", "prior_euploid", "prior_of_call", "prior_map_call",
        "kl_post_prior", "tv_post_prior", "log_bf_truth_vs_euploid",
        "loglik_truth", "loglik_euploid", "map_karyotype"]


CHECKED = [0]     # reference-policy draws whose stored posterior was checked (same log prior)


def label_sex(ev, labels, lab):
    """Sex (F/M) of the karyotypes with harness label ``lab`` (unique), else None."""
    s = set(np.asarray(ev["cond_sex"]).astype(str)[labels == lab])
    return s.pop() if len(s) == 1 else None


def draw_rows(ev, pol):
    """(table rows, bench-like rows) of every draw of a sidecar under policy ``pol``."""
    RS.check_default_sidecar(ev)
    labels = np.asarray(ev["cond_label"]).astype(str)
    names = np.asarray(ev["cond_name"]).astype(str)
    sex = np.asarray(ev["cond_sex"]).astype(str)
    unaff = np.asarray(ev["cond_unaffected"]).astype(bool)
    lp = np.asarray(RS.policy_log_prior(ev, pol), dtype=float)
    prior = np.exp(lp - logsumexp(lp))
    lp_n = np.log(prior)
    female = sex == "F"
    kprior_map = int(np.argmax(lp))
    out, bench = [], []
    for i in range(ev["status"].size):
        base = dict(dataset=str(ev["dataset"][i]), source=str(ev["source"][i]),
                    transform=str(ev["transform"][i]), gc=str(ev["gc"][i]),
                    case=str(ev["case"][i]), truth=str(ev["truth"][i]), N=int(ev["N"][i]),
                    rep=int(ev["rep"][i]), seed=int(ev["seed"][i]),
                    n_pool=None if int(ev["n_pool"][i]) < 0 else int(ev["n_pool"][i]))
        truth = base["truth"] if base["truth"] not in ("", "NA") else None
        st = str(ev["status"][i])
        r = dict(base, status=st, policy=pol.name)
        tsex = label_sex(ev, labels, truth) if truth else None
        keu = int(np.flatnonzero(unaff & (sex == tsex))[0]) if tsex else None
        tmask = labels == truth if truth else np.zeros(labels.size, bool)
        r["euploid_true_sex"] = names[keu] if keu is not None else None
        r["prior_female"] = float(prior[female].sum())
        r["prior_truth"] = float(prior[tmask].sum()) if truth else np.nan
        r["prior_euploid"] = float(prior[keu]) if keu is not None else np.nan
        r["prior_map_call"] = labels[kprior_map]
        if st == "insufficient_pool":
            res = Me._row("marthe@" + pol.name, "NA", st, False, n_used=0, flags=[st])
            r.update(n_used=0)
            for k in ("p_female", "posterior_euploid", "prior_of_call", "kl_post_prior",
                      "tv_post_prior", "log_bf_truth_vs_euploid", "loglik_truth",
                      "loglik_euploid"):
                r[k] = np.nan
            r.update(call="NA", raw_call=st, confident=False, posterior_of_call=np.nan,
                     posterior_truth=np.nan, map_karyotype=None)
        elif st == "no_fragments":
            # no likelihood: posterior = prior; the CLI makes no call
            res = Me._row("marthe@" + pol.name, "NA", st, False, n_used=0, flags=[st])
            r.update(n_used=0, call="NA", raw_call=st, confident=False,
                     posterior_of_call=np.nan,
                     posterior_truth=r["prior_truth"], p_female=r["prior_female"],
                     posterior_euploid=r["prior_euploid"], prior_of_call=np.nan,
                     kl_post_prior=0.0, tv_post_prior=0.0, log_bf_truth_vs_euploid=0.0,
                     loglik_truth=np.nan, loglik_euploid=np.nan, map_karyotype=None)
        else:
            marg = np.asarray(RS.policy_marginal(ev, i, pol), dtype=float)
            log_post, post, k = RS.posterior(lp, marg)
            lab, p_lab, p_truth = Me.marthe_label_stats(post, k, labels, truth)
            res = Me._row("marthe@" + pol.name, lab, names[k], p_lab >= Me.MARTHE_CONF, p_lab,
                          p_truth, int(round(float(ev["N_used"][i]))))
            pos = post > 0
            kl = float(np.sum(post[pos] * (log_post[pos] - lp_n[pos])))
            tv = 0.5 * float(np.abs(post - prior).sum())
            if truth and keu is not None:
                # p(D | truth label) = prior-weighted mixture of its karyotypes' marginals
                ll_t = float(logsumexp(lp[tmask] + marg[tmask]) - logsumexp(lp[tmask]))
                ll_e = float(marg[keu])
                lbf = ll_t - ll_e
            else:
                ll_t = ll_e = lbf = np.nan
            r.update(n_used=res["n_used"], call=lab, raw_call=names[k], confident=res["confident"],
                     posterior_of_call=p_lab, posterior_truth=p_truth,
                     p_female=float(post[female].sum()),
                     posterior_euploid=float(post[keu]) if keu is not None else np.nan,
                     prior_of_call=float(prior[labels == lab].sum()),
                     kl_post_prior=kl, tv_post_prior=tv, log_bf_truth_vs_euploid=lbf,
                     loglik_truth=ll_t, loglik_euploid=ll_e, map_karyotype=names[k])
            if pol.is_reference and np.array_equal(lp, ev["log_prior"][i]):
                CHECKED[0] += 1
                d = np.max(np.abs(post - ev["post"][i]))
                if not (d < 1e-9 and k == int(ev["map_index"][i])):
                    raise SystemExit("D re-scoring does not reproduce the stored posterior: %s "
                                     "draw %d (max diff %g)" % (base["case"], i, d))
        fr = RB.finish_row(base, res, base["truth"])
        r["correct"], r["correct_sex"] = fr["correct"], fr["correct_sex"]
        out.append(r)
        bench.append(fr)
    return out, bench


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("evid", nargs="+")
    ap.add_argument("--policy", required=True)
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--metrics-out")
    ap.add_argument("--compare-metrics", nargs="*", default=[])
    ap.add_argument("--compare-bench", nargs="*", default=[])
    ap.add_argument("--strict-compare", action="store_true",
                    help="fail on --compare-bench mismatches (expected after the prior fix)")
    a = ap.parse_args(argv)
    sys.stderr.write("incidences: %s; stored-posterior check of the reference policy: see the "
                     "last line\n" % (RS.INCIDENCES,))
    pol = RS.Policy(a.policy)
    paths = RS.find_sidecars(a.evid)
    rows, bench = [], []
    for p in paths:
        t, b = draw_rows(RB.read_evidence(p), pol)
        rows += t
        bench += b
    rows.sort(key=lambda r: (r["dataset"], r["case"], r["N"], r["rep"]))
    RB.write_rows(a.out, rows, COLS)
    print("%s: %d sidecars, %d draws (%s) -> %s" % (
        pol.name, len(paths), len(rows),
        ", ".join("%s %d" % (s, sum(r["status"] == s for r in rows))
                  for s in ("ok", "no_fragments", "insufficient_pool")), a.out))
    d = RS.frame(bench)
    mt = Rp.metrics(d)
    if a.metrics_out:
        mt.to_csv(a.metrics_out, sep="\t", index=False, float_format="%.4g")
    ok_all = True
    for path in a.compare_metrics:
        import pandas as pd
        ref = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
        ref = ref[ref["method"] == "marthe@" + pol.name]
        tmp = a.out + ".metrics.tmp"
        mt.to_csv(tmp, sep="\t", index=False, float_format="%.4g")
        mine = pd.read_csv(tmp, sep="\t", dtype=str, keep_default_na=False)
        os.remove(tmp)
        key = ["method", "dataset", "truth", "N"]
        m = ref.merge(mine, on=key, how="left", suffixes=("_ref", "_mine"), indicator=True)
        missing = int((m["_merge"] != "both").sum())
        cols = [c for c in ref.columns if c not in key]
        diff = {c: int((m[c + "_ref"] != m[c + "_mine"]).sum()) for c in cols}
        nd = sum(diff.values())
        print("metrics vs %s (method marthe@%s): %d cells, %d missing, %d differing values %s"
              % (path, pol.name, len(ref), missing, nd, {c: v for c, v in diff.items() if v}))
        ok_all &= missing == 0 and nd == 0 and len(ref) > 0
    for path in a.compare_bench:
        ref = {(r["dataset"], r["case"], int(r["N"]), int(r["rep"])): r
               for r in RB.read_rows(path) if r["method"] == "marthe_evid"}
        n, bad = 0, []
        for r in bench:
            b = ref.get((r["dataset"], r["case"], int(r["N"]), int(r["rep"])))
            if b is None:
                continue
            n += 1
            mine = tuple(RB._fmt(r[k]) for k in ("call", "raw_call", "confident",
                                                 "posterior_of_call", "posterior_truth",
                                                 "n_used"))
            theirs = tuple(b[k] for k in ("call", "raw_call", "confident", "posterior_of_call",
                                          "posterior_truth", "n_used"))
            if mine != theirs:
                bad.append((r["case"], r["N"], r["rep"], mine, theirs))
        print("rows vs %s marthe_evid: %d of %d draws compared (%d rows there), %d differ%s"
              % (path, n, len(bench), len(ref), len(bad), (": %s" % bad[:3]) if bad else ""))
        if a.strict_compare:
            ok_all &= not bad and n == len(ref)
        elif bad:
            print("  (differences expected: the priors are the corrected ones, not those the "
                  "draws were inferred under)")
    if pol.is_reference:
        print("reference policy: %d draws had the stored log prior and reproduced the stored "
              "posterior" % CHECKED[0])
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())

"""Per-draw tables of a downsampling run on empirical libraries with known karyotypes: realds with
BWA (04_realds/run.sh), realds with brewery (05_brewery/run_all.sh) and the present-day cell lines
(06_present_day/run.sh). One script for the three (the dataset ids real_karyotypes / modern_known
enter the draw seeds and are kept; display them as "Empirical, known karyotype").

    python3 make_draws.py BENCH_DIR -o DIR

Re-scores every marthe_evid sidecar (*.evid.npz, made under the legacy prior D) of OUT_DIR
with bench/rescore.py under the new CLI default SX10_wnoY1,1,0.3,0 (draws_new.tsv) and under
the legacy D = S1_weq (draws_legacy.tsv), with the columns shared with the simulated
benchmark's table:

  dataset case source transform truth N rep call raw_call posterior_of_call posterior_truth
  confident p_female post_euploid_same_sex prior_truth prior_euploid_same_sex kl_post_prior
  tv_post_prior log_bf_truth_vs_euploid

* call / raw_call / posterior_of_call / posterior_truth / confident: as rescore.py and the
  bench marthe rows (harness label of the MAP karyotype, label posteriors, confident = label
  posterior >= methods.MARTHE_CONF).
* p_female: posterior summed over the karyotypes of sex F; post_euploid_same_sex: posterior of
  unaffectedfemale / unaffectedmale of the truth's phenotypic sex (Y present: male).
* prior_truth, prior_euploid_same_sex: the policy's prior (normalized) of the same sets.
* kl_post_prior = sum_k post_k log(post_k / prior_k) (nats); tv_post_prior = 1/2 sum |post - prior|.
* log_bf_truth_vs_euploid: log marginal likelihood (policy epsY weighting) of the truth label
  minus that of the euploid of the same sex; a label with several karyotypes gets the
  prior-weighted marginal logsumexp(m_k + lp_k) - logsumexp(lp_k); 0 for euploid truths.
Draws without any passing fragment (status no_fragments) are kept with call NA, raw_call
no_fragments and NA posteriors (prior columns filled); insufficient_pool draws (N above the
pool) are dropped.  competitors.tsv: the bench.tsv rows of Rx, Ry, KaryoRxRy and ChASM_ext.
Also checks that the D re-scoring reproduces the marthe_evid rows of bench.tsv.
"""
import argparse
import glob
import os
import sys

import numpy as np
from scipy.special import logsumexp

sys.path.insert(0, os.path.join(os.environ.get("MARTHE_CODE") or os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "bench"))
import common as C          # noqa: E402
import methods as Me        # noqa: E402
import rescore as RS        # noqa: E402
import run_bench as RB      # noqa: E402

COLS = ["dataset", "case", "source", "transform", "truth", "N", "rep", "call", "raw_call",
        "posterior_of_call", "posterior_truth", "confident", "p_female", "post_euploid_same_sex",
        "prior_truth", "prior_euploid_same_sex", "kl_post_prior", "tv_post_prior",
        "log_bf_truth_vs_euploid"]
COMP_METHODS = ("Rx", "Ry", "KaryoRxRy", "ChASM_ext")


def fmt(v):
    if isinstance(v, (bool, np.bool_)):
        return "1" if v else "0"
    if isinstance(v, (float, np.floating)):
        return "NA" if not np.isfinite(v) else "%.6g" % v
    return str(v)


def draw_rows(ev, pol):
    RS.check_default_sidecar(ev)
    labels = np.asarray(ev["cond_label"]).astype(str)
    sex = np.asarray(ev["cond_sex"]).astype(str)
    unaff = np.asarray(ev["cond_unaffected"]).astype(bool)
    lp = np.asarray(RS.policy_log_prior(ev, pol), dtype=float)
    lp = lp - logsumexp(lp)
    prior = np.exp(lp)
    out = []
    for i in range(ev["status"].size):
        st = str(ev["status"][i])
        if st == "insufficient_pool":
            continue
        truth = str(ev["truth"][i])
        tsex = C.label_sex(truth)
        eu = np.flatnonzero(unaff & (sex == tsex))
        assert eu.size == 1, (truth, eu)
        eu = int(eu[0])
        tmask = labels == truth
        if not tmask.any():
            raise ValueError("truth %s is not a marthe karyotype label" % truth)
        r = dict(dataset=str(ev["dataset"][i]), case=str(ev["case"][i]),
                 source=str(ev["source"][i]), transform=str(ev["transform"][i]), truth=truth,
                 N=int(ev["N"][i]), rep=int(ev["rep"][i]),
                 prior_truth=float(prior[tmask].sum()), prior_euploid_same_sex=float(prior[eu]))
        if st != "ok":
            r.update(call="NA", raw_call=st, confident=False)
            out.append(r)
            continue
        marg = np.asarray(RS.policy_marginal(ev, i, pol), dtype=float)
        log_post, post, k = RS.posterior(lp, marg)
        lab, p_lab, p_truth = Me.marthe_label_stats(post, k, labels, truth)
        with np.errstate(divide="ignore", invalid="ignore"):
            kl = float(np.sum(np.where(post > 0, post * (log_post - lp), 0.0)))
        if C.is_euploid(truth):
            lbf = 0.0
        else:
            mt = logsumexp(marg[tmask] + lp[tmask]) - logsumexp(lp[tmask])
            lbf = float(mt - marg[eu])
        r.update(call=lab, raw_call=str(ev["cond_name"][k]), posterior_of_call=p_lab,
                 posterior_truth=p_truth, confident=p_lab >= Me.MARTHE_CONF,
                 p_female=float(post[sex == "F"].sum()), post_euploid_same_sex=float(post[eu]),
                 kl_post_prior=kl, tv_post_prior=float(0.5 * np.abs(post - prior).sum()),
                 log_bf_truth_vs_euploid=lbf)
        out.append(r)
    return out


def write(path, rows, cols):
    with open(path + ".tmp", "w") as fh:
        fh.write("\t".join(cols) + "\n")
        for r in rows:
            fh.write("\t".join(fmt(r.get(c, float("nan"))) for c in cols) + "\n")
    os.replace(path + ".tmp", path)


def read_tsv(path):
    with open(path) as fh:
        head = fh.readline().rstrip("\n").split("\t")
        return [dict(zip(head, ln.rstrip("\n").split("\t"))) for ln in fh]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("-o", required=True, help="output directory")
    a = ap.parse_args()
    paths = sorted(glob.glob(os.path.join(a.out, "**", "*.evid.npz"), recursive=True))
    evs = [RB.read_evidence(p) for p in paths]
    key = lambda r: (r["case"], r["N"], r["rep"])           # noqa: E731
    res = {}
    for tag, name in (("new", RS.CLI_DEFAULT_NAME), ("legacy", RS.LEGACY_NAME)):
        pol = RS.Policy(name)
        rows = [r for ev in evs for r in draw_rows(ev, pol)]
        rows.sort(key=key)
        write(os.path.join(a.o, "draws_%s.tsv" % tag), rows, COLS)
        res[tag] = rows
        print("%s (%s): %d draws from %d sidecars" % (tag, name, len(rows), len(paths)))
    bt = os.path.join(a.out, "bench.tsv")
    if os.path.exists(bt):
        bench = read_tsv(bt)
    else:                    # partial run: the chunk result files
        bench = [r for p in sorted(glob.glob(os.path.join(a.out, "*", "N*", "*.tsv")))
                 if not p.endswith((".counts.tsv", ".batches.tsv")) for r in read_tsv(p)]
    ev_rows = {(r["case"], int(r["N"]), int(r["rep"])): r for r in bench
               if r["method"] == "marthe_evid" and r["raw_call"] != "insufficient_pool"}
    bad = 0
    for r in res["legacy"]:
        b = ev_rows.get(key(r))
        if b is None:
            bad += 1
            continue
        if r["call"] != b["call"]:
            bad += 1
        elif r["call"] != "NA":
            for c in ("posterior_of_call", "posterior_truth"):
                if abs(float(b[c]) - r[c]) > 1e-5 * max(1.0, abs(r[c])):
                    bad += 1
                    break
    print("legacy re-scoring vs bench.tsv marthe_evid rows: %d draws compared, %d mismatches, "
          "%d bench rows" % (len(res["legacy"]), bad, len(ev_rows)))
    comp = [r for r in bench if r["method"] in COMP_METHODS]
    if comp:
        write(os.path.join(a.o, "competitors.tsv"), comp, list(bench[0].keys()))
    print("competitors.tsv: %d rows (%s)" % (len(comp), ", ".join(
        "%s %d" % (m, sum(r["method"] == m for r in comp)) for m in COMP_METHODS)))


if __name__ == "__main__":
    main()

#!/home/ctools/bin/python3
"""log10_bf_vs_second and the rule-out of euploid calls from evidence sidecars, under any prior
policy of rescore.py.

    ruleout.py EVID [EVID ...] -o OUT.tsv [--policies NAME ...] [--rule-out NAME[,NAME...]]

EVID: evidence sidecars (*.evid.npz of method marthe_evid, run_bench.py / evid_cli.py) or
directories searched recursively for them, of either format (1: every sidecar made before the
rule-out columns; 2: + methods.ruleout_evidence); they must be made under the reference policy
D (rescore.check_default_sidecar).  For every draw and policy (rescore.py names, default:
S1_weq = D and the current CLI default SX10_wnoY1,1,0.3,0) the call is re-derived under that
policy (rescore.posterior of rescore.policy_log_prior + rescore.policy_marginal: the call may
change with the policy, and every value below is that of the policy's call), then, with m the
policy's marginal log likelihood (its epsY weights are a nuisance prior, part of the marginal;
the karyotype prior cancels in every BF):

* ``log10_bf_vs_second`` / ``bf_alternative`` (summary.tsv of ``marthe.py call``): the
  runner-up is the karyotype with the highest posterior under the policy among those not
  equivalent to the call, and the log10 BF is (m_call - m_alt) / ln 10.
* ``not_excluded`` / ``log10_bf_vs_ruleout`` / ``ruleout_alternative`` /
  ``euploid_not_established`` (evidence; any sidecar): for a euploid call (under the policy)
  the checked karyotypes are the rule-out karyotypes of its sex (format 2: the stored
  ``ruleout_set``; format 1: output.RULE_OUT_DEFAULT resolved on the sidecar's condition
  table, as the CLI; or the --rule-out names), and for each the observed log10 BF of the call
  against it, (m_call - m_k) / ln 10, as output.rule_out: not_excluded = those below log10 20
  or equivalent to the call, ordered by that BF ascending; log10_bf_vs_ruleout /
  ruleout_alternative = the smallest BF and its karyotype; the flag = not_excluded not empty.
  "Of its sex": the karyotypes with the call's sex (cond_sex), which is the CLI's "whose
  reference is the call" on the shipped config (config.reference_indices).  Exact under every
  policy: the BFs need only the marginals.
* ``n_needed_euploid`` (power; format 2 only, NA for format 1): the stored joint value of the
  whole stored set (``n_needed_euploid``), or for a --rule-out subset the largest
  per-karyotype value (``n_needed_k``; the joint value equals it whenever the expected log BF
  grows with N, as it does without region dispersion).  In retained fragments (the unit of
  n_used, after marthe's read filters and bin screen), not in sampled reads (the draw's N);
  computed from the approximate expected log BF (natural log, target ln 20) of
  model.elbf_vs_euploid.  The expected log BFs are those of the
  sidecar's inference (policy D): the nuisance values are the euploid's MAP values and
  sigma_c's posterior mean under D.  For a policy other than D it is an approximation of what
  ``marthe.py call`` with that policy reports (the karyotype prior does not enter it; the epsY
  weights may move the euploid's MAP epsY and the karyotype posterior moves sigma_c's mean
  slightly; bench/tests/test_ruleout_bench.py measures it).  A format 1 sidecar cannot give
  it: the expected log BF at the draw's N needs the bin (or region) shares at the euploid's
  fitted nuisance values (the draw's stratum composition, MAP mixture, eps, epsY, tau, and
  sigma_c's posterior mean), none of which it stores; rerunning marthe_evid on the same spec
  (the draws are reproducible from their seeds) writes format 2 sidecars.

Equivalence (identical dosage on the bins the model used): format 2 sidecars hold the classes
(``equiv_class``); for format 1 they are taken from the evidence: karyotypes whose L_epsY rows
(hence marginals under every epsY policy) agree within EQUIV_TOL nats.  Identical dosage gives
identical likelihoods, so equivalent karyotypes are always found; a karyotype whose dosage
differs only on bins without mappable mass (no likelihood difference) is taken as equivalent
too, where the CLI keeps it apart (its log10 BF is 0 either way, so it is in not_excluded
either way, but it can be bf_alternative in the CLI and not here).
"""
import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402,F401  (sys.path for marthelib)
import rescore as RS  # noqa: E402
import run_bench as RB  # noqa: E402

LOG10_20 = math.log10(20.0)   # as output.LOG10_20: excluded at an observed log10 BF >= this
EQUIV_TOL = 1e-9          # nats: format 1 sidecars, equivalence from identical evidence
COLUMNS = ("dataset", "source", "case", "truth", "N", "rep", "seed", "N_used", "policy", "call",
           "posterior", "log10_bf_vs_second", "bf_alternative", "not_excluded",
           "n_needed_euploid", "log10_bf_vs_ruleout", "ruleout_alternative",
           "euploid_not_established")


def has_ruleout(ev):
    """True if the sidecar holds the rule-out keys (format 2, methods.ruleout_evidence)."""
    return all(k in ev for k in RB.RULEOUT_KEYS)


def equivalence_classes(ev, i):
    """(K,) class label of every karyotype of draw i (equal labels: equivalent karyotypes):
    the stored dosage classes (format 2), else classes of identical evidence (L_epsY rows equal
    within EQUIV_TOL; module docstring)."""
    if has_ruleout(ev) and np.all(ev["equiv_class"][i] >= 0):
        return np.asarray(ev["equiv_class"][i], dtype=np.int64)
    L = np.asarray(ev["L_epsY"][i], dtype=float)                                  # (K, Y)
    L = np.where(np.isfinite(L), L, -1e300)
    K = L.shape[0]
    lab = np.arange(K)
    for k in range(K):
        if lab[k] != k:
            continue
        same = np.all(np.abs(L[k + 1:] - L[k]) <= EQUIV_TOL, axis=1)
        lab[k + 1:][same & (lab[k + 1:] == np.arange(k + 1, K))] = k
    return lab


def bf_vs_second(log_post, marg, classes, k):
    """(runner-up index or None, log10 BF of k against it) as output.bf_alternative /
    output.log10_bf_between: the highest log posterior (ties: marginal, then index) among the
    karyotypes not equivalent to k."""
    cand = np.flatnonzero(np.asarray(classes) != classes[k])
    if cand.size == 0:
        return None, float("nan")

    def key(x):
        x = np.asarray(x, dtype=float)[cand]
        return -np.where(np.isnan(x), -np.inf, x)
    alt = int(cand[np.lexsort((cand, key(marg), key(log_post)))[0]])
    with np.errstate(invalid="ignore"):
        return alt, float((marg[k] - marg[alt]) / math.log(10.0))


def _conds(ev):
    """The sidecar's condition table as the karyotype objects output.resolve_rule_out reads
    (name, cls, is_unaffected)."""
    from types import SimpleNamespace as NS
    cn = np.asarray(ev["cond_name"]).astype(str)
    cls = np.asarray(ev["cond_cls"]).astype(str)
    unaff = np.asarray(ev["cond_unaffected"]).astype(bool)
    return [NS(name=n, cls=c or None, is_unaffected=bool(u)) for n, c, u in zip(cn, cls, unaff)]


def rule_out_names(ev, names=None):
    """(K,) bool mask of the rule-out karyotypes: the --rule-out ``names`` (strict, as the
    CLI: ValueError for an unknown or unaffected name), default output.RULE_OUT_DEFAULT (the
    names the sidecar's config has), resolved as output.resolve_rule_out (a name or its _m /
    _f autosomal forms)."""
    from marthelib import output
    K = np.asarray(ev["cond_name"]).size
    try:
        idx = output.resolve_rule_out(_conds(ev), names)
    except ValueError as exc:
        raise ValueError("--rule-out: %s" % exc)
    m = np.zeros(K, dtype=bool)
    m[idx] = True
    return m


def rule_out(ev, i, k, m, classes, names=None):
    """dict(not_excluded, log10_bf_vs_ruleout, ruleout_alternative, n_needed_euploid, flag) of
    draw i whose call (under the policy being scored) is karyotype k, m: the policy's marginal
    log likelihood (K,), classes: equivalence_classes (module docstring; output.rule_out):
    every value '-' and no flag for a non-euploid call or no checked karyotype;
    n_needed_euploid None (NA) for a format 1 sidecar, or for --rule-out names whose n_needed
    is not stored.  ``names``: --rule-out names (rule_out_names), default the stored
    ruleout_set (format 2) or output.RULE_OUT_DEFAULT (format 1)."""
    none = dict(not_excluded="-", n_needed_euploid="-", log10_bf_vs_ruleout="-",
                ruleout_alternative="-", flag=False)
    unaff = np.asarray(ev["cond_unaffected"]).astype(bool)
    if not unaff[k]:
        return none
    fmt2 = has_ruleout(ev) and int(ev["euploid_index"][i][0]) >= 0
    sex = np.asarray(ev["cond_sex"]).astype(str)
    stored = np.asarray(ev["ruleout_set"][i]).astype(bool) if fmt2 else None
    sel = stored if (names is None and fmt2) else rule_out_names(ev, names)
    mine = (sex == sex[k]) & ~unaff
    ks = np.flatnonzero(sel & mine)
    if ks.size == 0:
        return none
    cn = np.asarray(ev["cond_name"]).astype(str)
    m = np.asarray(m, dtype=float)
    with np.errstate(invalid="ignore"):
        bf = (m[k] - m[ks]) / math.log(10.0)
    classes = np.asarray(classes)
    order = np.lexsort((ks, np.where(np.isnan(bf), -np.inf, bf)))
    low = [int(j) for j in order if classes[ks[j]] == classes[k] or not bf[j] >= LOG10_20]
    j0 = int(order[0])
    out = dict(not_excluded=",".join(cn[ks[j]] for j in low) or "-", flag=bool(low),
               log10_bf_vs_ruleout=float(bf[j0]), ruleout_alternative=cn[ks[j0]],
               n_needed_euploid=None)
    if not fmt2:
        return out
    r = int(np.flatnonzero(np.asarray(ev["euploid_index"][i]) == k)[0])
    if np.array_equal(sel & mine, stored & mine):
        n = float(ev["n_needed_euploid"][i][r])
    else:
        nk = np.asarray(ev["n_needed_k"][i][r], dtype=float)[ks]
        n = None if np.any(np.isnan(nk)) else float(nk.max())
    if n is not None:
        out["n_needed_euploid"] = int(n) if math.isfinite(n) else n
    return out


def score_draw(ev, i, pol, names=None):
    """One output row (dict of COLUMNS) of draw i under policy ``pol`` (rescore.Policy)."""
    lp = RS.policy_log_prior(ev, pol)
    m = RS.policy_marginal(ev, i, pol)
    log_post, post, k = RS.posterior(lp, m)
    classes = equivalence_classes(ev, i)
    alt, bf = bf_vs_second(log_post, m, classes, k)
    cn = np.asarray(ev["cond_name"]).astype(str)
    ro = rule_out(ev, i, k, m, classes, names)
    return dict(dataset=str(ev["dataset"][i]), source=str(ev["source"][i]),
                case=str(ev["case"][i]), truth=str(ev["truth"][i]), N=int(ev["N"][i]),
                rep=int(ev["rep"][i]), seed=int(ev["seed"][i]), N_used=float(ev["N_used"][i]),
                policy=pol.name, call=cn[k], posterior=float(post[k]), log10_bf_vs_second=bf,
                bf_alternative=cn[alt] if alt is not None else None,
                not_excluded=ro["not_excluded"], n_needed_euploid=ro["n_needed_euploid"],
                log10_bf_vs_ruleout=ro["log10_bf_vs_ruleout"],
                ruleout_alternative=ro["ruleout_alternative"],
                euploid_not_established=ro["flag"])


def score(evs, policies, names=None):
    """Rows of every ok draw of the sidecars ``evs`` under every policy.  ValueError for a
    ``names`` entry unknown to (or unaffected in) a sidecar, raised before any draw is scored,
    whatever the calls are."""
    rows = []
    for ev in evs:
        RS.check_default_sidecar(ev)
        if names is not None:
            rule_out_names(ev, names)     # validate the names up front, euploid call or not
        for i in np.flatnonzero(np.asarray(ev["status"]) == "ok"):
            for pol in policies:
                rows.append(score_draw(ev, int(i), pol, names))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("evid", nargs="+", help="sidecars (*.evid.npz) or directories")
    ap.add_argument("-o", "--out", required=True, help="output table (TSV)")
    ap.add_argument("--policies", nargs="+", default=[RS.DEFAULT_NAME, RS.CLI_DEFAULT_NAME],
                    metavar="NAME", help="rescore.py policy names (default: %(default)s)")
    ap.add_argument("--rule-out", default=None, metavar="NAME[,NAME...]",
                    help="rule-out karyotypes or 'none' (as marthe.py call --rule-out; "
                    "default: the sidecar's own set, format 1: the CLI default list); "
                    "n_needed_euploid only for karyotypes of the sidecar's set")
    a = ap.parse_args(argv)
    names = None if a.rule_out is None else [x for x in a.rule_out.split(",") if x]
    if names is not None and [n.lower() for n in names] == ["none"]:
        names = []
    paths = RS.find_sidecars(a.evid)
    if not paths:
        ap.error("no sidecar found")
    pols = [RS.Policy(p) for p in a.policies]
    evs = [RB.read_evidence(p) for p in paths]
    try:
        rows = score(evs, pols, names)
    except ValueError as exc:
        if not str(exc).startswith("--rule-out"):
            raise
        ap.error(str(exc))
    from marthelib import output
    output.write_tsv(a.out, rows, COLUMNS)
    n2 = sum(has_ruleout(ev) for ev in evs)
    print("%d sidecars (%d with rule-out keys), %d draws x %d policies -> %s"
          % (len(evs), n2, len(rows) // max(len(pols), 1), len(pols), a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())

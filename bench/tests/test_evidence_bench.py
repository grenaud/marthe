"""marthe_evid, the evidence sidecars, rescore.py and evid_cli.py.

The whole-genome tests use the project's bundle and sources (skipped when missing) and the
frozen full_v1 results (work/bench/results/full_v1): marthe_evid on the same draws reproduces
the frozen marthe rows (draws, marginal likelihoods; since the prior fix of 2026-12-15 the
frozen posteriors are those of the pre-fix prior, which the sidecar's marginals reproduce), and
rescore.py with the default policy reproduces the new rows from the sidecar."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest
from scipy.special import logsumexp

import common as C
import rescore as RS
import run_bench as RB

SPECS = os.path.join(C.BENCH, "specs")
EVID_SPEC = os.path.join(SPECS, "full_v1_evid.yaml")
FROZEN = os.path.join(C.PROJECT, "work", "bench", "results", "full_v1")
WG_BUNDLE = os.path.join(C.PROJECT, "work", "bundles", "hs37d5_E1")
COUNTS = os.path.join(C.PROJECT, "work", "counts", "hs37d5_E1", "RISE580.sort.rmdup.realign.md"
                      ".counts.npz")
ORIG_CODE = os.environ.get("MARTHE_ORIG_CODE", os.path.join(C.PROJECT, "code"))

need_frozen = pytest.mark.skipif(
    not all(os.path.exists(p) for p in (os.path.join(FROZEN, "spec.json"),
                                        os.path.join(FROZEN, "bench.tsv"), WG_BUNDLE + ".npz")),
    reason="frozen full_v1 results or whole-genome bundle missing")


def _frozen_rows(method="marthe"):
    return [r for r in RB.read_rows(os.path.join(FROZEN, "bench.tsv")) if r["method"] == method]


# ------------------------------------------------------------------------------------------------
# spec and seeds
# ------------------------------------------------------------------------------------------------

@need_frozen
def test_evid_spec_equals_full_v1_but_methods_and_name():
    spec = RB.normalise_spec(C.load_spec(EVID_SPEC), EVID_SPEC)
    with open(os.path.join(FROZEN, "spec.json")) as fh:
        old = json.load(fh)
    assert spec["methods"] == ["marthe_evid"] and spec["name"] == "full_v1_evid"
    a = {k: v for k, v in spec.items() if k not in ("methods", "name")}
    b = {k: v for k, v in old.items() if k not in ("methods", "name")}
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


@need_frozen
def test_frozen_draw_seeds_depend_on_dataset_case_depth_rep_only():
    """Every row of the frozen run (every method, ChASM included) carries the seed
    seed_of(dataset, case, N, rep): the draws do not depend on the method list."""
    rows = RB.read_rows(os.path.join(FROZEN, "bench.tsv"))
    seen = {}
    for r in rows:
        key = (r["dataset"], r["case"], int(r["N"]), int(r["rep"]))
        s = int(r["seed"])
        assert s == C.seed_of(*key)
        assert seen.setdefault(key, s) == s
    assert len(seen) > 1000


def test_draws_independent_of_method_list(tmp_path, fake_sources):
    """Same spec with methods [Ry] and [Rx, Ry]: identical Ry rows (calls, n_used, seeds)."""
    from test_bench_runner import _spec
    out = {}
    for tag, methods in (("a", ["Ry"]), ("b", ["Rx", "Ry"])):
        sp = _spec(fake_sources, methods)
        p = str(tmp_path / ("spec_%s.json" % tag))
        with open(p, "w") as fh:
            json.dump(sp, fh)
        o = str(tmp_path / tag)
        assert RB.main([p, "--out", o]) == 0
        out[tag] = [r for r in RB.read_rows(os.path.join(o, "bench.tsv")) if r["method"] == "Ry"]
    assert out["a"] == out["b"] and len(out["a"]) > 0


def test_default_results_dir_next_to_the_code(monkeypatch):
    """The default --out is under the code's own parent (a development copy never writes into
    $MARTHE_PROJECT's results by default)."""
    assert C.RESULTS == os.path.join(os.path.dirname(C.CODE), "work", "bench", "results")
    assert C.LOCAL_WORK == os.path.join(os.path.dirname(C.CODE), "work", "bench")
    if not os.environ.get("MARTHE_PROJECT"):
        assert C.RESULTS == os.path.join(C.WORK, "results") and C.LOCAL_WORK == C.WORK
    # make_source.py's default output directory is next to the code too (not $MARTHE_PROJECT)
    import make_source as MS
    ap_src = open(MS.__file__).read()
    assert 'os.path.join(C.WORK, "sources")' not in ap_src
    assert ap_src.count('os.path.join(C.LOCAL_WORK, "sources")') == 2


# ------------------------------------------------------------------------------------------------
# rescore criterion on hand-made rows
# ------------------------------------------------------------------------------------------------

def _rows(policy, calls):
    """Bench-like rows: calls = {(dataset, truth, N): [call per rep]}."""
    out = []
    for (ds, truth, N), cs in calls.items():
        for rep, call in enumerate(cs):
            out.append(RB.finish_row(dict(dataset=ds, source="s", transform="identity", gc="none",
                                          case=truth, truth=truth, N=N, rep=rep, seed=rep,
                                          n_pool=10 ** 7),
                                     dict(method="marthe@" + policy, call=call, raw_call=call,
                                          confident=True, posterior_of_call=0.99,
                                          posterior_truth=0.5, n_used=N, flags=""), truth))
    return out


def test_criterion_clauses(monkeypatch):
    base = {("d1", "XX", 1000): ["XX"] * 4, ("d1", "XY", 1000): ["XY"] * 4,
            ("d1", "XXY", 1000): ["XX"] * 4, ("d1", "XXY", 300000): ["XXY"] * 4,
            ("d2", "XX", 1000): ["XX"] * 4, ("d2", "X0", 1000): ["XX"] * 4}
    good = dict(base)
    good[("d1", "XXY", 1000)] = ["XXY"] * 3 + ["XX"]
    good[("d1", "XX", 1000)] = ["XXX", "XX", "XX", "XX"]          # one extra FP: allowed
    unsafe = dict(good)
    unsafe[("d2", "XX", 1000)] = ["X0", "X0", "XX", "XX"]          # two extra FPs
    lossy = dict(good)
    lossy[("d1", "XXY", 300000)] = ["XX", "XX", "XXY", "XXY"]      # loses two correct draws
    small = dict(base)
    small[("d2", "X0", 1000)] = ["X0", "XX", "XX", "XX"]           # +25 pp on one of 3 cells
    rows = []
    for name, calls in (("S1_weq", base), ("S3_weq", good), ("S10_weq", unsafe),
                        ("S30_weq", lossy), ("S100_weq", small)):
        rows += _rows(name, calls)
    d = RS.frame(rows)
    crit = {r["policy"]: r for r in RS.criterion(d, [RS.Policy(n) for n in (
        "S1_weq", "S3_weq", "S10_weq", "S30_weq", "S100_weq")])}
    # without real libraries SAFETY (b) is n/a: never a pass, at best 'incomplete'
    assert crit["S3_weq"]["verdict"] == "incomplete" and not crit["S3_weq"]["pass_all"]
    assert crit["S3_weq"]["rank"] == 1
    assert crit["S3_weq"]["gain_pp"] == pytest.approx(100 * 0.75 / 2)   # N <= 1e5: d1 +75, d2 0
    assert not crit["S10_weq"]["safety_a"] and crit["S10_weq"]["max_extra_fp"] == 2
    assert crit["S30_weq"]["safety_a"] and not crit["S30_weq"]["cell_loss_ok"]
    assert crit["S30_weq"]["max_cell_loss"] == 2
    assert crit["S100_weq"]["gain_pp"] == pytest.approx(100 * 0.25 / 2)
    assert crit["S100_weq"]["gain_ok"] and crit["S100_weq"]["verdict"] == "incomplete"
    assert not crit["S1_weq"]["gain_ok"] and crit["S1_weq"]["safety_b"] == "n/a"
    for n in ("S10_weq", "S30_weq"):
        assert crit[n]["verdict"] == "FAIL" and not crit[n]["pass_all"]
    assert crit["S1_weq"]["verdict"] == "reference" and not crit["S1_weq"]["pass_all"]
    # SAFETY (b) evaluated: pass -> pass_all; FAIL -> FAIL whatever the other clauses
    pols = [RS.Policy(n) for n in ("S1_weq", "S3_weq", "S100_weq")]
    monkeypatch.setattr(RS, "real_safety", lambda evs, pol, dpol: ("pass", ""))
    crit = {r["policy"]: r for r in RS.criterion(d, pols, real_evs=["x"])}
    assert crit["S3_weq"]["verdict"] == "pass" and crit["S3_weq"]["pass_all"]
    assert crit["S3_weq"]["rank"] == 1 and crit["S100_weq"]["rank"] == 2
    monkeypatch.setattr(RS, "real_safety", lambda evs, pol, dpol: (
        ("FAIL", "lib:XY->XYY") if pol.name == "S3_weq" else ("pass", "")))
    crit = {r["policy"]: r for r in RS.criterion(d, pols, real_evs=["x"])}
    assert crit["S3_weq"]["verdict"] == "FAIL" and not crit["S3_weq"]["pass_all"]
    assert crit["S100_weq"]["verdict"] == "pass" and crit["S100_weq"]["rank"] == 1


def test_policy_names():
    p = RS.Policy("S10_w1,1,1,0.1")
    assert p.prior == "incidence" and p.scale == 10 and list(p.weights) == [1, 1, 1, 0.1]
    assert RS.Policy("equal_weq").prior == "equal" and RS.Policy("S1_weq").is_default
    assert len(RS.grid_policies()) == 30
    for bad in ("S0.5_weq", "equal", "x_weq", "S1_w1,-1", "S1_q", "SX0.5_weq", "SX3_wnoY1,-1",
                "SX3_wnoY0,0,0,0", "SXa_weq"):
        with pytest.raises(Exception):
            RS.Policy(bad)
    # X-aneuploidy family
    q = RS.Policy("SX3_wnoY1,1,1,0")
    assert (q.prior, q.scale, q.x_scale, q.weights) == ("incidence", 1.0, 3.0, None)
    assert list(q.weights_noY) == [1, 1, 1, 0] and not q.is_default
    assert RS.Policy("SX1_wnoY1,1,1,1").is_default and RS.Policy("SX1_wnoY2,2,2,2").is_default
    assert not RS.Policy("SX10_weq").is_default and RS.Policy("S3_weq").x_scale == 1.0
    gx = RS.grid_x_policies()
    assert len(gx) == 12 and len({p.name for p in gx}) == 12
    assert sum(p.is_default for p in gx) == 1
    names = [p.name for p in RS.policies_of(["all"])]
    assert len(names) == 42 and names[0] == "S1_weq" and "SX10_wnoY1,1,0.3,0" in names
    assert [p.name for p in RS.policies_of(["gridX"])][:2] == ["S1_weq", "SX1_wnoY1,1,1,1"]


def test_reference_policy_is_the_legacy_default_not_the_cli_default():
    """D (DEFAULT_NAME = LEGACY_NAME = S1_weq) is the legacy CLI default, reproduced by
    marthe.LEGACY_PRIOR_ARGS; the current CLI default (no prior options) is CLI_DEFAULT_NAME =
    SX10_wnoY1,1,0.3,0, which is not D."""
    import marthe
    assert RS.DEFAULT_NAME == RS.LEGACY_NAME == "S1_weq"
    d, cli = RS.Policy(RS.LEGACY_NAME), RS.Policy(RS.CLI_DEFAULT_NAME)
    assert d.is_reference and d.is_default and not cli.is_reference

    def opts(argv):
        a = marthe.build_parser().parse_args(["call"] + argv + ["x.bam"])
        return marthe.prior_options(a), marthe.x_prior_options(a)

    def norm(w):
        w = np.asarray(w, float)
        return w / w.sum()
    (pol, sc, w), (xs, noY) = opts([])
    assert (pol, sc, w) == (cli.prior, cli.scale, cli.weights) and xs == cli.x_scale == 10.0
    assert np.array_equal(norm(noY), norm(cli.weights_noY))
    (pol, sc, w), (xs, noY) = opts(list(marthe.LEGACY_PRIOR_ARGS))
    assert (pol, sc, w) == (d.prior, d.scale, d.weights) and xs == d.x_scale == 1.0
    assert d.weights_noY is None and noY == [1.0] * 4             # equal: as every karyotype


# ------------------------------------------------------------------------------------------------
# whole genome: marthe_evid on frozen draws, rescore, evid_cli
# ------------------------------------------------------------------------------------------------

MINI_CASES = {"sim": ["sim_kline", "sim_male"], "adna_empirical": ["adna_male~XXY"]}


@pytest.fixture(scope="module")
def evid_run(tmp_path_factory):
    """marthe_evid on 3 frozen full_v1 draws at N=1000 (rep 0): the evidence spec restricted to
    3 cases (case ids, hence seeds, unchanged)."""
    if not os.path.exists(os.path.join(FROZEN, "bench.tsv")) or not os.path.exists(WG_BUNDLE + ".npz"):
        pytest.skip("frozen full_v1 results or whole-genome bundle missing")
    spec = C.load_spec(EVID_SPEC)
    keep_ds = []
    for ds in spec["datasets"]:
        if ds["name"] not in MINI_CASES:
            continue
        cases = []
        for c in ds["cases"]:
            cid = c["source"] + ("~" + c["transform"] if "transform" in c else "")
            if cid in MINI_CASES[ds["name"]]:
                cases.append(c)
        ds["cases"] = cases
        keep_ds.append(ds)
    spec["datasets"] = keep_ds
    used = {c["source"] for ds in keep_ds for c in ds["cases"]}
    used |= {pc if isinstance(pc, str) else pc["source"] for ds in keep_ds
             for v in ds["panel"].values() for pc in (v if isinstance(v, list) else [v])}
    used |= {k for ds in keep_ds if isinstance(ds.get("baseline"), dict)
             for k in ds["baseline"] if k != "*"}
    spec["sources"] = {k: v for k, v in spec["sources"].items() if k in used}
    spec.update(depths=[1000], reps=1)
    d = tmp_path_factory.mktemp("evid")
    p = str(d / "mini_evid.json")
    with open(p, "w") as fh:
        json.dump(spec, fh)
    out = str(d / "out")
    assert RB.main([p, "--out", out]) == 0
    rows = RB.read_rows(os.path.join(out, "bench.tsv"))
    side = RS.find_sidecars([out])
    return dict(out=out, rows=rows, sidecars=side)


# the frozen full_v1 rows were inferred before the 2026-12-15 prior fix: M/F conditions at their
# incidence (per_sex=False) and the 1q21.1 deletion at 4.6e-8
PRE_FIX_1Q21DEL = 4.6e-8
PRIOR_COLS = ("call", "raw_call", "correct", "correct_sex", "confident", "posterior_of_call",
              "posterior_truth")
PRIOR_FLAGS = ("map", "p_map", "p_male", "log10bf")   # posterior-dependent fields of 'flags'


def _flags(s, prior_dependent=False):
    """'flags' of a bench row as a dict, without (default) or with only its posterior-dependent
    fields (PRIOR_FLAGS; log10bf: against the runner-up, which the posterior picks)."""
    d = dict(x.split("=", 1) if "=" in x else (x, "") for x in s.split(";"))
    return {k: v for k, v in d.items() if (k in PRIOR_FLAGS) == prior_dependent}


def _pre_fix_rescore(ev, i=0):
    """(call, raw_call, confident, posterior_of_call, posterior_truth) of draw i of a sidecar
    under the pre-fix legacy prior D (the inference of the frozen rows)."""
    import methods as Me
    inc = np.asarray(ev["cond_incidence"], float).copy()
    names = [str(n) for n in ev["cond_name"]]
    for suf in ("_m", "_f"):
        inc[names.index("1q21_1_deletion" + suf)] = PRE_FIX_1Q21DEL
    lp = RS._log_prior(ev, "incidence", 1.0, 1.0, inc, per_sex=False)
    _, post, k = RS.posterior(lp, ev["marginal_loglik"][i])
    truth = str(ev["truth"][i])
    lab, p_lab, p_truth = Me.marthe_label_stats(post, k, np.asarray(ev["cond_label"]).astype(str),
                                                truth)
    return lab, names[k], RB._fmt(p_lab >= Me.MARTHE_CONF), RB._fmt(p_lab), RB._fmt(p_truth)


def _pre_fix_flags(ev, i=0):
    """map / p_map / p_male fields of 'flags' of draw i under the pre-fix legacy prior D."""
    inc = np.asarray(ev["cond_incidence"], float).copy()
    names = [str(n) for n in ev["cond_name"]]
    for suf in ("_m", "_f"):
        inc[names.index("1q21_1_deletion" + suf)] = PRE_FIX_1Q21DEL
    lp = RS._log_prior(ev, "incidence", 1.0, 1.0, inc, per_sex=False)
    _, post, k = RS.posterior(lp, ev["marginal_loglik"][i])
    male = np.asarray(ev["cond_sex"]).astype(str) == "M"
    return {"map": names[k], "p_map": "%.4g" % post[k], "p_male": "%.4g" % post[male].sum()}


def test_marthe_evid_rows_equal_frozen_marthe_rows(evid_run):
    """Same draws as the frozen rows (every column but the prior-dependent ones); the
    prior-dependent ones are those of the new sidecar's marginals under the pre-fix prior."""
    frozen = {(r["dataset"], r["case"], r["N"], r["rep"]): r for r in _frozen_rows()}
    assert len(evid_run["rows"]) == 3
    for r in evid_run["rows"]:
        assert r["method"] == "marthe_evid"
        f = frozen[(r["dataset"], r["case"], r["N"], r["rep"])]
        for k in RB.COLUMNS:
            if k == "flags":
                assert _flags(r[k]) == _flags(f[k]), (k, r[k], f[k])
            elif k != "method" and k not in PRIOR_COLS:
                assert r[k] == f[k], (k, r[k], f[k])
    side = {(str(ev["dataset"][0]), str(ev["case"][0])): ev
            for ev in map(RB.read_evidence, evid_run["sidecars"])}
    for f in frozen.values():
        ev = side.get((f["dataset"], f["case"]))
        if ev is None or f["N"] != "1000" or f["rep"] != "0":
            continue
        assert RS.stored_prior_construction(ev) == "corrected"
        assert _pre_fix_rescore(ev) == (f["call"], f["raw_call"], f["confident"],
                                        f["posterior_of_call"], f["posterior_truth"])
        fl = _flags(f["flags"], prior_dependent=True)
        assert {k: fl[k] for k in ("map", "p_map", "p_male")} == _pre_fix_flags(ev)


def test_sidecars_and_default_rescoring_reproduce_the_rows(evid_run):
    assert len(evid_run["sidecars"]) == 3
    rows = {(r["dataset"], r["case"], int(r["N"]), int(r["rep"])): r for r in evid_run["rows"]}
    for path in evid_run["sidecars"]:
        ev = RB.read_evidence(path)
        assert int(ev["format"]) == RB.EVID_FORMAT and (ev["status"] == "ok").all()
        K = ev["cond_name"].size
        assert K > 150 and ev["L_epsY"].shape == (1, K, 4) and ev["L_mix"].shape[:2] == (1, K)
        assert list(ev["cond_label"][:2]) == ["XX", "XY"]
        # the split reproduces the inference's marginal
        rec = logsumexp(ev["L_epsY"][0] + ev["epsY_lp"][0][None, :], axis=1)
        diff = np.abs(rec - ev["marginal_loglik"][0]).max()
        assert diff < 1e-6
        # default policy: the frozen row's values, bit for bit after formatting
        for pol in (RS.Policy("S1_weq"), RS.Policy("S1_w1,1,1,1")):
            (r,) = RS.rescore_sidecar(ev, pol)
            b = rows[(r["dataset"], r["case"], r["N"], r["rep"])]
            assert r["call"] == b["call"] and r["raw_call"] == b["raw_call"]
            assert RB._fmt(r["posterior_of_call"]) == b["posterior_of_call"]
            assert RB._fmt(r["posterior_truth"]) == b["posterior_truth"]
            assert RB._fmt(r["confident"]) == b["confident"]
            assert RB._fmt(r["correct"]) == b["correct"]
        # the default posterior recomputed from the stored prior and marginal is the stored one
        lp = RS.policy_log_prior(ev, RS.Policy("S1_weq"))
        assert np.array_equal(lp, ev["log_prior"][0])
        _, post, k = RS.posterior(lp, ev["marginal_loglik"][0])
        assert np.array_equal(post, ev["post"][0]) and k == ev["map_index"][0]


def test_rescore_rejects_sidecars_of_a_non_default_policy(evid_run):
    """A sidecar made with --epsY-prior / --sex-prior call options cannot be re-scored (its
    marginal carries the run's weights, its L_epsY may lack values): ValueError."""
    ev = RB.read_evidence(evid_run["sidecars"][0])
    RS.check_default_sidecar(ev)
    bad = dict(ev, epsY_lp=np.log(np.array([[1, 1, 1, 0.1]]) / 3.1))
    with pytest.raises(ValueError, match="equal epsY weights"):
        RS.rescore_sidecar(bad, RS.Policy("S1_weq"))
    L = ev["L_epsY"].copy()
    L[:, :, 3] = np.nan
    with pytest.raises(ValueError, match="equal epsY weights"):
        RS.rescore_sidecar(dict(ev, L_epsY=L), RS.Policy("S10_weq"))
    lp = ev["log_prior"].copy()
    lp[0, 2] += 1e-3
    with pytest.raises(ValueError, match="not the default"):
        RS.rescore_sidecar(dict(ev, log_prior=lp), RS.Policy("equal_weq"))


def test_rescore_cli_on_sidecars(evid_run, tmp_path):
    out = str(tmp_path / "rs")
    assert RS.main([evid_run["out"], "-o", out, "--policies", "S10_w1,1,1,0.1", "equal_weq",
                    "--compare", os.path.join(evid_run["out"], "bench.tsv")]) == 0
    md = open(os.path.join(out, "rescore.md")).read()
    assert "3 draws compared, 0 differ" in md
    assert "Incidences differing from the stored ones: none." in md
    assert "Stored (inference) priors of the sidecars: 3 corrected." in md
    assert "SAFETY (b) was not evaluated" in md
    crit = RB.read_rows(os.path.join(out, "criterion.tsv"))
    assert {r["policy"] for r in crit} == {"S1_weq", "S10_w1,1,1,0.1", "equal_weq"}
    assert all(r["verdict"] in ("incomplete", "reference", "FAIL") and r["pass_all"] == "0"
               for r in crit)


@pytest.mark.skipif(not (os.path.exists(COUNTS) and os.path.exists(WG_BUNDLE + ".npz")),
                    reason="counts file or whole-genome bundle missing")
def test_evid_cli_matches_the_cli_call(tmp_path):
    """evid_cli.py on a saved counts file: the sidecar's re-scoring under D gives the call and
    posterior of 'marthe.py call --from-counts' with the legacy prior flags; other policies
    equal their CLI options, and the CLI default (no prior options) equals CLI_DEFAULT_NAME."""
    import evid_cli
    import marthe
    side = str(tmp_path / "real.evid.npz")
    assert evid_cli.main(["--bundle", WG_BUNDLE, "-o", side, COUNTS]) == 0
    ev = RB.read_evidence(side)
    assert str(ev["marthe_args"]).startswith("--x-aneuploidy-scale 1 --epsY-prior-noY 1,1,1,1")
    RS.check_default_sidecar(ev)
    for pol, extra in (("S1_weq", list(marthe.LEGACY_PRIOR_ARGS)),
                       (RS.CLI_DEFAULT_NAME, []),
                       ("equal_weq", ["--sex-prior", "equal", "--epsY-prior-noY", "1,1,1,1"]),
                       ("S1_w1,1,1,0", ["--epsY-prior", "1,1,1,0", "--x-aneuploidy-scale", "1",
                                        "--epsY-prior-noY", "1,1,1,0"]),
                       ("SX3_wnoY1,1,1,0", ["--x-aneuploidy-scale", "3",
                                            "--epsY-prior-noY", "1,1,1,0"]),
                       ("SX10_wnoY1,1,0.3,0", ["--x-aneuploidy-scale", "10",
                                               "--epsY-prior-noY", "1,1,0.3,0"])):
        out = str(tmp_path / pol.replace(",", "-"))
        assert marthe.main(["call", "--bundle", WG_BUNDLE, "-q", "-o", out] + extra +
                           ["--from-counts", COUNTS]) == 0
        with open(out + ".summary.tsv") as fh:
            head = fh.readline().rstrip("\n").split("\t")
            row = dict(zip(head, fh.readline().rstrip("\n").split("\t")))
        lp = RS.policy_log_prior(ev, RS.Policy(pol))
        _, post, k = RS.posterior(lp, RS.policy_marginal(ev, 0, RS.Policy(pol)))
        assert str(ev["cond_name"][k]) == row["call"]
        assert abs(post[k] - float(row["posterior"])) < 1e-4, (pol, post[k], row["posterior"])
        _check_posteriors(ev, post, out + ".marthe.tsv", pol)
    # the sex-chromosome copies stored by evid_cli agree with the config fallback
    info = RS.sex_info(ev)
    assert info["source"] == "sidecar"
    ev_old = {k: v for k, v in ev.items() if not k.startswith("cond_X_") and
              not k.startswith("cond_Y_")}
    info2 = RS.sex_info(ev_old)
    assert info2["source"] == "config"
    for k in ("has_y", "x_aneu", "copies"):
        assert np.array_equal(info[k], info2[k]), k
    names = list(ev["cond_name"])
    assert [n for n, x in zip(names, info["x_aneu"]) if x] == ["klinefelter", "Turner", "XXX"]
    assert [n for n, h in zip(names, info["has_y"]) if not h] == \
        [n for n in names if n in ("unaffectedfemale", "Turner", "XXX") or n.endswith("_f")]
    # --baseline-dir: per-sample baselines (here the bundle's own one under the sample's name)
    # give the same evidence as the default; a missing one is an error
    name = str(ev["source"][0])
    bdir = tmp_path / "bl"
    bdir.mkdir()
    with pytest.raises(SystemExit, match="no baseline"):
        evid_cli.main(["--bundle", WG_BUNDLE, "-o", str(tmp_path / "x.evid.npz"),
                       "--baseline-dir", str(bdir), COUNTS])
    os.symlink(WG_BUNDLE + ".baseline.npz", str(bdir / (name + ".baseline.npz")))
    side2 = str(tmp_path / "real_bd.evid.npz")
    assert evid_cli.main(["--bundle", WG_BUNDLE, "-o", side2, "--baseline-dir", str(bdir),
                          COUNTS]) == 0
    ev2 = RB.read_evidence(side2)
    for k in ("marginal_loglik", "L_epsY", "log_prior", "post"):
        assert np.array_equal(ev[k], ev2[k]), k
    assert "--baseline-dir" in str(ev2["marthe_args"])


def _check_posteriors(ev, post, tsv, pol):
    """The rescored posterior of every karyotype == the CLI's .marthe.tsv (%.6g)."""
    rows = RB.read_rows(tsv)
    cli = {r["karyotype"]: float(r["posterior"]) for r in rows}
    mine = dict(zip([str(n) for n in ev["cond_name"]], post))
    assert set(cli) == set(mine)
    for n, p in mine.items():
        assert abs(p - cli[n]) <= 1e-5 * max(p, 1e-300) + 1e-9, (pol, n, p, cli[n])


COUNTS_F = os.path.join(C.PROJECT, "work", "counts", "hs37d5_E1",
                        "HGDP00868.hg19.flt.sort.rmdup.realign.md.counts.npz")


@pytest.mark.skipif(not (os.path.exists(COUNTS_F) and os.path.exists(WG_BUNDLE + ".npz")),
                    reason="counts file or whole-genome bundle missing")
def test_noY_policies_match_the_cli_on_a_female_library(tmp_path):
    """A female library (the epsY weights of the karyotypes without a Y act on its own call):
    rescore.py's SX<s>_wnoY<w> policies == 'marthe.py call --from-counts --x-aneuploidy-scale
    s --epsY-prior-noY w' (call and every karyotype's posterior)."""
    import evid_cli
    import marthe
    side = str(tmp_path / "f.evid.npz")
    assert evid_cli.main(["--bundle", WG_BUNDLE, "-o", side, "--truth",
                          "HGDP00868.hg19.flt.sort.rmdup.realign.md=XX", COUNTS_F]) == 0
    ev = RB.read_evidence(side)
    for pol, extra in (("SX1_wnoY1,1,1,0.1", ["--x-aneuploidy-scale", "1",
                                              "--epsY-prior-noY", "1,1,1,0.1"]),
                       ("SX3_wnoY1,1,0.3,0", ["--x-aneuploidy-scale", "3",
                                              "--epsY-prior-noY", "1,1,0.3,0"]),
                       (RS.CLI_DEFAULT_NAME, [])):                 # the CLI default
        out = str(tmp_path / pol.replace(",", "-"))
        assert marthe.main(["call", "--bundle", WG_BUNDLE, "-q", "-o", out] + extra +
                           ["--from-counts", COUNTS_F]) == 0
        lp = RS.policy_log_prior(ev, RS.Policy(pol))
        m = RS.policy_marginal(ev, 0, RS.Policy(pol))
        assert not np.array_equal(m, ev["marginal_loglik"][0])
        _, post, k = RS.posterior(lp, m)
        (r,) = RS.rescore_sidecar(ev, RS.Policy(pol))
        assert r["raw_call"] == str(ev["cond_name"][k])
        _check_posteriors(ev, post, out + ".marthe.tsv", pol)


# ------------------------------------------------------------------------------------------------
# rescore on a hand-made sidecar: per-karyotype weights, X-aneuploidy priors, SAFETY (b)
# ------------------------------------------------------------------------------------------------

def _toy_sidecar(L, truths, sources, dataset="real_toy", with_copies=True):
    """A sidecar of 5 karyotypes (unaffectedfemale, unaffectedmale, klinefelter, Turner,
    Jacobs) and draws with L_epsY = L (R, 5, 4); default priors, marginal = equal weights."""
    names = ["unaffectedfemale", "unaffectedmale", "klinefelter", "Turner", "Jacobs"]
    inc = [0.5, 0.5, 0.00153846153, 0.0004, 0.001]
    sex = ["F", "M", "M", "F", "M"]
    cls = ["", "", "M", "F", "M"]
    role = ["unaffected", "unaffected", "sexchrom", "sexchrom", "sexchrom"]
    from marthelib import config
    conds = [config.Condition(n, s, 0.0, [], c == "", "config", cls=c or None, incidence=q)
             for n, s, c, q in zip(names, sex, cls, inc)]
    conds = config.recompute_priors(conds)          # parse_config's priors
    lp = config.log_priors(conds)
    L = np.asarray(L, float)
    R = L.shape[0]
    marg = logsumexp(L + np.log(0.25), axis=2)
    lpost = lp + marg
    post = np.exp(lpost - logsumexp(lpost, axis=1, keepdims=True))
    ev = dict(cond_name=np.array(names), cond_label=np.array([C.marthe_label(n) for n in names]),
              cond_role=np.array(role), cond_sex=np.array(sex), cond_kind=np.array(["config"] * 5),
              cond_cls=np.array(cls), cond_incidence=np.array(inc),
              cond_unaffected=np.array([True, True, False, False, False]),
              dataset=np.array([dataset] * R), source=np.array(sources), transform=np.array(["identity"] * R),
              gc=np.array(["none"] * R), case=np.array(sources), truth=np.array(truths),
              N=np.full(R, 1000), rep=np.zeros(R, int), seed=np.zeros(R, int), n_pool=np.full(R, -1),
              status=np.array(["ok"] * R), log_prior=np.tile(lp, (R, 1)), marginal_loglik=marg,
              post=post, map_index=np.argmax(post, axis=1), N_used=np.full(R, 1000.0),
              L_epsY=L, epsY_lp=np.tile(np.log(np.full(4, 0.25)), (R, 1)),
              epsY=np.array([0, 1e-5, 1e-4, 1e-3]), marthe_args=np.array(""))
    if with_copies:
        ev.update(cond_X_lo=np.array([2, 1, 2, 1, 1]), cond_X_hi=np.array([2, 1, 2, 1, 1]),
                  cond_Y_lo=np.array([0, 1, 1, 0, 2]), cond_Y_hi=np.array([0, 1, 1, 0, 2]))
    return ev


def test_rescore_per_karyotype_weights_and_x_priors_on_a_toy_sidecar():
    rng = np.random.RandomState(0)
    L = rng.normal(0, 3, (3, 5, 4))
    ev = _toy_sidecar(L, ["XX", "XY", "NA"], ["a.x", "b.y", "c"])
    info = RS.sex_info(ev)
    assert list(info["has_y"]) == [False, True, True, False, True]
    assert list(info["x_aneu"]) == [False, False, True, True, False]
    # the config fallback (data/homo_sapiens.cfg) agrees on these names
    info2 = RS.sex_info({k: v for k, v in ev.items() if not k.startswith(("cond_X_", "cond_Y_"))})
    assert info2["source"] == "config"
    for k in ("has_y", "x_aneu", "copies"):
        assert np.array_equal(info[k], info2[k]), k
    pol = RS.Policy("SX10_wnoY1,1,1,0")
    m = RS.policy_marginal(ev, 1, pol)
    w = np.log(np.array([1, 1, 1, 0.0]) / 3.0, where=np.array([1, 1, 1, 0]) > 0,
               out=np.full(4, -np.inf))
    exp = ev["marginal_loglik"][1].copy()
    for k in (0, 3):
        exp[k] = logsumexp(L[1, k] + w)
    assert np.allclose(m, exp, rtol=0, atol=1e-12)
    assert np.array_equal(m[[1, 2, 4]], ev["marginal_loglik"][1][[1, 2, 4]])
    lp = RS.policy_log_prior(ev, pol)
    p0 = np.exp(ev["log_prior"][0])
    p1 = np.exp(lp)
    assert p1[2] == pytest.approx(10 * p0[2]) and p1[3] == pytest.approx(10 * p0[3])
    assert p1[4] == p0[4] and p1.sum() == pytest.approx(1.0)
    assert p1[1] == pytest.approx(p0[1] - 9 * p0[2]) and p1[0] == pytest.approx(p0[0] - 9 * p0[3])
    # the default-equivalent policy reproduces D bit for bit
    for r0, r1 in zip(RS.rescore_sidecar(ev, RS.Policy("S1_weq")),
                      RS.rescore_sidecar(ev, RS.Policy("SX1_wnoY1,1,1,1"))):
        assert r0["posterior_of_call"] == r1["posterior_of_call"] and r0["call"] == r1["call"]


def test_rescore_guards_on_a_toy_sidecar():
    """No Y bins (Y copies -1): wnoY policies are an error, not 'every karyotype is Y-less';
    no X bins: SX policies are an error; a sidecar made with --epsY-prior-noY (epsY_lp NaN,
    per-karyotype epsY_lp_k) is rejected for re-scoring."""
    rng = np.random.RandomState(1)
    L = rng.normal(0, 3, (2, 5, 4))
    ev = _toy_sidecar(L, ["XX", "XY"], ["a.x", "b.y"])
    noy = dict(ev, cond_Y_lo=np.full(5, -1), cond_Y_hi=np.full(5, -1))
    with pytest.raises(ValueError, match="no chromosome-Y bins"):
        RS.policy_marginal(noy, 0, RS.Policy("SX1_wnoY1,1,1,0"))
    RS.policy_marginal(noy, 0, RS.Policy("S1_w1,1,1,0"))           # global weights: fine
    nox = dict(ev, cond_X_lo=np.full(5, -1), cond_X_hi=np.full(5, -1), cond_incidence=
               np.array(ev["cond_incidence"]) * 1.0)
    nox["cond_name"] = np.array([str(n) for n in ev["cond_name"]])   # fresh prior-cache key
    RS._PRIOR_CACHE.clear()
    with pytest.raises(ValueError, match="no chromosome-X bins"):
        RS.policy_log_prior(nox, RS.Policy("SX3_wnoY1,1,1,1"))
    RS._PRIOR_CACHE.clear()
    RS.check_default_sidecar(ev)
    k = dict(ev, epsY_lp=np.full((2, 4), np.nan),
             epsY_lp_k=np.tile(np.log(np.full(4, 0.25)), (2, 5, 1)))
    with pytest.raises(ValueError, match="equal epsY weights"):
        RS.check_default_sidecar(k)


def test_real_safety_flips_truth_soft_and_untruthed(tmp_path):
    """SAFETY (b): a library D calls correctly must stay correct (truth label); soft-truth
    libraries count but are listed apart; without truth the euploid -> aneuploid rule; D's
    wrong calls bind nothing; required datasets missing -> incomplete."""
    L = np.full((4, 5, 4), -50.0)
    # lib1 (truth XY): D calls XY; under S100 klinefelter wins (not under S3)
    L[0, 1] = [0, 0, 0, 0]
    L[0, 4] = [-6, -6, -6, -6]          # Jacobs: prior 0.001 vs 0.497 -> D: XY; S10: still XY
    L[0, 2] = [2, 2, 2, 2]              # klinefelter: 2 nats better; S100 (x100) makes it win
    # Oase (soft, truth XY): same pattern
    L[1] = L[0]
    # lib3 (truth XX): D wrong (calls XY) -> no constraint
    L[2, 1] = [0, 0, 0, 0]
    L[2, 0] = [-5, -5, -5, -5]
    # lib4 (no truth): D euploid XX; under S100 Turner wins
    L[3, 0] = [0, 0, 0, 0]
    L[3, 3] = [4, 4, 4, 4]
    ev = _toy_sidecar(L, ["XY", "XY", "XX", "NA"], ["lib1.bam", "Oase.hg19", "lib3", "lib4"])
    d = RS.Policy("S1_weq")
    for pn in ("S1_weq", "S3_weq"):
        assert RS.real_safety([ev], RS.Policy(pn), d) == ("pass", "")
    fl = RS.real_flips([ev], RS.Policy("S100_weq"), d)
    assert sorted((f["library"], f["soft"], f["call"]) for f in fl) == \
        [("Oase", True, "XXY"), ("lib1", False, "XXY"), ("lib4", False, "X0")]
    st, det = RS.real_safety([ev], RS.Policy("S100_weq"), d)
    assert st == "FAIL" and det.startswith("lib1@real_toy:XY->XXY(klinefelter ")
    assert " soft:Oase@real_toy:XY->XXY" in det
    # main without EVID: the real-library table; a required dataset missing
    side = str(tmp_path / "toy.evid.npz")
    np.savez_compressed(side, **ev)
    out = str(tmp_path / "real")
    assert RS.main(["--real", side, "-o", out, "--policies", "S100_weq", "SX3_wnoY1,1,1,0",
                    "--require-real", "real_toy", "real_other"]) == 0
    md = open(os.path.join(out, "real_safety.md")).read()
    assert "Required real datasets missing: real_other" in md
    assert "| S100_weq | FAIL | 2 | 1 |" in md and "| S1_weq | reference | 0 | 0 |" in md
    assert "lib3@real_toy: truth XX, D XY" in md
    fl = RB.read_rows(os.path.join(out, "real_safety.tsv"))
    assert {(r["policy"], r["library"]) for r in fl} == {("S100_weq", "lib1"), ("S100_weq", "Oase"),
                                                       ("S100_weq", "lib4")}
    calls = RB.read_rows(os.path.join(out, "real_calls.tsv"))
    assert len(calls) == 3 * 4


@pytest.mark.skipif(not (os.path.exists(COUNTS) and os.path.exists(WG_BUNDLE + ".npz")
                         and os.path.exists(os.path.join(ORIG_CODE, "marthe.py"))
                         and os.path.realpath(ORIG_CODE) != os.path.realpath(C.CODE)),
                    reason="no separate unmodified code, counts file or bundle")
def test_wg_legacy_prior_outputs_byte_identical_to_unmodified_code(tmp_path):
    """marthe.py call --from-counts (whole-genome bundle, -t 1) of this code with the legacy
    prior flags (marthe.LEGACY_PRIOR_ARGS) and of the unmodified code ($MARTHE_ORIG_CODE, its
    defaults): identical .marthe.tsv / .bins.tsv, and .summary.tsv / stdout identical but for
    the output-only rule-out additions of this code (summary columns appended after the old
    ones, qc flag euploid_not_established): every old column identical, the qc_flags once that
    flag is removed (a summary of the unmodified code that already has the new columns is
    compared whole)."""
    import marthe
    e = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
             OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    outs = {}
    for tag, code, extra in (("orig", ORIG_CODE, []),
                             ("dev", C.CODE, list(marthe.LEGACY_PRIOR_ARGS))):
        o = str(tmp_path / tag / "run")
        r = subprocess.run([sys.executable, "-B", os.path.join(code, "marthe.py"), "call",
                            "--bundle", WG_BUNDLE, "-q", "-t", "1", "--bins", "-o", o]
                           + extra + ["--from-counts", COUNTS], env=e, cwd=str(tmp_path),
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert r.returncode == 0, r.stderr.decode()[-2000:]
        outs[tag] = {x: open(o + x, "rb").read() for x in (".marthe.tsv", ".summary.tsv",
                                                            ".bins.tsv")}
        outs[tag]["stdout"] = r.stdout
    a, b = outs["orig"], outs["dev"]
    assert a[".marthe.tsv"] == b[".marthe.tsv"] and a[".bins.tsv"] == b[".bins.tsv"]
    sa, sb = (x[".summary.tsv"].decode().rstrip("\n").split("\n") for x in (a, b))
    ha, hb = sa[0].split("\t"), sb[0].split("\t")
    assert hb[:len(ha)] == ha and len(sa) == len(sb)
    q = ha.index("qc_flags")
    for la, lb in zip(sa[1:], sb[1:]):
        fa, fb = la.split("\t"), lb.split("\t")[:len(ha)]
        fb[q] = _strip_flag(fb[q])
        assert fa == fb
    oa, ob = a["stdout"].decode().split("\n"), b["stdout"].decode().split("\n")
    assert len(oa) == len(ob)
    for la, lb in zip(oa, ob):
        fb = lb.split("\t")
        if len(fb) == 6:
            fb[5] = _strip_flag(fb[5])
        assert la == "\t".join(fb)


def _strip_flag(q, flag="euploid_not_established"):
    """A qc_flags value without the rule-out flag and the output-only unexplained_cnv flags
    ('-' if nothing is left)."""
    return ",".join(f for f in q.split(",")
                    if f != flag and not f.startswith("unexplained_cnv:")) or "-"


def test_criterion_incomplete_when_a_required_real_dataset_is_missing(monkeypatch):
    base = {("d1", "XX", 1000): ["XX"] * 4, ("d1", "XXY", 1000): ["XX"] * 4}
    good = dict(base)
    good[("d1", "XXY", 1000)] = ["XXY"] * 4
    d = RS.frame(_rows("S1_weq", base) + _rows("SX3_wnoY1,1,1,0", good)
                 + _rows("SX1_wnoY1,1,1,1", base))
    pols = [RS.Policy(n) for n in ("S1_weq", "SX3_wnoY1,1,1,0", "SX1_wnoY1,1,1,1")]
    ev = _toy_sidecar(np.zeros((1, 5, 4)), ["XY"], ["lib"], dataset="real_a")
    monkeypatch.setattr(RS, "real_safety", lambda evs, pol, dpol: ("pass", ""))
    crit = {r["policy"]: r for r in RS.criterion(d, pols, real_evs=[ev],
                                                 real_required=["real_a", "real_b"])}
    assert crit["SX3_wnoY1,1,1,0"]["verdict"] == "incomplete"
    assert crit["SX3_wnoY1,1,1,0"]["safety_b"] == "incomplete"
    assert crit["SX3_wnoY1,1,1,0"]["safety_b_detail"] == "missing: real_b"
    assert crit["SX1_wnoY1,1,1,1"]["verdict"] == "reference"
    crit = {r["policy"]: r for r in RS.criterion(d, pols, real_evs=[ev], real_required=["real_a"])}
    assert crit["SX3_wnoY1,1,1,0"]["verdict"] == "pass"


# ------------------------------------------------------------------------------------------------
# 2026-12-15 prior fix: pre-fix sidecars, incidences from the current config or an override
# ------------------------------------------------------------------------------------------------

def _toy_1q21(per_sex=True, inc_1q21=PRE_FIX_1Q21DEL, R=2, seed=3):
    """The toy sidecar plus the 1q21.1 deletion (_m, _f) at incidence ``inc_1q21``, its stored
    log prior made with the corrected (per_sex) or the pre-fix construction."""
    from marthelib import config
    names = ["unaffectedfemale", "unaffectedmale", "1q21_1_deletion_m", "1q21_1_deletion_f",
             "klinefelter", "Turner", "Jacobs"]
    inc = [0.5, 0.5, inc_1q21, inc_1q21, 0.00153846153, 0.0004, 0.001]
    sex = ["F", "M", "M", "F", "M", "F", "M"]
    cls = ["", "", "a", "a", "M", "F", "M"]
    role = ["unaffected", "unaffected", "autosomal", "autosomal", "sexchrom", "sexchrom",
            "sexchrom"]
    conds = [config.Condition(n, s, 0.0, [], c == "", "config", cls=c or None, incidence=q)
             for n, s, c, q in zip(names, sex, cls, inc)]
    lp = config.log_priors(config.recompute_priors(conds, per_sex=per_sex))
    L = np.random.RandomState(seed).normal(0, 3, (R, 7, 4))
    marg = logsumexp(L + np.log(0.25), axis=2)
    lpost = lp + marg
    post = np.exp(lpost - logsumexp(lpost, axis=1, keepdims=True))
    src = ["a%d" % i for i in range(R)]
    return dict(cond_name=np.array(names), cond_label=np.array([C.marthe_label(n) for n in names]),
                cond_role=np.array(role), cond_sex=np.array(sex),
                cond_kind=np.array(["config"] * 7), cond_cls=np.array(cls),
                cond_incidence=np.array(inc), cond_unaffected=np.array([True, True] + [False] * 5),
                dataset=np.array(["toy"] * R), source=np.array(src),
                transform=np.array(["identity"] * R), gc=np.array(["none"] * R),
                case=np.array(src), truth=np.array(["XY"] * R), N=np.full(R, 1000),
                rep=np.zeros(R, int), seed=np.zeros(R, int), n_pool=np.full(R, -1),
                status=np.array(["ok"] * R), log_prior=np.tile(lp, (R, 1)),
                marginal_loglik=marg, post=post, map_index=np.argmax(post, axis=1),
                N_used=np.full(R, 1000.0), L_epsY=L,
                epsY_lp=np.tile(np.log(np.full(4, 0.25)), (R, 1)),
                epsY=np.array([0, 1e-5, 1e-4, 1e-3]), marthe_args=np.array(""),
                cond_X_lo=np.array([2, 1, 1, 2, 2, 1, 1]), cond_X_hi=np.array([2, 1, 1, 2, 2, 1, 1]),
                cond_Y_lo=np.array([0, 1, 1, 0, 1, 0, 2]), cond_Y_hi=np.array([0, 1, 1, 0, 1, 0, 2]))


@pytest.fixture
def incidences_reset():
    yield
    RS.set_incidences("config")


def test_pre_fix_sidecars_are_accepted_and_rescored_with_the_corrected_prior(incidences_reset):
    """A sidecar made before the fix (M/F conditions at their incidence, 1q21.1 deletion at
    4.6e-8) passes check_default_sidecar ('pre-fix'); its policy priors are the corrected ones
    with the CURRENT config's incidences: M/F conditions at incidence x P0(sex), the 1q21.1
    deletion at 2.9e-4 x 0.5 (data/homo_sapiens.cfg), under D, S10 and SX10."""
    ev = _toy_1q21(per_sex=False)
    RS.check_default_sidecar(ev)
    assert RS.stored_prior_construction(ev) == "pre-fix"
    assert RS.stored_prior_construction(_toy_1q21(per_sex=True)) == "corrected"
    bad = dict(ev, log_prior=ev["log_prior"] + np.array([0, 0, 0, 0, 1e-3, 0, 0]))
    with pytest.raises(ValueError, match="corrected or pre-fix"):
        RS.check_default_sidecar(bad)
    names = list(ev["cond_name"])
    q = {"klinefelter": 0.00153846153, "Turner": 0.0004, "Jacobs": 0.001}
    for pol, scale in (("S1_weq", {}), ("S10_weq", dict.fromkeys(q, 10.0)),
                       ("SX10_wnoY1,1,0.3,0", {"klinefelter": 10.0, "Turner": 10.0})):
        p = np.exp(RS.policy_log_prior(ev, RS.Policy(pol)))
        for n, x in q.items():
            assert p[names.index(n)] == pytest.approx(x * scale.get(n, 1.0) * 0.5, rel=1e-12), \
                (pol, n)
        for n in ("1q21_1_deletion_m", "1q21_1_deletion_f"):
            assert p[names.index(n)] == pytest.approx(2.9e-4 * 0.5, rel=1e-12), (pol, n)
        assert p.sum() == pytest.approx(1.0, abs=1e-12)
        for s, k in (("F", 0), ("M", 1)):
            assert p[np.asarray(ev["cond_sex"]) == s].sum() == pytest.approx(0.5, rel=1e-12)
    assert RS.incidence_changes([ev]) == [("1q21_1_deletion_f", 4.6e-8, 2.9e-4),
                                          ("1q21_1_deletion_m", 4.6e-8, 2.9e-4)]
    # the stored incidences ('sidecar'): corrected per-sex scaling, the run's 1q21.1 incidence
    RS.set_incidences("sidecar")
    p = np.exp(RS.policy_log_prior(ev, RS.Policy("S1_weq")))
    assert p[names.index("1q21_1_deletion_m")] == pytest.approx(4.6e-8 * 0.5, rel=1e-12)
    assert p[names.index("klinefelter")] == pytest.approx(0.00153846153 * 0.5, rel=1e-12)
    assert RS.incidence_changes([ev]) == []
    # rescored rows: posterior = normalised exp(corrected log prior + stored marginal)
    RS.set_incidences("config")
    lp = RS.policy_log_prior(ev, RS.Policy("S1_weq"))
    for i, r in enumerate(RS.rescore_sidecar(ev, RS.Policy("S1_weq"))):
        _, post, k = RS.posterior(lp, ev["marginal_loglik"][i])
        assert r["raw_call"] == names[k]


def test_incidence_override_and_explicit_config(tmp_path, incidences_reset):
    """--incidence NAME=Q overrides one condition (autosomal: both sexes); --incidences PATH
    takes another config; a karyotype missing from the config is an error."""
    ev = _toy_1q21(per_sex=False)
    names = list(ev["cond_name"])
    RS.set_incidences("config", {"1q21_1_deletion": 1e-3, "Jacobs": 2e-3})
    inc = RS.incidences_of(ev)
    assert inc[names.index("1q21_1_deletion_m")] == inc[names.index("1q21_1_deletion_f")] == 1e-3
    assert inc[names.index("Jacobs")] == 2e-3 and inc[names.index("Turner")] == 0.0004
    p = np.exp(RS.policy_log_prior(ev, RS.Policy("S1_weq")))
    assert p[names.index("Jacobs")] == pytest.approx(2e-3 * 0.5, rel=1e-12)
    with pytest.raises(ValueError, match="no such karyotype"):
        RS.set_incidences("config", {"Nope": 1e-3})
        RS.incidences_of(ev)
    with pytest.raises(ValueError, match="not a probability"):
        RS.set_incidences("config", {"Jacobs": 2.0})
    cfgp = tmp_path / "other.cfg"
    cfgp.write_text("unaffectedfemale: X X 0.6\nunaffectedmale: X Y 0.4\n"
                    "1q21_1_deletion: a 1q21.1d 5e-4\nklinefelter: M XD 0.002\n"
                    "Turner: F Xd 0.0004\nJacobs: M YD 0.001\n")
    RS.set_incidences(str(cfgp))
    p = np.exp(RS.policy_log_prior(ev, RS.Policy("S1_weq")))
    assert p[names.index("klinefelter")] == pytest.approx(0.002 * 0.4, rel=1e-12)
    assert p[names.index("1q21_1_deletion_f")] == pytest.approx(5e-4 * 0.6, rel=1e-12)
    assert p[np.asarray(ev["cond_sex"]) == "F"].sum() == pytest.approx(0.6, rel=1e-12)
    cfgp.write_text("klinefelter: M XD 0.002\nTurner: F Xd 0.0004\n")
    RS._CFG_CACHE.clear()
    RS.set_incidences(str(cfgp))
    with pytest.raises(ValueError, match="is not in config"):
        RS.policy_log_prior(ev, RS.Policy("S1_weq"))


def test_rescore_cli_incidence_options(tmp_path, incidences_reset):
    """rescore.py main: rescore.md records the incidence source, the changed incidences and the
    pre-fix construction of the stored priors; --incidences sidecar keeps the stored ones."""
    ev = _toy_1q21(per_sex=False, R=3)
    d = tmp_path / "ev"
    d.mkdir()
    np.savez_compressed(str(d / "toy.evid.npz"), **ev)
    for extra, want in (([], "1q21_1_deletion_m 4.6e-08 -> 0.00029"),
                        (["--incidences", "sidecar"], "stored ones: none."),
                        (["--incidence", "Jacobs=0.002"], "Jacobs 0.001 -> 0.002")):
        out = str(tmp_path / ("o%d" % len(extra)))
        assert RS.main([str(d), "-o", out, "--policies", "S10_weq"] + extra) == 0
        md = open(os.path.join(out, "rescore.md")).read()
        assert want in md, (extra, md[:800])
        assert "Stored (inference) priors of the sidecars: 1 pre-fix." in md
        assert "The reference D re-scored here is not the prior" in md
    with pytest.raises(SystemExit):
        RS.main([str(d), "-o", str(tmp_path / "bad"), "--incidence", "Jacobs"])

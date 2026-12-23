"""Karyotype prior policies (config.recompute_priors, --sex-prior / --sex-aneuploidy-scale /
--x-aneuploidy-scale) and the epsY prior weights (--epsY-prior / --epsY-prior-noY): prior
arithmetic on a stub build, and the CLI on the synthetic genome of test_cli.py (the default
policy is SX10_wnoY1,1,0.3,0; the legacy flags marthe.LEGACY_PRIOR_ARGS give outputs and
posteriors identical to the unmodified code for configs without M/F conditions; since
2026-12-15 an M/F condition's prior is incidence x P(sex), see test_mf_prior_is_incidence_times_sex_fraction)."""
import math
import os
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

from marthelib import config as cfg  # noqa: E402
from marthelib import model  # noqa: E402
from test_config import BASIC, StubBuild, by_name, parse, write  # noqa: E402

SEXC = {"klinefelter": 0.00153846153, "Turner": 0.0004, "XXX": 0.001, "XXYY": 3.3e-5,
        "XXXY": 2e-5, "Jacobs": 0.001}
AUTO = {"Down": 0.001, "Cri_du_chat": 2e-5, "Williams": 6.6e-5}


@pytest.fixture
def build():
    return StubBuild()


def _arm_map():
    m = {(c, a): 30_000_000 for c in cfg.AUTOSOMES for a in "pq"}
    for c in ("13", "14", "15", "21", "22"):
        m[(c, "p")] = 0
    return m


def _check_sums(conds, frac):
    assert sum(c.prior for c in conds) == pytest.approx(1.0, abs=1e-13)
    for s in "FM":
        assert sum(c.prior for c in conds if c.sex == s) == pytest.approx(frac[s], rel=1e-12)
    assert all(c.prior > 0 for c in conds)


def test_roles_and_incidences_recorded(tmp_path, build):
    conds = parse(write(tmp_path, BASIC), build)
    d = by_name(conds)
    assert cfg.condition_role(d["unaffectedmale"]) == "unaffected"
    assert d["unaffectedmale"].incidence == 0.5 and d["unaffectedfemale"].incidence == 0.5
    for n, q in SEXC.items():
        assert cfg.condition_role(d[n]) == "sexchrom" and d[n].incidence == q
    for n, q in AUTO.items():
        for suf in ("_m", "_f"):
            assert cfg.condition_role(d[n + suf]) == "autosomal" and d[n + suf].incidence == q
    out = cfg.add_arm_conditions(conds, build, 1e-5, _arm_map())
    arms = [c for c in out if c.kind == "arm"]
    assert arms and all(cfg.condition_role(c) == "arm" and c.incidence == 1e-5 for c in arms)


def test_default_policy_bit_identical(tmp_path, build):
    conds = parse(write(tmp_path, BASIC), build)
    full = cfg.add_arm_conditions(conds, build, 1e-5, _arm_map())
    for cs in (conds, full):
        for pol, s in (("incidence", 1.0), ("incidence", 1)):
            again = cfg.recompute_priors(cs, pol, s)
            assert [c.prior for c in again] == [c.prior for c in cs]
            assert np.array_equal(cfg.log_priors(again), cfg.log_priors(cs))
    assert cfg.is_default_sex_prior("incidence", 1.0)
    assert not cfg.is_default_sex_prior("incidence", 3.0)
    assert not cfg.is_default_sex_prior("equal", 1.0)


@pytest.mark.parametrize("S", [3.0, 10.0, 30.0, 100.0])
def test_scaled_prior(tmp_path, build, S):
    text = BASIC.replace("X X 0.5", "X X 0.3").replace("X Y 0.5", "X Y 0.2")   # P0 = 0.6 / 0.4
    conds = parse(write(tmp_path, text), build)
    x = by_name(cfg.recompute_priors(conds, "incidence", S))
    frac = {"F": 0.6, "M": 0.4}
    _check_sums(x.values(), frac)
    for n, q in SEXC.items():
        assert x[n].prior == q * S * frac[x[n].sex]          # incidence per birth of that sex
    for n, q in AUTO.items():
        assert x[n + "_m"].prior == q * frac["M"] and x[n + "_f"].prior == q * frac["F"]
    for s, name in (("F", "unaffectedfemale"), ("M", "unaffectedmale")):
        others = sum(c.prior for c in x.values() if c.sex == s and not c.is_unaffected)
        assert x[name].prior == pytest.approx(frac[s] - others, rel=1e-12)
    assert by_name(conds)["Jacobs"].prior == 0.001 * 0.4      # input untouched


def test_scaled_prior_without_unaffected_mass_is_an_error(tmp_path, build):
    """Male sex-chromosome conditions of BASIC: 0.00259146 x 0.5 x S, so S = 200 still leaves
    the unaffected male prior mass (it did not before the per-sex fix) and S = 400 does not."""
    conds = parse(write(tmp_path, BASIC), build)
    cfg.recompute_priors(conds, "incidence", 200.0)
    with pytest.raises(cfg.ConfigError, match="no prior mass"):
        cfg.recompute_priors(conds, "incidence", 400.0)


def test_equal_prior(tmp_path, build):
    conds = parse(write(tmp_path, BASIC), build)
    x = by_name(cfg.recompute_priors(conds, "equal"))
    n = len(SEXC)
    m = 1.0 / (2 + n)
    nF = sum(1 for k in SEXC if x[k].sex == "F")
    frac = {"F": m * (1 + nF), "M": m * (1 + n - nF)}
    _check_sums(x.values(), frac)
    for k in SEXC:
        assert x[k].prior == m
    for k, q in AUTO.items():
        assert x[k + "_m"].prior == q * frac["M"] and x[k + "_f"].prior == q * frac["F"]
    # every sex-chromosome karyotype holds m in total: the unaffected one with its autosomal
    # conditions
    for s, name in (("F", "unaffectedfemale"), ("M", "unaffectedmale")):
        auto = sum(x[k + ("_f" if s == "F" else "_m")].prior for k in AUTO)
        assert x[name].prior + auto == pytest.approx(m, rel=1e-12)


@pytest.mark.parametrize("pol,S", [("incidence", 10.0), ("incidence", 3.0), ("equal", 1.0)])
def test_policy_before_arm_scan_equals_recompute_on_full_list(tmp_path, build, pol, S):
    """The CLI applies the policy to the config conditions and then adds the arm scan
    (setup_model); rescore.py recomputes the priors of the full default list: same priors,
    bit for bit; arm events at arm prior x P(sex)."""
    conds = parse(write(tmp_path, BASIC), build)
    cli = cfg.add_arm_conditions(cfg.recompute_priors(conds, pol, S), build, 1e-5, _arm_map())
    full = cfg.add_arm_conditions(conds, build, 1e-5, _arm_map())
    off = cfg.recompute_priors(full, pol, S)
    assert [c.name for c in cli] == [c.name for c in off]
    assert [c.prior for c in cli] == [c.prior for c in off]
    tot = {s: sum(c.prior for c in cfg.recompute_priors(conds, pol, S) if c.sex == s) for s in "FM"}
    for c in off:
        if c.kind == "arm":
            assert c.prior == 1e-5 * tot[c.sex]
    _check_sums(off, tot)


def test_policy_errors(tmp_path, build):
    conds = parse(write(tmp_path, BASIC), build)
    for pol, S in (("equal", 2.0), ("incidence", 0.5), ("incidence", float("nan")),
                   ("uniform", 1.0), ("incidence", float("inf"))):
        with pytest.raises(cfg.ConfigError):
            cfg.recompute_priors(conds, pol, S)
    hand = [cfg.Condition("unaffectedfemale", "F", 0.5, [], True, "config"),
            cfg.Condition("unaffectedmale", "M", 0.5, [], True, "config")]
    with pytest.raises(cfg.ConfigError, match="incidence"):
        cfg.recompute_priors(hand, "equal")


# ------------------------------------------------------------------------------------------------
# CLI on the synthetic genome of test_cli.py
# ------------------------------------------------------------------------------------------------

import marthe  # noqa: E402
from test_cli import _args, _read_tsv, env  # noqa: E402,F401  (module fixture)

DEV_CODE = os.path.dirname(HERE)
# the unmodified code to compare with: $MARTHE_ORIG_CODE, else <project>/code (the project is
# $MARTHE_PROJECT or the parent of this code directory), as in test_cnvflag.py / test_ruleout.py;
# absent in a clone outside the project tree (the comparisons are then skipped)
ORIG_CODE = os.environ.get("MARTHE_ORIG_CODE") or os.path.join(
    os.environ.get("MARTHE_PROJECT") or os.path.dirname(DEV_CODE), "code")


def _orig_has_legacy_defaults():
    """True if ORIG_CODE is a separate code directory from before the default prior of
    2026-12-15 (no DEFAULT_X_ANEUPLOIDY_SCALE), i.e. whose defaults are LEGACY_PRIOR_ARGS."""
    path = os.path.join(ORIG_CODE, "marthe.py")
    if not os.path.exists(path) or os.path.realpath(ORIG_CODE) == os.path.realpath(DEV_CODE):
        return False
    with open(path) as fh:
        return "DEFAULT_X_ANEUPLOIDY_SCALE" not in fh.read()


needs_legacy_orig = pytest.mark.skipif(
    not _orig_has_legacy_defaults(),
    reason="no separate unmodified code from before the default prior ($MARTHE_ORIG_CODE)")

_ORIG_DRIVER = r"""
import os, sys
orig, tests, bundle, fa, cfg_path, prefix = sys.argv[1:7]
bams = sys.argv[7:]
sys.path.insert(0, orig)
sys.path.insert(0, tests)
import marthe
from marthelib import config, prepare
import pipeline_synth as S
assert os.path.dirname(os.path.abspath(marthe.__file__)) == os.path.abspath(orig)
build = S.StubBuild()
conds = config.parse_config(cfg_path, build, resolver=lambda b, e: (e, 0, b.lengths[e]))
args = marthe.build_parser().parse_args(["call", "--bundle", bundle, "--ref", fa, "-o", prefix,
                                         "--dedup", "no", "-q", "--bins"] + bams)
code = marthe.run_call(args, prepare.load_bundle(bundle), build, fa, conds,
                       list(range(len(bams))), {})
sys.exit(code)
"""


def _run_dev(env, prefix, extra=()):
    args = _args(env, prefix, list(extra) + ["--bins"])
    code = marthe.run_call(args, env["bundle"], env["build"], env["fa"], env["conds"], [0, 1], {})
    assert code == 0
    return {ext: open(prefix + ext, "rb").read()
            for ext in (".marthe.tsv", ".summary.tsv", ".bins.tsv")}


@needs_legacy_orig
def test_legacy_prior_outputs_byte_identical_to_unmodified_code(env):
    """The legacy prior flags (marthe.LEGACY_PRIOR_ARGS: --x-aneuploidy-scale 1
    --epsY-prior-noY 1,1,1,1): the call outputs (karyotype table, summary, bins) are
    byte-identical to those of the unmodified code ($MARTHE_ORIG_CODE, run in a subprocess on
    the same bundle and BAMs, with its defaults); the summary but for the output-only rule-out
    columns and flag of this code (test_ruleout.summary_matches_old)."""
    dev = _run_dev(env, os.path.join(env["dir"], "dev", "run"), marthe.LEGACY_PRIOR_ARGS)
    prefix = os.path.join(env["dir"], "orig", "run")
    os.makedirs(os.path.dirname(prefix), exist_ok=True)
    e = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
             OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    r = subprocess.run([sys.executable, "-B", "-c", _ORIG_DRIVER, ORIG_CODE,
                        os.path.join(ORIG_CODE, "tests"), os.path.join(env["dir"], "bun"),
                        env["fa"], env["cfg"], prefix] + env["bams"], env=e,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=env["dir"])
    assert r.returncode == 0, r.stderr.decode()[-2000:]
    for ext, data in dev.items():
        if ext == ".summary.tsv":     # + the output-only rule-out columns / flag (test_ruleout)
            from test_ruleout import summary_matches_old
            assert summary_matches_old(open(prefix + ext).read(), data.decode()), ext
        else:
            assert open(prefix + ext, "rb").read() == data, ext


_ORIG_POST_DRIVER = r"""
import os, sys
import numpy as np
orig, tests, bundle, fa, cfg_path, out = sys.argv[1:7]
bams = sys.argv[7:]
sys.path.insert(0, orig)
sys.path.insert(0, tests)
import marthe
from marthelib import config, fragments, prepare
import pipeline_synth as S
assert os.path.dirname(os.path.abspath(marthe.__file__)) == os.path.abspath(orig)
build = S.StubBuild()
conds = config.parse_config(cfg_path, build, resolver=lambda b, e: (e, 0, b.lengths[e]))
args = marthe.build_parser().parse_args(["call", "--bundle", bundle, "--ref", fa, "--dedup",
                                         "no", "-q"] + bams)
bun = prepare.load_bundle(bundle)
St = marthe.setup_model(bun, build, conds, args)
res = {"log_prior": St.log_prior}
for i, b in enumerate(bams):
    sc = fragments.count(b, fa, bun, marthe.fragment_opts(args))
    r = marthe.infer_counts(sc, St, bun, fa)
    r = r[0] if isinstance(r, tuple) else r
    res["post%d" % i] = r.post
    res["marg%d" % i] = r.marginal_loglik
np.savez(out, **res)
"""


def _orig_posteriors(env, tag):
    out = os.path.join(env["dir"], tag + ".npz")
    e = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
             OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    r = subprocess.run([sys.executable, "-B", "-c", _ORIG_POST_DRIVER, ORIG_CODE,
                        os.path.join(ORIG_CODE, "tests"), os.path.join(env["dir"], "bun"),
                        env["fa"], env["cfg"], out] + env["bams"], env=e,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=env["dir"])
    assert r.returncode == 0, r.stderr.decode()[-2000:]
    return dict(np.load(out))


def _dev_posteriors(env, extra=()):
    from marthelib import fragments
    a = _args(env, os.path.join(env["dir"], "x"), list(extra))
    S = marthe.setup_model(env["bundle"], env["build"], env["conds"], a)
    out = {"log_prior": S.log_prior, "S": S}
    for i, b in enumerate(env["bams"]):
        sc = fragments.count(b, env["fa"], env["bundle"], marthe.fragment_opts(a))
        r, _ = marthe.infer_counts(sc, S, env["bundle"], env["fa"])
        out["post%d" % i], out["marg%d" % i] = r.post, r.marginal_loglik
    return out


@needs_legacy_orig
def test_legacy_prior_posteriors_bit_identical_to_unmodified_code(env):
    """--x-aneuploidy-scale 1 --epsY-prior-noY 1,1,1,1 (marthe.LEGACY_PRIOR_ARGS): log prior,
    posterior and marginal likelihood of every karyotype bit for bit those of the unmodified
    code's defaults; the new defaults differ."""
    orig = _orig_posteriors(env, "orig_post")
    leg = _dev_posteriors(env, marthe.LEGACY_PRIOR_ARGS)
    assert leg["S"].epsY_prior_k is None
    for k in ("log_prior", "post0", "marg0", "post1", "marg1"):
        assert np.array_equal(leg[k], orig[k]), k
    new = _dev_posteriors(env)
    assert not np.array_equal(new["log_prior"], orig["log_prior"])
    assert not np.array_equal(new["marg0"], orig["marg0"])        # tri2_f: no Y, noY weights


def _xopts(argv):
    return marthe.x_prior_options(marthe.build_parser().parse_args(["call"] + argv + ["x.bam"]))


def test_default_prior_policy_resolution():
    """--x-aneuploidy-scale: unset -> 10 with --sex-prior incidence at --sex-aneuploidy-scale 1,
    else 1; explicit values are kept.  --epsY-prior-noY: unset -> 1,1,0.3,0 whatever
    --epsY-prior is; explicit values are kept."""
    noY = [1.0, 1.0, 0.3, 0.0]
    assert marthe.DEFAULT_X_ANEUPLOIDY_SCALE == 10.0 and list(marthe.DEFAULT_EPSY_PRIOR_NOY) == noY
    assert marthe.LEGACY_PRIOR_ARGS == ("--x-aneuploidy-scale", "1", "--epsY-prior-noY", "1,1,1,1")
    p = marthe.build_parser().parse_args(["call", "x.bam"])
    assert p.x_aneuploidy_scale is None and p.epsY_prior_noY is None      # sentinels
    assert _xopts([]) == (10.0, noY)
    assert _xopts(["--sex-prior", "incidence", "--sex-aneuploidy-scale", "1"]) == (10.0, noY)
    assert _xopts(["--sex-prior", "equal"]) == (1.0, noY)
    assert _xopts(["--sex-aneuploidy-scale", "3"]) == (1.0, noY)
    assert _xopts(["--epsY-prior", "1,1,1,0.5"]) == (10.0, noY)
    assert _xopts(["--x-aneuploidy-scale", "3"]) == (3.0, noY)
    assert _xopts(["--x-aneuploidy-scale", "1"]) == (1.0, noY)
    assert _xopts(["--epsY-prior-noY", "1,1,1,0"]) == (10.0, [1.0, 1.0, 1.0, 0.0])
    assert _xopts(list(marthe.LEGACY_PRIOR_ARGS)) == (1.0, [1.0] * 4)
    assert _xopts(["--sex-prior", "equal", "--x-aneuploidy-scale", "1"]) == (1.0, noY)
    import argparse
    assert marthe.x_prior_options(argparse.Namespace()) == (10.0, noY)   # args without them
    assert marthe.x_prior_options(argparse.Namespace(sex_prior="equal")) == (1.0, noY)
    assert marthe.noY_weights_explicit(argparse.Namespace()) is False
    assert marthe.noY_weights_explicit(marthe.build_parser().parse_args(
        ["call", "--epsY-prior-noY", "1,1,1,1", "x.bam"])) is True


def test_default_policy_is_the_explicit_winner(env):
    """No prior options == --x-aneuploidy-scale 10 --epsY-prior-noY 1,1,0.3,0 (the
    pre-registered winner SX10_wnoY1,1,0.3,0), outputs byte for byte."""
    base = _run_dev(env, os.path.join(env["dir"], "win0", "run"))
    same = _run_dev(env, os.path.join(env["dir"], "win1", "run"),
                    ["--x-aneuploidy-scale", "10", "--epsY-prior-noY", "1,1,0.3,0",
                     "--sex-prior", "incidence", "--sex-aneuploidy-scale", "1"])
    assert same == base
    legacy = _run_dev(env, os.path.join(env["dir"], "win2", "run"), marthe.LEGACY_PRIOR_ARGS)
    assert legacy[".marthe.tsv"] != base[".marthe.tsv"]


@pytest.mark.parametrize("extra,pri", [
    (["--sex-prior", "equal"], {"klinefelter": 0.2, "Turner": 0.2, "Jacobs": 0.2}),
    (["--sex-aneuploidy-scale", "3"], {"klinefelter": 3 * 0.0015 * 0.5, "Turner": 3 * 0.0004 * 0.5,
                                       "Jacobs": 3 * 0.001 * 0.5}),
])
def test_other_sex_priors_run_with_the_default_x_scale(env, capsys, extra, pri):
    """--sex-prior equal and --sex-aneuploidy-scale 3 run without --x-aneuploidy-scale (it
    resolves to 1 for them: no error, their own priors), with the default noY weights; also
    through marthe.main (validate_args)."""
    rows = _read_tsv_run(env, "oth" + extra[-1], extra)
    got = {r["karyotype"]: float(r["prior"]) for r in rows if r["sample"] == "tri2_f"}
    for k, v in pri.items():
        assert got[k] == pytest.approx(v, rel=1e-4), k
    S = marthe.setup_model(env["bundle"], env["build"], env["conds"],
                           _args(env, os.path.join(env["dir"], "x"), extra))
    assert S.epsY_prior_k is not None
    hy = cfg.has_y(S.D, S.bins["chrom"])
    assert np.array_equal(S.epsY_prior_k[~hy], np.tile([1, 1, 0.3, 0], ((~hy).sum(), 1)))
    prefix = os.path.join(env["dir"], "othmain" + extra[-1], "run")
    os.makedirs(os.path.dirname(prefix), exist_ok=True)
    argv = ["call", "--bundle", os.path.join(env["dir"], "bun"), "-o", prefix,
            "--dedup", "no", "-q"] + extra + env["bams"]
    marthe.validate_args(marthe.build_parser().parse_args(argv))     # no UserError


def test_explicit_default_options_identical(env):
    base = _run_dev(env, os.path.join(env["dir"], "dflt", "run"))
    same = _run_dev(env, os.path.join(env["dir"], "dflt2", "run"),
                    ["--sex-prior", "incidence", "--sex-aneuploidy-scale", "1",
                     "--epsY-prior", "1,1,1,1"])
    assert same == base


def test_sex_prior_options_change_priors(env):
    rows = _read_tsv_run(env, "eq", ["--sex-prior", "equal"])
    pri = {r["karyotype"]: float(r["prior"]) for r in rows if r["sample"] == "tri2_f"}
    # synthetic config: klinefelter (M), Turner (F), Jacobs (M): m = 1/5
    for k in ("klinefelter", "Turner", "Jacobs"):
        assert pri[k] == pytest.approx(0.2, rel=1e-5)
    assert sum(pri.values()) == pytest.approx(1.0, abs=1e-5)
    rows = _read_tsv_run(env, "s10", ["--sex-aneuploidy-scale", "10"])
    pri10 = {r["karyotype"]: float(r["prior"]) for r in rows if r["sample"] == "tri2_f"}
    assert pri10["klinefelter"] == pytest.approx(0.0075, rel=1e-5)      # 10 x 0.0015 x P(male)
    assert pri10["Turner"] == pytest.approx(0.002, rel=1e-5)
    assert sum(v for k, v in pri10.items()) == pytest.approx(1.0, abs=1e-5)


def _read_tsv_run(env, tag, extra):
    prefix = os.path.join(env["dir"], tag, "run")
    _run_dev(env, prefix, extra)
    return _read_tsv(prefix + ".marthe.tsv")


def test_setup_model_priors_follow_the_policy(env):
    """setup_model applies the policy before the arm scan: its log prior equals
    config.recompute_priors on the default setup's conditions (what rescore.py does)."""
    s0 = marthe.setup_model(env["bundle"], env["build"], env["conds"],
                            _args(env, os.path.join(env["dir"], "x")))
    for extra, (pol, S) in ((["--sex-prior", "equal"], ("equal", 1.0)),
                            (["--sex-aneuploidy-scale", "30"], ("incidence", 30.0))):
        s1 = marthe.setup_model(env["bundle"], env["build"], env["conds"],
                                _args(env, os.path.join(env["dir"], "x"), extra))
        assert [c.name for c in s1.conds] == [c.name for c in s0.conds]
        assert np.array_equal(s1.log_prior, cfg.log_priors(cfg.recompute_priors(s0.conds, pol, S)))
        assert s1.grids == s0.grids
    assert [c.prior for c in env["conds"]] == [c.prior for c in
                                               cfg.recompute_priors(env["conds"])]  # untouched


def test_epsY_prior_reaches_the_model_and_matches_rescoring(env):
    """--epsY-prior sets the epsY grid weights of the inference; the posterior equals the
    default inference's evidence split re-weighted (what rescore.py does), zero weight
    included."""
    from scipy.special import logsumexp
    from marthelib import fragments
    sc = fragments.count(env["bams"][1], env["fa"], env["bundle"],
                         marthe.fragment_opts(_args(env, os.path.join(env["dir"], "x"))))
    leg = list(marthe.LEGACY_PRIOR_ARGS)
    s0 = marthe.setup_model(env["bundle"], env["build"], env["conds"],
                            _args(env, os.path.join(env["dir"], "x"), leg))
    r0, _ = marthe.infer_counts(sc, s0, env["bundle"], env["fa"], evidence="epsY")
    r00, _ = marthe.infer_counts(sc, s0, env["bundle"], env["fa"])
    assert np.array_equal(r0.post, r00.post)
    assert np.array_equal(r0.marginal_loglik, r00.marginal_loglik)
    L = r0.evidence["L_epsY"]
    assert np.abs(logsumexp(L + r0.evidence["epsY_lp"], axis=1) - r0.marginal_loglik).max() < 1e-6
    for w in ([1, 1, 1, 0.1], [1, 1, 1, 0], [1, 1, 0.3, 0.03], [5, 1, 1, 1]):
        ws = ",".join(map(str, w))      # the same weights for every karyotype (legacy policy)
        a = _args(env, os.path.join(env["dir"], "x"),
                  ["--x-aneuploidy-scale", "1", "--epsY-prior", ws, "--epsY-prior-noY", ws])
        s1 = marthe.setup_model(env["bundle"], env["build"], env["conds"], a)
        assert s1.grids["epsY_prior"] == [float(x) for x in w] and s1.epsY_prior_k is None
        r1, _ = marthe.infer_counts(sc, s1, env["bundle"], env["fa"])
        wn = np.asarray(w, float) / sum(w)
        with np.errstate(divide="ignore"):
            marg = logsumexp(np.where(wn > 0, L + np.log(wn), -np.inf), axis=1)
        np.testing.assert_allclose(marg, r1.marginal_loglik, rtol=0, atol=1e-6)
        lp = s0.log_prior + marg
        post = np.exp(lp - logsumexp(lp))
        np.testing.assert_allclose(post, r1.post, rtol=0, atol=1e-9)
        assert not np.array_equal(r1.marginal_loglik, r0.marginal_loglik)


@pytest.mark.parametrize("extra,msg", [
    (["--sex-aneuploidy-scale", "0.5"], "scale"),
    (["--sex-prior", "equal", "--sex-aneuploidy-scale", "3"], "incidence prior only"),
    (["--epsY-prior", "1,1"], "--epsY-prior needs 4"),
])
def test_prior_option_errors(tmp_path, capsys, extra, msg):
    code = marthe.main(["call", "--bundle", str(tmp_path / "b"), "-o", str(tmp_path / "o")]
                       + extra + ["x.bam"])
    assert code == 2
    assert msg in capsys.readouterr().err


@pytest.mark.parametrize("bad", ["1,1,1,-1", "a,b", "0,0,0,0", "1,1,1,inf"])
def test_epsY_prior_parse_errors(tmp_path, bad):
    with pytest.raises(SystemExit):
        marthe.build_parser().parse_args(["call", "--epsY-prior", bad, "x.bam"])


def test_grid_weights_zero_is_handled_by_the_model():
    g = model.make_grids({"epsY_prior": [1, 1, 1, 0]})
    assert np.isneginf(g.epsY_lp[3]) and np.all(np.isfinite(g.epsY_lp[:3]))
    assert np.allclose(np.exp(g.epsY_lp[:3]), 1.0 / 3)
    assert math.isclose(np.exp(g.stray_lp).sum(), 1.0)


def test_warning_when_unaffected_is_no_longer_the_most_probable(env, capsys):
    """A large --sex-aneuploidy-scale that leaves the unaffected karyotype below a condition of
    its sex is accepted with a warning (synthetic config: klinefelter 0.0015 x 0.5 x S overtakes
    unaffectedmale 0.49945 - 0.00125 S above S = 249.7); below that, no warning."""
    marthe.setup_model(env["bundle"], env["build"], env["conds"],
                       _args(env, os.path.join(env["dir"], "x"), ["--sex-aneuploidy-scale", "200"]))
    assert "is below the prior of" not in capsys.readouterr().err
    marthe.setup_model(env["bundle"], env["build"], env["conds"],
                       _args(env, os.path.join(env["dir"], "x"), ["--sex-aneuploidy-scale", "300"]))
    err = capsys.readouterr().err
    assert "unaffectedmale (0.124) is below the prior of klinefelter (0.225)" in err
    assert "unaffectedfemale" not in err


def test_baseline_learning_priors_pinned(env, monkeypatch):
    """marthe.py baseline uses the config's incidences and equal epsY weights even if the call
    defaults of --sex-prior / --sex-aneuploidy-scale / --epsY-prior are changed."""
    seen = []

    class Stop(BaseException):
        pass

    def fake_setup(bundle, build, conds, args):
        seen.append(marthe.prior_options(args))
        S = real_setup(bundle, build, conds, args)
        seen.append((S.log_prior.copy(), dict(S.grids or {})))
        raise Stop()

    real_setup = marthe.setup_model
    real_parser = marthe.build_parser

    def changed_defaults_parser():
        p = real_parser()
        parse = p.parse_args

        def parse_args(argv=None, namespace=None):
            a = parse(argv, namespace)
            if getattr(a, "cmd", None) == "call":
                a.sex_prior, a.sex_aneuploidy_scale, a.epsY_prior = "incidence", 10.0, [1, 1, 1, 0]
            return a
        p.parse_args = parse_args
        return p

    monkeypatch.setattr(marthe.genome, "load_build", lambda name: env["build"])
    monkeypatch.setattr(marthe, "load_conditions", lambda path, build: env["conds"])
    monkeypatch.setattr(marthe, "setup_model", fake_setup)
    bun = os.path.join(env["dir"], "bun")
    argv = ["baseline", "--bundle", bun, "--ref", env["fa"], "-o",
            os.path.join(env["dir"], "pin.baseline.npz"), "-q", "x.counts.npz"]
    with pytest.raises(Stop):
        marthe.main(argv)
    monkeypatch.setattr(marthe, "build_parser", changed_defaults_parser)
    assert changed_defaults_parser().parse_args(
        ["call", "--bundle", bun, "x"]).sex_aneuploidy_scale == 10.0   # the patch is effective
    with pytest.raises(Stop):
        marthe.main(argv)
    assert seen[0] == seen[2] == ("incidence", 1.0, None)
    assert np.array_equal(seen[1][0], seen[3][0]) and seen[1][1] == seen[3][1]
    assert "epsY_prior" not in seen[3][1]


# ------------------------------------------------------------------------------------------------
# X-aneuploidy scale (--x-aneuploidy-scale) and epsY weights of the karyotypes without a Y
# (--epsY-prior-noY)
# ------------------------------------------------------------------------------------------------

X_ANEU = {"klinefelter", "Turner", "XXX", "XXXY"}      # change X and nothing else


@pytest.mark.parametrize("X", [3.0, 10.0])
def test_x_aneuploidy_scale_prior(tmp_path, build, X):
    conds = parse(write(tmp_path, BASIC), build)
    d = by_name(conds)
    assert {n for n, c in d.items() if cfg.is_x_aneuploidy(c)} == X_ANEU   # not XXYY, Jacobs
    x = by_name(cfg.recompute_priors(conds, "incidence", 1.0, X))
    _check_sums(x.values(), {"F": 0.5, "M": 0.5})
    for n, q in SEXC.items():
        assert x[n].prior == (q * X * 0.5 if n in X_ANEU else q * 1.0 * 0.5), n
    for n, q in AUTO.items():
        assert x[n + "_m"].prior == q * 0.5 and x[n + "_f"].prior == q * 0.5
    for s, name in (("F", "unaffectedfemale"), ("M", "unaffectedmale")):
        extra = sum(SEXC[n] * 0.5 * (X - 1) for n in X_ANEU if d[n].sex == s)
        assert x[name].prior == pytest.approx(d[name].prior - extra, rel=1e-12)
    # before the arm scan (CLI) == on the full list (rescore.py); arm priors unchanged (P(sex))
    full = cfg.add_arm_conditions(conds, build, 1e-5, _arm_map())
    cli = cfg.add_arm_conditions(cfg.recompute_priors(conds, "incidence", 1.0, X), build, 1e-5,
                                 _arm_map())
    off = cfg.recompute_priors(full, "incidence", 1.0, X)
    assert [c.prior for c in cli] == [c.prior for c in off]
    assert [c.prior for c in off if c.kind == "arm"] == pytest.approx(
        [c.prior for c in full if c.kind == "arm"], rel=1e-12)       # P(sex) up to rounding
    # X = 1: the config's priors bit for bit
    one = cfg.recompute_priors(full, "incidence", 1.0, 1.0)
    assert [c.prior for c in one] == [c.prior for c in full]
    assert cfg.is_default_sex_prior("incidence", 1.0, 1.0)
    assert not cfg.is_default_sex_prior("incidence", 1.0, X)


def test_x_aneuploidy_scale_errors(tmp_path, build):
    conds = parse(write(tmp_path, BASIC), build)
    for pol, S, X in (("incidence", 3.0, 3.0), ("equal", 1.0, 3.0), ("incidence", 1.0, 0.5),
                      ("incidence", 1.0, float("nan")), ("incidence", 1.0, float("inf"))):
        with pytest.raises(cfg.ConfigError):
            cfg.recompute_priors(conds, pol, S, X)
    cfg.recompute_priors(conds, "incidence", 1.0, 400.0)      # per-sex scaling: still fine
    with pytest.raises(cfg.ConfigError, match="no prior mass"):
        cfg.recompute_priors(conds, "incidence", 1.0, 800.0)


def test_has_y_from_dosage(env):
    s0 = marthe.setup_model(env["bundle"], env["build"], env["conds"],
                            _args(env, os.path.join(env["dir"], "x")))
    hy = cfg.has_y(s0.D, s0.bins["chrom"])
    names = [c.name for c in s0.conds]
    assert [n for n, h in zip(names, hy) if not h] == \
        [n for n in names if n in ("unaffectedfemale", "Turner") or n.endswith("_f")]
    rng = cfg.sex_copy_ranges(s0.D, s0.bins["chrom"])
    k = names.index("Jacobs")
    assert (rng["Y"][0][k], rng["Y"][1][k], rng["X"][1][k]) == (2, 2, 1)
    assert cfg.has_y(s0.D[:, :0], np.array([], dtype=str)).sum() == 0   # no Y bins: none


def test_epsY_prior_noY_needs_y_bins(env, monkeypatch):
    """Without chromosome-Y bins every karyotype would look Y-less and the males would get the
    noY weights silently: --epsY-prior-noY is a UserError there (other options still run)."""
    chrom = np.asarray(env["bundle"].bins["chrom"]).astype(str)
    assert (chrom == "Y").any()
    monkeypatch.setattr(marthe, "model_bin_set",
                        lambda bundle, build, args: np.flatnonzero(chrom != "Y"))
    s = marthe.setup_model(env["bundle"], env["build"], env["conds"],
                           _args(env, os.path.join(env["dir"], "x"), ["--x-aneuploidy-scale", "3"]))
    assert s.epsY_prior_k is None and "Y" not in set(np.asarray(s.bins["chrom"]).astype(str))
    with pytest.raises(marthe.UserError, match="no chromosome-Y bins"):
        marthe.setup_model(env["bundle"], env["build"], env["conds"],
                           _args(env, os.path.join(env["dir"], "x"), ["--epsY-prior-noY", "1,1,1,0"]))
    # the default noY weights are not applied there (no error); explicit weights equal to the
    # others change nothing, so they need no Y bins either
    for extra in ([], list(marthe.LEGACY_PRIOR_ARGS), ["--epsY-prior-noY", "2,2,2,2"],
                  ["--epsY-prior", "1,1,1,0", "--epsY-prior-noY", "1,1,1,0"]):
        s = marthe.setup_model(env["bundle"], env["build"], env["conds"],
                               _args(env, os.path.join(env["dir"], "x"), extra))
        assert s.epsY_prior_k is None, extra


def test_explicit_legacy_x_options_identical(env):
    """The legacy policy written out in other ways: same outputs as LEGACY_PRIOR_ARGS (noY
    weights equal to the others, normalised, are no per-karyotype weights at all)."""
    base = _run_dev(env, os.path.join(env["dir"], "xdflt", "run"), marthe.LEGACY_PRIOR_ARGS)
    for i, extra in enumerate((["--x-aneuploidy-scale", "1", "--epsY-prior-noY", "3,3,3,3"],
                               ["--x-aneuploidy-scale", "1", "--epsY-prior-noY", "1,1,1,1",
                                "--epsY-prior", "1,1,1,1", "--sex-prior", "incidence"])):
        same = _run_dev(env, os.path.join(env["dir"], "xdflt%d" % (i + 2), "run"), extra)
        assert same == base, extra


def test_setup_model_x_options(env):
    """--x-aneuploidy-scale: the log prior is config.recompute_priors(x_scale) of the default
    setup's conditions (what rescore.py does), grids unchanged; --epsY-prior-noY: the
    per-karyotype weights, rows without a Y get them, the others --epsY-prior (or equal).
    No options: X-aneuploidy scale 10 and noY weights 1,1,0.3,0."""
    leg = list(marthe.LEGACY_PRIOR_ARGS)
    s0 = marthe.setup_model(env["bundle"], env["build"], env["conds"],
                            _args(env, os.path.join(env["dir"], "x"), leg))
    assert s0.epsY_prior_k is None
    assert np.array_equal(s0.log_prior, cfg.log_priors(s0.conds))
    # up to rounding: the synthetic genome's arm scan adds no event, but the CLI's arm stage still
    # recomputes P(sex) as a sum of priors (recompute_priors has no arm stage without arm events)
    assert [c.prior for c in s0.conds] == pytest.approx(
        [c.prior for c in cfg.recompute_priors(s0.conds)], rel=1e-15)
    sd = marthe.setup_model(env["bundle"], env["build"], env["conds"],
                            _args(env, os.path.join(env["dir"], "x")))
    np.testing.assert_allclose(sd.log_prior, cfg.log_priors(cfg.recompute_priors(
        s0.conds, "incidence", 1.0, 10.0)), rtol=0, atol=1e-14)
    hy0 = cfg.has_y(sd.D, sd.bins["chrom"])
    assert np.array_equal(sd.epsY_prior_k[~hy0], np.tile([1, 1, 0.3, 0], ((~hy0).sum(), 1)))
    assert np.array_equal(sd.epsY_prior_k[hy0], np.ones((hy0.sum(), 4)))
    assert sd.grids == s0.grids
    s1 = marthe.setup_model(env["bundle"], env["build"], env["conds"],
                            _args(env, os.path.join(env["dir"], "x"),
                                  ["--x-aneuploidy-scale", "10", "--epsY-prior-noY", "1,1,1,1"]))
    np.testing.assert_allclose(s1.log_prior, cfg.log_priors(cfg.recompute_priors(
        s0.conds, "incidence", 1.0, 10.0)), rtol=0, atol=1e-14)
    p0 = {c.name: c.prior for c in s0.conds}
    p1 = {c.name: c.prior for c in s1.conds}
    assert p1["klinefelter"] == pytest.approx(10 * p0["klinefelter"], rel=1e-12)
    assert p1["Turner"] == pytest.approx(10 * p0["Turner"], rel=1e-12)
    assert p1["Jacobs"] == p0["Jacobs"] and s1.grids == s0.grids and s1.epsY_prior_k is None
    hy = cfg.has_y(s0.D, s0.bins["chrom"])
    for extra, wy in ((["--epsY-prior-noY", "1,1,1,0"], [1, 1, 1, 1]),
                      (["--epsY-prior-noY", "1,1,1,0", "--epsY-prior", "1,1,1,0.5"],
                       [1, 1, 1, 0.5])):
        s2 = marthe.setup_model(env["bundle"], env["build"], env["conds"],
                                _args(env, os.path.join(env["dir"], "x"),
                                      extra + ["--x-aneuploidy-scale", "1"]))
        assert np.array_equal(s2.log_prior, s0.log_prior)
        assert s2.epsY_prior_k.shape == (len(s0.conds), 4)
        assert np.array_equal(s2.epsY_prior_k[~hy], np.tile([1, 1, 1, 0], ((~hy).sum(), 1)))
        assert np.array_equal(s2.epsY_prior_k[hy], np.tile(wy, (hy.sum(), 1)))


def test_noY_weights_reach_the_model_and_match_rescoring(env):
    """--epsY-prior-noY (and --x-aneuploidy-scale): the posterior equals the default
    inference's evidence split re-weighted for the karyotypes without a Y, with the
    recomputed priors (what rescore.py does for SX<s>_wnoY<w> policies, from sidecars made
    under the legacy prior D); no options = SX10_wnoY1,1,0.3,0."""
    from scipy.special import logsumexp
    from marthelib import fragments
    s0 = marthe.setup_model(env["bundle"], env["build"], env["conds"],
                            _args(env, os.path.join(env["dir"], "x"),
                                  list(marthe.LEGACY_PRIOR_ARGS)))
    hy = cfg.has_y(s0.D, s0.bins["chrom"])
    for b in env["bams"]:
        sc = fragments.count(b, env["fa"], env["bundle"],
                             marthe.fragment_opts(_args(env, os.path.join(env["dir"], "x"))))
        r0, _ = marthe.infer_counts(sc, s0, env["bundle"], env["fa"], evidence="epsY")
        L = r0.evidence["L_epsY"]
        for w, X, dflt in (([1, 1, 1, 0.1], 1.0, False), ([1, 1, 1, 0], 3.0, False),
                           ([1, 1, 0.3, 0], 10.0, False), ([1, 1, 0.3, 0], 10.0, True)):
            extra = [] if dflt else \
                ["--epsY-prior-noY", ",".join(map(str, w)), "--x-aneuploidy-scale", str(X)]
            s1 = marthe.setup_model(env["bundle"], env["build"], env["conds"],
                                    _args(env, os.path.join(env["dir"], "x"), extra))
            r1, _ = marthe.infer_counts(sc, s1, env["bundle"], env["fa"])
            wn = np.asarray(w, float) / sum(w)
            with np.errstate(divide="ignore"):
                m_noY = logsumexp(np.where(wn > 0, L + np.log(wn), -np.inf), axis=1)
            marg = np.where(hy, r0.marginal_loglik, m_noY)
            np.testing.assert_allclose(marg, r1.marginal_loglik, rtol=0, atol=1e-6)
            lp = cfg.log_priors(cfg.recompute_priors(s0.conds, "incidence", 1.0, X)) + marg
            post = np.exp(lp - logsumexp(lp))
            np.testing.assert_allclose(post, r1.post, rtol=0, atol=1e-9)
            assert r1.map_index == int(np.argmax(lp))


@pytest.mark.parametrize("extra,msg", [
    (["--x-aneuploidy-scale", "0.5"], "X-aneuploidy scale must be"),
    (["--sex-aneuploidy-scale", "3", "--x-aneuploidy-scale", "3"], "--x-aneuploidy-scale"),
    (["--sex-prior", "equal", "--x-aneuploidy-scale", "3"], "--x-aneuploidy-scale"),
    (["--sex-prior", "equal", "--x-aneuploidy-scale", "10"], "--x-aneuploidy-scale"),
    (["--sex-aneuploidy-scale", "3", "--x-aneuploidy-scale", "10"], "--x-aneuploidy-scale"),
    (["--epsY-prior-noY", "1,1"], "--epsY-prior-noY needs 4"),
])
def test_x_option_errors(tmp_path, capsys, extra, msg):
    code = marthe.main(["call", "--bundle", str(tmp_path / "b"), "-o", str(tmp_path / "o")]
                       + extra + ["x.bam"])
    assert code == 2
    assert msg in capsys.readouterr().err


@pytest.mark.parametrize("bad", ["1,1,1,-1", "a,b", "0,0,0,0", "1,1,1,inf"])
def test_epsY_prior_noY_parse_errors(tmp_path, bad):
    with pytest.raises(SystemExit):
        marthe.build_parser().parse_args(["call", "--epsY-prior-noY", bad, "x.bam"])


def test_baseline_learning_pins_the_x_options(env, monkeypatch):
    """marthe.py baseline pins --x-aneuploidy-scale and --epsY-prior-noY too (BASELINE_PRIOR):
    changed call defaults do not reach the baseline's Setup."""
    s0 = marthe.setup_model(env["bundle"], env["build"], env["conds"],
                            _args(env, os.path.join(env["dir"], "x"),
                                  list(marthe.LEGACY_PRIOR_ARGS)))
    seen = []

    class Stop(BaseException):
        pass

    real_setup = marthe.setup_model
    real_parser = marthe.build_parser

    def fake_setup(bundle, build, conds, args):
        seen.append(marthe.x_prior_options(args))
        S = real_setup(bundle, build, conds, args)
        seen.append((S.log_prior.copy(), S.epsY_prior_k))
        raise Stop()

    def changed_defaults_parser():
        p = real_parser()
        parse = p.parse_args

        def parse_args(argv=None, namespace=None):
            a = parse(argv, namespace)
            if getattr(a, "cmd", None) == "call":
                a.x_aneuploidy_scale, a.epsY_prior_noY = 10.0, [1, 1, 1, 0]
            return a
        p.parse_args = parse_args
        return p

    monkeypatch.setattr(marthe.genome, "load_build", lambda name: env["build"])
    monkeypatch.setattr(marthe, "load_conditions", lambda path, build: env["conds"])
    monkeypatch.setattr(marthe, "setup_model", fake_setup)
    monkeypatch.setattr(marthe, "build_parser", changed_defaults_parser)
    bun = os.path.join(env["dir"], "bun")
    with pytest.raises(Stop):
        marthe.main(["baseline", "--bundle", bun, "--ref", env["fa"], "-o",
                     os.path.join(env["dir"], "pinx.baseline.npz"), "-q", "x.counts.npz"])
    assert changed_defaults_parser().parse_args(
        ["call", "--bundle", bun, "x"]).x_aneuploidy_scale == 10.0   # the patch is effective
    assert seen[0] == (1.0, [1.0] * 4) and seen[1][1] is None
    assert np.array_equal(seen[1][0], s0.log_prior)


_ORIG_BASELINE_DRIVER = r"""
import os, sys
orig, tests, bundle, fa, cfg_path, out = sys.argv[1:7]
files = sys.argv[7:]
sys.path.insert(0, orig)
sys.path.insert(0, tests)
import marthe
from marthelib import config
import pipeline_synth as S
assert os.path.dirname(os.path.abspath(marthe.__file__)) == os.path.abspath(orig)
build = S.StubBuild()
conds = config.parse_config(cfg_path, build, resolver=lambda b, e: (e, 0, b.lengths[e]))
marthe.genome.load_build = lambda name: build
marthe.load_conditions = lambda path, b: conds
sys.exit(marthe.main(["baseline", "--bundle", bundle, "--ref", fa, "-o", out, "-q",
                      "--sex", "tri2_f=F"] + files))
"""


def test_baseline_learner_priors_unchanged(env, monkeypatch, tmp_path):
    """The baseline learner keeps the legacy prior (BASELINE_PRIOR) under the new call
    defaults: its Setup has the config's own priors (those of a call with LEGACY_PRIOR_ARGS to
    1e-14 -- the arm scan sums P(sex) anew --, not those of a default call) and no per-karyotype
    epsY weights, and the learned baseline is bit for bit that of the unmodified code
    ($MARTHE_ORIG_CODE; not checked when it is this code; since the prior fix of 2026-12-15
    only while the fix does not change which training library is called euploid)."""
    import glob
    from marthelib import baseline as baseline_mod
    cdir = str(tmp_path / "c")
    a = _args(env, str(tmp_path / "a"), ["--save-counts", cdir])
    assert marthe.run_call(a, env["bundle"], env["build"], env["fa"], env["conds"], [0, 1], {}) == 0
    files = sorted(glob.glob(os.path.join(cdir, "*.npz")))
    seen = []
    real_setup = marthe.setup_model

    def spy_setup(bundle, build, conds, args):
        S = real_setup(bundle, build, conds, args)
        seen.append(S)
        return S

    monkeypatch.setattr(marthe.genome, "load_build", lambda name: env["build"])
    monkeypatch.setattr(marthe, "load_conditions", lambda path, build: env["conds"])
    monkeypatch.setattr(marthe, "setup_model", spy_setup)
    bun = os.path.join(env["dir"], "bun")
    out = str(tmp_path / "dev.baseline.npz")
    assert marthe.main(["baseline", "--bundle", bun, "--ref", env["fa"], "-o", out, "-q",
                        "--sex", "tri2_f=F"] + files) == 0
    monkeypatch.setattr(marthe, "setup_model", real_setup)
    assert len(seen) == 1
    Sb = seen[0]
    leg = real_setup(env["bundle"], env["build"], env["conds"],
                     _args(env, str(tmp_path / "x"), list(marthe.LEGACY_PRIOR_ARGS)
                           + ["--no-screen", "--no-baseline"]))
    new = real_setup(env["bundle"], env["build"], env["conds"],
                     _args(env, str(tmp_path / "x"), ["--no-screen", "--no-baseline"]))
    assert np.array_equal(Sb.log_prior, leg.log_prior)
    np.testing.assert_allclose(Sb.log_prior, cfg.log_priors(cfg.recompute_priors(Sb.conds)),
                               rtol=0, atol=1e-14)   # rounding: see test_setup_model_x_options
    assert [c.prior for c in Sb.conds] == [c.prior for c in leg.conds]
    assert Sb.epsY_prior_k is None and leg.epsY_prior_k is None and Sb.grids == leg.grids
    assert not np.array_equal(Sb.log_prior, new.log_prior) and new.epsY_prior_k is not None
    if not os.path.exists(os.path.join(ORIG_CODE, "marthe.py")) or \
            os.path.realpath(ORIG_CODE) == os.path.realpath(DEV_CODE):
        return
    ref = str(tmp_path / "orig.baseline.npz")
    e = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
             OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    r = subprocess.run([sys.executable, "-B", "-c", _ORIG_BASELINE_DRIVER, ORIG_CODE,
                        os.path.join(ORIG_CODE, "tests"), bun, env["fa"], env["cfg"], ref]
                       + files, env=e, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       cwd=env["dir"])
    assert r.returncode == 0, r.stderr.decode()[-2000:]
    mine, theirs = baseline_mod.load(out, env["bundle"]), baseline_mod.load(ref, env["bundle"])
    for k in ("log_b", "omega2"):
        assert np.array_equal(mine[k], theirs[k]), k
    assert mine["meta"]["libraries"] == theirs["meta"]["libraries"]
    assert mine["meta"]["sexes"] == theirs["meta"]["sexes"]


# ------------------------------------------------------------------------------------------------
# 2026-12-15 prior fix: an M/F condition's incidence is per birth of its sex (prior incidence x
# P0(sex)); the shipped config's 1q21.1 deletion incidence is 2.9e-4
# ------------------------------------------------------------------------------------------------

SHIPPED_CFG = os.path.join(DEV_CODE, "data", "homo_sapiens.cfg")


@pytest.fixture(scope="module")
def shipped():
    from marthelib import genome
    b = genome.load_build("GRCh37")
    return b, cfg.parse_config(SHIPPED_CFG, b)


def _sexc_incidences():
    _, raws = cfg.read_config(SHIPPED_CFG)
    return {r.name: (r.cls, r.incidence) for r in raws if r.cls in ("M", "F")}


def test_mf_prior_is_incidence_times_sex_fraction(shipped):
    """Shipped config (P0 = 0.5 per sex): every M/F condition's prior = incidence x P0(sex),
    in parse_config, recompute_priors at S = 1 (bit for bit), S = 10 and X = 10 (X aneuploidies
    only), before and after the arm scan; the pre-fix construction (per_sex=False) is the
    incidence itself (only for checking old inferences)."""
    b, conds = shipped
    sexc = _sexc_incidences()
    assert set(sexc) == {"klinefelter", "Turner", "XXX", "XXYY", "Jacobs"}
    d = by_name(conds)
    p0 = {s: d[n].incidence for s, n in (("F", "unaffectedfemale"), ("M", "unaffectedmale"))}
    assert p0 == {"F": 0.5, "M": 0.5}
    for n, (sx, q) in sexc.items():
        assert d[n].sex == sx and d[n].incidence == q
        assert d[n].prior == q * p0[sx], n
    assert d["klinefelter"].prior == pytest.approx(0.5 / 650, rel=1e-8)
    full = cfg.add_arm_conditions(conds, b, 1e-5, _arm_map())
    for cs in (conds, full):
        same = by_name(cfg.recompute_priors(cs))
        assert [c.prior for c in cfg.recompute_priors(cs)] == [c.prior for c in cs]
        s10 = by_name(cfg.recompute_priors(cs, "incidence", 10.0))
        x10 = by_name(cfg.recompute_priors(cs, "incidence", 1.0, 10.0))
        old = by_name(cfg.recompute_priors(cs, "incidence", 1.0, per_sex=False))
        for n, (sx, q) in sexc.items():
            assert same[n].prior == q * p0[sx]
            assert s10[n].prior == q * 10.0 * p0[sx]
            xa = n in ("klinefelter", "Turner", "XXX")
            assert cfg.is_x_aneuploidy(x10[n]) == xa
            assert x10[n].prior == q * (10.0 if xa else 1.0) * p0[sx], n
            assert old[n].prior == q
        for x in (same, s10, x10, old):
            assert sum(c.prior for c in x.values()) == pytest.approx(1.0, abs=1e-13)
            for s in "FM":
                assert sum(c.prior for c in x.values() if c.sex == s) == pytest.approx(
                    p0[s], rel=1e-12)


def test_mf_prior_scaling_follows_unequal_sex_fractions(tmp_path):
    """With a header of P0(F) = 0.6, P0(M) = 0.4 the M/F conditions scale with their own sex's
    fraction, as the autosomal ones (stub build of test_config)."""
    from test_config import StubBuild as SB
    text = BASIC.replace("X X 0.5", "X X 0.3").replace("X Y 0.5", "X Y 0.2")
    conds = parse(write(tmp_path, text), SB())
    d = by_name(conds)
    for n, q in SEXC.items():
        assert d[n].prior == q * {"F": 0.6, "M": 0.4}[d[n].sex], n
    x = by_name(cfg.recompute_priors(conds, "incidence", 1.0, 3.0))
    assert x["Turner"].prior == 0.0004 * 3.0 * 0.6 and x["klinefelter"].prior == \
        0.00153846153 * 3.0 * 0.4 and x["Jacobs"].prior == 0.001 * 1.0 * 0.4


def test_shipped_1q21_deletion_incidence(shipped):
    """1q21.1 deletion: incidence 2.9e-4 (about 1 in 3,400; Sonderby et al. 2021), prior
    2.9e-4 x 0.5 per sex."""
    _, conds = shipped
    d = by_name(conds)
    for suf in ("_m", "_f"):
        assert d["1q21_1_deletion" + suf].incidence == 2.9e-4
        assert d["1q21_1_deletion" + suf].prior == 2.9e-4 * 0.5
    assert d["1q21_1_duplication_m"].prior == 0.0003 * 0.5

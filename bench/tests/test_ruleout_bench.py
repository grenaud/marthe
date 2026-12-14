"""bench/ruleout.py and the rule-out keys of the evidence sidecars (format 2,
methods.ruleout_evidence): log10_bf_vs_second / bf_alternative and the rule-out of euploid
calls (evidence: not_excluded, log10_bf_vs_ruleout, ruleout_alternative, flag, from any
sidecar; power: n_needed_euploid, format 2 only) recomputed from a sidecar under a prior
policy, against ``marthe.py call`` with that policy on the same counts (draws of real
trisomy-21 libraries, whole-genome bundle; skipped when missing), on toy sidecars, and on an
existing format 1 sidecar of the realds benchmark against the stored marginals."""
import glob
import math
import os

import numpy as np
import pytest

import common as C
import evid_cli
import methods as Me
import rescore as RS
import ruleout as RO
import run_bench as RB
import transforms as T
from test_evidence_bench import WG_BUNDLE, _toy_sidecar

SOURCES = {"HKI002": ("XY+T21", os.path.join(C.PROJECT, "work", "manuscript", "realds", "sources",
                                             "wg_HKI002.npz")),
           "LAZ019": ("XX+T21", os.path.join(C.PROJECT, "work", "manuscript", "realds", "sources",
                                             "wg_LAZ019.npz"))}
# (N, rep) per source: euploid calls at 1e3 with aneuploidies not excluded, and LAZ019 at 3e3
# reads called euploid with the trisomy already testable in expectation (n_needed_euploid <= N)
# although the data favor Down_f (log10_bf_vs_second < 0: not excluded by the evidence); each
# draw costs ~1-2 min of inference (x 3 runs)
DRAWS = {"HKI002": [(1000, 0), (1000, 1), (3000, 0)], "LAZ019": [(1000, 0), (3000, 0)]}
POLICIES = (("S1_weq", None), (RS.CLI_DEFAULT_NAME, []))


# ------------------------------------------------------------------------------------------------
# toy sidecars (format 1: no rule-out keys)
# ------------------------------------------------------------------------------------------------

def test_format1_bf_vs_second_from_evidence_and_policy_call():
    rng = np.random.RandomState(3)
    L = rng.normal(0, 2, (3, 5, 4))
    L[1, 4] = L[1, 1]                  # Jacobs identical evidence to unaffectedmale: equivalent
    L[1, 1] += 30.0                    # and the call
    L[1, 4] += 30.0
    ev = _toy_sidecar(L, ["XX", "XY", "NA"], ["a", "b", "c"])
    assert not RO.has_ruleout(ev)
    cls = RO.equivalence_classes(ev, 1)
    assert cls[4] == cls[1] and len(set(cls.tolist())) == 4
    for pol in (RS.Policy("S1_weq"), RS.Policy("SX10_wnoY1,1,0.3,0")):
        for i in range(3):
            row = RO.score_draw(ev, i, pol)
            lp = RS.policy_log_prior(ev, pol)
            m = RS.policy_marginal(ev, i, pol)
            log_post, post, k = RS.posterior(lp, m)
            assert row["call"] == str(ev["cond_name"][k])           # the policy's own call
            alt = [j for j in np.argsort(-log_post, kind="stable")
                   if j != k and RO.equivalence_classes(ev, i)[j] != RO.equivalence_classes(ev, i)[k]][0]
            assert row["bf_alternative"] == str(ev["cond_name"][alt])
            want = ((log_post[k] - log_post[alt]) - (lp[k] - lp[alt])) / math.log(10.0)
            assert row["log10_bf_vs_second"] == pytest.approx(want, abs=1e-9)
            if i == 1:
                assert row["call"] == "unaffectedmale" and row["bf_alternative"] != "Jacobs"
                # Jacobs is equivalent to the call: never excluded, BF exactly 0 (identical
                # evidence); klinefelter is excluded (BF ~ 30 / ln 10)
                assert row["not_excluded"] == "Jacobs" and row["euploid_not_established"]
                assert (row["log10_bf_vs_ruleout"], row["ruleout_alternative"]) == (0.0,
                                                                                  "Jacobs")
            # format 1: the evidence columns from the marginals, the power column NA
            if row["call"].startswith("unaffected"):
                assert row["n_needed_euploid"] is None
                want = _independent(ev, i, m, k)
                assert (row["not_excluded"], row["ruleout_alternative"],
                        row["euploid_not_established"]) == (want[0], want[2], want[3])
                assert row["log10_bf_vs_ruleout"] == pytest.approx(want[1], abs=1e-12)
            else:
                assert all(row[c] == "-" for c in ("not_excluded", "n_needed_euploid",
                                                   "log10_bf_vs_ruleout",
                                                   "ruleout_alternative"))


def _independent(ev, i, m, k):
    """(not_excluded, min log10 BF, its karyotype, flag) of the euploid call k of draw i from
    the marginals m by hand: the default rule-out names of the call's sex, equivalence =
    identical L_epsY rows, sorted by BF then index, below log10 20 or equivalent."""
    cn = np.asarray(ev["cond_name"]).astype(str)
    sex = np.asarray(ev["cond_sex"]).astype(str)
    un = np.asarray(ev["cond_unaffected"]).astype(bool)
    names = set()
    for n in ("Down", "Edwards", "Patau", "klinefelter", "Jacobs", "Turner", "XXX"):
        names |= {n, n + "_m", n + "_f"}
    ks = [j for j in range(cn.size) if cn[j] in names and sex[j] == sex[k] and not un[j]]
    L = np.asarray(ev["L_epsY"][i])
    bf = {j: (m[k] - m[j]) / math.log(10.0) for j in ks}
    srt = sorted(ks, key=lambda j: (bf[j], j))
    low = [cn[j] for j in srt if np.all(L[j] == L[k]) or bf[j] < math.log10(20.0)]
    return ",".join(low) or "-", bf[srt[0]], cn[srt[0]], bool(low)


def test_format2_rule_out_from_stored_keys():
    """The evidence columns from the marginals, the power column from the stored keys: draw 0
    excludes Turner by its evidence although it is not powered (expected log BF 1.0 < ln 20,
    n_needed 4000 > N); draw 1 is powered for klinefelter, but the data favor Jacobs (log10 BF
    -1) and klinefelter only weakly (0.5): both listed, weakest first."""
    ln10 = math.log(10.0)
    L = np.zeros((2, 5, 4))
    L[0, 0] += 20                      # draw 0: unaffectedfemale; draw 1: unaffectedmale
    L[1, 1] += 20
    L[1, 4] += 20 + 1.0 * ln10         # Jacobs: log10 BF of the call -1
    L[1, 2] += 20 - 0.5 * ln10         # klinefelter: 0.5
    ev = _toy_sidecar(L, ["XX", "XY"], ["a", "b"])
    K = 5
    elbf = np.zeros((2, 2, K))
    elbf[0, 0] = [0, 9, 9, 1.0, 9]     # vs XX: Turner (3) below ln 20
    elbf[1, 1] = [9, 0, 5.0, 9, 0.5]   # vs XY: klinefelter ok, Jacobs (4) below
    nk = np.full((2, 2, K), np.nan)
    nk[0, 0, 3] = 4000
    nk[1, 1, [2, 4]] = [300, 7000]
    ev.update(equiv_class=np.tile(np.arange(K), (2, 1)), ruleout_set=np.ones((2, K), bool),
              euploid_index=np.tile([0, 1], (2, 1)), elbf_euploid=elbf, n_needed_k=nk,
              n_needed_euploid=np.array([[4000, np.nan], [np.nan, 7100]]))
    assert RO.has_ruleout(ev)
    pol = RS.Policy("S1_weq")
    r0, r1 = RO.score_draw(ev, 0, pol), RO.score_draw(ev, 1, pol)
    assert (r0["call"], r0["not_excluded"], r0["n_needed_euploid"], r0["ruleout_alternative"],
            r0["euploid_not_established"]) == ("unaffectedfemale", "-", 4000, "Turner", False)
    assert r0["log10_bf_vs_ruleout"] == pytest.approx(20 / ln10)
    assert (r1["call"], r1["not_excluded"], r1["n_needed_euploid"], r1["ruleout_alternative"],
            r1["euploid_not_established"]) == ("unaffectedmale", "Jacobs,klinefelter", 7100,
                                               "Jacobs", True)
    assert r1["log10_bf_vs_ruleout"] == pytest.approx(-1.0)
    # a subset: the largest per-karyotype value of n_needed
    sub = RO.score_draw(ev, 1, pol, ["klinefelter"])
    assert (sub["not_excluded"], sub["n_needed_euploid"], sub["euploid_not_established"]) == \
        ("klinefelter", 300, True)
    assert sub["log10_bf_vs_ruleout"] == pytest.approx(0.5)
    # a female-only list on a male call: nothing checked; none: nothing checked
    for names in (["Turner"], []):
        r = RO.score_draw(ev, 1, pol, names)
        assert (r["not_excluded"], r["log10_bf_vs_ruleout"], r["n_needed_euploid"],
                r["euploid_not_established"]) == ("-", "-", "-", False)
    with pytest.raises(ValueError):
        RO.score_draw(ev, 1, pol, ["unaffectedmale"])
    # the same sidecar as format 1: the evidence columns unchanged, n_needed NA
    old = {k: v for k, v in ev.items() if k not in RB.RULEOUT_KEYS}
    for i, r in ((0, r0), (1, r1)):
        o = RO.score_draw(old, i, pol)
        assert o["n_needed_euploid"] is None
        assert {c: o[c] for c in RO.COLUMNS if c != "n_needed_euploid"} == \
            {c: r[c] for c in RO.COLUMNS if c != "n_needed_euploid"}


def test_rule_out_names_validated_before_any_draw(monkeypatch, capsys):
    """An unknown or unaffected --rule-out name is rejected even when no draw is called
    euploid (rule_out returns early for those): ValueError from score, a parser error (exit 2,
    no traceback) from main, as marthe.py call --rule-out; valid names still score."""
    L = np.zeros((2, 5, 4))
    L[:, 4] += 30.0                    # both draws called Jacobs (not euploid)
    ev = _toy_sidecar(L, ["XYY", "XYY"], ["a", "b"])
    pol = RS.Policy("S1_weq")
    assert all(RO.score_draw(ev, i, pol)["call"] == "Jacobs" for i in range(2))
    for bad in (["Jacobs", "Foo"], ["unaffectedmale"]):
        with pytest.raises(ValueError, match="--rule-out"):
            RO.score([ev], [pol], bad)
    assert len(RO.score([ev], [pol], ["Jacobs", "Turner"])) == 2
    assert len(RO.score([ev], [pol], [])) == 2
    monkeypatch.setattr(RS, "find_sidecars", lambda paths: ["toy.evid.npz"])
    monkeypatch.setattr(RB, "read_evidence", lambda path: ev)
    with pytest.raises(SystemExit) as exc:
        RO.main(["toy.evid.npz", "-o", os.devnull, "--policies", "S1_weq",
                 "--rule-out", "Jacobs,Foo"])
    assert exc.value.code == 2
    assert "--rule-out: no karyotype named 'Foo'" in capsys.readouterr().err


REAL_V1 = os.path.join(C.PROJECT, "work", "manuscript", "realds", "bench", "real_karyotypes")


@pytest.mark.skipif(not os.path.isdir(REAL_V1), reason="realds benchmark sidecars missing")
def test_format1_real_sidecars_match_the_marginals():
    """Existing (format 1) sidecars of the realds benchmark, trisomic and euploid libraries at
    1e3-1e5 reads, under D and the CLI default: the evidence columns equal a computation by
    hand from the policy's marginals."""
    paths = []
    for N in (1000, 3000, 10000, 100000):
        for src in ("YUN039", "CRU001", "Ajv58", "prs012WGC"):
            paths += sorted(glob.glob(os.path.join(REAL_V1, "N%d" % N, src + "~*.evid.npz")))[:1]
    assert paths
    n_eu = n_flag = 0
    for p in paths:
        ev = RB.read_evidence(p)
        assert not RO.has_ruleout(ev)
        for pol in (RS.Policy("S1_weq"), RS.Policy(RS.CLI_DEFAULT_NAME)):
            for i in np.flatnonzero(np.asarray(ev["status"]) == "ok"):
                i = int(i)
                row = RO.score_draw(ev, i, pol)
                m = RS.policy_marginal(ev, i, pol)
                if pol.name == "S1_weq":
                    np.testing.assert_array_equal(m, ev["marginal_loglik"][i])
                k = int(np.argmax(RS.policy_log_prior(ev, pol) + m))
                assert row["call"] == str(ev["cond_name"][k])
                if not row["call"].startswith("unaffected"):
                    assert row["not_excluded"] == "-"
                    continue
                n_eu += 1
                n_flag += row["euploid_not_established"]
                want = _independent(ev, i, m, k)
                assert (row["not_excluded"], row["ruleout_alternative"],
                        row["euploid_not_established"]) == (want[0], want[2], want[3])
                assert row["log10_bf_vs_ruleout"] == pytest.approx(want[1], abs=1e-12)
                assert row["n_needed_euploid"] is None
    assert n_eu > 0 and 0 < n_flag < n_eu


# ------------------------------------------------------------------------------------------------
# whole genome: sidecar + helper vs the CLI on draws of real trisomy 21 libraries
# ------------------------------------------------------------------------------------------------

need_wg = pytest.mark.skipif(
    not (os.path.exists(WG_BUNDLE + ".npz") and all(os.path.exists(p) for _, p in
                                                     SOURCES.values())),
    reason="whole-genome bundle or realds sources missing")


@pytest.fixture(scope="module")
def drawn(tmp_path_factory):
    from marthelib import fragments
    d = tmp_path_factory.mktemp("ruleout_draws")
    m = Me.Marthe(WG_BUNDLE)
    paths = []
    for name, (truth, npz) in SOURCES.items():
        s = C.Source(npz)
        m.prepare_truncated(s.meta.get("trunc_R"))
        for N, rep in DRAWS[name]:
            idx, _ = T.draw(s, "identity", "none", N, C.seed_of("ruleout_test", name, N, rep))
            sc = m.counts(s, idx)
            p = str(d / ("%s_N%d_r%d.counts.npz" % (name, N, rep)))
            fragments.save_counts(p, sc, m.bundle, "%s_N%d_r%d" % (name, N, rep), "draw")
            paths.append(p)
    side = str(d / "draws.evid.npz")
    assert evid_cli.main(["--bundle", WG_BUNDLE, "-o", side] + paths) == 0
    return dict(dir=d, counts=paths, side=side)


@need_wg
def test_sidecar_format2_keys(drawn):
    ev = RB.read_evidence(drawn["side"])
    assert int(ev["format"]) == 2 and RO.has_ruleout(ev)
    RS.check_default_sidecar(ev)
    R, K = ev["marginal_loglik"].shape
    assert ev["elbf_euploid"].shape == (R, 2, K) and ev["n_needed_euploid"].shape == (R, 2)
    names = np.asarray(ev["cond_name"]).astype(str)
    assert set(names[ev["ruleout_set"][0]]) == {"Down_m", "Down_f", "Edwards_m", "Edwards_f",
                                                 "Patau_m", "Patau_f", "klinefelter", "Jacobs",
                                                 "Turner", "XXX"}
    eu = ev["euploid_index"][0]
    assert list(names[eu]) == ["unaffectedfemale", "unaffectedmale"]
    for i in range(R):
        assert np.all(ev["elbf_euploid"][i][[0, 1], eu] == 0.0)
        # per-karyotype n_needed only for the rule-out karyotypes of that euploid's sex; the
        # joint value is their maximum here (no region-model non-monotonicity at these values)
        for r, sx in enumerate("FM"):
            ks = np.flatnonzero(ev["ruleout_set"][i] & (ev["cond_sex"] == sx))
            nk = ev["n_needed_k"][i][r]
            assert np.all(~np.isnan(nk[ks])) and np.all(np.isnan(np.delete(nk, ks)))
            assert ev["n_needed_euploid"][i][r] >= np.max(nk[ks])


def _cli(drawn, tag, extra):
    import marthe
    out = str(drawn["dir"] / tag)
    assert marthe.main(["call", "--bundle", WG_BUNDLE, "-q", "-o", out] + extra +
                       ["--from-counts"] + drawn["counts"]) == 0
    with open(out + ".summary.tsv") as fh:
        head = fh.readline().rstrip("\n").split("\t")
        return {r["sample"]: r for r in (dict(zip(head, line.rstrip("\n").split("\t")))
                                         for line in fh)}


@need_wg
@pytest.mark.parametrize("pol,extra", POLICIES)
def test_helper_matches_the_cli(drawn, pol, extra):
    """Under the sidecar's own policy D the helper reproduces the CLI exactly (the log10 BFs to
    1e-5, every other column identically); under the CLI default policy the call, the BFs and
    the evidence columns still exactly (the policy's marginals), n_needed_euploid from D's
    nuisance fit within 2 %.  The same sidecar without its rule-out keys (format 1): the same
    evidence columns, n_needed_euploid NA."""
    import marthe
    ev = RB.read_evidence(drawn["side"])
    cli = _cli(drawn, pol.replace(",", "-"),
               list(marthe.LEGACY_PRIOR_ARGS) if extra is None else extra)
    rows = RO.score([ev], [RS.Policy(pol)])
    old = {k: v for k, v in ev.items() if k not in RB.RULEOUT_KEYS}
    for r, o in zip(rows, RO.score([old], [RS.Policy(pol)])):
        assert {c: o[c] for c in RO.COLUMNS if c != "n_needed_euploid"} == \
            {c: r[c] for c in RO.COLUMNS if c != "n_needed_euploid"}
        assert o["n_needed_euploid"] == ("-" if r["n_needed_euploid"] == "-" else None)
    assert len(rows) == len(cli) == len(drawn["counts"])
    n_euploid = 0
    for r in rows:
        c = cli[r["source"]]
        assert r["call"] == c["call"]
        assert r["posterior"] == pytest.approx(float(c["posterior"]), abs=1e-4)
        assert r["bf_alternative"] == c["bf_alternative"]
        assert r["log10_bf_vs_second"] == pytest.approx(float(c["log10_bf_vs_second"]),
                                                        rel=1e-5, abs=1e-5)
        assert r["not_excluded"] == c["not_excluded"]
        assert r["ruleout_alternative"] == c["ruleout_alternative"]
        if c["log10_bf_vs_ruleout"] == "-":
            assert r["log10_bf_vs_ruleout"] == "-"
        else:
            assert r["log10_bf_vs_ruleout"] == pytest.approx(float(c["log10_bf_vs_ruleout"]),
                                                             rel=1e-5, abs=1e-5)
        assert r["euploid_not_established"] == ("euploid_not_established" in c["qc_flags"])
        if r["n_needed_euploid"] == "-":
            assert c["n_needed_euploid"] == "-"
            continue
        n_euploid += 1
        if extra is None:
            assert output_fmt(r["n_needed_euploid"]) == c["n_needed_euploid"]
        elif c["n_needed_euploid"] == "inf":
            assert r["n_needed_euploid"] == math.inf
        else:
            assert abs(r["n_needed_euploid"] / float(c["n_needed_euploid"]) - 1) < 0.02
    assert n_euploid >= 1                 # some trisomic draw is called euploid at 1e3 reads


def output_fmt(x):
    from marthelib import output
    return output.fmt(x)


@need_wg
def test_ruleout_cli(drawn, tmp_path):
    out = str(tmp_path / "ro.tsv")
    assert RO.main([drawn["side"], "-o", out, "--policies", "S1_weq",
                    RS.CLI_DEFAULT_NAME]) == 0
    with open(out) as fh:
        head = fh.readline().rstrip("\n").split("\t")
        rows = [dict(zip(head, line.rstrip("\n").split("\t"))) for line in fh]
    assert tuple(head) == RO.COLUMNS and len(rows) == 2 * len(drawn["counts"])

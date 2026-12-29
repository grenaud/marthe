"""Fast tests of the benchmark harness: labels, seeds, transforms, draws, competitor adapters,
ChASM counts and result conversion."""
import os

import numpy as np
import pytest

import common as C
import methods as Me
import transforms as T


def test_labels():
    assert C.marthe_label("unaffectedfemale") == "XX"
    assert C.marthe_label("Down_m") == "XY+T21" and C.marthe_label("Down_f") == "XX+T21"
    assert C.marthe_label("klinefelter") == "XXY" and C.marthe_label("Jacobs") == "XYY"
    assert C.marthe_label("Turner") == "X0" and C.marthe_label("Edwards_f") == "XX+T18"
    for n in ("cri_du_chat_fullp_m", "cri_du_chat_5p13_3_m", "cri_du_chat_5p15_2_m", "arm_5p_loss_m"):
        assert C.marthe_label(n) == "XY+del5p"
    assert C.marthe_label("DiGeorge_f") == "XX+DiGeorge"
    assert C.truth_from_name("/x/criduchat_0_01.bam") == "XY+del5p"
    assert C.truth_from_name("Down_1.bam") == "{sex}+T21"
    assert C.truth_from_name("nonAffectedMale_0_5") == "XY" and C.truth_from_name("foo") is None
    assert C.split_label("XY+T21") == ("XY", "T21") and C.split_label("NA") == (None, None)
    assert C.label_sex("XXY") == "M" and C.label_sex("X0") == "F" and C.is_euploid("XX")
    assert not C.is_euploid("XX+T21")


def test_seeds_deterministic():
    a = C.seed_of("ds", "case", 1000, 3)
    assert a == C.seed_of("ds", "case", 1000, 3) and a != C.seed_of("ds", "case", 1000, 4)
    assert 0 <= a < 2 ** 63


def test_transform_truth():
    assert T.transform_truth("XY", "T21") == "XY+T21"
    assert T.transform_truth("XY", "XXY") == "XXY" and T.transform_truth("XX", "X0") == "X0"
    assert T.transform_truth("XX", "del5p") == "XX+del5p"
    assert T.transform_truth("XY+T21", "identity") == "XY+T21"
    for src, tr in (("XX", "XXY"), ("XY", "X0"), ("XY+T21", "T18"), ("XX", "bogus")):
        with pytest.raises(ValueError):
            T.transform_truth(src, tr)


@pytest.mark.parametrize("tr,keep", [("T21", {"21": 1, "1": 2 / 3, "X": 2 / 3, "MT": 2 / 3}),
                                     ("XXY", {"X": 1, "1": .5, "Y": .5}),
                                     ("XYY", {"Y": 1, "X": .5, "7": .5}),
                                     ("X0", {"X": .5, "1": 1, "Y": 1}),
                                     ("XXX", {"X": 1, "2": 2 / 3, "Y": 2 / 3})])
def test_keep_prob(fake_sources, tr, keep):
    s = C.Source(fake_sources["male"])
    p = T.keep_prob(s, s.pool, tr)
    canon = s.cols["canon"][s.pool]
    for c, v in keep.items():
        code = C.OTHER if c == "MT" else C.CANON_INDEX[c]
        assert np.allclose(p[canon == code], v)


def test_del5p_only_p_arm(fake_sources):
    s = C.Source(fake_sources["female"])
    p = T.keep_prob(s, s.pool, "del5p")
    c5 = s.cols["canon"][s.pool] == C.CANON_INDEX["5"]
    pos = s.cols["pos"][s.pool]
    cen = T._chr5_p_end("GRCh37")
    assert 40e6 < cen < 50e6
    assert np.all(p[c5 & (pos < cen)] == 0.5) and np.all(p[~(c5 & (pos < cen))] == 1)


def test_gc_weights():
    rng = np.random.default_rng(0)
    g = np.r_[rng.normal(0.42, 0.06, 5000), np.nan]
    for mode in ("bump", "exp"):
        for _ in range(20):
            par = T.sample_gc_params(rng, mode)
            w = T.gc_weights(g, par)
            assert np.all((w >= 0) & (w <= 1)) and w.max() > 0.95
            assert np.isclose(w[-1], w[:-1].mean())
            if mode == "bump":
                assert 0.35 <= par["mu"] <= 0.55 and 0.05 <= par["sd"] <= 0.12
            else:
                assert abs(par["slope"]) <= 8
    assert T.sample_gc_params(rng, "none") is None


def test_draw_identical_and_without_replacement(fake_sources):
    s = C.Source(fake_sources["male"])
    a, ia = T.draw(s, "XXY", "random", 5000, 123)
    b, ib = T.draw(s, "XXY", "random", 5000, 123)
    c, _ = T.draw(s, "XXY", "random", 5000, 124)
    assert np.array_equal(a, b) and ia == ib and not np.array_equal(a, c)
    assert a.size == 5000 and np.unique(a).size == 5000
    assert np.all(np.isin(a, s.pool)) and not s.cols["dup"][a].any()
    none, info = T.draw(s, "identity", "none", s.pool.size + 1, 1)
    assert none is None and info["n_candidates"] == s.pool.size


def test_draw_thinning_ratio(fake_sources):
    """XXY from a male: X / autosome ratio doubles in expectation."""
    s = C.Source(fake_sources["male"])
    i0, _ = T.draw(s, "identity", "none", 15000, 5)
    i1, _ = T.draw(s, "XXY", "none", 15000, 5)
    r = []
    for idx in (i0, i1):
        cn = s.cols["canon"][idx]
        r.append((cn == C.I_X).sum() / (cn < 22).sum())
    assert 1.6 < r[1] / r[0] < 2.5


def test_competitors_on_draws(fake_sources):
    m, f = C.Source(fake_sources["male"]), C.Source(fake_sources["female"])
    im, _ = T.draw(m, "identity", "none", 30000, 1)
    if_, _ = T.draw(f, "identity", "none", 30000, 1)
    ix, _ = T.draw(m, "XXY", "none", 15000, 1)
    assert Me.run_rx(m, im)["call"] == "XY" and Me.run_rx(f, if_)["call"] == "XX"
    assert Me.run_ry(f, if_)["call"] == "XX"
    k = Me.run_karyo(f, if_)
    assert k["call"] == "XX" and k["confident"] and k["n_used"] > 0
    # KaryoRxRy is calibrated on real data: only check it runs and reports its statistics
    for src, idx in ((m, im), (m, ix)):
        r = Me.run_karyo(src, idx)
        assert "Rx=" in r["flags"] and r["method"] == "KaryoRxRy"
    cnt = Me.contig_counts(m, im, 30)
    assert sum(cnt.values()) == int((m.cols["mapq"][im] >= 30).sum())


def test_chasm_counts_filters(fake_sources):
    s = C.Source(fake_sources["male"])
    idx, _ = T.draw(s, "identity", "none", 20000, 9)
    c = Me.chasm_counts(s, idx)
    sel = idx[(s.cols["mapq"][idx] >= 25) & (s.cols["seq_len"][idx] >= 35)]
    cn = s.cols["canon"][sel]
    assert c.shape == (24,) and c.sum() == int((cn < 24).sum())
    assert c[C.I_Y] == int((cn == C.I_Y).sum())
    assert Me.chasm_names_ok(s)


def test_chasm_probabilities_survive_threshold_reanalysis():
    for low, cutoff in [(0.94996, 0.95), (0.98996, 0.99)]:
        for pa, ps in [(low, 1.0), (1.0, low), (cutoff, cutoff)]:
            row = Me.chasm_row(dict(sca_call="XY", autosomal_call="Trisomy 21",
                                    automsomal_maxP=str(pa), sca_maxP=str(ps),
                                    sca_total="70000"), "XY+T21")
            flags = dict(s.split("=", 1) for s in row["flags"].split(";") if "=" in s)
            saved = float(flags["autoP"]), float(flags["scaP"])
            assert saved == (pa, ps)
            assert (min(saved) >= cutoff) == (min(pa, ps) >= cutoff)
            assert row["confident"] == (min(saved) >= Me.CHASM_CONF)


def test_chasm_row_conversion():
    r = {"sca_call": "XY", "autosomal_call": "Trisomy 21", "automsomal_maxP": "0.99",
         "sca_maxP": "0.97", "Posterior_XY": "0.97", "Posterior_21": "0.99", "Posterior_N": "0.01",
         "sca_total": "70000", "unusual": "FALSE", "C_call": "No Sig XX+XY", "error": "NA"}
    x = Me.chasm_row(r, "XY+T21")
    assert x["call"] == "XY+T21" and x["confident"]
    assert np.isclose(x["posterior_of_call"], 0.99 * 0.97) and np.isclose(x["posterior_truth"], 0.97 * 0.99)
    y = Me.chasm_row(dict(r, sca_total="5000", automsomal_maxP="0.6"), "XY")
    assert not y["confident"] and "below_chasm_min_reads_6e4" in y["flags"]
    assert np.isclose(y["posterior_truth"], 0.97 * 0.01)
    assert Me.chasm_row(r, "XY+del5p")["posterior_truth"] == 0.0
    e = Me.chasm_row({"error": "boom"}, "XX")
    assert e["call"] == "NA" and "chasm_error=boom" in e["flags"]
    assert Me.chasm_row(None, "XX")["call"] == "NA"


def test_marthe_dedup_single_end_only(fake_sources, tmp_path):
    """The marthe adapter deduplicates only single-end reads, as the CLI (qlen >= 0): position
    duplicates among paired reads are kept."""
    import shutil
    src = str(tmp_path / "s.npz")
    shutil.copy(fake_sources["male"], src)
    shutil.copy(C.meta_path(fake_sources["male"]), C.meta_path(src))
    s = C.Source(src)
    cols = dict(s.cols)
    n = cols["canon"].size
    cols["passes"] = np.ones(n, bool)
    cols["stratum"] = np.zeros(n, np.int32)
    cols["bin"] = np.zeros(n, np.int32)
    k = np.arange(200)
    cols = {c: np.r_[v, v[k]] for c, v in cols.items()}      # 200 exact position duplicates
    paired = np.zeros(n + 200, bool)
    paired[k[:100]] = paired[n + k[:100]] = True             # 100 of the duplicate pairs paired
    cols["paired"] = paired
    np.savez_compressed(src, **cols)
    s = C.Source(src)
    s.meta["marthe_dedup_auto"] = True
    m = Me.Marthe.__new__(Me.Marthe)
    m.B = 1
    sc = m.counts(s, np.arange(n + 200))
    assert sc.stats["dedup_removed"] == 100 and sc.N == n + 100
    assert m.counts(s, np.arange(n + 200), dedup=False).N == n + 200
    # the competitors use the same rule
    assert Me.competitor_reads(s, np.arange(n + 200))[1] == 100


def test_gc_ext_covariate(fake_sources, tmp_path):
    """gc_cov: ext thins on the gc_ext column (another covariate than marthe's strata GC);
    extended_gc = GC of the window +- pad on the FASTA."""
    import make_source
    s = C.Source(fake_sources["female"])
    a, ia = T.draw(s, "identity", "exp", 5000, 3)
    b, ib = T.draw(s, "identity", "exp", 5000, 3, gc_cov="ext")
    assert ia["gc"]["slope"] == ib["gc"]["slope"] and not np.array_equal(a, b)
    assert "cov=ext" in T.gc_desc(ib["gc"]) and "cov" not in T.gc_desc(ia["gc"])
    with pytest.raises(ValueError):
        T.gc_values(s, s.pool, "bogus")
    rng = np.random.default_rng(0)
    seq = "".join(rng.choice(list("ACGTN"), size=3000, p=[.3, .2, .2, .25, .05]))
    fa = tmp_path / "t.fa"
    fa.write_text(">c1\n" + "\n".join(seq[i:i + 60] for i in range(0, 3000, 60)) + "\n")
    start = np.array([0, 100, 1500, 2950])
    length = np.array([50, 0, 70, 50])
    g = make_source.extended_gc([str(fa)], ["c1"], np.zeros(4, int), start, length, pad=150, block=1000)
    for i in range(4):
        w = seq[max(0, start[i] - 150):min(3000, start[i] + max(length[i], 1) + 150)]
        acgt = sum(ch in "ACGT" for ch in w)
        assert np.isclose(g[i], sum(ch in "GC" for ch in w) / acgt, atol=1e-6)
    assert np.isnan(make_source.extended_gc([str(fa)], ["c2"], np.zeros(1, int), start[:1], length[:1]))[0]


def test_spec_env_expansion(tmp_path, monkeypatch):
    """load_spec expands ${NAME} from the environment (render_spec.py rules); MARTHE_WORK
    defaults to <PROJECT>/work; an unset variable is an error naming it."""
    env = {"MARTHE_WORK": "/w", "X_DIR": "/x"}
    txt = "a: ${MARTHE_WORK}/b\nc: ${X_DIR}/d\ne: $X_DIR\nf: $${X_DIR}\n"
    assert C.expand_spec_vars(txt, env) == "a: /w/b\nc: /x/d\ne: $X_DIR\nf: ${X_DIR}\n"
    assert C.expand_spec_vars("${MARTHE_WORK}/s", {}) == os.path.join(C.PROJECT, "work") + "/s"
    assert C.expand_spec_vars("${MARTHE_WORK}", {"MARTHE_WORK": ""}) == os.path.join(C.PROJECT, "work")
    with pytest.raises(ValueError, match="NOPE_A, NOPE_B"):
        C.expand_spec_vars("${NOPE_B} ${NOPE_A} ${NOPE_B}", {})
    monkeypatch.setenv("MARTHE_WORK", str(tmp_path / "w"))
    p = tmp_path / "s.json"
    p.write_text('{"bundle": "${MARTHE_WORK}/bundles/b", "sources": {}}')
    assert C.load_spec(str(p))["bundle"] == str(tmp_path / "w") + "/bundles/b"
    monkeypatch.delenv("BENCH_TEST_UNSET_VAR", raising=False)
    p.write_text('{"bundle": "${BENCH_TEST_UNSET_VAR}/b"}')
    with pytest.raises(ValueError, match="BENCH_TEST_UNSET_VAR"):
        C.load_spec(str(p))


def test_evid_spec_paths_follow_marthe_work(monkeypatch):
    """specs/full_v1_evid.yaml holds no absolute path: every path is under $MARTHE_WORK."""
    pytest.importorskip("yaml")
    monkeypatch.setenv("MARTHE_WORK", "/some/work")
    spec = C.load_spec(os.path.join(C.BENCH, "specs", "full_v1_evid.yaml"))
    paths = [spec["bundle"]] + list(spec["sources"].values())
    paths += [v for ds in spec["datasets"] if isinstance(ds.get("baseline"), dict)
              for v in ds["baseline"].values() if v not in ("none", "default")]
    assert len(paths) > 20 and all(p.startswith("/some/work/") for p in paths)

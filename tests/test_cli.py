"""Integration of the modules behind marthe.py on the synthetic genome of pipeline_synth:
bundle -> BAMs -> run_call (counting, truncated M, arm scan, inference, output files), the
forked worker path, GenMap input handling, friendly errors and output helpers."""
import os
import random
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import pipeline_synth as S  # noqa: E402
import marthe  # noqa: E402
from marthelib import config, genmap, output, prepare  # noqa: E402

CFG = """\
autosomes: 1 2
sex: X Y
unaffectedfemale: X X 0.5
unaffectedmale: X Y 0.5
Tri2: a 2D 0.001
Mono1: a 1d 0.0001
klinefelter: M XD 0.0015
Turner: F Xd 0.0004
Jacobs: M YD 0.001
"""


def whole_chrom(build, expr):
    """Resolver for the synthetic genome: whole chromosomes only."""
    return expr, 0, build.lengths[expr]


def simulate(env, copies, n, lengths, seed):
    """Reads uniform over valid start positions, chromosome weight = copies (no bias)."""
    rng = random.Random(seed)
    chroms = list(S.CHROMS)
    w = [copies[c] * S.CHROMS[c] for c in chroms]
    reads = []
    while len(reads) < n:
        c = rng.choices(chroms, weights=w)[0]
        L = rng.choice(lengths)
        p = rng.randint(0, S.CHROMS[c] - L)
        if S.window_valid(env["seqs"], env["uniq"], c, p, L, S.k_for(L)):
            reads.append(S.read("r%d" % len(reads), c, p, L, flag=16 * rng.randint(0, 1)))
    return reads


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("cli"))
    fa, seqs = S.make_genome(d)
    uniq = S.make_unique_masks(seqs)
    paths = S.write_freq8(d, uniq, seqs)
    build = S.StubBuild()
    cfg = os.path.join(d, "synth.cfg")
    with open(cfg, "w") as fh:
        fh.write(CFG)
    conds = config.parse_config(cfg, build, resolver=whole_chrom)
    tracks = genmap.load_tracks(list(paths.values()), fa + ".fai")
    bun = prepare.build_bundle(fa, tracks, build, conds, os.path.join(d, "bun"), binsize=15_000,
                               name_map={c: c for c in S.CHROMS}, lgrid_base=S.LGRID_BASE)
    e = dict(dir=d, fa=fa, seqs=seqs, uniq=uniq, build=build, conds=conds, bundle=bun, cfg=cfg)
    # lengths on the synthetic (coarse) length grid: every GC bin of the true span is reachable
    tri2_f = simulate(e, {"1": 2, "2": 3, "X": 2, "Y": 0}, 5000, [36, 40, 45, 52, 60, 75, 100], 1)
    male = simulate(e, {"1": 2, "2": 2, "X": 1, "Y": 1}, 5000, [50], 2)   # all at R: truncated
    e["bams"] = [S.make_bam(os.path.join(d, "tri2_f.bam"), tri2_f),
                 S.make_bam(os.path.join(d, "male.bam"), male)]
    return e


def _args(env, prefix, extra=()):
    argv = ["call", "--bundle", os.path.join(env["dir"], "bun"), "--ref", env["fa"], "-o", prefix,
            "--dedup", "no", "-q"] + list(extra) + env["bams"]
    return marthe.build_parser().parse_args(argv)


def _read_tsv(path):
    with open(path) as fh:
        head = fh.readline().rstrip("\n").split("\t")
        return [dict(zip(head, line.rstrip("\n").split("\t"))) for line in fh]


def test_run_call_end_to_end_synthetic(env, capsys):
    prefix = os.path.join(env["dir"], "out", "run")
    args = _args(env, prefix, ["--bins", "--plot"])
    code = marthe.run_call(args, env["bundle"], env["build"], env["fa"], env["conds"], [0, 1], {})
    assert code == 0
    summ = {r["sample"]: r for r in _read_tsv(prefix + ".summary.tsv")}
    assert summ["tri2_f"]["call"] == "Tri2_f" and float(summ["tri2_f"]["posterior"]) > 0.99
    assert summ["male"]["call"] == "unaffectedmale" and float(summ["male"]["posterior"]) > 0.9
    assert float(summ["male"]["p_male"]) > 0.99 and float(summ["tri2_f"]["p_male"]) < 0.01
    assert summ["male"]["truncated_R"] == "50" and summ["tri2_f"]["truncated_R"] == "100"
    assert all(r["status"] == "ok" for r in summ.values())
    assert summ["tri2_f"]["qc_flags"] == "-" and summ["tri2_f"]["dropped_fragments"] == "0"
    rows = _read_tsv(prefix + ".marthe.tsv")
    K = len(env["conds"])
    assert len(rows) == 2 * K and tuple(rows[0]) == output.KARYO_COLUMNS
    for s in ("tri2_f", "male"):
        post = [float(r["posterior"]) for r in rows if r["sample"] == s]
        assert abs(sum(post) - 1.0) < 1e-6
    bins = _read_tsv(prefix + ".bins.tsv")
    assert len(bins) == 2 * env["bundle"].n_bins
    obs = sum(int(r["observed"]) for r in bins if r["sample"] == "male")
    assert obs == int(summ["male"]["N"])
    tri2 = [r for r in bins if r["sample"] == "tri2_f" and r["chrom"] == "2"]
    ratio = sum(int(r["observed"]) for r in tri2) / sum(float(r["expected_unaffected"]) for r in tri2)
    assert 1.3 < ratio < 1.7
    out = capsys.readouterr().out
    assert "Tri2_f" in out and "unaffectedmale" in out
    try:
        import matplotlib  # noqa: F401
        assert os.path.exists(prefix + ".tri2_f.png")
    except ImportError:
        pass
    assert os.path.exists(os.path.join(env["dir"], "bun.trunc_R50.npz"))


def test_forked_worker_path_gives_same_result(env, monkeypatch):
    p1, p2 = os.path.join(env["dir"], "inproc"), os.path.join(env["dir"], "forked")
    marthe.run_call(_args(env, p1, ["--no-arms"]), env["bundle"], env["build"], env["fa"],
                    env["conds"], [0, 1], {})
    monkeypatch.setattr(marthe, "_FORCE_POOL", [True])     # one worker process at a time
    marthe.run_call(_args(env, p2, ["--no-arms"]), env["bundle"], env["build"], env["fa"],
                    env["conds"], [0, 1], {})
    a, b = _read_tsv(p1 + ".marthe.tsv"), _read_tsv(p2 + ".marthe.tsv")
    assert [r["posterior"] for r in a] == [r["posterior"] for r in b]


def test_failed_bam_is_reported_not_fatal(env):
    prefix = os.path.join(env["dir"], "witherr")
    args = _args(env, prefix)
    args.bams = env["bams"] + [os.path.join(env["dir"], "missing.bam")]
    code = marthe.run_call(args, env["bundle"], env["build"], env["fa"], env["conds"], [0, 1, 2], {})
    assert code == 1
    summ = _read_tsv(prefix + ".summary.tsv")
    assert summ[2]["status"].startswith("error") and summ[0]["status"] == "ok"


def test_contamination_option_fixes_mixture(env):
    prefix = os.path.join(env["dir"], "contam")
    args = _args(env, prefix, ["--contamination", "0.1", "--no-arms"])
    marthe.run_call(args, env["bundle"], env["build"], env["fa"], env["conds"], [0], {})
    s = _read_tsv(prefix + ".summary.tsv")[0]
    # reported as the effective mixture: mixing with an identical (XX) partner counts as 0
    assert 0.05 < float(s["mixture"]) <= 0.1 + 1e-12 and float(s["p_mixture"]) > 0.4


def test_config_not_matching_bundle_breakpoints(env, tmp_path):
    cfg = tmp_path / "other.cfg"
    cfg.write_text("build: TEST\n" + CFG + "Partial1: a 1:1-33333d 0.0001\n")
    conds = config.parse_config(str(cfg), env["build"], resolver=lambda b, e: (
        ("1", 0, 33333) if e.startswith("1:") else whole_chrom(b, e)))
    with pytest.raises(marthe.UserError, match="prepare"):
        marthe.setup_model(env["bundle"], env["build"], conds, _args(env, str(tmp_path / "x")))


def test_genmap_inputs_and_bundle_cache_key(env, tmp_path):
    with pytest.raises(marthe.UserError, match="index --version-check 0"):
        marthe.expand_genmap([], "ref.fa")
    with pytest.raises(marthe.UserError, match="not found"):
        marthe.expand_genmap([str(tmp_path / "nope")], "ref.fa")
    # GENMAP_OUT/K*_E1/... found one level deep; bundles cached next to tracks are ignored
    specs = marthe.expand_genmap([env["dir"]], env["fa"])
    assert sorted(os.path.basename(s) for s in specs) == ["K30_E1", "K35_E1", "K50_E1"]
    assert genmap.is_track_name("K35_E1.mask.npz") and not genmap.is_track_name("bun.npz")
    tracks = marthe.load_tracks(specs, env["fa"])
    k1 = marthe.bundle_key(env["fa"], tracks, env["build"], env["conds"], 3e6, 1000, {"1", "2"})
    k2 = marthe.bundle_key(env["fa"], tracks, env["build"], env["conds"], 1e6, 1000, {"1", "2"})
    assert k1 != k2 and k1 == marthe.bundle_key(env["fa"], tracks, env["build"], env["conds"],
                                                3e6, 1000, {"2", "1"})
    assert marthe.cache_dir_for(specs, None) == env["dir"]
    with pytest.raises(marthe.UserError, match="FASTA index sums"):
        marthe.load_tracks(["K35=" + os.path.join(specs[1], "tiny.genmap.freq8")],
                           _short_fai(tmp_path, env["fa"]))


def _short_fai(tmp_path, fa):
    """A FASTA path whose .fai lists one contig less than the tracks."""
    lines = open(fa + ".fai").read().splitlines()[:-1]
    p = str(tmp_path / "short.fa")
    open(p, "w").close()
    with open(p + ".fai", "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return p


def test_friendly_errors_from_main(tmp_path, capsys):
    assert marthe.main(["call", "--ref", str(tmp_path / "none.fa"), "x.bam"]) == 2
    assert "reference FASTA not found" in capsys.readouterr().err
    fa = tmp_path / "r.fa"
    fa.write_text(">1\nACGT\n")
    assert marthe.main(["call", "--ref", str(fa), "x.bam"]) == 2
    assert "samtools faidx" in capsys.readouterr().err
    open(str(fa) + ".fai", "w").write("1\t4\t3\t4\t5\n")
    assert marthe.main(["call", "--ref", str(fa), "x.bam"]) == 2
    err = capsys.readouterr().err
    assert "map --version-check 0" in err and "-r -fs" in err
    assert marthe.main(["call", "--bundle", str(tmp_path / "nob"), "--ref", str(fa), "x.bam"]) == 2
    assert "bundle not found" in capsys.readouterr().err


def test_check_bam_errors(env, tmp_path):
    with pytest.raises(marthe.UserError, match="not found"):
        marthe.check_bam(str(tmp_path / "x.bam"), env["fa"], env["bundle"])
    with pytest.raises(marthe.UserError, match="needs --ref"):
        open(str(tmp_path / "x.cram"), "w").close()
        marthe.check_bam(str(tmp_path / "x.cram"), None, env["bundle"])
    # synthetic contigs match no human build
    with pytest.raises(marthe.UserError, match="supported builds"):
        marthe.check_bam(env["bams"][0], env["fa"], env["bundle"])


def test_output_helpers():
    assert output.fmt(True) == "yes" and output.fmt(None) == "NA" and output.fmt(float("nan")) == "NA"
    assert output.fmt(0.123456789) == "0.123457" and output.fmt(np.int64(3)) == "3"
    D = np.array([[1, 1, 0.5], [1, 1.5, 0.5], [1, 1, 0.5], [1, 1.5, 0.5]])
    assert list(output.testable(D, [2, 0, 0, 0])) == [False, True, False, True]
    assert list(output.equivalents(D, 1)) == [3]
    assert marthe.sample_names(["a/x.bam", "b/x.bam", "y.cram"]) == ["x", "x_2", "y"]


# --------------------------------------------------------------------------------------------
# robustness regressions
# --------------------------------------------------------------------------------------------

def test_zero_fragment_bam_gets_no_call_and_reasons(env, capsys):
    """N=0 (here: every read below the MAPQ filter): no named call, status no_fragments, the
    read-drop reasons in summary.tsv and on stderr, exit code 1."""
    reads = [S.read("q%d" % i, "1", 3000 + 100 * i, 50, mapq=10) for i in range(20)]
    lowq = S.make_bam(os.path.join(env["dir"], "lowq.bam"), reads)
    prefix = os.path.join(env["dir"], "zero")
    args = _args(env, prefix)
    args.bams = [env["bams"][0], lowq]
    code = marthe.run_call(args, env["bundle"], env["build"], env["fa"], env["conds"], [0, 1], {})
    assert code == 1
    summ = {r["sample"]: r for r in _read_tsv(prefix + ".summary.tsv")}
    z = summ["lowq"]
    assert z["status"] == "no_fragments" and z["call"] == "NA" and z["posterior"] == "NA"
    assert z["N"] == "0" and z["dropped_reasons"] == "low_mapq:20"
    assert summ["tri2_f"]["status"] == "ok" and summ["tri2_f"]["dropped_reasons"] != "NA"
    cap = capsys.readouterr()
    assert "lowq\tNA" in cap.out and "low_mapq:20" in cap.err
    rows = [r for r in _read_tsv(prefix + ".marthe.tsv") if r["sample"] == "lowq"]
    # the posterior is the prior: the default policy's (X aneuploidies at
    # marthe.DEFAULT_X_ANEUPLOIDY_SCALE x incidence)
    pri = config.recompute_priors(env["conds"], "incidence", 1.0, marthe.DEFAULT_X_ANEUPLOIDY_SCALE)
    assert [r["posterior"] for r in rows] == [output.fmt(c.prior / sum(x.prior for x in pri))
                                              for c in pri]
    assert [r["posterior"] for r in rows] == [r["prior"] for r in rows]


def test_unwritable_output_fails_before_work(env, tmp_path, capsys):
    ro = tmp_path / "ro"
    ro.mkdir()
    os.chmod(str(ro), 0o555)
    base = ["call", "--bundle", os.path.join(env["dir"], "bun"), "--ref", env["fa"], "-q"]
    try:
        for o in (str(ro / "x"), str(ro / "sub" / "x")):
            assert marthe.main(base + ["-o", o, env["bams"][0]]) == 2
            assert "cannot write into" in capsys.readouterr().err
        assert marthe.main(base + ["--cache", str(ro / "c"), env["bams"][0]]) == 2
        assert "--cache" in capsys.readouterr().err
    finally:
        os.chmod(str(ro), 0o755)
    assert marthe.main(base + ["-o", str(tmp_path) + os.sep, env["bams"][0]]) == 2
    assert "not a directory" in capsys.readouterr().err


@pytest.mark.parametrize("opt", [["--arm-prior", "-1"], ["--arm-prior", "0"],
                                 ["--arm-prior", "2"], ["-t", "0"], ["--binsize", "0"],
                                 ["--maxlen", "-5"], ["--target", "0"],
                                 ["--contamination", "1.5"]])
def test_numeric_options_validated(env, tmp_path, capsys, opt):
    argv = ["call", "--bundle", os.path.join(env["dir"], "bun"), "--ref", env["fa"], "-q",
            "-o", str(tmp_path / "x")] + opt + [env["bams"][0]]
    assert marthe.main(argv) == 2
    err = capsys.readouterr().err
    assert "must be" in err and "Traceback" not in err


def test_arm_condition_errors_are_user_errors(env, tmp_path, monkeypatch):
    def boom(*a, **k):
        raise config.ConfigError("condition priors of sex F sum to 1.2")
    monkeypatch.setattr(config, "add_arm_conditions", boom)
    with pytest.raises(marthe.UserError, match="--arm-prior"):
        marthe.setup_model(env["bundle"], env["build"], env["conds"],
                           _args(env, str(tmp_path / "x"), ["--arm-prior", "0.4"]))


def test_main_turns_unexpected_errors_into_messages(monkeypatch, tmp_path, capsys):
    def fail(args):
        raise PermissionError(13, "Permission denied", "/x/y")
    monkeypatch.setattr(marthe, "cmd_prepare", fail)
    assert marthe.main(["prepare", "--ref", "r.fa"]) == 2
    err = capsys.readouterr().err
    assert "Permission denied" in err and "Traceback" not in err
    with pytest.raises(PermissionError):
        marthe.main(["prepare", "--ref", "r.fa", "--debug"])


def _die_on_one(i):
    """Pool task: the worker for item 1 dies like an OOM kill."""
    if i == 1:
        os._exit(137)
    return i, "ok", None


def test_dead_worker_fails_its_bam_only(monkeypatch):
    """Regression: a worker killed by the system made pool.map hang forever."""
    import signal
    monkeypatch.setitem(marthe._G, "bams", ["a.bam", "b.bam", "c.bam"])
    signal.alarm(60)                                     # never hang the test suite
    try:
        res = marthe._pool_map(_die_on_one, [0, 1, 2], 2, marthe._infer_crashed)
    finally:
        signal.alarm(0)
    assert [r[0] for r in res] == [0, 1, 2]
    assert res[0][1] == "ok" and res[2][1] == "ok"
    assert res[1][1] is None and "worker process died" in res[1][2]


def test_maxlen_checked_against_bundle(env, tmp_path):
    args = _args(env, str(tmp_path / "x"), ["--maxlen", "5000"])
    with pytest.raises(marthe.UserError, match="length grid"):
        marthe.check_length_limits(args, env["bundle"])
    marthe.check_length_limits(_args(env, str(tmp_path / "x"), ["--maxlen", "100"]),
                               env["bundle"])


def test_quiet_open_silences_htslib(env, tmp_path, capfd):
    import shutil
    from marthelib import fragments
    noidx = str(tmp_path / "noidx.bam")
    shutil.copy(env["bams"][0], noidx)
    with fragments.quiet_open(noidx, env["fa"]) as af:
        assert not af.has_index()
    assert "idx_find_and_load" not in capfd.readouterr().err

"""Runner and report on synthetic sources (no marthe bundle needed); ChASM through R when
RChASM is installed."""
import json
import os
import shutil
import subprocess

import numpy as np
import pytest

import common as C
import run_bench as RB


def _spec(fake_sources, methods, **kw):
    s = dict(name="t", sources={"f": fake_sources["female"], "m": fake_sources["male"],
                                "fy": fake_sources["female_y"]},
             depths=[3000], reps=3, chunk_reps=2, methods=methods,
             datasets=[dict(name="d", panel={"XX": "fy", "XY": "m"},
                            cases=[dict(source="f"), dict(source="m"),
                                   dict(source="m", transform="XXY"),
                                   dict(source="f", transform="X0", gc="random")])])
    s.update(kw)
    return s


def _run(tmp_path, spec, extra=()):
    p = tmp_path / "spec.json"
    p.write_text(json.dumps(spec))
    out = str(tmp_path / "out")
    code = RB.main([str(p), "--out", out] + list(extra))
    return code, out


def _rows(path):
    return RB.read_rows(path)


def test_runner_competitors_resume_and_report(tmp_path, fake_sources):
    code, out = _run(tmp_path, _spec(fake_sources, ["KaryoRxRy", "Ry", "Rx"]))
    assert code == 0
    rows = _rows(os.path.join(out, "bench.tsv"))
    assert len(rows) == 4 * 3 * 3
    assert set(rows[0]) == set(RB.COLUMNS)
    truths = {r["case"]: r["truth"] for r in rows}
    assert truths == {"f~identity~none": "XX", "m~identity~none": "XY", "m~XXY~none": "XXY",
                      "f~X0~random": "X0"}
    for r in rows:
        assert r["correct"] == ("1" if r["call"] == r["truth"] else "0")
        if r["case"] == "f~X0~random":
            assert "gc_" in r["flags"]
    # the three methods saw the same draw: same seed per (case, rep)
    seeds = {}
    for r in rows:
        seeds.setdefault((r["case"], r["rep"]), set()).add(r["seed"])
    assert all(len(v) == 1 for v in seeds.values())
    # resumable: a chunk file removed is recomputed identically, the others are kept
    chunk = os.path.join(out, "d", "N3000", "m~XXY~none.r000-002.tsv")
    before = open(chunk).read()
    mt = os.path.getmtime(os.path.join(out, "d", "N3000", "f~identity~none.r000-002.tsv"))
    os.remove(chunk)
    code, out = _run(tmp_path, _spec(fake_sources, ["KaryoRxRy", "Ry", "Rx"]))
    assert code == 0 and open(chunk).read() == before
    assert os.path.getmtime(os.path.join(out, "d", "N3000", "f~identity~none.r000-002.tsv")) == mt
    # a spec differing in more than reps / depths / methods / cases is refused
    bad = _spec(fake_sources, ["KaryoRxRy", "Ry", "Rx"])
    bad["datasets"][0]["protocol"] = "other"
    code, _ = _run(tmp_path, bad)
    assert code == 2
    import report
    assert report.main([os.path.join(out, "bench.tsv"), "-o", str(tmp_path / "rep")]) == 0
    md = open(str(tmp_path / "rep" / "summary.md")).read()
    assert "Dataset `d`" in md and "Minimal N" in md
    assert os.path.exists(str(tmp_path / "rep" / "acc_d.png"))


def test_runner_parallel_equals_serial(tmp_path, fake_sources):
    spec = _spec(fake_sources, ["Ry", "Rx"])
    code, out1 = _run(tmp_path, spec)
    p = tmp_path / "spec2.json"
    p.write_text(json.dumps(spec))
    out2 = str(tmp_path / "out2")
    assert RB.main([str(p), "--out", out2, "--threads", "2"]) == 0
    a = sorted(open(os.path.join(out1, "bench.tsv")).read().splitlines())
    b = sorted(open(os.path.join(out2, "bench.tsv")).read().splitlines())
    assert a == b


def test_insufficient_pool_rows(tmp_path, fake_sources):
    code, out = _run(tmp_path, _spec(fake_sources, ["Ry"], depths=[39000]))
    rows = _rows(os.path.join(out, "bench.tsv"))
    xxy = [r for r in rows if r["case"] == "m~XXY~none"]
    assert xxy and all(r["call"] == "NA" and "insufficient_pool" in r["flags"] for r in xxy)


def test_resume_grows_reps_and_methods(tmp_path, fake_sources):
    """Adding a method or replicates to an existing OUT: only the missing work is done, and
    existing rows are kept unchanged (--force-spec not needed)."""
    code, out = _run(tmp_path, _spec(fake_sources, ["Ry"]))
    assert code == 0
    ry1 = sorted(r["seed"] + r["call"] for r in _rows(os.path.join(out, "bench.tsv")))
    code, out = _run(tmp_path, _spec(fake_sources, ["Ry", "Rx"], reps=4))
    assert code == 0
    rows = _rows(os.path.join(out, "bench.tsv"))
    assert len(rows) == 4 * 4 * 2
    for case in ("f~identity~none", "m~XXY~none"):
        for rep in range(4):
            ms = sorted(r["method"] for r in rows if r["case"] == case and r["rep"] == str(rep))
            assert ms == ["Rx", "Ry"], (case, rep, ms)
    ry2 = sorted(r["seed"] + r["call"] for r in rows if r["method"] == "Ry" and int(r["rep"]) < 3)
    assert ry1 == ry2
    # every chunk on disk now holds both methods
    chunk = os.path.join(out, "d", "N3000", "m~XXY~none.r000-002.tsv")
    assert {r["method"] for r in _rows(chunk)} == {"Ry", "Rx"}


def test_dedup_applies_to_competitors(tmp_path, fake_sources):
    """A library marthe deduplicates (marthe_dedup_auto) is deduplicated for every method: the
    competitors' counts come from the deduplicated draw (flag dedup_removed)."""
    import json as _json
    import common as C2
    import methods as Me
    src = tmp_path / "dup.npz"
    shutil.copy(fake_sources["male"], str(src))
    meta = _json.load(open(C2.meta_path(fake_sources["male"])))
    meta["marthe_dedup_auto"] = True
    _json.dump(meta, open(C2.meta_path(str(src)), "w"))
    s = C2.Source(str(src))
    # duplicate the first 500 pool reads (same contig, position, strand, length)
    cols = dict(s.cols)
    k = s.pool[:500]
    for c in cols:
        cols[c] = np.r_[cols[c], cols[c][k]]
    cols["name_hash"][-500:] += 1
    np.savez_compressed(str(src), **cols)
    s = C2.Source(str(src))
    idx = s.pool
    kept, nd = Me.competitor_reads(s, idx)
    assert nd >= 500 and kept.size == idx.size - nd
    # paired reads are never deduplicated
    cols["paired"] = np.ones(len(cols["canon"]), dtype=bool)
    np.savez_compressed(str(src), **cols)
    s = C2.Source(str(src))
    assert Me.competitor_reads(s, s.pool)[1] == 0
    cols.pop("paired")
    np.savez_compressed(str(src), **cols)
    spec = _spec(fake_sources, ["Ry", "Rx"])
    spec["sources"]["m"] = str(src)
    code, out = _run(tmp_path, spec)
    assert code == 0
    rows = [r for r in _rows(os.path.join(out, "bench.tsv")) if r["source"] == "m"]
    assert rows and all("dedup_removed=" in r["flags"] for r in rows)


def test_y_mismap_identical_for_all_methods(tmp_path, fake_sources):
    """y_mismap adds the same Poisson number of Y reads to every method's view of a draw."""
    spec = _spec(fake_sources, ["KaryoRxRy", "Ry", "Rx"], depths=[20000])
    spec["datasets"][0]["y_mismap"] = 1e-3
    code, out = _run(tmp_path, spec)
    assert code == 0
    rows = [r for r in _rows(os.path.join(out, "bench.tsv")) if "insufficient_pool" not in r["flags"]]
    assert len(rows) >= 12
    by = {}
    for r in rows:
        k = [f for f in r["flags"].split(";") if f.startswith("y_mismap=")]
        assert len(k) == 1
        by.setdefault((r["case"], r["rep"]), set()).add(k[0])
    assert all(len(v) == 1 for v in by.values())
    assert any(int(next(iter(v)).split("=")[1]) > 0 for v in by.values())
    # the female draws now carry Y reads: Ry is no longer exactly 0
    fem = [r for r in rows if r["case"] == "f~identity~none" and r["method"] == "Ry"]
    assert any("Ry=0;" not in r["flags"] + ";" for r in fem)
    counts = RB.read_rows(os.path.join(out, "d", "N20000", "f~identity~none.r000-002.counts.tsv"))
    for c in counts:
        k = int(c["flags"].split("y_mismap=")[1].split(";")[0])
        assert int(c["Y"]) == k          # the fake female has no Y read of its own
    spec["datasets"][0]["chasm_y_noise"] = 1e-3
    with pytest.raises(ValueError):
        RB.normalise_spec(spec)


def test_karyo_recalibrated(tmp_path, fake_sources):
    import methods as Me
    spec = _spec(fake_sources, ["KaryoRxRy", "KaryoRxRy_cal"], depths=[20000])
    code, out = _run(tmp_path, spec)
    assert code == 0
    rows = _rows(os.path.join(out, "bench.tsv"))
    cal = [r for r in rows if r["method"] == "KaryoRxRy_cal"]
    assert len(cal) == 12
    assert all("cal_scale=" in r["flags"] for r in cal if "insufficient_pool" not in r["flags"])
    # scaling: a dataset whose euploids sit at the original window centres keeps the windows
    ref = Me.KARYO_REF
    c = Me.karyo_calibration(dict(Rx=ref["Rx_XX"], Ry=0, R21=ref["R21"]),
                             dict(Rx=ref["Rx_XY"], Ry=ref["Ry_XY"], R21=ref["R21"]))
    assert np.isclose(c["r21"], 0.02) and np.isclose(c["thresh"]["XYupperRy"], 0.0032)
    c2 = Me.karyo_calibration(dict(Rx=ref["Rx_XX"], Ry=0, R21=0.0156),
                              dict(Rx=ref["Rx_XY"], Ry=ref["Ry_XY"], R21=0.0136))
    assert np.isclose(c2["r21"], 0.02 * (0.0156 + 0.0136) / 2 / 0.0143)


def test_panel_disjoint_from_tests(tmp_path, fake_sources):
    """ChASM panel draws: other seeds than every test draw, and reads from the other half of
    a source that is also a test source (panel_reads: disjoint)."""
    import transforms as T
    spec = RB.normalise_spec(_spec(fake_sources, ["Ry", "ChASM"],
                                   chasm=dict(modes=["cohort"], panel_per_sex=4)))
    ds = spec["datasets"][0]
    assert ds["split_sources"] == ["m"]            # m: XY panel and test cases; fy: panel only
    src = RB.load_sources(spec)
    out = str(tmp_path / "o")
    RB._W.update(spec=spec, out=out, sources=src)
    try:
        tasks = RB.draw_tasks(spec, out)
        for t in tasks:
            assert RB.run_task(t)[1] is None
    finally:
        RB._W.clear()
    pan = RB.read_rows(RB.panel_path(out, "d", 3000, "XY", 3000, 4))
    test = []
    for t in tasks:
        if t[0] == "draw":
            test += RB.read_rows(t[-1][:-4] + ".counts.tsv")
    assert len(pan) == 4 and not ({r["seed"] for r in pan} & {r["seed"] for r in test})
    assert all("pool_half=1" in r["flags"] for r in pan)
    assert all("pool_half=0" in r["flags"] for r in test if r["case"].startswith("m~"))
    assert not any("pool_half" in r["flags"] for r in test if r["case"].startswith("f~"))
    s = src["m"]
    a, _ = T.draw(s, "identity", "none", 3000, 1, half=0)
    b, _ = T.draw(s, "identity", "none", 3000, 1, half=1)
    assert not np.intersect1d(a, b).size
    assert np.all(s.cols["name_hash"][a] % 2 == 0) and np.all(s.cols["name_hash"][b] % 2 == 1)
    # several individuals per sex: used in turn
    spec2 = _spec(fake_sources, ["Ry"])
    spec2["datasets"][0]["panel"] = {"XX": ["fy", "f"], "XY": "m"}
    ds2 = RB.normalise_spec(spec2)["datasets"][0]
    assert [RB.panel_draw(ds2, "XX", r)[0]["source"] for r in range(4)] == ["fy", "f", "fy", "f"]
    assert set(ds2["split_sources"]) == {"f", "m"}


def test_make_batches_mixed():
    """ChASM runs: <= batch draws, <= max_per_type draws of one aneuploid truth, types mixed,
    every draw once, reproducible."""
    todo = [dict(case=c, rep=r, truth=t) for c, t in (("f", "XX"), ("m", "XY"), ("mT21", "XY+T21"),
                                                      ("down", "XY+T21"), ("fX0", "X0"), ("mXXY", "XXY"))
            for r in range(10)]
    b = RB.make_batches(todo, 5, 1, 7)
    assert b == RB.make_batches(todo, 5, 1, 7)
    key = sorted((t["case"], t["rep"]) for t in todo)
    assert sorted((t["case"], t["rep"]) for x in b for t in x) == key
    assert len(b) == 20                       # T21: 20 draws (two cases), one per run
    for x in b:
        aneu = [t["truth"] for t in x if t["truth"] not in ("XX", "XY")]
        assert len(x) <= 5 and len(aneu) == len(set(aneu))
    # one case only: one draw per run; two allowed: pairs
    one = [dict(case="T21", rep=r, truth="XY+T21") for r in range(6)]
    assert len(RB.make_batches(one, 5, 1, 1)) == 6
    two = RB.make_batches(one, 5, 2, 1)
    assert len(two) == 3 and all(len(x) == 2 for x in two)
    # euploids are not capped
    eup = [dict(case="f", rep=r, truth="XX") for r in range(10)]
    assert [len(x) for x in RB.make_batches(eup, 5, 1, 1)] == [5, 5]
    # the old layout (consecutive replicates of one case) is not reproduced
    assert not any(len({t["case"] for t in x}) == 1 and len(x) > 1 for x in b)


def test_report_errors_not_scored(tmp_path):
    """Draws where runChASM failed are 'not run': excluded from accuracy / no-call (n_error);
    calibration only on truths the method can express."""
    import report
    cols = list(RB.COLUMNS)
    rows = []
    for rep in range(4):
        rows.append(dict(dataset="d", source="s", transform="identity", gc="none", case="c", truth="XX",
                         N=1000, rep=rep, method="ChASM", call="NA", raw_call="error", correct=0,
                         correct_sex=0, confident=0, posterior_of_call="NA", posterior_truth="NA",
                         n_used=0, n_pool=900000, seed=rep, flags="chasm_error=singular"))
        rows.append(dict(rows[-1], method="marthe", call="XX", raw_call="unaffectedfemale", correct=1,
                         correct_sex=1, confident=1, posterior_of_call=0.99, posterior_truth=0.99,
                         flags=""))
        rows.append(dict(rows[-1], truth="XY+del5p", case="c2", method="ChASM", call="XY",
                         correct=0, posterior_of_call=0.999, posterior_truth=0, n_pool=2000))
    p = tmp_path / "b.tsv"
    with open(str(p), "w") as fh:
        fh.write("\t".join(cols) + "\n")
        for r in rows:
            fh.write("\t".join(str(r[c]) for c in cols) + "\n")
    d = report.load([str(p)])
    mt = report.metrics(d)
    ch = mt[(mt["method"] == "ChASM") & (mt["truth"] == "XX")].iloc[0]
    assert ch["n"] == 0 and ch["n_error"] == 4 and not np.isfinite(ch["acc"])
    assert not np.isfinite(ch["nocall"])
    dep = mt[(mt["method"] == "ChASM") & (mt["truth"] == "XY+del5p")].iloc[0]
    assert dep["dependent"] and np.isclose(dep["pool_frac"], 0.5)
    assert not mt[(mt["method"] == "marthe")].iloc[0]["dependent"]
    cal = report.calibration(d)
    assert set(cal["method"]) == {"marthe"}          # ChASM rows: failed or unsupported truth
    assert {"N<6e4"} <= set(cal["depth"]) and "all" in set(cal["dataset"])
    md = report.summary_md(d, mt, cal, report.min_n(mt), [])
    assert "err 4" in md and "counted as wrong" not in md and "~0 (" in md


def _have_chasm():
    if shutil.which(C.RSCRIPT) is None:
        return False
    import chasm as CH
    env = CH.r_env(os.path.join(os.environ.get("MARTHE_TEST_TMP") or os.path.join(C.CODE, ".pytest_tmp"),
                                "rtmp_probe"))
    r = subprocess.run([C.RSCRIPT, "-e", ".libPaths(c('%s', .libPaths())); library(RChASM)" % C.R_LIBS],
                       env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return r.returncode == 0


def test_r_tempdir_inside_workdir(tmp_path):
    """Rscript's tempdir() must not be /tmp (TMPDIR set to a directory under the work dir)."""
    import chasm as CH
    env = CH.r_env(str(tmp_path / "rtmp"))
    assert env["TMPDIR"] == str(tmp_path / "rtmp") and os.path.isdir(env["TMPDIR"])
    if shutil.which(C.RSCRIPT) is None:
        return
    r = subprocess.run([C.RSCRIPT, "-e", "cat(tempdir())"], env=env, stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, universal_newlines=True)
    assert r.returncode == 0 and r.stdout.strip().splitlines()[-1].startswith(str(tmp_path / "rtmp")), r.stdout


@pytest.mark.skipif(not _have_chasm(), reason="Rscript / RChASM not available")
def test_runner_chasm_cohort_and_external(tmp_path, fake_sources):
    spec = _spec(fake_sources, ["Ry", "ChASM"], depths=[8000], reps=2,
                 chasm=dict(modes=["cohort", "external"], panel_per_sex=20, batch=5))
    spec["datasets"][0]["y_mismap"] = 3e-4
    code, out = _run(tmp_path, spec)
    assert code == 0
    rows = _rows(os.path.join(out, "bench.tsv"))
    ch = [r for r in rows if r["method"] == "ChASM"]
    ext = [r for r in rows if r["method"] == "ChASM_ext"]
    assert len(ch) == 8 and len(ext) == 8
    # no test draw is a panel member: every test draw is in a batch run (run >= 1), at most
    # one draw of an aneuploid truth per run
    runs = {}
    for r in ch:
        rid = r["flags"].split("run=")[1].split(";")[0]
        assert rid != "0"
        if r["truth"] not in ("XX", "XY"):
            runs.setdefault(rid, []).append(r["truth"])
    assert all(len(v) == len(set(v)) for v in runs.values())
    assert all("single_individual_panel" in r["flags"] for r in ch)
    comp = RB.read_rows(os.path.join(out, "d", "N8000", "chasm_cohort.batches.tsv"))
    assert sum(int(c["n_tests"]) for c in comp) == sum("insufficient_pool" not in r["flags"] for r in ch)
    assert os.path.isdir(os.path.join(out, "d", "N8000", "chasm_cohort_work", "rtmp"))
    # rerun: the ChASM result is kept (same inputs)
    mt = os.path.getmtime(os.path.join(out, "d", "N8000", "chasm_cohort.tsv"))
    code, out = _run(tmp_path, spec)
    assert code == 0 and os.path.getmtime(os.path.join(out, "d", "N8000", "chasm_cohort.tsv")) == mt
    ok = [r for r in ch + ext if r["call"] != "NA"]
    assert ok, [r["flags"] for r in ch + ext]
    for r in ok:
        assert 0 <= float(r["posterior_of_call"]) <= 1
    # cohort panel = same protocol: euploids right; the external real-data panel does not match
    # these synthetic length-proportional counts, so only the sex is checked there
    assert all(r["correct"] == "1" for r in ch if r["truth"] in ("XX", "XY"))
    assert sum(r["correct_sex"] == "1" for r in ext if r["truth"] in ("XX", "XY")) >= 3


@pytest.mark.skipif(not os.path.isfile(C.CHASM_EMPIRICAL),
                    reason="ChASM_empirical.tsv required for empirical Y resampling")
def test_y_mismap_empirical():
    """y_mismap: empirical = per-draw rate resampled from real female shotgun libraries."""
    r = C.female_y_rates()
    assert r.size > 100 and 0.3 < (r == 0).mean() < 0.8 and 1e-5 < r.mean() < 1e-4
    k = [RB._y_extra("empirical", 10 ** 6, s) for s in range(400)]
    assert k == [RB._y_extra("empirical", 10 ** 6, s) for s in range(400)]
    assert 0.3 < np.mean(np.array(k) == 0) < 0.8 and 10 < np.mean(k) < 60
    assert RB._y_extra(0.0, 10 ** 6, 1) == 0


def test_chasm_panel_too_small_not_run(tmp_path, fake_sources):
    """A ChASM cohort whose panel pools are too small is 'not run' (chasm_error rows, no R)."""
    spec = _spec(fake_sources, ["ChASM"], depths=[25000], reps=2,
                 chasm=dict(modes=["cohort"], panel_per_sex=20))
    code, out = _run(tmp_path, spec)
    assert code == 0
    rows = _rows(os.path.join(out, "bench.tsv"))
    ok = [r for r in rows if "insufficient_pool" not in r["flags"]]
    assert ok and all("chasm_error=panel_too_small(20_draws)" in r["flags"] for r in ok)


# ---------------------------------------------------------------------------------------------
# per-dataset / per-source marthe options (baseline) and the marthe_nobl method
# ---------------------------------------------------------------------------------------------

def _bl_spec(fake_sources, tmp_path, **kw):
    bl_f, bl_m = tmp_path / "f.baseline.npz", tmp_path / "m.baseline.npz"
    bl_f.write_bytes(b"x")
    bl_m.write_bytes(b"x")
    s = _spec(fake_sources, ["marthe", "marthe_nobl", "Ry"], marthe_args=["--no-arms"])
    s["datasets"] = [
        dict(name="sim", baseline="none", panel={"XX": "fy", "XY": "m"},
             cases=[dict(source="f"), dict(source="m")]),
        dict(name="emp", baseline={"f": str(bl_f), "m": "m.baseline.npz", "*": "none"},
             marthe_args=["--arm-prior", "0.01"], panel={"XX": "fy", "XY": "m"},
             cases=[dict(source="f"), dict(source="m", transform="XXY"), dict(source="fy")]),
        dict(name="dflt", panel={"XX": "fy", "XY": "m"}, cases=[dict(source="f")])]
    s.update(kw)
    return s, str(bl_f), str(bl_m)


def test_marthe_args_per_dataset_and_source(tmp_path, fake_sources):
    """Baseline per dataset (none / default / file) and per source (mapping with '*'
    fallback, paths relative to the spec); marthe_nobl = the same options with --no-baseline."""
    s, bl_f, bl_m = _bl_spec(fake_sources, tmp_path)
    spec = RB.normalise_spec(s, str(tmp_path / "spec.json"))
    sim, emp, dflt = spec["datasets"]
    assert RB.marthe_args_of(spec, sim, "f") == ["--no-arms", "--no-baseline"]
    assert RB.marthe_args_of(spec, emp, "f") == ["--no-arms", "--arm-prior", "0.01", "--baseline", bl_f]
    assert RB.marthe_args_of(spec, emp, "m") == ["--no-arms", "--arm-prior", "0.01", "--baseline", bl_m]
    assert RB.marthe_args_of(spec, emp, "fy") == ["--no-arms", "--arm-prior", "0.01", "--no-baseline"]
    assert RB.marthe_args_of(spec, dflt, "f") == ["--no-arms"]          # CLI default (sidecar)
    # marthe_evid: the legacy prior D of rescore.py first (sidecars re-scorable), then marthe's
    import marthe
    legacy = list(marthe.LEGACY_PRIOR_ARGS)
    assert RB.legacy_prior_args() == legacy == ["--x-aneuploidy-scale", "1",
                                                "--epsY-prior-noY", "1,1,1,1"]
    for ds in (sim, emp, dflt):
        for src in ("f", "m"):
            assert RB.marthe_args_of(spec, ds, src, "marthe_evid") == \
                legacy + RB.marthe_args_of(spec, ds, src)
    for ds in (sim, emp, dflt):
        for src in ("f", "m"):
            a = RB.marthe_args_of(spec, ds, src, "marthe_nobl")
            assert a[-1] == "--no-baseline" and "--baseline" not in a
    sets = RB.marthe_arg_sets(spec)
    assert len(sets) == len(set(sets)) == 5
    # the baseline is part of the invariant spec (a changed baseline is not resumed silently)
    s2, _, _ = _bl_spec(fake_sources, tmp_path)
    s2["datasets"][1]["baseline"]["m"] = str(bl_f)
    spec2 = RB.normalise_spec(s2, str(tmp_path / "spec.json"))
    assert json.dumps(RB.invariant_spec(spec2), sort_keys=True) != \
        json.dumps(RB.invariant_spec(spec), sort_keys=True)


def test_marthe_args_errors(tmp_path, fake_sources):
    s, _, _ = _bl_spec(fake_sources, tmp_path)
    s["datasets"][1]["baseline"]["nosuch"] = "none"
    with pytest.raises(ValueError, match="unknown source"):
        RB.normalise_spec(s, str(tmp_path / "spec.json"))
    s, _, _ = _bl_spec(fake_sources, tmp_path)
    s["datasets"][0]["baseline"] = "missing.baseline.npz"
    with pytest.raises(ValueError, match="not found"):
        RB.normalise_spec(s, str(tmp_path / "spec.json"))
    s, _, _ = _bl_spec(fake_sources, tmp_path, marthe_args=["--no-baseline"])
    with pytest.raises(ValueError, match="give one of them"):
        RB.normalise_spec(s, str(tmp_path / "spec.json"))


class _FakeMarthe(object):
    """Stand-in for methods.Marthe recording the options of every call."""
    calls = []

    def __init__(self, bundle, ref, cache, extra_args, config):
        self.extra_args = tuple(extra_args)
        self.bundle = type("B", (), {"fingerprint": None})()
        self.built = []

    def setup_for(self, a):
        self.built.append(tuple(a))
        bl = a[a.index("--baseline") + 1] if "--baseline" in a else None
        return None, type("S", (), {"baseline_path": bl})(), None

    def prepare_truncated(self, R):
        pass

    def reopen(self):
        pass

    def run(self, src, idx, truth, extra_y=0, seed=0, dedup=None, extra_args=None, method="marthe"):
        a = tuple(extra_args)
        _FakeMarthe.calls.append((method, src.name, a))
        bl = a[a.index("--baseline") + 1] if "--baseline" in a else "none"
        return Me_row(method, bl)


def Me_row(method, bl):
    import methods as Me
    return Me._row(method, "XX", "x", True, 0.95, 0.9, 10, ["baseline=%s" % os.path.basename(bl)])


def test_runner_passes_per_source_marthe_args(tmp_path, fake_sources, monkeypatch):
    """Every marthe draw gets its dataset's / source's options; marthe_nobl gets
    --no-baseline; when both variants have the same options (baseline none) marthe is run once
    and the row is reused."""
    import methods as Me
    monkeypatch.setattr(Me, "Marthe", _FakeMarthe)
    _FakeMarthe.calls = []
    s, bl_f, bl_m = _bl_spec(fake_sources, tmp_path, reps=2)
    code, out = _run(tmp_path, s)
    assert code == 0
    rows = _rows(os.path.join(out, "bench.tsv"))
    for r in rows:
        if r["method"] not in ("marthe", "marthe_nobl"):
            continue
        want = "none"
        if r["method"] == "marthe" and r["dataset"] == "emp":
            want = {"f": os.path.basename(bl_f), "m": os.path.basename(bl_m)}.get(r["source"], "none")
        if r["method"] == "marthe" and r["dataset"] == "dflt":
            want = "none"           # the fake has no sidecar: CLI default = no option at all
        assert "baseline=%s" % want in r["flags"], r
    # calls: sim (baseline none) runs marthe once per draw for both methods
    n_sim = sum(1 for m, src, a in _FakeMarthe.calls if "--no-baseline" in a and "--arm-prior" not in a)
    n_sim_rows = sum(1 for r in rows if r["dataset"] == "sim" and r["method"].startswith("marthe"))
    assert n_sim_rows == 2 * 2 * 2 and n_sim == 2 * 2 + 2       # 4 sim draws + 2 dflt nobl draws
    emp = [(m, src, a) for m, src, a in _FakeMarthe.calls if "--arm-prior" in a]
    assert {(m, a[-1]) for m, src, a in emp if src == "female"} == \
        {("marthe", bl_f), ("marthe_nobl", "--no-baseline")}


@pytest.mark.skipif(not _have_chasm(), reason="Rscript / RChASM not available")
def test_chasm_relative_workdir(tmp_path, monkeypatch):
    """run_cohorts with a relative work directory (run_bench --out RELATIVE): R runs with
    cwd=workdir, so the input/output paths must be absolute (was: 'chasm_in.tsv does not
    exist')."""
    import chasm as CH
    rng = np.random.default_rng(0)
    L = np.array(conftest_lengths(), float)
    def draw(sex):
        d = np.full(24, 2.0)
        d[22], d[23] = (2.0, 1e-3) if sex == "XX" else (1.0, 0.4)
        return rng.multinomial(20000, L * d / (L * d).sum())
    rows = [("p%d" % i, "x", draw("XX" if i % 2 else "XY")) for i in range(40)]
    monkeypatch.chdir(tmp_path)
    res = CH.run_cohorts([dict(run="1", fit_min_reads=10000, rows=rows)], "rel/work")
    assert len(res) == 40 and os.path.exists(tmp_path / "rel" / "work" / "chasm_out.tsv")


def conftest_lengths():
    from conftest import GRCH37
    return GRCH37


def test_datasets_option_runs_subset(tmp_path, fake_sources):
    """--datasets computes only the named datasets; bench.tsv collects every finished chunk;
    a later run of the rest completes the spec."""
    s = _spec(fake_sources, ["Ry"])
    s["datasets"].append(dict(s["datasets"][0], name="d2"))
    code, out = _run(tmp_path, s, ["--datasets", "d2"])
    assert code == 0
    assert {r["dataset"] for r in _rows(os.path.join(out, "bench.tsv"))} == {"d2"}
    code, out = _run(tmp_path, s)
    assert {r["dataset"] for r in _rows(os.path.join(out, "bench.tsv"))} == {"d", "d2"}


def test_r_env_home_inside_workdir(tmp_path):
    """R (ChASM) runs with HOME, XDG and R user directories under the work directory: nothing is
    written into the real home (~/.Rhistory, ~/.cache/R ...)."""
    import chasm as CH
    real_home = os.path.expanduser("~")
    env = CH.r_env(str(tmp_path / "rtmp"))
    for k in ("HOME", "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "R_USER_CACHE_DIR", "R_USER_CONFIG_DIR"):
        assert env[k].startswith(str(tmp_path)), k
    assert os.path.isdir(env["HOME"])
    if shutil.which(C.RSCRIPT) is None:
        return
    r = subprocess.run([C.RSCRIPT, "-e", "cat(path.expand('~'), tools::R_user_dir('x', 'cache'), sep='\\n')"],
                       env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    assert r.returncode == 0, r.stderr
    out = r.stdout.strip().splitlines()[-2:]      # (R may print an R_HOME warning first)
    assert out[0] == env["HOME"] and out[1].startswith(str(tmp_path))
    assert not out[0].startswith(real_home) or str(tmp_path).startswith(real_home)


def test_resume_refuses_mixing_default_priors(tmp_path, fake_sources):
    """OUT/spec.json records marthe's CLI default prior; resuming plain marthe rows into an OUT
    made under another (or an unrecorded, i.e. legacy) default prior is refused, while methods
    that do not depend on it (competitors, marthe_evid, explicit prior options) still resume."""
    import marthe
    tag = RB.default_prior_tag()
    assert tag == "x_aneuploidy_scale=10;epsY_prior_noY=1,1,0.3,0"
    code, out = _run(tmp_path, _spec(fake_sources, ["Ry"]))
    assert code == 0
    sp = os.path.join(out, "spec.json")
    assert json.load(open(sp))[RB.DEFAULT_PRIOR_KEY] == tag
    # an OUT written by the earlier code (no key): plain marthe refused before any work
    old = json.load(open(sp))
    del old[RB.DEFAULT_PRIOR_KEY]
    open(sp, "w").write(json.dumps(old))
    code, _ = _run(tmp_path, _spec(fake_sources, ["Ry", "marthe"]))
    assert code == 2
    for m in ("marthe_nobl", "marthe_noscreen"):
        assert _run(tmp_path, _spec(fake_sources, ["Ry", m]))[0] == 2
    # competitors only: resumed, and the OUT keeps its (absent) record
    code, _ = _run(tmp_path, _spec(fake_sources, ["Ry", "Rx"]))
    assert code == 0 and RB.DEFAULT_PRIOR_KEY not in json.load(open(sp))
    # the check itself (no marthe bundle needed)
    spec = RB.normalise_spec(_spec(fake_sources, ["marthe"]), str(tmp_path / "spec.json"))
    assert "legacy default" in RB.check_default_prior({}, spec)
    assert RB.check_default_prior({RB.DEFAULT_PRIOR_KEY: "x_aneuploidy_scale=3;epsY_prior_noY="
                                   "1,1,1,1"}, spec)
    assert RB.check_default_prior({RB.DEFAULT_PRIOR_KEY: tag}, spec) is None
    for methods in (["marthe_evid"], ["Ry", "Rx"]):
        s2 = RB.normalise_spec(_spec(fake_sources, methods), str(tmp_path / "spec.json"))
        assert not RB.uses_default_prior(s2) and RB.check_default_prior({}, s2) is None
    # explicit prior options in the spec's (or a dataset's) marthe_args: no dependence
    for kw in (dict(marthe_args=list(marthe.LEGACY_PRIOR_ARGS)),
               dict(marthe_args=["--x-aneuploidy-scale=10", "--epsY-prior-noY", "1,1,0.3,0"])):
        s3 = RB.normalise_spec(_spec(fake_sources, ["marthe", "marthe_nobl"], **kw),
                               str(tmp_path / "spec.json"))
        assert not RB.uses_default_prior(s3) and RB.check_default_prior({}, s3) is None
    s4 = RB.normalise_spec(_spec(fake_sources, ["marthe"],
                                 marthe_args=["--x-aneuploidy-scale", "1"]),
                           str(tmp_path / "spec.json"))
    assert RB.uses_default_prior(s4)
    # the recorded key is not part of the invariant spec
    assert RB.DEFAULT_PRIOR_KEY not in RB.invariant_spec(dict(spec, **{RB.DEFAULT_PRIOR_KEY: tag}))

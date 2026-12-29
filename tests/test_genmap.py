"""Tests for marthelib.genmap: reader parity (freq8 / bedgraph / wig / packed npz), K/E parsing,
slicing and aliases; plus parity on real GenMap output when the binary is available."""
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline_synth as S  # noqa: E402
from marthelib import genmap  # noqa: E402

# GenMap binary for the end-to-end test: $MARTHE_GENMAP, else genmap on the PATH (skipped if neither).
GENMAP = os.environ.get("MARTHE_GENMAP") or shutil.which("genmap") or ""
PACK = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "pack_mask.py")


def _write_bedgraph(path, per, mappability=False):
    """GenMap-style bedgraph: runs of equal non-zero value, zero runs omitted."""
    with open(path, "w") as fh:
        for c, v in per.items():
            d = np.flatnonzero(np.diff(np.r_[-1, v, -1]) != 0)
            for s, e in zip(d[:-1], d[1:]):
                if v[s]:
                    val = ("%g" % (1.0 / v[s])) if mappability else str(int(v[s]))
                    fh.write("%s\t%d\t%d\t%s\n" % (c, s, e, val))


def _write_wig(path, per):
    """GenMap-style wig: one variableStep block per run (1-based start, span)."""
    with open(path, "w") as fh:
        for c, v in per.items():
            d = np.flatnonzero(np.diff(np.r_[-1, v, -1]) != 0)
            for s, e in zip(d[:-1], d[1:]):
                if v[s]:
                    fh.write("variableStep chrom=%s span=%d\n%d %d\n" % (c, e - s, s + 1, v[s]))


def _pack(fai, freq8, K, out):
    """Pack like work/genmap_test/pack_mask.py (re-implemented if the script is absent)."""
    if os.path.exists(PACK):
        subprocess.check_call([sys.executable, "-I", PACK, fai, freq8, str(K), out, "1"])
        return
    f = np.fromfile(freq8, dtype=np.uint8)
    d, off = {"K": np.array(K), "maxfreq": np.array(1)}, 0
    for c, L in genmap.read_fai(fai).items():
        d[c + "__bits"] = np.packbits(f[off:off + L] == 1)
        d[c + "__len"] = np.array(L)
        off += L
    np.savez_compressed(out, **d)


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("genmap_synth"))
    fa, seqs = S.make_genome(d)
    uniq = S.make_unique_masks(seqs, ks=(35,))
    paths = S.write_freq8(d, uniq, seqs)
    per = uniq[35]
    _write_bedgraph(os.path.join(d, "K35_E1", "tiny.genmap.bedgraph"), per)
    _write_bedgraph(os.path.join(d, "float_K35_E1.bedgraph"), per, mappability=True)
    _write_wig(os.path.join(d, "K35_E1", "tiny.genmap.wig"), per)
    _pack(fa + ".fai", paths[35], 35, os.path.join(d, "K35_E1.mask.npz"))
    return dict(dir=d, fa=fa, seqs=seqs, per=per, freq8=paths[35])


def _all_masks(t):
    return {c: t.is_unique(c, t.ks[0]) for c in t.contigs}


def test_reader_parity_synthetic(synth):
    d, fai = synth["dir"], synth["fa"] + ".fai"
    files = [synth["freq8"], os.path.join(d, "K35_E1", "tiny.genmap.bedgraph"),
             os.path.join(d, "float_K35_E1.bedgraph"),
             os.path.join(d, "K35_E1", "tiny.genmap.wig"), os.path.join(d, "K35_E1.mask.npz")]
    ref = {c: v == 1 for c, v in synth["per"].items()}
    for f in files:
        t = genmap.load_tracks([f], fai)
        assert t.ks == [35] and t.es[35] == 1, f
        got = _all_masks(t)
        for c in ref:
            assert np.array_equal(got[c], ref[c]), (f, c)


def test_slices_and_aliases(synth):
    fai = synth["fa"] + ".fai"
    ref = synth["per"]["X"] == 1
    for f in (synth["freq8"], os.path.join(synth["dir"], "K35_E1.mask.npz"),
              os.path.join(synth["dir"], "K35_E1", "tiny.genmap.wig")):
        t = genmap.load_tracks([f], fai)
        for a, b in [(0, 1), (3, 17), (13, 9_999), (2_499, 2_501), (51_000, 60_000)]:
            assert np.array_equal(t.is_unique("chrX", 35, a, b), ref[a:min(b, ref.size)])
    with pytest.raises(KeyError):
        t.is_unique("chr7", 35)


def test_k_parsing_and_preference(synth):
    d, fai = synth["dir"], synth["fa"] + ".fai"
    t = genmap.load_tracks([os.path.join(d, "K35_E1")], fai)   # directory: freq8 preferred
    assert t.tracks[35].fmt == "freq8"
    t = genmap.load_tracks(["50=" + synth["freq8"]], fai)       # explicit K wins
    assert t.ks == [50]
    t = genmap.load_tracks([(36, synth["freq8"])], fai)
    assert t.ks == [36] and t.k_for_length(35) is None and t.k_for_length(40) == 36
    with pytest.raises(ValueError):
        genmap.load_tracks(["K36=" + os.path.join(d, "K35_E1.mask.npz")], fai)
    assert genmap._parse_ke("/x/out_chr21_K30_E1/chr21.genmap.freq8") == (30, 1)
    assert genmap._parse_ke("/x/y/K100_E0.mask.npz") == (100, 0)


def test_freq8_size_mismatch(synth, tmp_path):
    bad = tmp_path / "K35_E0.freq8"
    np.zeros(10, np.uint8).tofile(str(bad))
    with pytest.raises(ValueError):
        genmap.load_tracks([str(bad)], synth["fa"] + ".fai")


@pytest.mark.skipif(not os.path.exists(GENMAP), reason="GenMap binary not available")
def test_real_genmap_parity(tmp_path):
    """Run GenMap (1 thread) on a tiny FASTA; all output formats must give the same mask."""
    fa, seqs = S.make_genome(str(tmp_path))
    run = ["nice", "-n", "19", GENMAP]
    # GenMap (SeqAn) writes version-check files to $HOME/.config/seqan even with
    # --version-check 0: give it a HOME inside the test's temporary directory.
    env = dict(os.environ, HOME=str(tmp_path / "home"))
    # ... and it still starts a background `wget`/`curl` update check (which can hang and
    # outlive the test, keeping files open in tmp_path): shadow both with failing stubs, so
    # SeqAn finds no download program and makes no network request.
    stubs = tmp_path / "nonet"
    stubs.mkdir()
    for prog in ("wget", "curl"):
        (stubs / prog).write_text("#!/bin/sh\nexit 1\n")
        os.chmod(str(stubs / prog), 0o755)
    env["PATH"] = str(stubs) + os.pathsep + env.get("PATH", "")
    subprocess.check_call(run + ["index", "--version-check", "0", "-F", fa, "-I",
                                 str(tmp_path / "idx")], stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL, env=env)
    out = str(tmp_path / "out_K30_E1")
    os.makedirs(out)
    subprocess.check_call(run + ["map", "--version-check", "0", "-T", "1", "-I",
                                 str(tmp_path / "idx"), "-O", out, "-K", "30", "-E", "1",
                                 "-r", "-fs", "-bg", "-w"], stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL, env=env)
    freq8 = os.path.join(out, "tiny.genmap.freq8")
    _pack(fa + ".fai", freq8, 30, str(tmp_path / "K30_E1.mask.npz"))
    raw = np.fromfile(freq8, dtype=np.uint8)
    masks = []
    for f in (freq8, os.path.join(out, "tiny.genmap.bedgraph"), os.path.join(out, "tiny.genmap.wig"),
              str(tmp_path / "K30_E1.mask.npz")):
        t = genmap.load_tracks([f], fa + ".fai")
        assert t.ks == [30]
        masks.append(np.concatenate([t.is_unique(c, 30) for c in t.contigs]))
    for m in masks[1:]:
        assert np.array_equal(m, masks[0])
    assert np.array_equal(masks[0], raw == 1)
    off = 0
    for c, s in seqs.items():                 # GenMap semantics: last K-1 positions are 0
        assert (raw[off + len(s) - 29: off + len(s)] == 0).all()
        off += len(s)
    shutil.rmtree(str(tmp_path / "idx"))

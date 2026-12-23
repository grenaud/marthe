"""Stream inputs (stdin, /dev/fd/N, FIFO; BAM, uncompressed BAM, SAM, bgzipped SAM, CRAM) and the
pass-through BAM output of ``call --bam-out`` on the synthetic genome of pipeline_synth.

The stdin/stdout/descriptor tests run marthe in a subprocess (tests/_synth_cli.py, which makes
marthe accept the synthetic build); the others call marthe.main in this process."""
import os
import random
import struct
import subprocess
import sys
import threading
import time
from collections import OrderedDict

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import _synth_cli  # noqa: E402
import pipeline_synth as S  # noqa: E402
import marthe  # noqa: E402
from marthelib import config, fragments, genmap, prepare, streams  # noqa: E402

pysam = pytest.importorskip("pysam")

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
DRIVER = os.path.join(HERE, "_synth_cli.py")
# the BAM contigs: the bundle chromosomes plus contigs marthe does not count
CONTIGS = OrderedDict(list(S.CHROMS.items()) + [("decoy", 5_000), ("MT", 16_569)])
HEADER = ("@HD\tVN:1.6\tSO:coordinate\n"
          + "".join("@SQ\tSN:%s\tLN:%d\n" % kv for kv in CONTIGS.items())
          + "@RG\tID:rg1\tSM:SAMPLE1\tLB:lib1\tPL:ILLUMINA\n"
          + "@PG\tID:bwa\tPN:bwa\tVN:0.7.17\tCL:bwa samse ref.fa x.sai x.fq\n"
          + "@PG\tID:samtools\tPN:samtools\tPP:bwa\tVN:1.13\tCL:samtools view -b\n"
          + "@CO\tsynthetic test library\n")
TID = {c: i for i, c in enumerate(CONTIGS)}
EOF_BLOCK = bytes.fromhex("1f8b08040000000000ff0600424302001b0003000000000000000000")


# --------------------------------------------------------------------------------------------
# fixtures
# --------------------------------------------------------------------------------------------

def simulate(env, copies, n, lengths, seed):
    """(chrom, pos, length, minus) uniform over valid start positions (weight = copies)."""
    rng = random.Random(seed)
    chroms = list(S.CHROMS)
    w = [copies[c] * S.CHROMS[c] for c in chroms]
    out = []
    while len(out) < n:
        c = rng.choices(chroms, weights=w)[0]
        L = rng.choice(lengths)
        p = rng.randint(0, S.CHROMS[c] - L)
        if S.window_valid(env["seqs"], env["uniq"], c, p, L, S.k_for(L)):
            out.append((c, p, L, rng.random() < 0.5))
    return out


def make_records(env, n=3000, seed=1, special=True, header=HEADER, copies=None):
    """AlignedSegments (coordinate order, unmapped reads at the end): n counted SE reads of a
    Tri2 female plus, with ``special``, reads every filter drops (secondary, supplementary,
    QC-fail, duplicate, low MAPQ, a proper pair, reads on decoy/MT, unmapped reads)."""
    rng = random.Random(seed)
    hdr = pysam.AlignmentHeader.from_text(header)
    tid = {c: i for i, c in enumerate(hdr.references)}
    recs = []

    def mk(name, chrom, pos, L, flag=0, mapq=37, tlen=0, mpos=-1):
        a = pysam.AlignedSegment(hdr)
        a.query_name = name
        a.query_sequence = "".join(rng.choice("ACGT") for _ in range(L))
        a.query_qualities = pysam.qualitystring_to_array("".join(rng.choice("5?I") for _ in range(L)))
        a.flag = flag
        if chrom is None:
            a.reference_id, a.reference_start = -1, -1
        else:
            a.reference_id, a.reference_start = tid[chrom], pos
            if not flag & 4:
                a.cigartuples = [(0, L)]
        a.mapping_quality = mapq if chrom is not None and not flag & 4 else 0
        a.next_reference_id = tid[chrom] if mpos >= 0 else -1
        a.next_reference_start = mpos
        a.template_length = tlen
        a.set_tag("RG", "rg1")
        recs.append(a)

    copies = copies or {"1": 2, "2": 3, "X": 2, "Y": 0}
    for k, (c, p, L, minus) in enumerate(simulate(env, copies, n, [36, 40, 45, 52, 60, 75, 100],
                                                  seed)):
        mk("r%d" % k, c, p, L, flag=16 if minus else 0)
    if special:
        for k in range(5):
            mk("sec%d" % k, "1", 1000 + 7000 * k, 50, flag=256)
            mk("sup%d" % k, "2", 2000 + 6000 * k, 50, flag=2048)
            mk("qcf%d" % k, "1", 3000 + 7000 * k, 50, flag=512)
            mk("dup%d" % k, "X", 4000 + 5000 * k, 50, flag=1024)
            mk("lowq%d" % k, "2", 5000 + 5000 * k, 50, mapq=3)
            mk("decoy%d" % k, "decoy", 100 + 900 * k, 50)
            mk("mt%d" % k, "MT", 100 + 3000 * k, 50)
            mk("uplaced%d" % k, "2", 7000 + 3000 * k, 50, flag=4)
            mk("unm%d" % k, None, -1, 50, flag=4)
        mk("pair", "1", 20_500, 50, flag=99, tlen=180, mpos=20_630)
        mk("pair", "1", 20_630, 50, flag=147, tlen=-180, mpos=20_500)
    recs.sort(key=lambda a: (a.reference_id if a.reference_id >= 0 else 1 << 30,
                             a.reference_start))
    return hdr, recs


def write_alignments(path, hdr, recs, mode="wb", ref=None):
    """Write records with pysam (mode wb, wb0, w (SAM), wc (CRAM))."""
    kw = dict(reference_filename=ref) if ref else {}
    with pysam.AlignmentFile(path, mode, header=hdr, **kw) as out:
        for a in recs:
            out.write(a)
    return path


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("streams"))
    fa, seqs = S.make_genome(d)
    uniq = S.make_unique_masks(seqs)
    paths = S.write_freq8(d, uniq, seqs)
    build = S.StubBuild()
    cfg = os.path.join(d, "synth.cfg")
    with open(cfg, "w") as fh:
        fh.write(CFG)
    conds = config.parse_config(cfg, build, resolver=_synth_cli.whole_chrom)
    tracks = genmap.load_tracks(list(paths.values()), fa + ".fai")
    bun = prepare.build_bundle(fa, tracks, build, conds, os.path.join(d, "bun"), binsize=15_000,
                               name_map={c: c for c in S.CHROMS}, lgrid_base=S.LGRID_BASE)
    e = dict(dir=d, fa=fa, seqs=seqs, uniq=uniq, build=build, conds=conds, bundle=bun, cfg=cfg,
             bun=os.path.join(d, "bun"))
    hdr, recs = make_records(e)
    e["hdr"], e["recs"] = hdr, recs
    e["bam"] = write_alignments(os.path.join(d, "full.bam"), hdr, recs)
    pysam.index(e["bam"])
    e["noidx"] = write_alignments(os.path.join(d, "noidx.bam"), hdr, recs)
    e["ubam"] = write_alignments(os.path.join(d, "full.u.bam"), hdr, recs, "wb0")
    e["sam"] = write_alignments(os.path.join(d, "full.sam"), hdr, recs, "w")
    e["samgz"] = os.path.join(d, "full.sam.gz")
    pysam.tabix_compress(e["sam"], e["samgz"])
    # CRAM: only contigs of the FASTA
    h2 = "".join(line + "\n" for line in HEADER.splitlines()
                 if not line.startswith(("@SQ\tSN:decoy", "@SQ\tSN:MT")))
    hc, rc = make_records(e, special=False, header=h2)
    e["cram"] = write_alignments(os.path.join(d, "full.cram"), hc, rc, "wc", ref=fa)
    return e


@pytest.fixture
def synth(monkeypatch):
    """marthe accepts the synthetic build in this process."""
    attrs, load_build = _synth_cli.patch(marthe)
    for k, v in attrs:
        monkeypatch.setattr(marthe, k, v)
    monkeypatch.setattr(marthe.genome, "load_build", load_build)


def base_argv(env, prefix, cmd="call", quiet=True):
    return [cmd, "--bundle", env["bun"], "--ref", env["fa"], "--config", env["cfg"], "-o", prefix] \
        + (["-q"] if quiet else []) + (["--dedup", "no"] if cmd == "call" else [])


def run_cli(env, prefix, extra, inputs, stdin=None, pass_fds=(), timeout=300, cmd="call"):
    """marthe (synthetic build) in a subprocess: (exit code, stdout bytes, stderr text)."""
    argv = [sys.executable, "-B", DRIVER] + base_argv(env, prefix, cmd) + list(extra) + list(inputs)
    p = subprocess.run(argv, stdin=stdin if stdin is not None else subprocess.DEVNULL,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, pass_fds=pass_fds,
                       timeout=timeout)
    return p.returncode, p.stdout, p.stderr.decode()


def read_tsv(path):
    with open(path) as fh:
        head = fh.readline().rstrip("\n").split("\t")
        return [dict(zip(head, line.rstrip("\n").split("\t"))) for line in fh]


_FILE_RUN = {}


def file_mode_summary(env):
    """summary row of the plain file-mode call of full.bam (in-process, cached)."""
    if "row" not in _FILE_RUN:
        attrs, load_build = _synth_cli.patch(marthe)
        saved = [(k, getattr(marthe, k)) for k, _ in attrs] + [("lb", marthe.genome.load_build)]
        try:
            for k, v in attrs:
                setattr(marthe, k, v)
            marthe.genome.load_build = load_build
            prefix = os.path.join(env["dir"], "filemode", "f")
            assert marthe.main(base_argv(env, prefix) + [env["bam"]]) == 0
        finally:
            for k, v in saved:
                if k == "lb":
                    marthe.genome.load_build = v
                else:
                    setattr(marthe, k, v)
        _FILE_RUN["row"] = read_tsv(prefix + ".summary.tsv")[0]
        _FILE_RUN["karyo"] = read_tsv(prefix + ".marthe.tsv")
    return _FILE_RUN["row"]


def same_call(row, ref):
    """The call columns of two summary rows agree (sample and bam path excepted)."""
    for k in ("status", "call", "posterior", "p_male", "N", "level", "truncated_R",
              "dropped_reasons", "chi2"):
        assert row[k] == ref[k], (k, row[k], ref[k])


def records_of(path, ref=None):
    """(header text, [record strings]) of an alignment file."""
    with pysam.AlignmentFile(path, "r", check_sq=False, reference_filename=ref) as af:
        return str(af.header), [r.to_string() for r in af.fetch(until_eof=True)]


def assert_passthrough(src, out, pg=True, ref=None):
    """``out`` holds the header of ``src`` (+ one marthe @PG line) and every record of it,
    unchanged and in the same order; returns the @PG line (or None)."""
    h_in, r_in = records_of(src, ref)
    h_out, r_out = records_of(out)
    lin = [x for x in h_in.splitlines() if x]          # (blank lines are dropped)
    lout = [x for x in h_out.splitlines() if x]
    pgl = None
    if pg:
        assert len(lout) == len(lin) + 1
        pgl = lout[-1]
        assert pgl.startswith("@PG\tID:marthe") and "\tPN:marthe\t" in pgl and "\tCL:" in pgl
        lout = lout[:-1]
    assert lout == lin
    assert len(r_out) == len(r_in) and r_out == r_in
    return pgl


def bgzf_blocks(path):
    """[(cdata bytes, isize)] of the BGZF blocks of a file."""
    data = open(path, "rb").read()
    out, off = [], 0
    while off < len(data):
        assert data[off:off + 4] == b"\x1f\x8b\x08\x04", "not BGZF at %d" % off
        xlen = struct.unpack("<H", data[off + 10:off + 12])[0]
        extra = data[off + 12:off + 12 + xlen]
        assert extra[:2] == b"BC"
        bsize = struct.unpack("<H", extra[4:6])[0] + 1
        cdata = data[off + 12 + xlen:off + bsize - 8]
        isize = struct.unpack("<I", data[off + bsize - 4:off + bsize])[0]
        out.append((cdata, isize))
        off += bsize
    return out


# --------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------

def test_descriptor_and_stream_detection(tmp_path):
    assert streams.descriptor("-") == 0 and streams.descriptor("/dev/stdin") == 0
    assert streams.descriptor("/dev/fd/63") == 63 and streams.descriptor("/proc/self/fd/5") == 5
    assert streams.descriptor("/proc/%d/fd/7" % os.getpid()) == 7
    assert streams.descriptor("/proc/1/fd/7") is None
    assert streams.descriptor("x.bam") is None and streams.descriptor("/dev/fd/x") is None
    assert streams.output_descriptor("-") == 1 and streams.output_descriptor("/dev/stdout") == 1
    assert streams.output_descriptor("/dev/fd/4") == 4 and streams.output_descriptor("o.bam") is None
    assert streams.default_name("-") == "stdin" and streams.default_name("/dev/fd/63") == "fd63"
    f = tmp_path / "x.bam"
    f.write_bytes(b"x")
    fifo = str(tmp_path / "x.fifo")
    os.mkfifo(fifo)
    assert not streams.is_stream(str(f)) and streams.is_stream(fifo) and streams.is_stream("-")
    assert not streams.is_stream(str(tmp_path / "missing.bam"))
    assert marthe.sample_names(["-", "/dev/fd/63", "a/x.bam"]) == ["stdin", "fd63", "x"]


def test_add_pg_ids_and_chaining():
    t = "@HD\tVN:1.6\n@PG\tID:bwa\tPN:bwa\n@PG\tID:marthe\tPN:marthe\tPP:bwa\n"
    out = streams.add_pg(t, "9.9", "marthe.py call\t-x")
    last = out.splitlines()[-1].split("\t")
    assert out.startswith(t) and last[:4] == ["@PG", "ID:marthe.1", "PN:marthe", "PP:marthe"]
    assert last[4:] == ["VN:9.9", "CL:marthe.py call -x"]
    first = streams.add_pg("@HD\tVN:1.6", "1", "c").splitlines()
    assert first == ["@HD\tVN:1.6", "@PG\tID:marthe\tPN:marthe\tVN:1\tCL:c"]


# --------------------------------------------------------------------------------------------
# counting: streams give the same counts as the unindexed path on the file
# --------------------------------------------------------------------------------------------

def _pipe_input(path, ref, passthrough_to=None, ubam=False, data=None):
    """streams.Input on /dev/fd/N of a pipe fed by a thread (the data of ``path``)."""
    r, w = os.pipe()
    data = open(path, "rb").read() if data is None else data

    def feed():
        with os.fdopen(w, "wb") as fh:
            try:
                fh.write(data)
            except BrokenPipeError:
                pass
    t = threading.Thread(target=feed, daemon=True)
    t.start()
    h = streams.Input("/dev/fd/%d" % r, streams.open_alignment("/dev/fd/%d" % r, ref))
    if passthrough_to:
        h.passthrough = streams.PassThrough(passthrough_to, str(h.af.header), ubam=ubam)
    return h, r, t


_KEYS = ("N", "level", "truncated_R", "read_filters", "fragment_filters", "read_length_hist",
         "fragment_length_hist", "dedup_applied", "kept_truncated", "has_dup_flag")


def _same_counts(a, b):
    assert np.array_equal(a.strata, b.strata) and np.array_equal(a.n_sb, b.n_sb)
    assert a.level == b.level and a.trunc_R == b.trunc_R
    for k in _KEYS:
        if k == "read_filters":       # 'outside_tiles' depends on when reads were thinned
            ra = {x: v for x, v in a.stats[k].items() if x != "outside_tiles"}
            rb = {x: v for x, v in b.stats[k].items() if x != "outside_tiles"}
            assert ra == rb
        else:
            assert a.stats[k] == b.stats[k], k


@pytest.mark.parametrize("target", [3e6, 150])
def test_stream_counts_equal_unindexed_file(env, tmp_path, target):
    """--target 150: the adaptive subset level is raised while streaming (bounded memory)."""
    opts = dict(target=target)
    sc_file = fragments.count(env["noidx"], env["fa"], env["bundle"], opts)
    h, r, t = _pipe_input(env["bam"], env["fa"], str(tmp_path / "pt.bam"))
    try:
        sc_stream = fragments.count(h, env["fa"], env["bundle"], opts)
        assert h.passthrough.closed and h.passthrough.n == len(env["recs"])
    finally:
        h.close()
        os.close(r)
    t.join()
    _same_counts(sc_file, sc_stream)
    assert sc_file.N > (2000 if target > 1e3 else 300)
    assert (sc_file.level > 0) == (target < 1e3)
    assert_passthrough(env["bam"], str(tmp_path / "pt.bam"), pg=False)


def test_unsorted_stream_gives_the_same_counts(env, tmp_path):
    """Aligner output is not coordinate-sorted: the counts do not depend on the read order."""
    recs = list(env["recs"])
    random.Random(5).shuffle(recs)
    shuffled = write_alignments(str(tmp_path / "shuf.bam"), env["hdr"], recs)
    for target in (3e6, 150):
        opts = dict(target=target, dedup=False)
        sc_file = fragments.count(env["noidx"], env["fa"], env["bundle"], opts)
        h, r, t = _pipe_input(shuffled, env["fa"])
        try:
            sc = fragments.count(h, env["fa"], env["bundle"], opts)
        finally:
            h.close()
            os.close(r)
        t.join()
        _same_counts(sc_file, sc)


# --------------------------------------------------------------------------------------------
# stream inputs through the CLI
# --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("fmt", ["bam", "ubam", "sam", "samgz", "cram"])
def test_stdin_formats(env, fmt):
    prefix = os.path.join(env["dir"], "stdin_" + fmt, "s")
    with open(env[fmt], "rb") as fh:
        code, out, err = run_cli(env, prefix, [], ["-"], stdin=fh)
    assert code == 0, err
    row = read_tsv(prefix + ".summary.tsv")[0]
    assert row["sample"] == "SAMPLE1" and row["bam"] == "-"          # @RG SM
    if fmt == "cram":            # same reads without the decoy/MT/unmapped extras
        assert row["call"] == "Tri2_f" and int(row["N"]) > 2000
    else:
        same_call(row, file_mode_summary(env))
    assert b"SAMPLE1\tTri2_f" in out


def test_fifo_input(env, tmp_path):
    fifo = str(tmp_path / "in.fifo")
    os.mkfifo(fifo)

    def feed():
        with open(fifo, "wb") as w, open(env["ubam"], "rb") as r:
            w.write(r.read())
    t = threading.Thread(target=feed, daemon=True)
    t.start()
    prefix = str(tmp_path / "fifo")
    code, out, err = run_cli(env, prefix, ["--sample", "viafifo"], [fifo])
    t.join(30)
    assert code == 0, err
    row = read_tsv(prefix + ".summary.tsv")[0]
    assert row["sample"] == "viafifo"
    same_call(row, file_mode_summary(env))


@pytest.mark.parametrize("kind", ["dev_fd", "proc_self_fd", "socket"])
def test_descriptor_input_like_process_substitution(env, tmp_path, kind):
    """bash <(samtools view -u x.bam) gives /dev/fd/63: a pipe inherited by marthe; a socket
    descriptor cannot be reopened by path and must be read through the descriptor."""
    import socket
    if kind == "socket":
        a, b = socket.socketpair()
        r = a.fileno()
        data = open(env["bam"], "rb").read()

        def feed():
            b.sendall(data)
            b.close()
        t = threading.Thread(target=feed, daemon=True)
        t.start()
    else:
        r, w = os.pipe()
        t = subprocess.Popen(["cat", env["bam"]], stdout=w)
        os.close(w)
    path = ("/proc/self/fd/%d" if kind == "proc_self_fd" else "/dev/fd/%d") % r
    prefix = str(tmp_path / kind)
    try:
        code, out, err = run_cli(env, prefix, [], [path], pass_fds=(r,))
    finally:
        if kind == "socket":
            a.close()
            t.join(30)
        else:
            os.close(r)
            t.wait(30)
    assert code == 0, err
    row = read_tsv(prefix + ".summary.tsv")[0]
    assert row["bam"] == path and row["sample"] == "SAMPLE1"
    same_call(row, file_mode_summary(env))


def test_closed_descriptor_is_a_usage_error(env, tmp_path):
    code, out, err = run_cli(env, str(tmp_path / "x"), [], ["/dev/fd/97"])
    assert code == 2 and "descriptor 97 is not open" in err and not out


def test_mixed_stream_and_files_keep_input_order(env, tmp_path, synth, monkeypatch):
    """A stream is counted in this process, the files by the worker pool; rows keep the
    input order."""
    h_r, w = os.pipe()

    def feed():
        with os.fdopen(w, "wb") as fh:
            fh.write(open(env["bam"], "rb").read())
    t = threading.Thread(target=feed, daemon=True)
    t.start()
    prefix = str(tmp_path / "mixed")
    monkeypatch.setattr(marthe, "_FORCE_POOL", [True])
    try:
        code = marthe.main(base_argv(env, prefix) + ["-t", "2", env["bam"], "/dev/fd/%d" % h_r,
                                                     env["noidx"]])
    finally:
        os.close(h_r)
        t.join(30)
    assert code == 0
    rows = read_tsv(prefix + ".summary.tsv")
    assert [r["sample"] for r in rows] == ["full", "SAMPLE1", "noidx"]
    ref = file_mode_summary(env)
    for r in rows:
        same_call(r, ref)


def test_dump_from_stdin(env, tmp_path):
    prefix = str(tmp_path / "d")
    with open(env["sam"], "rb") as fh:
        code, out, err = run_cli(env, prefix, [], ["-"], stdin=fh, cmd="dump")
    assert code == 0, err
    z = np.load(prefix + ".SAMPLE1.fragments.npz")
    with pysam.AlignmentFile(env["bam"]) as af:
        n_mapped = sum(1 for r in af.fetch(until_eof=True) if not r.flag & 0xF04
                       and r.reference_name in S.CHROMS and not (r.flag & 1 and r.flag & 0x80))
    assert z["start"].size == n_mapped


def test_save_counts_of_a_stream(env, tmp_path, synth):
    r, w = os.pipe()
    def feed():
        with os.fdopen(w, "wb") as fh:
            fh.write(open(env["bam"], "rb").read())
    t = threading.Thread(target=feed, daemon=True)
    t.start()
    d = str(tmp_path / "counts")
    try:
        code = marthe.main(base_argv(env, str(tmp_path / "a")) + ["--save-counts", d,
                                                                  "/dev/fd/%d" % r])
    finally:
        os.close(r)
        t.join(30)
    assert code == 0
    sc, meta = fragments.load_counts(os.path.join(d, "SAMPLE1" + fragments.COUNTS_SUFFIX))
    assert meta["sample"] == "SAMPLE1" and meta["bam"] == "/dev/fd/%d" % r
    code = marthe.main(base_argv(env, str(tmp_path / "b")) + ["--from-counts", os.path.join(
        d, "SAMPLE1" + fragments.COUNTS_SUFFIX)])
    assert code == 0
    a, b = read_tsv(str(tmp_path / "a.summary.tsv"))[0], read_tsv(str(tmp_path / "b.summary.tsv"))[0]
    same_call(a, b)
    assert b["sample"] == "SAMPLE1" and b["bam"] == "/dev/fd/%d" % r


# --------------------------------------------------------------------------------------------
# --bam-out pass-through
# --------------------------------------------------------------------------------------------

def test_bam_out_regular_file(env, tmp_path, synth, capsys):
    out = str(tmp_path / "pt.bam")
    prefix = str(tmp_path / "f")
    code = marthe.main(base_argv(env, prefix, quiet=False) + ["--bam-out", out, env["bam"]])
    assert code == 0
    pgl = assert_passthrough(env["bam"], out)
    assert "\tPP:samtools\t" in pgl and "--bam-out %s" % out in pgl
    cap = capsys.readouterr()
    assert "SAMPLE1" not in cap.out and "full\tTri2_f" in cap.out      # file name kept
    assert "read sequentially" in cap.err
    same_call(read_tsv(prefix + ".summary.tsv")[0], file_mode_summary(env))
    blocks = bgzf_blocks(out)
    assert blocks[-1] == (b"\x03\x00", 0)                 # BGZF EOF block written
    assert sum(len(c) for c, _ in blocks) < 0.8 * sum(n for _, n in blocks)   # compressed


@pytest.mark.parametrize("fmt", ["bam", "sam"])
def test_stdout_carries_only_the_bam(env, tmp_path, fmt):
    prefix = str(tmp_path / "o")
    with open(env[fmt], "rb") as fh:
        code, out, err = run_cli(env, prefix, ["--bam-out", "-", "--ubam"], ["-"], stdin=fh)
    assert code == 0, err
    p = str(tmp_path / "stdout.bam")
    with open(p, "wb") as fh:
        fh.write(out)
    assert_passthrough(env[fmt], p)
    assert "#sample\tcall" in err and "SAMPLE1\tTri2_f" in err       # summary on stderr
    assert out.startswith(b"\x1f\x8b\x08\x04") and b"#sample" not in out
    blocks = bgzf_blocks(p)                                         # whole stdout is BGZF
    assert blocks[-1] == (b"\x03\x00", 0)
    for cdata, isize in blocks[:-1]:            # --ubam: deflate 'stored' blocks (level 0)
        assert cdata[0] & 0x06 == 0 and len(cdata) == isize + 5
    same_call(read_tsv(prefix + ".summary.tsv")[0], file_mode_summary(env))


def test_bam_out_descriptor_and_threads(env, tmp_path):
    """--bam-out /dev/fd/N writes through the inherited descriptor (closed at the end of the
    input, before inference); compressed output with an extra thread."""
    r, w = os.pipe()
    sink = str(tmp_path / "fd.bam")
    with open(sink, "wb") as fh:
        cat = subprocess.Popen(["cat"], stdin=r, stdout=fh)
    os.close(r)
    prefix = str(tmp_path / "o")
    try:
        with open(env["bam"], "rb") as fh:
            code, out, err = run_cli(env, prefix, ["--bam-out", "/dev/fd/%d" % w,
                                                   "--bam-out-threads", "1"], ["-"], stdin=fh,
                                     pass_fds=(w,))
    finally:
        os.close(w)
    assert cat.wait(30) == 0
    assert code == 0, err
    assert_passthrough(env["bam"], sink)
    assert b"SAMPLE1\tTri2_f" in out


def test_no_pg_and_sample_and_pg_chaining(env, tmp_path, synth):
    o1, o2, o3 = (str(tmp_path / x) for x in ("o1.bam", "o2.bam", "o3.bam"))
    assert marthe.main(base_argv(env, str(tmp_path / "a")) + ["--bam-out", o1, "--no-PG",
                                                              "--sample", "S1", env["bam"]]) == 0
    assert_passthrough(env["bam"], o1, pg=False)
    assert read_tsv(str(tmp_path / "a.summary.tsv"))[0]["sample"] == "S1"
    assert marthe.main(base_argv(env, str(tmp_path / "b")) + ["--bam-out", o2, o1]) == 0
    p2 = assert_passthrough(o1, o2).split("\t")
    assert p2[1:4] == ["ID:marthe", "PN:marthe", "PP:samtools"]
    assert marthe.main(base_argv(env, str(tmp_path / "c")) + ["--bam-out", o3, o2]) == 0
    p3 = assert_passthrough(o2, o3).split("\t")
    assert p3[1:4] == ["ID:marthe.1", "PN:marthe", "PP:marthe"]


def test_empty_bam_gives_header_only_output(env, tmp_path):
    empty = write_alignments(str(tmp_path / "empty.bam"), env["hdr"], [])
    out = str(tmp_path / "pt.bam")
    prefix = str(tmp_path / "e")
    with open(empty, "rb") as fh:
        code, _, err = run_cli(env, prefix, ["--bam-out", out], ["-"], stdin=fh)
    assert code == 1, err
    assert_passthrough(empty, out)
    row = read_tsv(prefix + ".summary.tsv")[0]
    assert row["status"] == "no_fragments" and row["N"] == "0"


def test_wrong_build_still_copies_everything(env, tmp_path):
    """A header that fails marthe's checks: with --bam-out the stream is copied in full, then
    exit 2; without it, exit 2 at once."""
    bad = HEADER.replace("@SQ\tSN:1\tLN:%d" % S.CHROMS["1"], "@SQ\tSN:1\tLN:1000000")
    hdr, recs = make_records(env, n=300, header=bad)
    p = write_alignments(str(tmp_path / "bad.bam"), hdr, recs)
    out = str(tmp_path / "pt.bam")
    with open(p, "rb") as fh:
        code, _, err = run_cli(env, str(tmp_path / "x"), ["--bam-out", out], ["-"], stdin=fh)
    assert code == 2 and "supported build" in err and "Traceback" not in err
    assert "whole input copied" in err
    assert_passthrough(p, out)
    assert not os.path.exists(str(tmp_path / "x.summary.tsv"))
    with open(p, "rb") as fh:
        code, out_b, err = run_cli(env, str(tmp_path / "y"), [], ["-"], stdin=fh)
    assert code == 2 and "supported build" in err and not out_b
    # unaligned input (no @SQ): copied too
    hu = pysam.AlignmentHeader.from_text("@HD\tVN:1.6\tSO:unsorted\n@RG\tID:a\tSM:u\n")
    au = pysam.AlignedSegment(hu)
    au.query_name, au.query_sequence, au.flag = "u1", "ACGTACGTAC", 4
    au.query_qualities = pysam.qualitystring_to_array("IIIIIIIIII")
    pu = write_alignments(str(tmp_path / "unaligned.bam"), hu, [au] * 3)
    with open(pu, "rb") as fh:
        code, _, err = run_cli(env, str(tmp_path / "z"), ["--bam-out", out], ["-"], stdin=fh)
    assert code == 2 and "no @SQ lines" in err
    assert_passthrough(pu, out)


def test_counting_error_mid_stream_copies_the_rest(env, tmp_path, synth, monkeypatch, capsys):
    calls = [0]
    orig = fragments._scan

    def failing(*a, **k):
        calls[0] += 1
        if calls[0] == 2:
            raise RuntimeError("simulated counting failure")
        return orig(*a, **k)
    monkeypatch.setattr(fragments, "_scan", failing)
    out = str(tmp_path / "pt.bam")
    prefix = str(tmp_path / "e")
    code = marthe.main(base_argv(env, prefix) + ["--bam-out", out, env["bam"]])
    assert code == 1
    assert_passthrough(env["bam"], out)
    err = capsys.readouterr().err
    assert "simulated counting failure" in err and "all its records were copied" in err
    row = read_tsv(prefix + ".summary.tsv")[0]
    assert row["status"].startswith("error") and "simulated" in row["status"]


def test_truncated_input_is_reported(env, tmp_path):
    data = open(env["bam"], "rb").read()
    cut = str(tmp_path / "cut.bam")
    with open(cut, "wb") as fh:
        fh.write(data[:len(data) // 2])
    out = str(tmp_path / "pt.bam")
    # seekable standard input (a file) without --bam-out: the missing EOF block is seen at once
    with open(cut, "rb") as fh:
        code, _, err = run_cli(env, str(tmp_path / "t"), [], ["-"], stdin=fh)
    assert code == 2 and "truncated" in err and "Traceback" not in err
    # with --bam-out the readable records are copied first, as from a pipe
    with open(cut, "rb") as fh:
        code, _, err = run_cli(env, str(tmp_path / "t"), ["--bam-out", out], ["-"], stdin=fh)
    assert code == 1 and "could not be read to its end" in err and "Traceback" not in err
    with pysam.AlignmentFile(out) as af:
        n_seek = sum(1 for _ in af.fetch(until_eof=True))
    assert 0 < n_seek < len(env["recs"])
    # a pipe: the damage shows up while reading; the records read before it are passed through,
    # the output is closed, the error reported
    cat = subprocess.Popen(["cat", cut], stdout=subprocess.PIPE)
    code, _, err = run_cli(env, str(tmp_path / "t"), ["--bam-out", out], ["-"], stdin=cat.stdout)
    cat.wait()
    assert code == 1 and "Traceback" not in err
    assert "could not be read to its end" in err
    with pysam.AlignmentFile(out) as af:
        n = sum(1 for _ in af.fetch(until_eof=True))
    assert 0 < n < len(env["recs"]) and n == n_seek
    row = read_tsv(str(tmp_path / "t.summary.tsv"))[0]
    assert row["status"].startswith("error")


def test_input_without_eof_block_is_reported(env, tmp_path):
    """A BAM cut at a block boundary (only the EOF block missing) on seekable stdin: with
    --bam-out every record is copied, the truncation reported, exit 1 (no call)."""
    data = open(env["bam"], "rb").read()
    assert data.endswith(EOF_BLOCK)
    cut = str(tmp_path / "noeof.bam")
    with open(cut, "wb") as fh:
        fh.write(data[:-len(EOF_BLOCK)])
    out = str(tmp_path / "pt.bam")
    with open(cut, "rb") as fh:
        code, _, err = run_cli(env, str(tmp_path / "t"), ["--bam-out", out], ["-"], stdin=fh)
    assert code == 1 and "truncated" in err and "Traceback" not in err
    assert_passthrough(env["bam"], out)
    row = read_tsv(str(tmp_path / "t.summary.tsv"))[0]
    assert row["status"].startswith("error") and "truncated" in row["status"]
    # a regular file too
    code, _, err = run_cli(env, str(tmp_path / "u"), ["--bam-out", out], [cut])
    assert code == 1 and "truncated" in err
    assert_passthrough(env["bam"], out)


def test_consumer_dying_early_gives_an_error_not_a_hang(env, tmp_path):
    hdr, recs = make_records(env, n=20_000, seed=3)
    big = write_alignments(str(tmp_path / "big.bam"), hdr, recs)
    argv = [sys.executable, "-B", DRIVER] + base_argv(env, str(tmp_path / "x")) + \
        ["--bam-out", "-", "--ubam", "-"]
    with open(big, "rb") as fin:
        p = subprocess.Popen(argv, stdin=fin, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        p.stdout.read(1000)
        p.stdout.close()                          # the consumer exits
        p.stdout = None
        try:
            _, err = p.communicate(timeout=300)
        except subprocess.TimeoutExpired:
            p.kill()
            raise
    err = err.decode()
    assert p.returncode == 1, err
    assert "broken pipe" in err and "Traceback" not in err and "Exception ignored" not in err


def _dead_pipe_run(env, tmp_path, src):
    """marthe --bam-out - with standard output a pipe whose reader has already exited."""
    r, w = os.pipe()
    os.close(r)
    argv = [sys.executable, "-B", DRIVER] + base_argv(env, str(tmp_path / "x")) + \
        ["--bam-out", "-", "-"]
    try:
        with open(src, "rb") as fin:
            p = subprocess.run(argv, stdin=fin, stdout=w, stderr=subprocess.PIPE, timeout=300)
    finally:
        os.close(w)
    return p.returncode, p.stderr.decode()


def test_consumer_gone_before_the_last_block_of_a_small_output(env, tmp_path):
    """The whole (small) output fits in the last BGZF block, written only by the close (whose
    error pysam ignores): a consumer that is gone must still give an error, not exit 0."""
    hdr, recs = make_records(env, n=60, seed=5, special=False)
    small = write_alignments(str(tmp_path / "small.bam"), hdr, recs)
    code, err = _dead_pipe_run(env, tmp_path, small)
    assert code == 1, err
    assert "broken pipe" in err and "Traceback" not in err and "Exception ignored" not in err
    assert not os.path.exists(str(tmp_path / "x.summary.tsv"))       # no call
    # a consumer that reads everything (even slowly) is fine
    argv = [sys.executable, "-B", DRIVER] + base_argv(env, str(tmp_path / "y")) + \
        ["--bam-out", "-", "-"]
    with open(small, "rb") as fin:
        p = subprocess.Popen(argv, stdin=fin, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        time.sleep(1.0)
        data = p.stdout.read()
        _, err = p.communicate(timeout=300)
    err = err.decode()
    assert "broken pipe" not in err and "Traceback" not in err
    assert data.endswith(EOF_BLOCK)
    out = str(tmp_path / "y.bam")
    with open(out, "wb") as fh:
        fh.write(data)
    assert_passthrough(small, out)


@pytest.mark.parametrize("buffering", [0, -1], ids=["unbuffered", "buffered"])
def test_consumer_reading_a_bit_of_a_small_output_from_a_fifo(env, tmp_path, buffering):
    """A FIFO path as --bam-out (opened as it is): a reader that stops early is detected.
    Unbuffered, the reader takes exactly 10 bytes from the FIFO; buffered, read(10) takes up to
    8 KiB and can empty it, so that the reader exits while marthe's close writes the end of the
    output into the FIFO (a failed write that pysam does not report)."""
    fifo = str(tmp_path / "o.fifo")
    os.mkfifo(fifo)
    got = []

    def reader():
        with open(fifo, "rb", buffering=buffering) as fh:
            got.append(fh.read(10))
    t = threading.Thread(target=reader, daemon=True)
    t.start()
    code, _, err = run_cli(env, str(tmp_path / "x"), ["--bam-out", fifo], [env["bam"]])
    t.join(30)
    assert code == 1 and "Traceback" not in err and "Exception ignored" not in err, err
    # htslib can report a failed write without exposing EPIPE to pysam.
    write_failed = ("writing --bam-out " + fifo + " failed after " in err
                    and "sam_write1 failed with error code -1" in err)
    assert "broken pipe" in err.lower() or write_failed, err
    assert got and len(got[0]) == 10


def test_reader_exiting_while_the_output_is_closed(env, monkeypatch):
    """The race behind the test above, made deterministic: the reader is still there when the
    close starts and has emptied the pipe, then exits before the close writes the end of the
    output.  The write fails with EPIPE, which pysam drops, and nothing is left unread in the
    pipe: the failure must still be reported.  A reader that reads up to the EOF block and
    exits (nothing unread either) is fine; the SIGPIPE disposition is restored."""
    import signal
    before = signal.getsignal(signal.SIGPIPE)
    recs = env["recs"][:50]
    r, w = os.pipe()
    pt = streams.PassThrough(w, str(env["hdr"]))
    for a in recs:
        pt.out.write(a)                     # small: all in htslib's buffers until the close
    os.close(r)                             # the reader exits now...
    with monkeypatch.context() as m:        # ...but was seen when the close started
        m.setattr(streams, "_broken_pipe", lambda fd: False)
        with pytest.raises(streams.OutputError) as ei:
            pt.close()
    assert "broken pipe" in str(ei.value) and "failed at its end" in str(ei.value)
    assert pt.failed and signal.getsignal(signal.SIGPIPE) == before
    # a reader that reads everything and exits as soon as it has the EOF block
    r, w = os.pipe()
    got = bytearray()

    def reader():
        with os.fdopen(r, "rb", buffering=0) as fh:
            while not got.endswith(EOF_BLOCK):
                chunk = fh.read(65536)
                if not chunk:
                    break
                got.extend(chunk)
    t = threading.Thread(target=reader, daemon=True)
    t.start()
    pt = streams.PassThrough(w, str(env["hdr"]))
    for a in recs:
        pt.out.write(a)
    pt.close()
    t.join(30)
    assert pt.failed is None and got.endswith(EOF_BLOCK)
    assert signal.getsignal(signal.SIGPIPE) == before


def test_bam_out_to_dev_null_and_a_fifo_path(env, tmp_path, synth):
    assert marthe.main(base_argv(env, str(tmp_path / "n")) + ["--bam-out", os.devnull,
                                                              env["bam"]]) == 0
    fifo = str(tmp_path / "o.fifo")
    os.mkfifo(fifo)
    out = str(tmp_path / "f.bam")
    # the reader is another process: pysam writes holding the GIL, so a reader thread of this
    # process could not drain the FIFO
    with open(out, "wb") as fh:
        cat = subprocess.Popen(["cat", fifo], stdout=fh)
        try:
            assert marthe.main(base_argv(env, str(tmp_path / "f")) + ["--bam-out", fifo,
                                                                      env["bam"]]) == 0
        finally:
            cat.wait(60)
    assert cat.returncode == 0
    assert_passthrough(env["bam"], out)


def test_sample_names_a_regular_file_and_saved_counts(env, tmp_path, synth):
    """--sample applies to any single input, not only streams / --bam-out."""
    d = str(tmp_path / "counts")
    assert marthe.main(base_argv(env, str(tmp_path / "a")) + ["--sample", "FOO", "--save-counts",
                                                              d, env["bam"]]) == 0
    assert read_tsv(str(tmp_path / "a.summary.tsv"))[0]["sample"] == "FOO"
    saved = os.path.join(d, "FOO" + fragments.COUNTS_SUFFIX)
    assert os.path.exists(saved)
    assert marthe.main(base_argv(env, str(tmp_path / "b")) + ["--sample", "BAR", saved]) == 0
    row = read_tsv(str(tmp_path / "b.summary.tsv"))[0]
    assert row["sample"] == "BAR" and row["bam"] == env["bam"]


def test_descriptors_not_given_to_marthe_are_refused(env, tmp_path):
    """/dev/fd/3 without '3<file' (fd 3 may be taken by marthe's own imports, e.g.
    /dev/urandom), standard input or output closed: usage errors, nothing read or written."""
    code, out, err = run_cli(env, str(tmp_path / "x"), [], ["/dev/fd/3"])
    assert code == 2 and "descriptor 3 is not open" in err, err
    code, out, err = run_cli(env, str(tmp_path / "x"), ["--bam-out", "/dev/fd/3"], [env["bam"]])
    assert code == 2 and "descriptor 3 is not open" in err, err
    argv = [sys.executable, "-B", DRIVER] + base_argv(env, str(tmp_path / "x")) + ["-"]
    p = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300,
                       preexec_fn=lambda: os.close(0))
    assert p.returncode == 2 and b"standard input is not open" in p.stderr, p.stderr


def test_bam_is_not_written_to_a_terminal(env, tmp_path):
    pty = pytest.importorskip("pty")
    master, slave = pty.openpty()
    try:
        argv = [sys.executable, "-B", DRIVER] + base_argv(env, str(tmp_path / "x")) + \
            ["--bam-out", "-", env["bam"]]
        p = subprocess.run(argv, stdin=subprocess.DEVNULL, stdout=slave, stderr=subprocess.PIPE,
                           timeout=300)
    finally:
        os.close(slave)
        os.close(master)
    assert p.returncode == 2 and b"terminal" in p.stderr


def test_dump_all_reads_of_a_stream_is_a_usage_error(env, tmp_path):
    with open(env["bam"], "rb") as fh:
        code, _, err = run_cli(env, str(tmp_path / "d"), ["--all-reads"], ["-"], stdin=fh,
                               cmd="dump")
    assert code == 2 and "--all-reads" in err and "stream" in err


@pytest.mark.parametrize("extra,inputs,msg", [
    ([], ["-", "/dev/stdin"], "at most one input"),
    (["--bam-out", "o.bam"], ["a.bam", "b.bam"], "exactly one"),
    (["--bam-out", "o.bam"], ["x" + fragments.COUNTS_SUFFIX], "exactly one"),
    (["--ubam"], ["a.bam"], "--ubam needs --bam-out"),
    (["--no-PG"], ["a.bam"], "--no-PG needs --bam-out"),
    (["--sample", "x"], ["a.bam", "b.bam"], "--sample"),
    (["--bam-out", "/dev/stderr"], ["a.bam"], "standard error"),
    (["--bam-out", "o.bam", "--bam-out-threads", "-1"], ["a.bam"], ">= 0"),
])
def test_usage_errors(env, tmp_path, capsys, extra, inputs, msg):
    argv = base_argv(env, str(tmp_path / "u")) + extra + inputs
    if "o.bam" in extra:
        argv[argv.index("o.bam")] = str(tmp_path / "o.bam")
    assert marthe.main(argv) == 2
    err = capsys.readouterr().err
    assert msg in err and "Traceback" not in err


def test_bam_out_onto_its_input_is_refused(env, tmp_path, capsys):
    assert marthe.main(base_argv(env, str(tmp_path / "u")) + ["--bam-out", env["bam"],
                                                              env["bam"]]) == 2
    assert "is the input file" in capsys.readouterr().err

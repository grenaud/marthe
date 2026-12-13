#!/home/ctools/bin/python3
"""Make a benchmark SOURCE: a BAM (optionally pre-subsampled uniformly) + its per-read table + truth.

    make_source.py BAM --bundle BUNDLE [--ref REF] [--gc-ref FULL.fa] [--subsample FRAC --seed S]
                   [--name NAME] [--truth LABEL] [--out-dir DIR]

1. ``--subsample FRAC``: ``samtools view -s SEED.FRAC -b`` (uniform over the whole genome;
   never by genomic tiles, ChASM / Rx need whole-genome uniform reads) into OUT_DIR, then
   ``samtools index``.
2. ``marthelib.fragments.dump(..., all_reads=True)`` at level 0: EVERY primary mapped read of
   the BAM (any MAPQ, duplicate-flagged and QC-fail included, every contig) with marthe's verdict
   at MAPQ 30 (``passes``, deduplication left to the harness), bin, stratum, reference GC of the
   fragment window, SEQ length, MAPQ, read-name hash.
3. Writes OUT_DIR/NAME.npz (compressed columns) + OUT_DIR/NAME.json (metadata: source BAM,
   subsampling, bundle path + md5, reference, build, truth, truncated read length, marthe's
   automatic dedup decision, per-chromosome counts).

Truth: ``--truth LABEL`` (see common.py), else from the simKaryo name (criduchat, Down,
klinefelter, nonAffectedFemale/Male, Turner, XYY); ``{sex}`` is resolved from the data
(Y / X read ratio at MAPQ >= 30).
"""
import argparse
import datetime
import json
import os
import subprocess
import sys
import warnings
from collections import OrderedDict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import transforms as T  # noqa: E402
import marthe  # noqa: E402
from marthelib import fragments, genome, prepare  # noqa: E402


def frac_arg(seed, frac):
    """samtools -s argument SEED.FRAC (integer part = seed, fractional part = fraction)."""
    if not 0.0 < frac < 1.0:
        raise ValueError("--subsample must be in (0, 1)")
    f = ("%.9f" % frac).rstrip("0")          # '0.05'
    return "%d%s" % (int(seed), f[1:])


def subsample(bam, out_bam, frac, seed, threads=0, samtools=C.SAMTOOLS):
    """Uniform read subsample with samtools view -s; indexed.  Returns out_bam."""
    tmp = out_bam + ".tmp.bam"
    cmd = [samtools, "view", "-s", frac_arg(seed, frac), "-b", "-@%d" % threads, "-o", tmp, bam]
    subprocess.run(cmd, check=True)
    os.replace(tmp, out_bam)
    subprocess.run([samtools, "index", out_bam], check=True)
    return out_bam


def name_keep(qname, frac, seed):
    """True if read name ``qname`` (bytes or str) is kept by the 'random' subsample: a uniform
    number in [0, 1) from BLAKE2b of (seed, name), compared with ``frac``.  Both mates of a pair
    share their name, hence their fate.  Unlike ``samtools view -s`` (a 32-bit X31 string hash of
    the name XORed with the seed), a cryptographic hash is uniform by construction even when
    read names are structured (simKaryo names begin with the source contig and position; the
    simKaryo _0_01.._0_09 files, hash-subsampled with a patched samtools at tiny fractions, have
    skewed per-chromosome shares).  Checked on simKaryo Down_1.bam at 0.25: this method gives
    per-chromosome |z| <= 2.2 vs the input, samtools 1.13 -s 13.25 |z| <= 2.7 (no material skew
    at that fraction either)."""
    import hashlib
    if isinstance(qname, str):
        qname = qname.encode()
    h = hashlib.blake2b(qname, digest_size=8, key=b"%d" % int(seed)).digest()
    return int.from_bytes(h, "little") / 18446744073709551616.0 < frac


def subsample_random(bam, out_bam, frac, seed, threads=0, samtools=C.SAMTOOLS):
    """Uniform read subsample by a seeded cryptographic hash of the read name (name_keep):
    unaffected by structured read names; pairs stay together.  Writes out_bam (same header,
    same record order) and indexes it.  Returns out_bam."""
    import pysam
    if not 0.0 < frac < 1.0:
        raise ValueError("--subsample must be in (0, 1)")
    tmp = out_bam + ".tmp.bam"
    with pysam.AlignmentFile(bam, "rb", threads=max(1, threads)) as fi, \
            pysam.AlignmentFile(tmp, "wb", template=fi, threads=max(1, threads)) as fo:
        for r in fi.fetch(until_eof=True):
            if name_keep(r.query_name, frac, seed):
                fo.write(r)
    os.replace(tmp, out_bam)
    subprocess.run([samtools, "index", out_bam], check=True)
    return out_bam


def canon_codes(contigs):
    """{contig name: canonical code 0..23 (1..22,X,Y) or 24} via build detection on the header
    (falls back to a partial match, then to names)."""
    sq = OrderedDict((n, int(l)) for n, l in contigs)
    try:
        build, name_map = genome.detect_build(sq)
    except genome.GenomeError:
        try:
            build, name_map = marthe.detect_partial(sq)
        except marthe.UserError:
            build, name_map = None, {}
    out = {}
    for n, _ in contigs:
        c = name_map.get(n)
        if c is None:
            nn = n[3:] if n.startswith("chr") else n
            c = nn if (build is None and nn in C.CANON_INDEX) else None
        out[n] = C.CANON_INDEX[c] if c is not None else C.OTHER
    return out, (build.name if build is not None else None)


def build_table(d):
    """Source columns from a dump(all_reads=True) result."""
    st = d["stats"]
    names = [n for n, _ in st["bam_contigs"]]
    codes, build = canon_codes(st["bam_contigs"])
    code_of = np.array([codes[n] for n in names], dtype=np.int8)
    rr = fragments.READ_REASONS
    flag = d["flag"].astype(np.int64)
    cols = dict(
        canon=code_of[d["contig"]], contig=d["contig"].astype(np.int32),
        pos=d["ref_start"].astype(np.int64), chrom=d["chrom"].astype(np.uint8),
        mapq=d["mapq"].astype(np.uint8), seq_len=d["seq_len"].astype(np.int32),
        length=d["length"].astype(np.int32), ref_start=d["ref_start"].astype(np.int64),
        ref_len=d["ref_len"].astype(np.int32), minus=d["minus"].astype(bool),
        dup=(flag & 0x400) > 0, qcfail=(flag & 0x200) > 0, passes=d["passes"].astype(bool),
        read_reason=d["read_reason"].astype(np.uint8), bin=d["bin"].astype(np.int32),
        stratum=d["stratum"].astype(np.int32), gc=d["gc"].astype(np.float32),
        name_hash=d["name_hash"].astype(np.uint32), truncated=d["truncated"].astype(bool),
        paired=(flag & 0x1) > 0)
    order = np.lexsort((cols["pos"], cols["contig"]))
    cols = {k: v[order] for k, v in cols.items()}
    assert set(rr[:3]) == {"ok", "qcfail", "duplicate_flag"}
    return cols, build


def extended_gc(fastas, contig_names, contig, start, length, pad=T.GC_EXT_PAD, block=4000000):
    """(n,) float32: G+C fraction of the ACGT bases of [start - pad, start + length + pad) on
    the first FASTA holding the contig (NaN if none or no ACGT base).  Reads are processed in
    position blocks per contig (one fetch + cumulative sums per block)."""
    import pysam
    n = start.size
    out = np.full(n, np.nan, dtype=np.float32)
    fas = [pysam.FastaFile(f) for f in fastas if f]
    lut_gc = np.zeros(256, dtype=np.int32)
    lut_acgt = np.zeros(256, dtype=np.int32)
    for b in b"GCgc":
        lut_gc[b] = 1
    for b in b"ACGTacgt":
        lut_acgt[b] = 1
    try:
        for ci in np.unique(contig):
            name = contig_names[int(ci)]
            fa = next((f for f in fas if name in f.references), None)
            if fa is None:
                continue
            clen = fa.get_reference_length(name)
            sel = np.flatnonzero(contig == ci)
            a = np.clip(start[sel].astype(np.int64) - pad, 0, clen)
            e = np.clip(start[sel].astype(np.int64) + np.maximum(length[sel].astype(np.int64), 1) + pad,
                        0, clen)
            order = np.argsort(a, kind="stable")
            i = 0
            while i < order.size:
                lo = int(a[order[i]])
                j = int(np.searchsorted(a[order], lo + block, side="left"))
                j = max(j, i + 1)
                blk = order[i:j]
                hi = int(e[blk].max())
                seq = np.frombuffer(fa.fetch(name, lo, hi).encode("ascii"), dtype=np.uint8)
                cg = np.concatenate(([0], np.cumsum(lut_gc[seq])))
                ca = np.concatenate(([0], np.cumsum(lut_acgt[seq])))
                aa, ee = a[blk] - lo, e[blk] - lo
                ng, na = cg[ee] - cg[aa], ca[ee] - ca[aa]
                with np.errstate(invalid="ignore", divide="ignore"):
                    out[sel[blk]] = np.where(na > 0, ng / np.maximum(na, 1), np.nan)
                i = j
    finally:
        for f in fas:
            f.close()
    return out


def add_gc_ext(npz, fasta=None, pad=T.GC_EXT_PAD):
    """Add (or recompute) the ``gc_ext`` column of an existing source (FASTA: ``fasta``, else the
    source's gc_ref and ref).  Returns the number of reads without a value."""
    src = C.Source(npz)
    fastas = [fasta] if fasta else [src.meta.get("gc_ref"), src.meta.get("ref")]
    cols = dict(src.cols)
    cols["gc_ext"] = extended_gc(fastas, src.contig_names, cols["contig"], cols["ref_start"],
                                 cols["ref_len"], pad)
    meta = dict(src.meta)
    meta["gc_ext_pad"] = int(pad)
    meta["gc_ext_fasta"] = [os.path.abspath(f) for f in fastas if f]
    tmp = npz + ".tmp.npz"
    np.savez_compressed(tmp, **cols)
    with open(C.meta_path(npz) + ".tmp", "w") as fh:
        json.dump(meta, fh, indent=1)
    os.replace(tmp, npz)
    os.replace(C.meta_path(npz) + ".tmp", C.meta_path(npz))
    return int(np.isnan(cols["gc_ext"]).sum())


def infer_sex(cols):
    """'XY' if the Y / X ratio of MAPQ >= 30 reads exceeds 0.02, else 'XX'."""
    q = (cols["mapq"] >= 30) & ~cols["dup"]
    nx = int((q & (cols["canon"] == C.I_X)).sum())
    ny = int((q & (cols["canon"] == C.I_Y)).sum())
    return ("XY" if ny > 0.02 * max(nx, 1) else "XX"), nx, ny


def make_source(bam, bundle_path, ref=None, gc_ref=None, frac=None, seed=0, name=None, truth=None,
                out_dir=None, cache=None, samtools_threads=0, keep_bam=True, method="samtools",
                reuse_subsample=False):
    """Build a source; returns (npz path, metadata)."""
    out_dir = out_dir or os.path.join(C.LOCAL_WORK, "sources")
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.basename(bam)
    base = base[:-4] if base.endswith(".bam") else base
    if name is None:
        name = base + ("_s%d_%s" % (seed, ("%g" % frac).replace(".", "p")) if frac else "")
    in_bam = bam
    if frac:
        fn = {"samtools": subsample, "random": subsample_random}[method]
        sub = os.path.join(out_dir, name + ".bam")
        if reuse_subsample and os.path.exists(sub) and os.path.exists(sub + ".bai"):
            in_bam = sub            # same BAM, frac, seed and method (bundle-independent step)
        else:
            in_bam = fn(bam, sub, frac, seed, samtools_threads)
    bundle = prepare.load_bundle(bundle_path)
    ref = ref or bundle.header.get("ref_fa")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = fragments.dump(in_bam, ref, bundle, dict(all_reads=True, dedup=False, gc_ref=gc_ref,
                                                     cache_dir=cache))
    st = d["stats"]
    cols, build = build_table(d)
    cols["gc_ext"] = extended_gc([gc_ref, ref], [n for n, _ in st["bam_contigs"]], cols["contig"],
                                 cols["ref_start"], cols["ref_len"])
    sex, nx, ny = infer_sex(cols)
    template = truth or C.truth_from_name(base)
    if template is None:
        raise ValueError("no truth for %s: give --truth (e.g. XX, XY+T21)" % base)
    lab = template.replace("{sex}", sex)
    if C.split_label(lab)[0] not in C.SEXES:
        raise ValueError("bad truth label %r" % lab)
    if C.label_sex(lab) != ("M" if sex == "XY" else "F"):
        warnings.warn("%s: truth %s but the Y/X read ratio says %s (X=%d, Y=%d MAPQ>=30 reads)"
                      % (name, lab, sex, nx, ny))
    rf = st.get("read_filters", {})
    dedup_auto = bool(rf.get("duplicate_flag", 0) == 0 and st.get("n_single", 0) > st.get("n_paired_frag", 0))
    no_gc = int(np.isnan(cols["gc"]).sum())
    pool = ~cols["dup"] & ~cols["qcfail"]
    meta = OrderedDict(
        name=name, truth=lab, truth_template=template, inferred_sex=sex,
        source_bam=os.path.abspath(bam), bam=os.path.abspath(in_bam),
        subsample=dict(frac=frac, seed=seed, method=method) if frac else None,
        bundle=os.path.abspath(prepare._bundle_paths(bundle_path)[0][:-4]),
        bundle_md5=C.file_md5(bundle.path), bundle_json_md5=C.file_md5(prepare._bundle_paths(bundle_path)[1]),
        bundle_fingerprint=bundle.fingerprint, bundle_build=bundle.build, bundle_chroms=bundle.chroms,
        ref=os.path.abspath(ref), gc_ref=os.path.abspath(gc_ref) if gc_ref else None,
        build=build or bundle.build, bam_contigs=st["bam_contigs"], contig_map=st["contig_map"],
        trunc_R=st.get("truncated_R"), truncated_fraction=st.get("truncated_fraction"),
        marthe_dedup_auto=dedup_auto, marthe_min_mapq=30, n_paired_reads=int(cols["paired"].sum()),
        gc_ext_pad=T.GC_EXT_PAD,
        n_reads=int(cols["canon"].size), n_pool=int(pool.sum()), n_passes=int(cols["passes"].sum()),
        n_no_gc=no_gc,
        pool_per_chrom={c: int((pool & (cols["canon"] == i)).sum()) for i, c in
                        enumerate(C.CANON + ["other"])},
        read_filters=rf, created=datetime.datetime.now().isoformat(timespec="seconds"),
        marthe_version=marthe.__version__)
    npz = os.path.join(out_dir, name + ".npz")
    tmp = npz + ".tmp.npz"
    np.savez_compressed(tmp, **cols)
    with open(C.meta_path(npz) + ".tmp", "w") as fh:
        json.dump(meta, fh, indent=1)
    os.replace(tmp, npz)
    os.replace(C.meta_path(npz) + ".tmp", C.meta_path(npz))
    if frac and not keep_bam:
        for p in (in_bam, in_bam + ".bai"):
            if os.path.exists(p):
                os.remove(p)
    return npz, meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bam", help="BAM (or, with --add-gc-ext, an existing source .npz)")
    ap.add_argument("--bundle", help="marthe bundle (prefix or .npz; required unless --add-gc-ext)")
    ap.add_argument("--add-gc-ext", action="store_true",
                    help="only add the gc_ext column (GC of the window +-%d bp, imposed-bias "
                    "covariate gc_cov: ext) to the existing source given as BAM (FASTA: --gc-ref, "
                    "else the source's gc_ref and ref)" % T.GC_EXT_PAD)
    ap.add_argument("--ref", help="reference FASTA of the bundle (default: the bundle's)")
    ap.add_argument("--gc-ref", help="FASTA holding the contigs that are not bundle chromosomes "
                    "(e.g. the whole-genome FASTA when the bundle is partial), for their GC")
    ap.add_argument("--subsample", type=float, default=None, metavar="FRAC")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--subsample-method", choices=("samtools", "random"), default="samtools",
                    help="samtools: 'samtools view -s SEED.FRAC' (32-bit hash of the read name; fast; "
                    "can be skewed per chromosome when read names encode the position, as in "
                    "simKaryo); random: seeded BLAKE2b hash of the read name (uniform for any "
                    "names, pairs kept together; Python, ~0.5-1 M reads/s)")
    ap.add_argument("--samtools-threads", type=int, default=0,
                    help="extra samtools compression threads (-@; default 0 = one thread)")
    ap.add_argument("--name")
    ap.add_argument("--truth", help="truth label, e.g. XX, XY+T21, XXY ({sex} allowed)")
    ap.add_argument("--out-dir", default=os.path.join(C.LOCAL_WORK, "sources"))
    ap.add_argument("--cache")
    ap.add_argument("--drop-bam", action="store_true", help="delete the subsampled BAM afterwards")
    ap.add_argument("--reuse-subsample", action="store_true",
                    help="use OUT_DIR/NAME.bam (+ .bai) if it exists instead of subsampling again "
                    "(rebuilding a source for a new bundle; give the same --subsample/--seed)")
    a = ap.parse_args(argv)
    if a.add_gc_ext:
        nan = add_gc_ext(a.bam, a.gc_ref)
        print("%s\tgc_ext added (%d reads without a value)" % (a.bam, nan))
        return 0
    if not a.bundle:
        ap.error("--bundle is required")
    npz, meta = make_source(a.bam, a.bundle, a.ref, a.gc_ref, a.subsample, a.seed, a.name, a.truth,
                            a.out_dir, a.cache, a.samtools_threads, not a.drop_bam,
                            a.subsample_method, a.reuse_subsample)
    print("%s\t%s\treads=%d pool=%d passes_marthe=%d no_gc=%d R=%s dedup_auto=%s"
          % (npz, meta["truth"], meta["n_reads"], meta["n_pool"], meta["n_passes"], meta["n_no_gc"],
             meta["trunc_R"], meta["marthe_dedup_auto"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())

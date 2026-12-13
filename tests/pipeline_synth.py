"""Synthetic tiny genome, mappability tracks, stub build and brute-force references for the
pipeline tests (test_genmap, test_prepare, test_fragments).  Pure Python reference code
(no numpy tricks) so that it is an independent check of prepare.py / fragments.py."""

import os
import random
import sys
from collections import OrderedDict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

CHROMS = OrderedDict([("1", 64_013), ("2", 41_337), ("X", 52_101), ("Y", 23_456)])
KS = (30, 35, 50)
LGRID_BASE = [30, 31, 34, 36, 40, 45, 52, 60, 75, 100, 150]
MASKS = [("X", 0, 2_500, "PAR1"), ("Y", 0, 2_500, "PAR1"),
         ("X", 30_000, 34_000, "XTR"), ("Y", 10_000, 14_000, "XTR"),
         ("X", 50_000, 52_101, "PAR2"), ("Y", 21_000, 23_456, "PAR2")]


class StubBuild:
    """Minimal object satisfying the genome.Build contract used by prepare."""

    def __init__(self, lengths=CHROMS, masks=MASKS, name="TEST"):
        self.name = name
        self.lengths = OrderedDict(lengths)
        self.masks = list(masks)
        self.arms = {c: {"p": (0, n // 3), "q": (n // 3, n)} for c, n in self.lengths.items()}
        self.cytobands = []


def make_genome(outdir, seed=7):
    """Write tiny.fa (+ .fai) with N runs, an IUPAC base, lowercase and repeats; return seqs."""
    rng = random.Random(seed)
    seqs = OrderedDict()
    for c, n in CHROMS.items():
        s = [rng.choice("ACGT") if rng.random() > 0.15 else rng.choice("GC") for _ in range(n)]
        seqs[c] = s
    s1 = seqs["1"]
    s1[5_000:5_600] = ["N"] * 600                       # N run
    s1[20_000:20_400] = s1[30_000:30_400]               # repeat
    s1[40_000] = "R"                                    # IUPAC
    s1[50_000:50_300] = [b.lower() for b in s1[50_000:50_300]]
    seqs["2"][0:300] = ["N"] * 300
    seqs["Y"][-200:] = ["N"] * 200
    seqs = OrderedDict((c, "".join(v)) for c, v in seqs.items())
    fa = os.path.join(outdir, "tiny.fa")
    with open(fa, "w") as fh:
        for c, s in seqs.items():
            fh.write(">%s test contig\n" % c)
            for i in range(0, len(s), 70):
                fh.write(s[i:i + 70] + "\n")
    import pysam
    pysam.faidx(fa)
    return fa, seqs


def make_unique_masks(seqs, ks=KS, seed=3):
    """Synthetic 'GenMap' values per K: 1 = unique, 2 = repeat, 0 = last K-1 / N k-mers.

    Uniqueness shrinks with smaller K (nested like real tracks) and is random in runs."""
    rng = np.random.RandomState(seed)
    out = {}
    base = {}
    for c, s in seqs.items():
        n = len(s)
        rep = np.zeros(n, dtype=bool)
        for _ in range(n // 3000):
            a = rng.randint(0, n)
            rep[a:a + rng.randint(20, 900)] = True
        base[c] = rep
    for K in ks:
        out[K] = OrderedDict()
        for c, s in seqs.items():
            n = len(s)
            v = np.where(base[c], 2, 1).astype(np.uint8)
            extra = rng.rand(n) < (0.02 * 35.0 / K)
            v[extra] = 2
            v[n - K - 300:n - K + 1] = 1          # unique k-mers up to the contig end
            v[n - K + 1:] = 0
            out[K][c] = v
    return out


def write_freq8(outdir, masks, seqs):
    """Write one GenMap-like raw freq8 file per K (contigs concatenated in FASTA order)."""
    paths = {}
    for K, per in masks.items():
        d = os.path.join(outdir, "K%d_E1" % K)
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, "tiny.genmap.freq8")
        np.concatenate([per[c] for c in seqs]).tofile(p)
        paths[K] = p
    return paths


# ------------------------------------------------------------------ brute-force references

def k_for(L, ks=KS):
    """Largest K <= L or None."""
    c = [k for k in ks if k <= L]
    return max(c) if c else None


def in_mask(c, p, masks=MASKS):
    """Position p of chromosome c inside a PAR/XTR mask."""
    return any(mc == c and s <= p < e for mc, s, e, _ in masks)


def window_valid(seqs, uniq, c, p, L, K):
    """Fragment/read window [p, p+L) valid with the start test at K (pure Python)."""
    s = seqs[c]
    if p < 0 or p + L > len(s) or K is None:
        return False
    w = s[p:p + L].upper()
    if any(ch not in "ACGT" for ch in w):
        return False
    if in_mask(c, p):
        return False
    return uniq[K][c][p] == 1


def gc_count(seqs, c, a, b):
    """Number of G/C (any case) in seqs[c][a:b]."""
    w = seqs[c][a:b].upper()
    return w.count("G") + w.count("C")


def rhu(num, den):
    """round(num/den) with halves rounded up, for non-negative integers."""
    return (2 * num + den) // (2 * den)


def tile_level_py(build_name, c, t):
    """Pure-Python reimplementation of prepare.hash32-based tile level."""
    import zlib
    M64 = (1 << 64) - 1
    x = ((zlib.crc32(("%s|%s" % (build_name, c)).encode()) << 32) | t) & M64
    x = (x + 0x9E3779B97F4A7C15) & M64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & M64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & M64
    h = (x ^ (x >> 31)) >> 32
    lev = 0
    for j in (0, 2, 4, 6):
        if h % (2 ** j) == 0:
            lev = j
    return lev


def brute_M(seqs, uniq, bundle, levels=(0,)):
    """Complete-class M by explicit loops: {level: dict (stratum, bin) -> count}."""
    out = {j: {} for j in levels}
    lgrid = [int(x) for x in bundle.lgrid]
    kofl = [k_for(L) for L in lgrid]
    for c in bundle.chroms:
        s_up = seqs[c].upper()
        n = len(s_up)
        bad = [ch not in "ACGT" for ch in s_up]
        tl = {}
        idx = np.flatnonzero(bundle.bins["chrom"] == c)
        for b in idx:
            s, e = int(bundle.bins["start"][b]), int(bundle.bins["end"][b])
            for p in range(s, e):
                t = p // 10_000
                if t not in tl:
                    tl[t] = tile_level_py(bundle.build, c, t)
                if in_mask(c, p):
                    continue
                for li, L in enumerate(lgrid):
                    K = kofl[li]
                    if p + L > n or uniq[K][c][p] != 1 or any(bad[p:p + L]):
                        continue
                    w = s_up[p:p + L]
                    st = li * 101 + rhu(100 * (w.count("G") + w.count("C")), L)
                    for j in levels:
                        if tl[t] >= j:
                            d = out[j]
                            d[(st, int(b))] = d.get((st, int(b)), 0) + 1
    return out


# ------------------------------------------------------------------ BAM construction

def read(name, chrom, pos, length, flag=0, mapq=37, tlen=0, mpos=-1, mchrom=None, seq_rng=None,
         cigar=None):
    """Dict describing one alignment (all-match CIGAR unless ``cigar`` is given)."""
    return dict(name=name, chrom=chrom, pos=pos, length=length, flag=flag, mapq=mapq,
                tlen=tlen, mpos=mpos, mchrom=mchrom if mchrom is not None else chrom, cigar=cigar)


def make_bam(path, reads, contigs=CHROMS, rename=None, index=True):
    """Write a coordinate-sorted (and indexed) BAM from read dicts; return the path."""
    import pysam
    rename = rename or {}
    names = [rename.get(c, c) for c in contigs]
    hdr = pysam.AlignmentHeader.from_dict(
        {"HD": {"VN": "1.6", "SO": "coordinate"},
         "SQ": [{"SN": n, "LN": int(contigs[c])} for n, c in zip(names, contigs)]})
    tid = {c: i for i, c in enumerate(contigs)}
    recs = []
    for r in reads:
        a = pysam.AlignedSegment(hdr)
        a.query_name = r["name"]
        cig = r.get("cigar") or [(0, r["length"])]
        ql = sum(n for op, n in cig if op in (0, 1, 4, 7, 8))
        a.query_sequence = "A" * ql
        a.query_qualities = pysam.qualitystring_to_array("I" * ql)
        a.flag = r["flag"]
        a.reference_id = tid[r["chrom"]]
        a.reference_start = r["pos"]
        a.mapping_quality = r["mapq"]
        a.cigartuples = cig
        a.next_reference_id = tid[r["mchrom"]] if r["mpos"] >= 0 else -1
        a.next_reference_start = r["mpos"]
        a.template_length = r["tlen"]
        recs.append(a)
    recs.sort(key=lambda a: (a.reference_id, a.reference_start))
    with pysam.AlignmentFile(path, "wb", header=hdr) as out:
        for a in recs:
            out.write(a)
    if index:
        pysam.index(path)
    return path


def valid_positions(seqs, uniq, c, L, rng, n, avoid_masks=True):
    """n random leftmost positions p on chromosome c at which a fragment of length L is valid."""
    out = []
    K = k_for(L)
    while len(out) < n:
        p = rng.randint(0, len(seqs[c]) - L)
        if window_valid(seqs, uniq, c, p, L, K):
            out.append(p)
    return out


def expected_complete(seqs, bundle, c, p, L):
    """(stratum, bin) of a complete fragment by explicit computation."""
    lgrid = [int(x) for x in bundle.lgrid]
    li = max(i for i, g in enumerate(lgrid) if g <= L)
    st = li * 101 + rhu(100 * gc_count(seqs, c, p, p + L), L)
    idx = np.flatnonzero((bundle.bins["chrom"] == c) & (bundle.bins["start"] <= p)
                         & (bundle.bins["end"] > p))
    return st, int(idx[0]) if idx.size else -1


def expected_truncated(seqs, bundle, c, p, R, minus):
    """Truncated-class stratum (global id) of an R-long read window at leftmost p."""
    s = seqs[c].upper()
    n = len(s)
    gr = gc_count(seqs, c, p, p + R)
    a = p + R - 250 if minus else p
    a, b = max(0, a), min(n, a + 250)
    w = s[a:b]
    gctx = w.count("G") + w.count("C")
    acgt = sum(w.count(ch) for ch in "ACGT")
    return bundle.n_complete + int(minus) * 441 + rhu(20 * gr, R) * 21 + rhu(20 * gctx, acgt)

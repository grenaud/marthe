"""Fragment counting from BAM/CRAM (design section 4).

Per read, only cheap flag/MAPQ/TLEN checks run in Python; starts, lengths and strands are
collected per chromosome and then everything else (truncation, mappability, N, PAR/XTR,
GC, stratum, bin, subset level, dedup) is vectorised per chromosome with numpy, using the
same definitions as the M tables (see prepare.py).

Rules:
* reads dropped when unmapped, secondary, supplementary, QC-fail, duplicate-flagged, or
  MAPQ < min_mapq;
* pairs: proper pair and mate mapped required; only the leftmost read is counted (read1 when
  both start at the same position); span = [start, start + |TLEN|);
* single-end/merged: span = aligned reference span; if >= trunc_min_frac of SE reads have the
  maximum read length R, those reads form the truncated class (window = R bases anchored at
  the 5' end), the others are complete fragments;
* a fragment is kept when its length is in [min K, max_len], its window is inside the
  chromosome and N-free, its leftmost position is outside PAR/XTR and unique for the largest
  K <= length (complete: the floor-Lgrid length, which has the same K), and it lies in a bin;
* if no read is duplicate-flagged and the library is single-end, 5'-position + strand + length
  deduplication is applied (dedup="auto").
"""

import array
import warnings
import zlib
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from . import prepare as P
from . import streams

REASONS = ("kept", "too_short", "too_long", "beyond_end", "overlaps_N", "masked_region",
           "not_unique", "outside_bins", "outside_tiles", "dedup",
           # only in dump(..., all_reads=True): failed a read-level filter / not on a bundle chromosome
           "read_filter", "not_in_bundle")
_R = {r: i for i, r in enumerate(REASONS)}
MASK_REASONS = ("too_short", "beyond_end", "overlaps_N", "masked_region", "not_unique")
# read-level verdicts recorded by dump(..., all_reads=True) (0 = passes marthe's read filters)
READ_REASONS = ("ok", "qcfail", "duplicate_flag", "low_mapq", "not_proper_pair", "mate_unmapped",
                "tlen_zero", "mate_counted")
_RR = {r: i for i, r in enumerate(READ_REASONS)}

DEFAULTS = dict(min_mapq=30, min_len=None, max_len=None, proper_pair=True, target=3e6,
                level=None, dedup="auto", trunc_min_frac=0.02, keep_guess=0.5, cache_dir=None,
                gc_span="true", sparse_frac=0.125)


@dataclass
class SampleCounts:
    """Counts of one BAM.  ``n_sb`` is dense over the observed strata only.

    ``strata``: (S,) global stratum ids (complete class: lgrid_index*101 + gcbin; truncated
    class: bundle.n_complete + strand*441 + rgc*21 + cgc, at read length ``trunc_R``).
    """
    strata: np.ndarray
    n_sb: np.ndarray
    Ns: np.ndarray
    n_b: np.ndarray
    level: int
    trunc_R: Optional[int]
    stats: dict = field(default_factory=dict)

    @property
    def N(self):
        """Total kept fragments."""
        return int(self.Ns.sum())


# --------------------------------------------------------------------------------------------
# small vectorised helpers
# --------------------------------------------------------------------------------------------

def range_sums(x, a, b):
    """sum(x[a_i:b_i]) for every i (0 <= a <= b <= len(x)), without a full cumsum.

    Few/short windows: gather the window bases and reduce them (cost ~ total window length).
    Otherwise: one np.add.reduceat pass over x at the sorted window edges.
    """
    a, b = np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64)
    if a.size == 0:
        return np.zeros(0, dtype=np.int64)
    lens = b - a
    tot = int(lens.sum())
    if tot <= max(1, x.shape[0] // 4):
        out = np.zeros(a.shape, dtype=np.int64)
        nz = lens > 0
        L, st = lens[nz], a[nz]
        if L.size:
            first = np.r_[0, np.cumsum(L)[:-1]]
            pos = np.repeat(st - first, L) + np.arange(tot)
            out[nz] = np.add.reduceat(x[pos], first, dtype=np.int64)
        return out
    n = x.shape[0]
    pts = np.unique(np.concatenate([a, b]))
    idx = pts[pts < n]
    if idx.size == 0:
        return np.zeros(a.shape, dtype=np.int64)
    seg = np.add.reduceat(x, idx, dtype=np.int64)
    first = int(x[:idx[0]].sum())
    pref = np.r_[first + np.r_[0, np.cumsum(seg[:-1])],
                 np.full(pts.size - idx.size, first + int(seg.sum()))]
    return pref[np.searchsorted(pts, b)] - pref[np.searchsorted(pts, a)]


class SeqWindows:
    """G/C and non-ACGT counts over windows of one chromosome, read from the FASTA.

    When the (merged) windows cover less than ``sparse_frac`` of the chromosome only those
    pieces are fetched, so ultra-low-coverage BAMs never load whole chromosomes.  Every
    queried window must be one of (or inside one of) the windows given at construction.
    """

    def __init__(self, fa, contig, n, starts, ends, sparse_frac=0.125, gap=2_000):
        starts, ends = np.asarray(starts, dtype=np.int64), np.asarray(ends, dtype=np.int64)
        ms, me = self._merge(starts, ends, gap)
        self.sparse = bool((me - ms).sum() < sparse_frac * n)
        if not self.sparse:
            ms, me = np.array([0], dtype=np.int64), np.array([n], dtype=np.int64)
        codes = [P.seq_codes(fa.fetch(contig, int(a), int(b))) for a, b in zip(ms, me)]
        if sum(c.shape[0] for c in codes) != int((me - ms).sum()):
            raise ValueError("FASTA contig %s is shorter than expected" % contig)
        codes = np.concatenate(codes) if codes else np.zeros(0, np.uint8)
        self.ms, self.off = ms, np.r_[0, np.cumsum(me - ms)[:-1]].astype(np.int64)
        self.gc, self.bad = (codes == 1).view(np.uint8), (codes == 2).view(np.uint8)

    @staticmethod
    def _merge(starts, ends, gap):
        """Merge windows closer than gap; returns (starts, ends)."""
        keep = ends > starts
        if not keep.any():
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        o = np.argsort(starts[keep], kind="stable")
        s, e = starts[keep][o], np.maximum.accumulate(ends[keep][o])
        brk = np.flatnonzero(s[1:] > e[:-1] + gap) + 1
        return s[np.r_[0, brk]], e[np.r_[brk - 1, e.size - 1]]

    def _map(self, a):
        """Chromosome coordinate -> index in the fetched pieces."""
        k = np.searchsorted(self.ms, a, side="right") - 1
        return a - self.ms[np.maximum(k, 0)] + self.off[np.maximum(k, 0)]

    def counts(self, which, a, b):
        """Per-window count of G/C ('gc') or non-ACGT ('bad') bases in [a, b)."""
        a, b = np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64)
        ca = self._map(a)
        return range_sums(self.gc if which == "gc" else self.bad, ca, ca + (b - a))


def map_contigs(sq, bundle):
    """canon -> BAM contig name, by length (name aliases break ties); raises if missing."""
    out = {}
    for c in bundle.chroms:
        L = bundle.lengths[c]
        hits = [n for n, l in sq.items() if l == L]
        if len(hits) > 1:
            pref = [n for n in hits if n in (c, "chr" + c, bundle.header["fasta_names"][c])]
            hits = pref or hits
        if not hits:
            raise ValueError("no BAM contig of length %d (chromosome %s of %s): the BAM was not "
                             "aligned to the bundle's reference" % (L, c, bundle.build))
        if len(hits) > 1:
            raise ValueError("ambiguous BAM contigs for chromosome %s: %s" % (c, hits))
        out[c] = hits[0]
    return out


# --------------------------------------------------------------------------------------------
# read collection (the only per-read Python code)
# --------------------------------------------------------------------------------------------

class _Acc:
    """Per-chromosome compact buffers (array.array, ~25 bytes per read) filled by the read loop."""

    _CODES = dict(start="q", length="q", minus="b", qlen="q", mapq="B", name="I", rfail="B",
                  seqlen="l", flag="H")
    _ALL = ("rfail", "seqlen", "flag")

    def __init__(self, extra, all_reads=False):
        self.extra = extra
        self.start, self.length, self.minus, self.qlen = (array.array(self._CODES[k]) for k in
                                                          ("start", "length", "minus", "qlen"))
        self.mapq, self.name = ((array.array("B"), array.array("I")) if extra else (None, None))
        # all_reads (dump for benchmarks): reads failing read-level filters are stored too, with
        # their verdict (rfail), SEQ length and FLAG
        for k in self._ALL:
            setattr(self, k, array.array(self._CODES[k]) if all_reads else None)

    def add_failed(self, r, why):
        """Store a primary mapped read that fails a read-level filter (all_reads mode only).
        Its span is the aligned reference span (no pair logic)."""
        s = r.reference_start
        self.start.append(s)
        self.length.append(max(0, (r.reference_end or s) - s))
        self.minus.append(bool(r.flag & 16))
        self.qlen.append(-1 if r.flag & 1 else (r.infer_read_length() or 0))
        self.mapq.append(min(255, r.mapping_quality))
        self.name.append(zlib.crc32(r.query_name.encode()))
        self.rfail.append(_RR[why])
        self.seqlen.append(r.query_length)
        self.flag.append(r.flag)

    def __len__(self):
        return len(self.start)

    def arrays(self):
        """Convert to numpy arrays."""
        d = dict(start=np.array(self.start, dtype=np.int64),
                 length=np.array(self.length, dtype=np.int64),
                 minus=np.array(self.minus, dtype=bool),
                 qlen=np.array(self.qlen, dtype=np.int64))
        if self.mapq is not None:
            d["mapq"] = np.array(self.mapq, dtype=np.uint8)
            d["name_hash"] = np.array(self.name, dtype=np.uint32)
        if self.rfail is not None:
            d["rfail"] = np.array(self.rfail, dtype=np.uint8)
            d["seq_len"] = np.array(self.seqlen, dtype=np.int64)
            d["flag"] = np.array(self.flag, dtype=np.uint16)
        return d

    def keep(self, mask):
        """Drop the reads where ``mask`` (bool over stored reads) is False."""
        for k in ("start", "length", "minus", "qlen", "mapq", "name") + self._ALL:
            a = getattr(self, k)
            if a is not None:
                kept = np.frombuffer(a, dtype=np.dtype(a.typecode))[mask] if len(a) else []
                setattr(self, k, array.array(a.typecode, bytes(np.ascontiguousarray(kept))
                                             if len(a) else b""))


def _scan(it, lo, hi, minq, proper, acc, rs):
    """Apply read-level filters to an iterator of reads; append fragments starting in [lo, hi)."""
    st, ln, mi, ql = acc.start.append, acc.length.append, acc.minus.append, acc.qlen.append
    extra = acc.mapq is not None
    keep_all = acc.rfail is not None       # dump(all_reads=True): failing reads are stored too
    for r in it:
        f = r.flag
        if f & 0xB04:
            why = ("unmapped" if f & 4 else "secondary" if f & 0x100 else
                   "qcfail" if f & 0x200 else "supplementary")
            rs[why] += 1
            if keep_all and why == "qcfail" and not f & 0x800:
                acc.add_failed(r, why)
            continue
        if f & 0x400:
            rs["duplicate_flag"] += 1
            if keep_all:
                acc.add_failed(r, "duplicate_flag")
            continue
        q = r.mapping_quality
        if q < minq:
            rs["low_mapq"] += 1
            if keep_all:
                acc.add_failed(r, "low_mapq")
            continue
        s = r.reference_start
        if f & 1:
            why = None
            if proper and not f & 2:
                why = "not_proper_pair"
            elif f & 8:
                why = "mate_unmapped"
            else:
                t = r.template_length
                if t == 0:
                    why = "tlen_zero"
                elif (s == r.next_reference_start and not f & 0x40) or \
                        (s != r.next_reference_start and t < 0):
                    why = "mate_counted"
            if why is not None:
                rs[why] += 1
                if keep_all:
                    acc.add_failed(r, why)
                continue
            L, qlen = abs(t), -1
        else:
            L, qlen = r.reference_end - s, r.infer_read_length()
        if s < lo or s >= hi:
            rs["outside_tiles"] += 1
            continue
        st(s)
        ln(L)
        mi(bool(f & 16))
        ql(qlen)
        if extra:
            acc.mapq.append(q)
            acc.name.append(zlib.crc32(r.query_name.encode()))
        if keep_all:
            acc.rfail.append(0)
            acc.seqlen.append(r.query_length)
            acc.flag.append(f)
    return rs


def quiet_open(bam, ref_fa):
    """Open a BAM/CRAM/SAM (format detected by htslib, not from the file name; streams and
    descriptors as in streams.open_alignment) with pysam without htslib's stderr messages
    (e.g. the '[E::idx_find_and_load] Could not retrieve index file' lines for unindexed files;
    marthe reports a missing index itself)."""
    return streams.open_alignment(bam, ref_fa)


_open = quiet_open


def _is_paired(af):
    """True if the first primary mapped read of the file is paired."""
    for r in af.head(1000):
        if not r.flag & 0x904:
            return bool(r.flag & 1)
    return False


def choose_level(af, c2b, bundle, opts):
    """Subset level from idxstats: coarsest level with expected kept fragments >= target."""
    if opts["level"] is not None:
        return int(opts["level"]), None
    try:
        stats = {s.contig: s.mapped for s in af.get_index_statistics()}
    except (ValueError, AttributeError):
        return 0, None
    mapped = sum(stats.get(b, 0) for b in c2b.values())
    est = mapped * (0.5 if _is_paired(af) else 1.0) * opts["keep_guess"]
    for j in sorted(bundle.levels, reverse=True):
        if est * 2.0 ** -j >= opts["target"]:
            return j, mapped
    return 0, mapped


TILE_PAD = 1_000      # max |reference span - read length| of a truncated read (indels, clips)


def padded_runs(runs, pad, n):
    """Tile runs widened by ``pad`` on both sides, clipped to [0, n) and merged (disjoint)."""
    out = []
    for lo, hi in runs:
        lo, hi = max(0, lo - pad), min(n, hi + pad)
        if out and lo <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], hi))
        else:
            out.append((lo, hi))
    return out


def collect(af, bundle, c2b, level, opts, extra=False, reads=None):
    """Run the read loop over the selected tiles of every bundle chromosome.

    At subset levels > 0 the tile runs are padded by TILE_PAD: a truncated minus-strand read is
    counted at p = start + span - R, which may lie in a selected tile although its start does
    not.  The tile rule itself is applied on p in annotate_chrom (as for M).  ``reads``: an
    iterator over every record of the input (a stream): the unindexed path is used on it."""
    rs = Counter()
    accs = OrderedDict()
    indexed = reads is None and af.has_index()
    for c in bundle.chroms:
        acc = accs[c] = _Acc(extra, bool(opts.get("all_reads")))
        n = bundle.lengths[c]
        runs = [(0, n)] if level == 0 else padded_runs(P.level_runs(bundle.build, c, n, level),
                                                       TILE_PAD, n)
        if not indexed:
            continue
        for lo, hi in runs:
            _scan(af.fetch(c2b[c], lo, hi), lo, hi, opts["min_mapq"], opts["proper_pair"], acc, rs)
    if not indexed:
        level = _scan_unindexed(af, {b: c for c, b in c2b.items()}, accs, bundle, level,
                                opts["level"] is None, opts, rs, reads=reads)
    return OrderedDict((c, a.arrays()) for c, a in accs.items()), rs, level


def _near_level(bundle, canon, s, pad=TILE_PAD):
    """(n,) int: highest subset level of the tiles within ``pad`` of positions s."""
    n = bundle.lengths[canon]
    lev = P.tile_levels(bundle.build, canon, n)
    lo = np.clip(s - pad, 0, n - 1) // P.TILE
    hi = np.clip(s + pad, 0, n - 1) // P.TILE
    return np.maximum(lev[lo], lev[hi])


def _thin(accs, bundle, level, rs, first=None):
    """Drop stored reads that cannot be in a tile of ``level`` (the tile rule is applied on p
    later).  ``first``: {canon: index} of the first read to check (default: all)."""
    for c, acc in accs.items():
        i0 = (first or {}).get(c, 0)
        if len(acc) > i0:
            ok = np.ones(len(acc), dtype=bool)
            ok[i0:] = _near_level(bundle, c, np.array(acc.start[i0:], dtype=np.int64)) >= level
            rs["outside_tiles"] += int((~ok).sum())
            acc.keep(ok)


def _scan_unindexed(af, b2c, accs, bundle, level, adaptive, opts, rs, batch=500_000,
                    reads=None):
    """Stream a BAM without index, dispatching reads to their chromosome accumulators.

    Subsetting is done on the fly: at a level > 0 each batch of reads is thinned to the level's
    tiles; with ``adaptive`` (no --level) the level is raised (levels are nested, so earlier
    reads are simply thinned again) whenever more than 4 * target / keep_guess reads are
    stored, so memory stays bounded at any depth.  The input need not be sorted.  ``reads``:
    the record iterator (default: the whole file from its start).  Returns the final level."""
    from itertools import groupby, islice
    cap = int(4 * opts["target"] / opts["keep_guess"])
    levels = sorted(bundle.levels)
    if reads is None:
        reads = af.fetch(until_eof=True)
    for tid, grp in groupby(reads, key=lambda r: r.reference_name):
        c = b2c.get(tid)
        if c is None:
            continue
        while True:
            i0, seen = len(accs[c]), sum(rs.values())
            _scan(islice(grp, batch), 0, 1 << 62, opts["min_mapq"], opts["proper_pair"],
                  accs[c], rs)
            if len(accs[c]) == i0 and sum(rs.values()) == seen:
                break
            if level > 0:
                _thin({c: accs[c]}, bundle, level, rs, {c: i0})
            while adaptive and level < levels[-1] and sum(map(len, accs.values())) > cap:
                level = levels[levels.index(level) + 1]
                _thin(accs, bundle, level, rs)
    return level


# --------------------------------------------------------------------------------------------
# per-chromosome vectorised annotation
# --------------------------------------------------------------------------------------------

def _decide(raw, rs, opts):
    """Library-level decisions: truncated read length R and whether to deduplicate."""
    ql = np.concatenate([a["qlen"] for a in raw.values()]) if raw else np.zeros(0, np.int64)
    se = ql[ql >= 0]
    R, frac = None, 0.0
    if se.size:
        rmax = int(se.max())
        frac = float((se == rmax).mean())
        if frac >= opts["trunc_min_frac"]:
            R = rmax
    paired = int((ql < 0).sum())
    dd = opts["dedup"]
    dedup = (rs["duplicate_flag"] == 0 and se.size > paired) if dd == "auto" else bool(dd)
    hist = np.bincount(se) if se.size else np.zeros(0, np.int64)
    return R, frac, dedup, dict(read_length_hist={int(i): int(v) for i, v in enumerate(hist) if v},
                                n_single=int(se.size), n_paired_frag=paired)


def _set(reason, cond, name):
    """Assign a reason code where none is set yet."""
    reason[(reason == 0) & cond] = _R[name]


def _windows(p, Lc, trunc, minus, R, n, live):
    """Reference windows needed for live fragments: span (and 5' context if truncated)."""
    a, b = [p[live]], [p[live] + Lc[live]]
    t = live & trunc
    if t.any():
        ca, cb = P.context_window(p[t], R, minus[t], n)
        a.append(ca)
        b.append(cb)
    return np.concatenate(a), np.concatenate(b)


def annotate_chrom(bundle, fa, canon, a, R, level, opts):
    """Per-fragment arrays for one chromosome: p, Lc, trunc, reason, bin, stratum, tile_level."""
    n = bundle.lengths[canon]
    start, L, minus, ql = a["start"], a["length"], a["minus"], a["qlen"]
    Rv = R if R is not None else 0
    trunc = (ql == Rv) if R is not None else np.zeros(start.shape, bool)
    Lc = np.where(trunc, Rv, L)
    p = np.where(trunc & minus, start + L - Rv, start)
    reason = np.zeros(start.shape, dtype=np.uint8)
    min_len = opts["min_len"] or min(bundle.ks)
    _set(reason, Lc < max(min_len, min(bundle.ks)), "too_short")
    # truncated reads: the fragment is at least R long, so R > max_len means too long
    _set(reason, Lc > opts["max_len"], "too_long")
    _set(reason, (p < 0) | (p + Lc > n), "beyond_end")
    live = reason == 0
    gc_all = bool(opts.get("gc_all"))
    # gc_all (dump for benchmarks): the reference GC of every in-bounds window is reported too
    wlive = (live | ((p >= 0) & (p + Lc <= n) & (Lc > 0))) if gc_all else live
    wa, wb = _windows(p, Lc, trunc, minus, Rv, n, wlive)
    seq = SeqWindows(fa, bundle.header["fasta_names"][canon], n, wa, wb,
                     sparse_frac=opts.get("sparse_frac", 0.125))
    nbad = np.zeros(p.shape, dtype=np.int64)
    nbad[live] = seq.counts("bad", p[live], p[live] + Lc[live])
    _set(reason, nbad > 0, "overlaps_N")
    _set(reason, P.in_intervals(p, bundle.chrom_masks(canon)), "masked_region")
    Lk = np.where(trunc, Lc, bundle.lgrid[np.maximum(P.lgrid_index(Lc, bundle.lgrid), 0)])
    K = P.k_for_lengths(Lk, bundle.ks)
    uniq = np.zeros(p.shape, dtype=bool)
    live = reason == 0
    for k in np.unique(K[live]):
        sel = live & (K == k)
        uniq[sel] = P.bits_at(bundle.mask_bits(canon, int(k)), p[sel])
    _set(reason, ~uniq, "not_unique")
    gidx, bstart, bend = bundle.chrom_bins(canon)
    bi = P._bin_index(np.clip(p, 0, n), bstart, bend)
    _set(reason, bi < 0, "outside_bins")
    tl = P.tile_levels(bundle.build, canon, n)[np.clip(p, 0, n - 1) // P.TILE]
    _set(reason, tl < level, "outside_tiles")
    Lgc = Lc if opts["gc_span"] == "true" else np.where(trunc, Lc, Lk)
    strat = _strata(bundle, seq, p, Lgc, trunc, minus, Rv, reason == 0, n)
    out = dict(p=p, Lc=Lc, trunc=trunc, reason=reason, tile_level=tl, sparse_ref=seq.sparse,
               bin=np.where(bi >= 0, gidx[np.maximum(bi, 0)], -1), stratum=strat)
    if gc_all:
        out["gc"] = window_gc(seq, p, Lc, wlive)
    return out


def window_gc(seq, a, L, sel):
    """float32 G+C fraction of the ACGT bases of [a, a + L) where ``sel`` (NaN elsewhere or when
    the window has no ACGT base)."""
    out = np.full(a.shape, np.nan, dtype=np.float32)
    if sel.any():
        g = seq.counts("gc", a[sel], a[sel] + L[sel])
        den = L[sel] - seq.counts("bad", a[sel], a[sel] + L[sel])
        out[sel] = np.where(den > 0, g / np.maximum(den, 1), np.nan)
    return out


def _strata(bundle, seq, p, Lc, trunc, minus, R, ok, n):
    """Stratum ids for valid fragments (-1 elsewhere); GC over [p, p + Lc)."""
    out = np.full(p.shape, -1, dtype=np.int64)
    c = ok & ~trunc
    out[c] = bundle.stratum_id(Lc[c], seq.counts("gc", p[c], p[c] + Lc[c]))
    t = ok & trunc
    if t.any():
        q, mi = p[t], minus[t]
        gr = seq.counts("gc", q, q + R)
        a, b = P.context_window(q, R, mi, n)
        acgt = (b - a) - seq.counts("bad", a, b)
        out[t] = bundle.n_complete + P.trunc_stratum(mi, gr, R, seq.counts("gc", a, b), acgt)
    return out


def _scan_other(af, bundle_contigs, o):
    """all_reads mode: every primary mapped read on the BAM contigs that are not bundle
    chromosomes (other chromosomes of a partial bundle, MT, decoys, unplaced contigs).

    Returns dict of arrays (contig = index into af.references) with the read-level verdict
    (READ_REASONS; pair checks are not applied) and the reference GC of the aligned span when
    ``o["gc_ref"]`` (a FASTA holding those contigs) is given, else NaN."""
    import pysam
    if not af.has_index():
        raise ValueError("dump(all_reads=True) needs an indexed BAM")
    cols = {k: array.array(t) for k, t in (("contig", "l"), ("start", "q"), ("end", "q"),
                                           ("mapq", "B"), ("flag", "H"), ("seq_len", "l"),
                                           ("name_hash", "I"), ("rfail", "B"))}
    minq = o["min_mapq"]
    for ti, name in enumerate(af.references):
        if name in bundle_contigs:
            continue
        for r in af.fetch(name):
            f = r.flag
            if f & 0x904:
                continue
            s = r.reference_start
            cols["contig"].append(ti)
            cols["start"].append(s)
            cols["end"].append(r.reference_end or s)
            cols["mapq"].append(min(255, r.mapping_quality))
            cols["flag"].append(f)
            cols["seq_len"].append(r.query_length)
            cols["name_hash"].append(zlib.crc32(r.query_name.encode()))
            cols["rfail"].append(_RR["qcfail"] if f & 0x200 else _RR["duplicate_flag"] if f & 0x400
                                 else _RR["low_mapq"] if r.mapping_quality < minq else 0)
    out = {k: np.array(v, dtype=np.dtype(v.typecode)) for k, v in cols.items()}
    out["gc"] = np.full(out["start"].shape, np.nan, dtype=np.float32)
    gc_ref = o.get("gc_ref")
    if gc_ref and out["start"].size:
        with pysam.FastaFile(gc_ref) as fa:
            have = dict(zip(fa.references, fa.lengths))
            for ti in np.unique(out["contig"]):
                name = af.references[ti]
                if have.get(name) != af.lengths[ti]:
                    continue
                sel = np.flatnonzero(out["contig"] == ti)
                a, b = out["start"][sel], out["end"][sel]
                seq = SeqWindows(fa, name, have[name], a, b, sparse_frac=o.get("sparse_frac", 0.125))
                out["gc"][sel] = window_gc(seq, a, b - a, b > a)
    return out


def _dedup(a, ann):
    """Mark SE duplicates (same 5' position, strand and span length) among kept fragments."""
    keep = (ann["reason"] == 0) & (a["qlen"] >= 0)
    idx = np.flatnonzero(keep)
    if idx.size == 0:
        return 0
    dup = position_duplicates(a["start"][idx], a["length"][idx], a["minus"][idx])
    ann["reason"][idx[dup]] = _R["dedup"]
    return int(dup.sum())


def position_duplicates(start, length, minus):
    """(n,) bool: True for every fragment but the first of each (5' position, strand, span
    length) group -- the rule of the automatic single-end deduplication."""
    s = np.asarray(start, dtype=np.int64)
    L = np.asarray(length, dtype=np.int64)
    mi = np.asarray(minus, dtype=bool)
    five = np.where(mi, s + L - 1, s)
    key = (five * 2 + mi) * 8192 + np.minimum(L, 8191)
    _, first = np.unique(key, return_index=True)
    dup = np.ones(s.size, dtype=bool)
    dup[first] = False
    return dup


# --------------------------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------------------------

def _opts(bundle, opts):
    """Merge user options with defaults."""
    o = dict(DEFAULTS)
    o.update(opts or {})
    if o["max_len"] is None:
        o["max_len"] = int(bundle.header["max_len"])
    return o


def _run(bam, ref_fa, bundle, opts, extra):
    """Shared pipeline of count() and dump(): collect, decide, annotate per chromosome."""
    import pysam
    o = _opts(bundle, opts)
    fai_match = P.check_reference(bundle, ref_fa)       # raises if canonical lengths differ
    # an opened streams.Input (stream / --bam-out input): read once, sequentially, in full; its
    # owner closes it (after copying what is left to the pass-through output on failure)
    handle = bam if isinstance(bam, streams.Input) else None
    af = handle.af if handle is not None else _open(bam, ref_fa)
    try:
        sq = OrderedDict(zip(af.references, af.lengths))
        c2b = map_contigs(sq, bundle)
        if handle is not None:
            level, mapped = (0 if o["level"] is None else int(o["level"])), None
            raw, rs, level = collect(af, bundle, c2b, level, o, extra, reads=handle.reads())
        else:
            level, mapped = choose_level(af, c2b, bundle, o)
            raw, rs, level = collect(af, bundle, c2b, level, o, extra)
        other = _scan_other(af, set(c2b.values()), o) if o.get("all_reads") else None
    finally:
        if handle is None:
            af.close()
    if o.get("all_reads"):      # library decisions only from reads passing the read filters
        R, frac, dedup, st = _decide({c: dict(qlen=a["qlen"][a["rfail"] == 0])
                                      for c, a in raw.items()}, rs, o)
    else:
        R, frac, dedup, st = _decide(raw, rs, o)
    if dedup and o["dedup"] == "auto":
        warnings.warn("%s: no duplicate flags in a single-end library; applying 5'-position/"
                      "strand/length deduplication (pre-deduplicated input is expected)" % bam)
    anns, n_dedup = OrderedDict(), 0
    with pysam.FastaFile(ref_fa) as fa:
        for c, a in raw.items():
            if a["start"].size == 0:
                anns[c] = None
                continue
            anns[c] = annotate_chrom(bundle, fa, c, a, R, level, o)
            if o.get("all_reads"):
                anns[c]["reason"][a["rfail"] != 0] = _R["read_filter"]
            if dedup:
                n_dedup += _dedup(a, anns[c])
    st.update(level=level, mapped_reads_index=mapped, truncated_R=R, truncated_fraction=frac,
              dedup_applied=bool(dedup), dedup_removed=n_dedup,
              has_dup_flag=rs["duplicate_flag"] > 0, read_filters=dict(rs), options=o,
              ref_fai_md5_match=fai_match)
    st.update(contig_map=dict(c2b), bam_contigs=[[k, int(v)] for k, v in sq.items()])
    if other is not None:
        st["_other_contigs"] = other
    return raw, anns, st


def count(bam, ref_fa, bundle, opts=None):
    """Count kept fragments per (stratum, bin); returns SampleCounts (see module docstring).

    ``bam``: a path, or an opened streams.Input (stream, or the input of ``call --bam-out``),
    which is read once, sequentially and in full by the unindexed path (subset level from
    ``level`` or adaptive from 0; records passed through to its output if it has one).

    ``opts`` keys (defaults in DEFAULTS): min_mapq, min_len (default min K), max_len (default
    bundle max_len), proper_pair, target (fragments wanted when choosing a subset level),
    level (force), dedup ("auto"/True/False), trunc_min_frac, keep_guess, gc_span ("true":
    GC over the true fragment span as in the design; "grid": GC over the first Lgrid(L) bases,
    i.e. exactly the window M is computed on, so no fragment falls in a GC bin unreachable at
    the grid length).
    """
    raw, anns, st = _run(bam, ref_fa, bundle, opts, extra=False)
    reasons = np.concatenate([x["reason"] for x in anns.values() if x is not None] or [np.zeros(0, np.uint8)])
    b = np.concatenate([x["bin"] for x in anns.values() if x is not None] or [np.zeros(0, np.int64)])
    s = np.concatenate([x["stratum"] for x in anns.values() if x is not None] or [np.zeros(0, np.int64)])
    Lc = np.concatenate([x["Lc"] for x in anns.values() if x is not None] or [np.zeros(0, np.int64)])
    tr = np.concatenate([x["trunc"] for x in anns.values() if x is not None] or [np.zeros(0, bool)])
    kept = reasons == 0
    strata, inv = np.unique(s[kept], return_inverse=True)
    B = bundle.n_bins
    n_sb = np.bincount(inv * B + b[kept], minlength=strata.size * B).reshape(strata.size, B)
    st["fragment_filters"] = {REASONS[i]: int(v) for i, v in enumerate(np.bincount(reasons, minlength=len(REASONS)))}
    st["N"] = int(kept.sum())
    st["fragment_length_hist"] = {int(i): int(v) for i, v in enumerate(np.bincount(Lc[kept])) if v}
    st["kept_truncated"] = int((kept & tr).sum())
    return SampleCounts(strata=strata, n_sb=n_sb, Ns=n_sb.sum(axis=1), n_b=n_sb.sum(axis=0),
                        level=int(st["level"]), trunc_R=st["truncated_R"], stats=st)


def dump(bam, ref_fa, bundle, opts=None):
    """Per-fragment arrays for benchmarking: every fragment passing the read-level filters.

    MAPQ filtering is off by default here (``min_mapq`` = 0) so that other tools' filters can be
    re-applied; ``reason`` gives marthe's verdict (0 = kept at marthe's default MAPQ is NOT
    implied: filter ``mapq >= 30`` yourself).  Returns a dict of equal-length arrays: chrom
    (index into bundle.chroms), start (leftmost of the counted window), length, mapq, bin,
    stratum, passes_mask, reason (index into REASONS), name_hash (crc32 of read name),
    tile_level, truncated, minus; plus "stats" and "reasons".

    ``opts["all_reads"] = True`` (benchmark harness) records EVERY primary mapped read of the BAM
    instead (QC-fail and duplicate-flagged ones included, on every contig; indexed BAM and level
    0 required).  Reads failing a read-level filter at ``min_mapq`` (default 30 in this mode, the
    ``call`` default) get reason ``read_filter`` and ``read_reason`` (index into READ_REASONS);
    reads on contigs that are not bundle chromosomes get chrom 255 and reason ``not_in_bundle``.
    ``passes`` = reason 0 is then exactly marthe's verdict (deduplication excluded: pass
    ``dedup=False`` to leave it to the caller).  Extra columns: contig (index into
    stats["bam_contigs"]), ref_start / ref_len (alignment start and the span marthe uses:
    |TLEN| for counted pairs, else the aligned span), seq_len (SEQ length), flag, read_reason,
    passes, gc (G+C fraction of the ACGT bases of the window [start, start + length) on the
    reference; for non-bundle contigs the aligned span, read from ``opts["gc_ref"]`` (a FASTA
    with those contigs; NaN if not given)).  stratum is -1 for reads that do not pass.
    """
    o = dict(opts or {})
    all_reads = bool(o.get("all_reads"))
    o.setdefault("min_mapq", 30 if all_reads else 0)
    o.setdefault("level", 0)
    if all_reads:
        if o["level"] != 0:
            raise ValueError("dump(all_reads=True) needs subset level 0")
        o["gc_all"] = True
        return _dump_all(bam, ref_fa, bundle, o)
    raw, anns, st = _run(bam, ref_fa, bundle, o, extra=True)
    cols = dict(chrom=[], start=[], length=[], mapq=[], bin=[], stratum=[], passes_mask=[],
                reason=[], name_hash=[], tile_level=[], truncated=[], minus=[])
    mask_codes = [_R[r] for r in MASK_REASONS]
    for ci, (c, a) in enumerate(raw.items()):
        x = anns[c]
        if x is None:
            continue
        cols["chrom"].append(np.full(x["p"].size, ci, dtype=np.uint8))
        cols["start"].append(x["p"])
        cols["length"].append(x["Lc"])
        cols["mapq"].append(a["mapq"])
        cols["bin"].append(x["bin"])
        cols["stratum"].append(x["stratum"])
        cols["passes_mask"].append(~np.isin(x["reason"], mask_codes))
        cols["reason"].append(x["reason"])
        cols["name_hash"].append(a["name_hash"])
        cols["tile_level"].append(x["tile_level"])
        cols["truncated"].append(x["trunc"])
        cols["minus"].append(a["minus"])
    out = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in cols.items()}
    out["stats"], out["reasons"] = st, REASONS
    return out


def _dump_all(bam, ref_fa, bundle, o):
    """dump(all_reads=True): see dump()."""
    if isinstance(bam, streams.Input):
        raise ValueError("dump(all_reads=True) needs an indexed BAM file, not a stream: %s" % bam)
    with _open(bam, ref_fa) as af:
        if not af.has_index():
            raise ValueError("dump(all_reads=True) needs an indexed BAM: %s" % bam)
    raw, anns, st = _run(bam, ref_fa, bundle, o, extra=True)
    other = st.pop("_other_contigs")
    tid = {name: i for i, (name, _) in enumerate(st["bam_contigs"])}
    keys = ("chrom", "contig", "start", "length", "ref_start", "ref_len", "seq_len", "mapq", "flag",
            "bin", "stratum", "reason", "read_reason", "passes", "gc", "name_hash", "truncated",
            "minus", "tile_level")
    cols = {k: [] for k in keys}
    for ci, (c, a) in enumerate(raw.items()):
        x = anns[c]
        if x is None:
            continue
        n = x["p"].size
        ok = x["reason"] == 0
        for k, v in (("chrom", np.full(n, ci, dtype=np.uint8)),
                     ("contig", np.full(n, tid[st["contig_map"][c]], dtype=np.int32)),
                     ("start", x["p"]), ("length", x["Lc"]), ("ref_start", a["start"]),
                     ("ref_len", a["length"]), ("seq_len", a["seq_len"]), ("mapq", a["mapq"]),
                     ("flag", a["flag"]), ("bin", x["bin"]),
                     ("stratum", np.where(ok, x["stratum"], -1)), ("reason", x["reason"]),
                     ("read_reason", a["rfail"]), ("passes", ok), ("gc", x["gc"]),
                     ("name_hash", a["name_hash"]), ("truncated", x["trunc"]),
                     ("minus", a["minus"]), ("tile_level", x["tile_level"])):
            cols[k].append(v)
    n = other["start"].size
    span = other["end"] - other["start"]
    for k, v in (("chrom", np.full(n, 255, dtype=np.uint8)), ("contig", other["contig"]),
                 ("start", other["start"]), ("length", span), ("ref_start", other["start"]),
                 ("ref_len", span), ("seq_len", other["seq_len"]), ("mapq", other["mapq"]),
                 ("flag", other["flag"]), ("bin", np.full(n, -1, dtype=np.int64)),
                 ("stratum", np.full(n, -1, dtype=np.int64)),
                 ("reason", np.full(n, _R["not_in_bundle"], dtype=np.uint8)),
                 ("read_reason", other["rfail"]), ("passes", np.zeros(n, dtype=bool)),
                 ("gc", other["gc"]), ("name_hash", other["name_hash"]),
                 ("truncated", np.zeros(n, dtype=bool)), ("minus", (other["flag"] & 16) > 0),
                 ("tile_level", np.zeros(n, dtype=np.int64))):
        cols[k].append(v)
    out = {k: np.concatenate(v) for k, v in cols.items()}
    out["contig"] = out["contig"].astype(np.int32)
    out["stats"], out["reasons"], out["read_reasons"] = st, REASONS, READ_REASONS
    return out


def model_inputs(sc, bundle, ref_fa=None, cache_dir=None, keep=None):
    """Arrays for model.infer: drops strata with sum_b M = 0 (and their fragments).

    ``keep``: None (all bundle bins) or an index array of the bundle bins the model uses
    (``call`` leaves out the bins inside centromere acen bands): the columns of the counts and
    of M are subset first, so the fragments of the other bins are not counted and the stratum
    totals Ns are those of the kept bins (the model conditions on them).

    Returns dict(n_sb (S,B'), Ns (S,), n_b (B',), M (S,B') float64, strata (S,),
    dropped_strata, dropped_fragments, excluded_fragments (in bins not kept)).
    """
    nc = bundle.n_complete
    M = np.zeros((sc.strata.size, bundle.n_bins))
    comp = sc.strata < nc
    if comp.any():
        M[comp] = bundle.M(sc.level)[sc.strata[comp]]
    if (~comp).any():
        Mt = bundle.truncated_M(sc.trunc_R, sc.level, ref_fa, cache_dir)
        M[~comp] = Mt[sc.strata[~comp] - nc]
    n_all = sc.n_sb
    if n_all.shape[1] != M.shape[1]:
        raise ValueError("counts have %d bins, the bundle %d" % (n_all.shape[1], M.shape[1]))
    excluded = 0
    if keep is not None:
        keep = np.asarray(keep, dtype=np.int64)
        excluded = int(n_all.sum() - n_all[:, keep].sum())
        M, n_all = M[:, keep], n_all[:, keep]
    n_sb, Ns, n_b, M, ok = subset_inputs(n_all, M, None, return_ok=True)
    return dict(n_sb=n_sb, Ns=Ns, n_b=n_b, M=M,
                strata=sc.strata[ok], dropped_strata=int((~ok).sum()),
                dropped_fragments=int(n_all[~ok].sum()), excluded_fragments=excluded)


def subset_inputs(n_sb, M, keep=None, return_ok=False):
    """Model inputs on the columns ``keep`` (bool mask or index array; None: all) of n_sb and
    M: (n_sb, Ns, n_b, M) with the strata whose M is 0 on those columns dropped and the
    stratum totals Ns recomputed from the kept columns (the multinomial conditions on them;
    fragments in the other columns are not counted).  The one code path for column subsets
    (model_inputs(keep=), the aberrant-bin screen of ``call``).  ``return_ok``: also return
    the (S,) mask of the kept strata."""
    if keep is not None:
        M, n_sb = M[:, keep], n_sb[:, keep]
    ok = M.sum(axis=1) > 0
    n_sub = n_sb[ok]
    out = (n_sub, n_sub.sum(axis=1).astype(float), n_sub.sum(axis=0), M[ok])
    return out + (ok,) if return_ok else out


# --------------------------------------------------------------------------------------------
# counts cache (call --save-counts / --from-counts)
# --------------------------------------------------------------------------------------------

COUNTS_VERSION = 1
COUNTS_SUFFIX = ".counts.npz"


def _json_safe(o):
    """json.dumps default: numpy scalars/arrays and other objects."""
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def save_counts(path, sc, bundle, sample, bam):
    """Write one sample's SampleCounts (strata, n_sb, level, truncated R, stats incl. the dedup
    decision) with the bundle fingerprint, so that ``call --from-counts`` reproduces the BAM
    call bit for bit without reading the BAM again."""
    import json
    meta = dict(version=COUNTS_VERSION, sample=sample, bam=bam, level=int(sc.level),
                trunc_R=None if sc.trunc_R is None else int(sc.trunc_R),
                bundle_fingerprint=bundle.fingerprint, build=bundle.build, n_bins=bundle.n_bins)
    stats = {k: v for k, v in sc.stats.items() if not k.startswith("_")}
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, strata=np.asarray(sc.strata, dtype=np.int64),
                        n_sb=np.asarray(sc.n_sb, dtype=np.int64),
                        meta=np.array(json.dumps(meta)),
                        stats=np.array(json.dumps(stats, default=_json_safe)))
    import os
    os.replace(tmp, path)
    return path


def load_counts(path, bundle=None):
    """(SampleCounts, meta dict) from save_counts; ValueError if made with another bundle."""
    import json
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        stats = json.loads(str(z["stats"]))
        strata, n_sb = z["strata"].astype(np.int64), z["n_sb"].astype(np.int64)
    if meta.get("version") != COUNTS_VERSION:
        raise ValueError("%s: counts format %s, expected %d" % (path, meta.get("version"),
                                                                 COUNTS_VERSION))
    if bundle is not None and meta.get("bundle_fingerprint") != bundle.fingerprint:
        raise ValueError("%s was counted with another bundle (fingerprint %s..., this bundle "
                         "%s...): recount the BAM" % (path, str(meta.get("bundle_fingerprint"))[:12],
                                                      bundle.fingerprint[:12]))
    n_sb = n_sb.reshape(strata.size, int(meta["n_bins"]))
    sc = SampleCounts(strata=strata, n_sb=n_sb, Ns=n_sb.sum(axis=1), n_b=n_sb.sum(axis=0),
                      level=int(meta["level"]), trunc_R=meta["trunc_R"], stats=stats)
    return sc, meta

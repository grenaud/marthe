"""Reference bundle: bins, strata definitions, mappability masks and M tables (design sections 3-5).

Definitions shared with fragments.py (both modules import them from here, so data and M agree):

* sequence classes: A/C/G/T (any case) -> AT=0 / GC=1; anything else (N, IUPAC) -> 2 = "bad".
* a fragment/read window [p, p+L) is *valid* iff it lies inside the chromosome, contains no bad
  base, p is not in a PAR/XTR mask interval and the K-mer at p is unique in the GenMap track
  with the largest K <= L.  Fragments are assigned to the bin containing p (leftmost coordinate).
* exclusions (``genome.Build.exclusions``, data/exclude/<build>.tsv): positions inside them are
  cleared from the valid-start bits like a non-unique K-mer, but - unlike PAR/XTR masks - their
  edges are NOT segment breakpoints; a segment left with too few mappable positions is dropped.
* complete-fragment class: length L is assigned to the largest Lgrid value <= L ("floor"; every
  K is in Lgrid so the mappability track used for data and for M is the same); stratum
  ``li * 101 + gcbin`` with ``gcbin = round_half_up(100 * gc / L)`` from the reference over
  the true span.  M is computed at the grid length itself.
* truncated class (SE reads that reach the last cycle, read length R): stratum
  ``strand * 441 + rgc * 21 + cgc`` with rgc = round_half_up(20 * gc_read / R) and cgc the same
  on the context window of 250 bp anchored at the read's 5' end, going in read direction and
  clipped to the chromosome (+: [p, p+250), -: [p+R-250, p+R)); context GC fraction is over
  A/C/G/T bases only.  p is always the leftmost coordinate of the R-long read window.
* subset levels: the genome is tiled in 10 kb tiles; tile t of chromosome c is in level j iff
  ``hash32(build, c, t) % 2**j == 0`` (j in 0,2,4,6 -> fractions 1, 1/4, 1/16, 1/64), with
  ``hash32 = splitmix64((crc32("build|canon") << 32) | t) >> 32``.  Levels are nested.
"""

import datetime
import glob
import hashlib
import json
import multiprocessing
import os
import warnings
import zipfile
import zlib

import numpy as np

from . import genmap as _genmap

BUNDLE_VERSION = 1
N_GC = 101
LEVELS = (0, 2, 4, 6)
TILE = 10_000
CTX = 250
N_GC5 = 21
N_TRUNC = 2 * N_GC5 * N_GC5
CHUNK = 400 * TILE                       # 4 Mb; multiple of TILE and of 8
# design section 4: 25..100 step 1 (exact lengths where aDNA fragments are), then coarser.
# Off-grid lengths L > 100 still reach every 1 % GC bin at their grid length.
BASE_LGRID = np.r_[np.arange(25, 101), np.arange(105, 201, 5),
                   np.arange(220, 601, 20), np.arange(650, 1001, 50)]
HASH_DEF = ("tile t (10 kb, 0-based: [t*10000,(t+1)*10000)) of canonical chromosome c is in level j "
            "iff (splitmix64((crc32(utf8(build+'|'+c)) << 32) | t) >> 32) % 2**j == 0")

_LUT = np.full(256, 2, dtype=np.uint8)
for _ch in b"ATat":
    _LUT[_ch] = 0
for _ch in b"GCgc":
    _LUT[_ch] = 1


# --------------------------------------------------------------------------------------------
# shared definitions
# --------------------------------------------------------------------------------------------

def make_lgrid(ks, base=BASE_LGRID, max_len=1000):
    """Length grid: base values plus every K, restricted to [min K, max_len]."""
    g = np.union1d(np.asarray(base, dtype=np.int64), np.asarray(ks, dtype=np.int64))
    return g[(g >= min(ks)) & (g <= max_len)]


def lgrid_index(L, lgrid):
    """Index of the largest grid value <= L (-1 if L is below the grid)."""
    return np.searchsorted(lgrid, np.asarray(L), side="right") - 1


def k_for_lengths(L, ks):
    """Largest K <= L per element (0 where none)."""
    ks = np.asarray(sorted(ks), dtype=np.int64)
    i = np.searchsorted(ks, np.asarray(L), side="right") - 1
    return np.where(i >= 0, ks[np.maximum(i, 0)], 0)


def gc_bin(gc, L):
    """Percent GC bin 0..100, round half up, integer arithmetic."""
    gc, L = np.asarray(gc, dtype=np.int64), np.asarray(L, dtype=np.int64)
    return (200 * gc + L) // (2 * L)


def gc5_bin(gc, n):
    """5 % GC bin 0..20, round half up."""
    gc, n = np.asarray(gc, dtype=np.int64), np.asarray(n, dtype=np.int64)
    return (40 * gc + n) // (2 * n)


def seq_codes(seq):
    """Sequence string/bytes -> uint8 codes (0 = A/T, 1 = G/C, 2 = other)."""
    if isinstance(seq, str):
        seq = seq.encode("ascii")
    return _LUT[np.frombuffer(seq, dtype=np.uint8)]


def _splitmix64(x):
    """Vectorised splitmix64 finaliser on a uint64 array (wraps modulo 2**64)."""
    x = np.asarray(x, dtype=np.uint64) + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def hash32(build_name, canon, tiles):
    """Deterministic 32-bit hash of (build, canonical chromosome, tile index)."""
    seed = np.uint64(zlib.crc32(("%s|%s" % (build_name, canon)).encode("utf-8")))
    t = np.asarray(tiles, dtype=np.uint64)
    with np.errstate(over="ignore"):
        return (_splitmix64((seed << np.uint64(32)) | t) >> np.uint64(32)).astype(np.uint32)


def tile_levels(build_name, canon, length, levels=LEVELS, tile=TILE):
    """uint8 per tile: the highest level j the tile belongs to (levels are nested)."""
    nt = -(-int(length) // tile)
    h = hash32(build_name, canon, np.arange(nt)).astype(np.uint64)
    out = np.zeros(nt, dtype=np.uint8)
    for j in sorted(levels):
        out[(h % np.uint64(2 ** j)) == 0] = j
    return out


def level_runs(build_name, canon, length, level, tile=TILE):
    """Merged [start, end) runs of the tiles selected at a subset level."""
    lev = tile_levels(build_name, canon, length, tile=tile)
    sel = np.r_[False, lev >= level, False].astype(np.int8)
    d = np.diff(sel)
    s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return [(int(a) * tile, min(int(b) * tile, int(length))) for a, b in zip(s, e)]


class BadRuns:
    """Runs of non-ACGT bases of one chromosome, for vectorised 'next bad base' queries."""

    def __init__(self, codes):
        bad = np.r_[False, codes == 2, False].astype(np.int8)
        d = np.diff(bad)
        self.starts = np.flatnonzero(d == 1)
        self.ends = np.flatnonzero(d == -1)
        self.n = codes.shape[0]
        self._s_ext = np.r_[self.starts, self.n]

    def next_bad(self, p):
        """Smallest bad position >= p (chromosome end n counts as bad)."""
        p = np.asarray(p, dtype=np.int64)
        i = np.searchsorted(self.ends, p, side="right")
        return np.maximum(self._s_ext[i], p)

    def window_ok(self, p, L):
        """True where [p, p+L) is inside the chromosome and free of bad bases."""
        p = np.asarray(p, dtype=np.int64)
        return (p >= 0) & (self.next_bad(np.maximum(p, 0)) >= p + L)


def interval_mask(intervals, start, end):
    """Bool array over [start, end): True inside any of the (s, e) intervals."""
    m = np.zeros(end - start, dtype=bool)
    for s, e in intervals:
        a, b = max(s, start), min(e, end)
        if a < b:
            m[a - start:b - start] = True
    return m


def in_intervals(p, intervals):
    """Vectorised membership of positions p in a list of (s, e) intervals."""
    p = np.asarray(p, dtype=np.int64)
    m = np.zeros(p.shape, dtype=bool)
    for s, e in intervals:
        m |= (p >= s) & (p < e)
    return m


def bits_at(packed, p):
    """Test bits of an np.packbits (big-endian) array at positions p."""
    p = np.asarray(p, dtype=np.int64)
    return ((packed[p >> 3] >> (7 - (p & 7)).astype(np.uint8)) & 1).astype(bool)


def file_md5(path):
    """md5 hex digest of a file."""
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


# --------------------------------------------------------------------------------------------
# segments and bins
# --------------------------------------------------------------------------------------------

def chrom_breakpoints(canon, length, given, arms, masks):
    """Sorted unique breakpoints of one chromosome (given + ends + arms + mask edges)."""
    pts = {0, int(length)}
    pts.update(int(x) for x in given.get(canon, []))
    for s, e in (arms or {}).get(canon, {}).values():
        pts.update((int(s), int(e)))
    for s, e in masks:
        pts.update((int(s), int(e)))
    return sorted(x for x in pts if 0 <= x <= length)


def split_segment(s, e, tile_counts, binsize, tile=TILE):
    """Cut [s, e) into ~equal-mappable pieces at tile boundaries; returns list of (s, e)."""
    t0, t1 = -(-s // tile), e // tile
    total = float(tile_counts[t0:t1].sum()) if t1 > t0 else 0.0
    n = max(1, int(round(total / float(binsize))))
    if n == 1 or t1 - t0 < 2:
        return [(s, e)]
    cum = np.cumsum(tile_counts[t0:t1])
    targets = total * np.arange(1, n) / n
    cut_t = t0 + 1 + np.searchsorted(cum, targets, side="left")
    cuts = np.unique(np.clip(cut_t * tile, s + 1, e - 1))
    edges = [s] + [int(c) for c in cuts] + [e]
    return [(a, b) for a, b in zip(edges[:-1], edges[1:]) if b > a]


# --------------------------------------------------------------------------------------------
# per-chromosome work
# --------------------------------------------------------------------------------------------

class _ChromJob:
    """All inputs of the per-chromosome computation (picklable)."""

    def __init__(self, **kw):
        self.__dict__.update(kw)


def _load_codes(ref_fa, contig, length):
    """Fetch a contig from the FASTA as sequence codes, checking the length."""
    import pysam
    with pysam.FastaFile(ref_fa) as fa:
        codes = seq_codes(fa.fetch(contig))
    if codes.shape[0] != length:
        raise ValueError("contig %s has length %d in the FASTA, expected %d"
                         % (contig, codes.shape[0], length))
    return codes


def _valid_masks(job, tracks):
    """Packed (unique & not masked & not excluded) bit arrays per K for the whole chromosome."""
    out = {}
    off = list(job.masks) + list(getattr(job, "excl", ()))
    for K in job.ks:
        parts = []
        for cs in range(0, job.length, CHUNK):
            ce = min(job.length, cs + CHUNK)
            u = tracks.is_unique(job.contig, K, cs, ce) & ~interval_mask(off, cs, ce)
            parts.append(np.packbits(u))
        out[K] = np.concatenate(parts) if parts else np.zeros(0, np.uint8)
    return out


def _unpack(packed, cs, ce):
    """Unpack bits [cs, ce) of a packed array (cs multiple of 8)."""
    return np.unpackbits(packed[cs >> 3:(ce + 7) >> 3])[:ce - cs].astype(bool)


def _mappable_counts(job, runs, valid, bps):
    """Per-tile counts, and exact cumulative counts at breakpoints, of K_bin-mappable positions.

    A position is K_bin-mappable when its start bit is set and [p, p+K_bin) is N-free.
    """
    nt = -(-job.length // TILE)
    counts = np.zeros(nt, dtype=np.int64)
    bps = np.asarray(bps, dtype=np.int64)
    cum_at = np.zeros(len(bps), dtype=np.int64)
    kb, total = job.k_bin, 0
    for cs in range(0, job.length, CHUNK):
        ce = min(job.length, cs + CHUNK)
        p = np.arange(cs, ce)
        ok = _unpack(valid[kb], cs, ce) & (runs.next_bad(p) - p >= kb)
        okc = np.r_[0, np.cumsum(ok, dtype=np.int64)]
        sel = (bps >= cs) & (bps < ce)
        cum_at[sel] = total + okc[bps[sel] - cs]
        counts[cs // TILE: cs // TILE + -(-(ce - cs) // TILE)] += np.add.reduceat(
            ok.astype(np.int64), np.arange(0, ce - cs, TILE))
        total += int(okc[-1])
    cum_at[bps >= job.length] = total
    return counts, cum_at


def _make_bins(job, bps, tile_counts, cum_at):
    """Segments and bins of one chromosome.

    A segment is kept when it is not a PAR/XTR mask and has >= min_bin_frac * binsize
    K_bin-mappable positions; kept segments are split into ~binsize-mappable bins.  Segments
    overlapping exclusions (``job.excl``, merged) get ``excluded_bp``; wholly covered ones also
    ``excluded=True`` (they have no mappable positions, hence no bins).
    """
    segs, bins = [], []
    excl = list(getattr(job, "excl", ()))
    for si, (s, e) in enumerate(zip(bps[:-1], bps[1:])):
        nmap = int(cum_at[si + 1] - cum_at[si])
        masked = any(ms <= s and e <= me for ms, me in job.masks)
        keep = (not masked) and nmap > 0 and nmap >= job.min_bin_frac * job.binsize
        seg = dict(chrom=job.canon, start=int(s), end=int(e), masked=masked, kept=keep,
                   mappable_kbin=nmap)
        xbp = sum(max(0, min(e, xe) - max(s, xs)) for xs, xe in excl)
        if xbp:                         # keys only when present: unchanged headers without tables
            seg["excluded_bp"] = int(xbp)
            if xbp >= e - s:
                seg["excluded"] = True
        segs.append(seg)
        if keep:
            bins += [(a, b, si) for a, b in split_segment(s, e, tile_counts, job.binsize)]
    return segs, bins


def _chunk_context(codes, cs, ce, lmax):
    """GC cumulative sum (uint32, leading 0) over [cs, min(n, ce + lmax))."""
    hi = min(codes.shape[0], ce + lmax)
    C = np.zeros(hi - cs + 1, dtype=np.uint32)
    np.cumsum(codes[cs:hi] == 1, out=C[1:])
    return C


def _chunk_levels(lev_t, cs, ce):
    """Per-position tile level over [cs, ce) (cs multiple of TILE)."""
    return np.repeat(lev_t[cs // TILE: -(-ce // TILE)], TILE)[:ce - cs]


def _bin_index(p, bstart, bend):
    """Local bin index of positions p (-1 outside every bin)."""
    i = np.searchsorted(bstart, p, side="right") - 1
    ok = (i >= 0) & (p < bend[np.maximum(i, 0)])
    return np.where(ok, i, -1)


def _accumulate(Mc, keys, lev, nkeys, levels):
    """Add bincounts of keys to Mc[level_index] for every nested subset level."""
    for jl, j in enumerate(levels):
        k = keys if j == 0 else keys[lev >= j]
        Mc[jl] += np.bincount(k, minlength=nkeys)


def _complete_M(job, codes, runs, valid, bins):
    """M for the complete-fragment class: (n_levels, nL * 101, n_bins) int64.

    Per chunk and per K, the candidate starts (valid bit, inside a bin, N-free for the
    shortest L of that K) are found once; each L then only filters candidates by N-free
    room and looks up GC bins in a per-L table.
    """
    nb, nL, nlev = len(bins), len(job.lgrid), len(job.levels)
    bstart = np.array([b[0] for b in bins], dtype=np.int64)
    bend = np.array([b[1] for b in bins], dtype=np.int64)
    lev_t = tile_levels(job.build_name, job.canon, job.length)
    Mc = np.zeros((nlev, nL, nb * N_GC), dtype=np.int64)
    kofl = k_for_lengths(job.lgrid, job.ks)
    lmax = int(job.lgrid.max())
    tabs = [gc_bin(np.arange(L + 1), L).astype(np.int64) for L in job.lgrid]
    for cs in range(0, job.length, CHUNK):
        ce = min(job.length, cs + CHUNK)
        p = np.arange(cs, ce)
        bidx = _bin_index(p, bstart, bend)
        if not (bidx >= 0).any():
            continue
        room = runs.next_bad(p) - p
        lev = _chunk_levels(lev_t, cs, ce)
        C = _chunk_context(codes, cs, ce, lmax).astype(np.int64)
        for K in job.ks:
            lis = np.flatnonzero(kofl == K)
            if lis.size == 0:
                continue
            cand = np.flatnonzero(_unpack(valid[K], cs, ce) & (bidx >= 0)
                                  & (room >= job.lgrid[lis[0]]))
            roomc, c0, kb = room[cand], C[cand], bidx[cand] * N_GC
            top = C.shape[0] - 1          # windows past the chunk context end are masked by sel
            lmasks = [None if j == 0 else lev[cand] >= j for j in job.levels]
            for li in lis:
                L = int(job.lgrid[li])
                keys = kb + tabs[li][C[np.minimum(cand + L, top)] - c0]
                sel = roomc >= L
                full = bool(sel.all())
                for jl in range(nlev):
                    m = lmasks[jl]
                    m = (None if full else sel) if m is None else (m if full else m & sel)
                    k = keys if m is None else keys[m]
                    Mc[jl, li] += np.bincount(k, minlength=nb * N_GC)
    # (levels, L, bin*101+g) -> (levels, L*101+g, bin)
    Mc = Mc.reshape(nlev, nL, nb, N_GC).transpose(0, 1, 3, 2)
    return Mc.reshape(nlev, nL * N_GC, nb)


def process_chrom(job, tracks=None):
    """Compute masks, segments, bins and complete-class M for one chromosome."""
    if tracks is None:
        tracks = _WORKER_TRACKS
    codes = _load_codes(job.ref_fa, job.contig, job.length)
    runs = BadRuns(codes)
    valid = _valid_masks(job, tracks)
    bps = chrom_breakpoints(job.canon, job.length, job.breakpoints, job.arms, job.masks)
    tcounts, cum_at = _mappable_counts(job, runs, valid, bps)
    segs, bins = _make_bins(job, bps, tcounts, cum_at)
    Mc = _complete_M(job, codes, runs, valid, bins) if bins else \
        np.zeros((len(job.levels), len(job.lgrid) * N_GC, 0), dtype=np.int64)
    return dict(canon=job.canon, segments=segs, bins=bins, M=Mc, valid=valid,
                n_bad=int((codes == 2).sum()))


_WORKER_TRACKS = None


def _worker_init(track_specs, contigs, aliases):
    """Pool initializer: open the mappability tracks once per worker."""
    global _WORKER_TRACKS
    _WORKER_TRACKS = _genmap.load_tracks(track_specs, contigs)
    _WORKER_TRACKS.aliases = aliases


def _run_jobs(jobs, tracks, threads, force_pool=False):
    """Run process_chrom over jobs, in-process (threads=1) or with a multiprocessing pool."""
    if not force_pool and (threads <= 1 or len(jobs) <= 1):
        for job in jobs:
            yield process_chrom(job, tracks)
        return
    specs = [(k, t.path) for k, t in tracks.tracks.items()]
    ctx = multiprocessing.get_context("fork")
    with ctx.Pool(max(1, min(threads, len(jobs))), initializer=_worker_init,
                  initargs=(specs, dict(tracks.contigs), dict(tracks.aliases))) as pool:
        for res in pool.imap_unordered(process_chrom, jobs):
            yield res


# --------------------------------------------------------------------------------------------
# bundle assembly and IO
# --------------------------------------------------------------------------------------------

def _bundle_paths(path):
    """(npz, json) paths for a bundle path given with or without extension."""
    base = path[:-4] if path.endswith((".npz", ".json")) else path
    if path.endswith(".json"):
        base = path[:-5]
    return base + ".npz", base + ".json"


def _npz_add(zf, name, arr):
    """Stream one array into an open zip (npz) file."""
    with zf.open(name + ".npy", "w", force_zip64=True) as fh:
        np.lib.format.write_array(fh, np.asanyarray(arr), allow_pickle=False)


def _resolve_names(build, fai, name_map):
    """canon -> FASTA contig name, by the given map or genome.detect_build on the .fai."""
    if name_map is None:
        from . import genome
        b2, nm = genome.detect_build(dict(fai))
        if getattr(b2, "name", None) != build.name:
            raise ValueError("FASTA looks like %s, not %s" % (b2.name, build.name))
        name_map = nm
    inv = {}
    for k, v in name_map.items():          # accept contig->canon or canon->contig
        if k in fai:
            inv[v] = k
        elif v in fai:
            inv[k] = v
    return inv


def _given_breakpoints(conds, build):
    """Breakpoints from a list of conditions (config.breakpoints), a dict, or None."""
    if conds is None:
        return {}
    if isinstance(conds, dict):
        return {c: list(v) for c, v in conds.items()}
    from . import config
    return config.breakpoints(conds, build)


def exclusion_plan(build, chroms, exclude=True, exclusions=None, exclusions_source=None):
    """(per-chromosome merged exclusion intervals {canon: [(s, e)]}, header entry or None).

    ``exclusions``: list of (canon, start, end, class) overriding the build's table
    (``build.exclusions``, absent on test stubs); ``exclude=False`` switches exclusion off.  The
    header entry is None when the table has no rows on ``chroms`` (so bundles of builds without
    a table, e.g. GRCh37, keep exactly the header they had before exclusions existed)."""
    from .genome import merge_intervals
    if exclusions is None:
        exclusions = getattr(build, "exclusions", None) or []
        if exclusions_source is None:
            exclusions_source = getattr(build, "exclusions_source", None)
    rows = [(c, int(s), int(e), str(k)) for c, s, e, k in exclusions if c in set(chroms)]
    if not rows:
        return {}, None
    per = {c: merge_intervals([(s, e) for rc, s, e, _ in rows if rc == c]) for c in chroms}
    per = {c: v for c, v in per.items() if v}
    by_class = {}
    for k in sorted({r[3] for r in rows}):
        m = [(c, merge_intervals([(s, e) for rc, s, e, rk in rows if rc == c and rk == k]))
             for c in chroms]
        by_class[k] = int(sum(e - s for _, iv in m for s, e in iv))
    entry = dict(enabled=bool(exclude), source=exclusions_source, n_rows=len(rows),
                 bp_by_class=by_class,
                 bp_total=int(sum(e - s for iv in per.values() for s, e in iv)),
                 note="positions removed from the valid starts; not segment breakpoints")
    if not exclude:
        return {}, entry
    entry["intervals"] = [[c, int(s), int(e)] for c in chroms for s, e in per.get(c, [])]
    return per, entry


def build_bundle(ref_fa, tracks, build, conds_for_breakpoints, out_path, threads=1,
                 binsize=3_000_000, chroms=None, name_map=None, levels=LEVELS,
                 lgrid_base=BASE_LGRID, max_len=1000, min_bin_frac=0.1, log=None,
                 exclude=True, exclusions=None, exclusions_source=None):
    """Compute and write a bundle (``<base>.npz`` + ``<base>.json``); returns the Bundle.

    ``tracks``: genmap.MappabilityTracks for the FASTA.  ``build``: genome.Build (uses .name,
    .lengths, .arms, .masks, .exclusions).  ``conds_for_breakpoints``: conditions (->
    config.breakpoints), or a dict canon -> positions, or None.  ``chroms``: restrict to these
    canonical chromosomes (benchmarks/tests).  ``name_map``: contig<->canon map (default:
    detect_build).  ``exclude``/``exclusions``/``exclusions_source``: see exclusion_plan; the
    exclusion table used is recorded in the header (key ``exclusions``) when it has rows.
    """
    fai_path = ref_fa + ".fai"
    fai = _genmap.read_fai(fai_path)
    c2f = _resolve_names(build, fai, name_map)
    chroms = [c for c in (chroms or list(build.lengths)) if c in c2f]
    for c in chroms:
        if fai[c2f[c]] != build.lengths[c]:
            raise ValueError("chromosome %s: FASTA length %d != build %s length %d"
                             % (c, fai[c2f[c]], build.name, build.lengths[c]))
    tracks.aliases.update(c2f)
    ks = list(tracks.ks)
    lgrid = make_lgrid(ks, lgrid_base, max_len)
    k_bin = 35 if 35 in ks else min(ks)
    bps = _given_breakpoints(conds_for_breakpoints, build)
    masks = [(c, int(s), int(e), lab) for c, s, e, lab in getattr(build, "masks", [])]
    excl, excl_entry = exclusion_plan(build, chroms, exclude, exclusions, exclusions_source)
    jobs = [_ChromJob(ref_fa=ref_fa, contig=c2f[c], canon=c, length=int(build.lengths[c]),
                      ks=ks, k_bin=k_bin, lgrid=lgrid, levels=tuple(levels), binsize=binsize,
                      min_bin_frac=min_bin_frac, build_name=build.name, breakpoints=bps,
                      arms=getattr(build, "arms", {}),
                      masks=[(s, e) for mc, s, e, _ in masks if mc == c],
                      excl=excl.get(c, []))
            for c in sorted(chroms, key=lambda c: -build.lengths[c])]
    results = {}
    for res in _run_jobs(jobs, tracks, threads):
        results[res["canon"]] = res
        if log:
            log("prepare: %s done (%d bins)" % (res["canon"], len(res["bins"])))
    header = dict(
        format_version=BUNDLE_VERSION, build=build.name, chroms=chroms,
        fasta_names={c: c2f[c] for c in chroms}, lengths={c: int(build.lengths[c]) for c in chroms},
        ref_fa=os.path.abspath(ref_fa), fai_md5=file_md5(fai_path),
        fai_lengths={k: int(v) for k, v in fai.items()},
        ks=ks, es={str(k): tracks.es.get(k) for k in ks}, tracks=tracks.describe(), k_bin=k_bin,
        lgrid=[int(x) for x in lgrid], lgrid_assign="floor", max_len=int(max_len), n_gc=N_GC,
        gc_bin="floor((200*gc + L) / (2*L))", levels=list(levels), tile_size=TILE,
        hash=HASH_DEF, binsize=int(binsize), min_bin_frac=min_bin_frac,
        masks=[list(m) for m in masks if m[0] in chroms], ctx_window=CTX, n_gc5=N_GC5,
        truncated_strata="strand*441 + rgc*21 + cgc",
        created=datetime.datetime.now().isoformat(timespec="seconds"))
    if excl_entry is not None:
        header["exclusions"] = excl_entry
    return _write_bundle(out_path, header, results, chroms, build, k_bin, lgrid)


def _write_bundle(out_path, header, results, chroms, build, k_bin, lgrid):
    """Assemble per-chromosome results, write npz + json, return the loaded Bundle."""
    segs, bins, Ms = [], [], []
    for c in chroms:
        r = results[c]
        off = len(segs)
        segs += r["segments"]
        bins += [(c, s, e, off + si) for s, e, si in r["bins"]]
        Ms.append(r["M"])
    M = np.concatenate(Ms, axis=2) if Ms else np.zeros((len(header["levels"]), 0, 0))
    kb = int(np.flatnonzero(lgrid == k_bin)[0])
    mapp = M[0, kb * N_GC:(kb + 1) * N_GC].sum(axis=0) if M.shape[2] else np.zeros(0)
    seg_map = np.zeros(len(segs), dtype=np.int64)
    for (_, _, _, si), m in zip(bins, mapp):
        seg_map[si] += m
    for i, s in enumerate(segs):
        s["mappable"] = int(seg_map[i])
    header["segments"] = segs
    header["dropped_segments"] = [s for s in segs if not s["kept"] and not s["masked"]
                                  and not s.get("excluded")]
    header["arm_mappable"] = _arm_mappable(build, segs)
    header["n_bins"] = len(bins)
    npz_path, json_path = _bundle_paths(out_path)
    tmp = "%s.%d.tmp" % (npz_path, os.getpid())      # unique per process (concurrent builds)
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
        _npz_add(zf, "bins_chrom", np.array([b[0] for b in bins], dtype="U2"))
        _npz_add(zf, "bins_start", np.array([b[1] for b in bins], dtype=np.int64))
        _npz_add(zf, "bins_end", np.array([b[2] for b in bins], dtype=np.int64))
        _npz_add(zf, "bins_segment", np.array([b[3] for b in bins], dtype=np.int64))
        _npz_add(zf, "bins_mappable", mapp.astype(np.int64))
        for jl, j in enumerate(header["levels"]):
            _npz_add(zf, "M_level%d" % j, M[jl].astype(np.float32))
        for c in chroms:
            for K, bits in results[c]["valid"].items():
                _npz_add(zf, "mask__%s__K%d" % (c, K), bits)
    tmp_js = "%s.%d.tmp" % (json_path, os.getpid())
    with open(tmp_js, "w") as fh:
        json.dump(header, fh, indent=1)
    _remove_trunc_caches(npz_path)
    os.replace(tmp, npz_path)
    os.replace(tmp_js, json_path)
    return load_bundle(npz_path)


def _trunc_cache_glob(npz_path, cache_dir=None):
    """Glob pattern of the truncated-class caches of a bundle."""
    base = os.path.basename(npz_path)[:-4]
    cdir = cache_dir or os.path.dirname(os.path.abspath(npz_path))
    return os.path.join(glob.escape(cdir), glob.escape(base) + ".trunc_R*.npz")


def _remove_trunc_caches(npz_path):
    """Delete truncated-class caches next to a bundle that is being (re)written."""
    for f in glob.glob(_trunc_cache_glob(npz_path)):
        try:
            os.remove(f)
        except OSError:
            pass


def _arm_mappable(build, segs):
    """{"canon:arm": mappable positions} summed over kept segments inside each arm."""
    out = {}
    for c, arms in getattr(build, "arms", {}).items():
        for arm, (s, e) in arms.items():
            out["%s:%s" % (c, arm)] = int(sum(g["mappable"] for g in segs
                                              if g["chrom"] == c and g["start"] >= s and g["end"] <= e))
    return out


class Bundle:
    """A loaded bundle.  Attributes from the JSON header plus lazy access to npz arrays.

    ``bins``: dict of arrays chrom/start/end/segment/mappable.  ``M(level)`` -> (S_c, B)
    float32 for the complete class.  ``mask_bits(canon, K)`` -> packed valid-start bits.
    """

    def __init__(self, npz_path, header):
        self.path, self.header = npz_path, header
        self._z = np.load(npz_path)
        self.build = header["build"]
        self.chroms = header["chroms"]
        self.lengths = header["lengths"]
        self.ks = [int(k) for k in header["ks"]]
        self.lgrid = np.array(header["lgrid"], dtype=np.int64)
        self.levels = [int(j) for j in header["levels"]]
        self.n_complete = len(self.lgrid) * N_GC
        self.bins = {k: self._z["bins_" + k] for k in ("chrom", "start", "end", "segment", "mappable")}
        self.n_bins = len(self.bins["start"])
        self.masks = [tuple(m) for m in header["masks"]]
        self.exclusions = header.get("exclusions")      # None: no exclusion table at prepare
        self.arm_mappable = {tuple(k.split(":")): v for k, v in header["arm_mappable"].items()}
        self._M, self._trunc = {}, {}
        self.fingerprint = bundle_fingerprint(header, self.bins)

    def M(self, level=0):
        """(S_c, B) float32 complete-class M at a subset level."""
        if level not in self._M:
            self._M[level] = self._z["M_level%d" % level]
        return self._M[level]

    def mask_bits(self, canon, K):
        """Packed bits: K-mer at position unique in the track and not in a PAR/XTR mask."""
        return self._z["mask__%s__K%d" % (canon, K)]

    def chrom_bins(self, canon):
        """(global bin indices, starts, ends) of one chromosome's bins."""
        idx = np.flatnonzero(self.bins["chrom"] == canon)
        return idx, self.bins["start"][idx], self.bins["end"][idx]

    def chrom_masks(self, canon):
        """List of (s, e) PAR/XTR mask intervals of a chromosome."""
        return [(int(s), int(e)) for c, s, e, _ in self.masks if c == canon]

    def stratum_id(self, L, gc):
        """Complete-class stratum ids for fragment lengths and GC counts (-1 if L off grid)."""
        L = np.asarray(L, dtype=np.int64)
        li = lgrid_index(L, self.lgrid)
        ok = (li >= 0) & (L <= self.header["max_len"])
        return np.where(ok, li * N_GC + gc_bin(gc, np.maximum(L, 1)), -1)

    def level_fraction(self, level):
        """Nominal fraction of the genome in a subset level."""
        return 2.0 ** -level

    def truncated_M(self, R, level, ref_fa=None, cache_dir=None):
        """(N_TRUNC, B) M of the truncated class at read length R (computed lazily, cached)."""
        key = int(R)
        if key not in self._trunc:
            self._trunc[key] = _load_or_compute_trunc(self, key, ref_fa, cache_dir)
        return self._trunc[key][self.levels.index(level)]


def bundle_fingerprint(header, bins):
    """Hex digest identifying a bundle's contents: its JSON header (tracks, fai md5, bin size,
    segments, creation time, ...) and its bin coordinates."""
    h = hashlib.sha1(json.dumps(header, sort_keys=True, default=str).encode())
    for k in ("chrom", "start", "end"):
        h.update(np.ascontiguousarray(bins[k]).tobytes())
    return h.hexdigest()


def load_bundle(path):
    """Load a bundle written by build_bundle (path with or without .npz/.json)."""
    npz_path, json_path = _bundle_paths(path)
    with open(json_path) as fh:
        header = json.load(fh)
    if header.get("format_version") != BUNDLE_VERSION:
        raise ValueError("bundle %s has format %s, expected %d"
                         % (path, header.get("format_version"), BUNDLE_VERSION))
    return Bundle(npz_path, header)


def check_reference(bundle, ref_fa):
    """Raise if the FASTA does not match the bundle (canonical contig lengths, md5 of .fai)."""
    fai = _genmap.read_fai(ref_fa + ".fai")
    for c in bundle.chroms:
        name = bundle.header["fasta_names"][c]
        if fai.get(name) != bundle.lengths[c]:
            raise ValueError("reference %s does not match the bundle at %s" % (ref_fa, c))
    return file_md5(ref_fa + ".fai") == bundle.header["fai_md5"]


# --------------------------------------------------------------------------------------------
# truncated class (lazy)
# --------------------------------------------------------------------------------------------

def trunc_stratum(strand_minus, gc_read, R, gc_ctx, acgt_ctx):
    """Truncated-class stratum index from read GC count and context GC/ACGT counts."""
    return (np.asarray(strand_minus, dtype=np.int64) * (N_GC5 * N_GC5)
            + gc5_bin(gc_read, R) * N_GC5 + gc5_bin(gc_ctx, np.maximum(acgt_ctx, 1)))


def context_window(p, R, minus, length):
    """[a, b) of the 250 bp 5'-anchored context window of an R-long read at leftmost p."""
    p = np.asarray(p, dtype=np.int64)
    a = np.where(minus, p + R - CTX, p)
    return np.clip(a, 0, length), np.clip(a + CTX, 0, length)


def _trunc_chrom(bundle, ref_fa, canon, R):
    """(n_levels, N_TRUNC, n_bins_chrom) truncated-class counts for one chromosome."""
    gidx, bstart, bend = bundle.chrom_bins(canon)
    nb, n = len(gidx), int(bundle.lengths[canon])
    out = np.zeros((len(bundle.levels), N_TRUNC * nb), dtype=np.int64)
    if nb == 0:
        return out.reshape(len(bundle.levels), nb, N_TRUNC).transpose(0, 2, 1)
    codes = _load_codes(ref_fa, bundle.header["fasta_names"][canon], n)
    runs = BadRuns(codes)
    bits = bundle.mask_bits(canon, int(k_for_lengths([R], bundle.ks)[0]))
    lev_t = tile_levels(bundle.build, canon, n)
    for cs in range(0, n, CHUNK):
        ce = min(n, cs + CHUNK)
        p = np.arange(cs, ce)
        bidx = _bin_index(p, bstart, bend)
        ok = (bidx >= 0) & _unpack(bits, cs, ce) & (runs.next_bad(p) - p >= R)
        q = p[ok]
        if q.size == 0:
            continue
        lo = max(0, min(cs, cs + R - CTX))
        hi = min(n, ce + max(R, CTX))
        G = np.r_[0, np.cumsum(codes[lo:hi] == 1, dtype=np.int64)]
        A = np.r_[0, np.cumsum(codes[lo:hi] != 2, dtype=np.int64)]
        gr = G[q + R - lo] - G[q - lo]
        keys = []
        for minus in (0, 1):
            a, b = context_window(q, R, bool(minus), n)
            s = trunc_stratum(minus, gr, R, G[b - lo] - G[a - lo], A[b - lo] - A[a - lo])
            keys.append(bidx[ok] * N_TRUNC + s)
        lev = _chunk_levels(lev_t, cs, ce)[ok]
        for k in keys:
            _accumulate(out, k, lev, N_TRUNC * nb, bundle.levels)
    return out.reshape(len(bundle.levels), nb, N_TRUNC).transpose(0, 2, 1)


def compute_truncated_M(bundle, ref_fa, R):
    """(n_levels, N_TRUNC, B) float32 truncated-class M for read length R."""
    M = np.zeros((len(bundle.levels), N_TRUNC, bundle.n_bins), dtype=np.float32)
    for c in bundle.chroms:
        gidx = bundle.chrom_bins(c)[0]
        if len(gidx):
            M[:, :, gidx] = _trunc_chrom(bundle, ref_fa, c, R)
    return M


def _read_trunc_cache(bundle, cpath):
    """Cached truncated M if ``cpath`` holds one for exactly this bundle, else None."""
    if not os.path.exists(cpath):
        return None
    try:
        with np.load(cpath) as z:
            if str(z["bundle_id"]) != bundle.fingerprint:
                return None
            M = z["M"]
    except Exception:  # noqa: BLE001 - corrupt, partial or old-format cache: recompute
        warnings.warn("ignoring unreadable truncated-read cache %s (recomputing)" % cpath)
        return None
    want = (len(bundle.levels), N_TRUNC, bundle.n_bins)
    return M if M.shape == want else None


def _write_trunc_cache(bundle, cpath, M):
    """Write the truncated M cache atomically; warn (do not fail) if impossible."""
    tmp = "%s.%d.tmp.npz" % (cpath, os.getpid())     # unique per process (parallel calls)
    try:
        d = os.path.dirname(cpath)
        if not os.path.isdir(d):
            os.makedirs(d)
        np.savez_compressed(tmp, M=M, fai_md5=np.array(bundle.header["fai_md5"]),
                            bundle_id=np.array(bundle.fingerprint))
        os.replace(tmp, cpath)
    except OSError as exc:
        warnings.warn("cannot write the truncated-read cache %s (%s): it will be recomputed on "
                      "every run; give a writable --cache DIR" % (cpath, exc))
        try:
            os.remove(tmp)
        except OSError:
            pass


def _load_or_compute_trunc(bundle, R, ref_fa, cache_dir):
    """Truncated M from the on-disk cache next to the bundle (or in ``cache_dir``), or computed
    and cached.  The cache is used only if it was made from this very bundle (fingerprint)."""
    base = os.path.basename(bundle.path)[:-4]
    cdir = cache_dir or os.path.dirname(os.path.abspath(bundle.path))
    cpath = os.path.join(cdir, "%s.trunc_R%d.npz" % (base, R))
    M = _read_trunc_cache(bundle, cpath)
    if M is not None:
        return M
    if ref_fa is None:
        ref_fa = bundle.header["ref_fa"]
    M = compute_truncated_M(bundle, ref_fa, R)
    _write_trunc_cache(bundle, cpath, M)
    return M

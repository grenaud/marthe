"""GenMap mappability tracks: readers and a uniform per-contig "unique k-mer start" interface.

Semantics (see notes/genmap.md): GenMap writes, for every 0-based position i of a contig, the
frequency of the K-mer starting at i (both strands, <= E mismatches).  Value 1 means unique.
Positions without a valid K-mer (the last K-1 bases of each contig, N-containing K-mers at E=0)
are 0.  With E >= 1 a K-mer containing <= E N's may still be 1, so callers must mask N runs from
the reference themselves (prepare.py does).

Accepted inputs (one track per K):
  * raw ``-r -fs`` output (``*.freq8``): uint8 per position, contigs concatenated in FASTA order;
    split with the FASTA index.
  * ``-bg`` bedgraph (``*.bedgraph``): ``contig start end value`` 0-based half-open, zero runs
    omitted; value is a frequency (with -fs/-fl) or a mappability 1/freq (default).  Both are
    exactly 1 for unique K-mers.
  * ``-w`` wig (``*.wig``): ``variableStep chrom=C span=S`` blocks, ``pos value`` lines with
    1-based pos; ``fixedStep`` is also accepted.
  * packed npz from work/genmap_test/pack_mask.py (``K{K}_E{E}.mask.npz``): keys ``C__bits``
    (np.packbits, big-endian bit order) and ``C__len`` per contig, plus ``K`` and ``maxfreq``.

K (and E when present) are taken from an explicit ``K=path`` / ``(K, path)`` form, from the npz
``K`` key, or from ``K<digits>`` / ``E<digits>`` in the file or parent directory name.
"""

import os
import re
import warnings
from collections import OrderedDict

import numpy as np

_HEADER_PREFIXES = ("#", "track", "browser")
FORMAT_PREFERENCE = ("npz", "freq8", "bedgraph", "wig")
_EXT = {".freq8": "freq8", ".bedgraph": "bedgraph", ".bg": "bedgraph", ".wig": "wig", ".npz": "npz"}


def read_fai(fai):
    """Return an OrderedDict contig -> length from a .fai file (FASTA order)."""
    out = OrderedDict()
    with open(fai) as fh:
        for line in fh:
            if line.strip():
                f = line.split("\t")
                out[f[0]] = int(f[1])
    return out


def _alias_candidates(name):
    """Name variants tried when a contig is not found verbatim ("chr1" <-> "1", "chrM" <-> "MT")."""
    c = [name]
    if name.startswith("chr"):
        c.append(name[3:])
    else:
        c.append("chr" + name)
    if name in ("MT", "chrM", "M"):
        c += ["MT", "chrM", "M"]
    return c


# --------------------------------------------------------------------------------------------
# individual track readers
# --------------------------------------------------------------------------------------------

class _Track:
    """Base class: one K, one file. Subclasses implement ``unique(contig, start, end)``."""

    fmt = None

    def __init__(self, path, K, E=None):
        self.path, self.K, self.E = path, int(K), E
        self.lengths = OrderedDict()

    def unique(self, contig, start, end):  # pragma: no cover - abstract
        raise NotImplementedError


class Freq8Track(_Track):
    """Raw ``-r -fs`` uint8 output; memory-mapped, split by the FASTA index (FASTA order)."""

    fmt = "freq8"

    def __init__(self, path, K, E, fai_lengths):
        super().__init__(path, K, E)
        self._mm = np.memmap(path, dtype=np.uint8, mode="r")
        self.lengths = OrderedDict(fai_lengths)
        tot = sum(self.lengths.values())
        if tot != self._mm.shape[0]:
            raise ValueError("%s has %d values but the FASTA index sums to %d: wrong .fai or a "
                             "16-bit (-fl) file?" % (path, self._mm.shape[0], tot))
        self._off, o = {}, 0
        for c, L in self.lengths.items():
            self._off[c] = o
            o += L

    def unique(self, contig, start, end):
        o = self._off[contig]
        return np.asarray(self._mm[o + start:o + end]) == 1


class NpzTrack(_Track):
    """Packed bit mask produced by pack_mask.py (1 bit per K-mer start, 1 = freq in [1,maxfreq])."""

    fmt = "npz"

    def __init__(self, path, K=None, E=None):
        self._z = np.load(path)
        files = set(self._z.files)
        if K is None:
            if "K" not in files:
                raise ValueError("%s has no K key; pass it as K=path" % path)
            K = int(self._z["K"])
        elif "K" in files and int(self._z["K"]) != int(K):
            raise ValueError("%s: K in file (%d) != K given (%d)" % (path, int(self._z["K"]), K))
        super().__init__(path, K, E)
        if "maxfreq" in files and int(self._z["maxfreq"]) != 1:
            warnings.warn("%s was packed with maxfreq=%d: bits mean freq<=%d, not unique"
                          % (path, int(self._z["maxfreq"]), int(self._z["maxfreq"])))
        for key in self._z.files:
            if key.endswith("__len"):
                self.lengths[key[:-5]] = int(self._z[key])
        self._bits = {}

    def packed(self, contig):
        """Return the packed uint8 bit array of a contig (cached)."""
        if contig not in self._bits:
            self._bits[contig] = self._z[contig + "__bits"]
        return self._bits[contig]

    def unique(self, contig, start, end):
        bits = self.packed(contig)
        b0, b1 = start >> 3, (end + 7) >> 3
        u = np.unpackbits(bits[b0:b1])
        return u[start - (b0 << 3): end - (b0 << 3)].astype(bool)


class IntervalTrack(_Track):
    """Track stored as sorted, non-overlapping unique intervals per contig (from bedgraph/wig)."""

    def __init__(self, path, K, E, intervals, lengths):
        super().__init__(path, K, E)
        self._iv = intervals          # contig -> (starts int64, ends int64)
        self.lengths = OrderedDict(lengths)

    def unique(self, contig, start, end):
        out = np.zeros(end - start + 1, dtype=np.int32)
        if contig in self._iv:
            s, e = self._iv[contig]
            i0 = np.searchsorted(e, start, side="right")
            i1 = np.searchsorted(s, end, side="left")
            ss = np.clip(s[i0:i1], start, end) - start
            ee = np.clip(e[i0:i1], start, end) - start
            np.add.at(out, ss, 1)
            np.add.at(out, ee, -1)
        return np.cumsum(out[:-1]) > 0


def _finish_intervals(raw):
    """Convert contig -> list of (s, e) into sorted int64 arrays, merging touching runs."""
    out = {}
    for c, lst in raw.items():
        a = np.array(lst, dtype=np.int64).reshape(-1, 2)
        a = a[np.argsort(a[:, 0], kind="stable")]
        s, e = a[:, 0], a[:, 1]
        if len(s) > 1:
            brk = np.flatnonzero(s[1:] > e[:-1]) + 1
            s, e = s[np.r_[0, brk]], np.maximum.reduceat(e, np.r_[0, brk])
        out[c] = (s, e)
    return out


def _is_one(v):
    """True when a bedgraph/wig value string denotes a unique K-mer (1, 1.0, 1.000...)."""
    try:
        return float(v) == 1.0
    except ValueError:
        return False


def read_bedgraph(path, K, E=None, fai_lengths=None):
    """Read a GenMap bedgraph into an IntervalTrack of value==1 runs."""
    raw = OrderedDict()
    with open(path) as fh:
        for line in fh:
            if not line.strip() or line.startswith(_HEADER_PREFIXES):
                continue
            f = line.split()
            if len(f) >= 4 and _is_one(f[3]):
                raw.setdefault(f[0], []).append((int(f[1]), int(f[2])))
    lengths = OrderedDict(fai_lengths or {})
    t = IntervalTrack(path, K, E, _finish_intervals(raw), lengths)
    t.fmt = "bedgraph"
    return t


def read_wig(path, K, E=None, fai_lengths=None):
    """Read a GenMap wig (variableStep or fixedStep) into an IntervalTrack of value==1 runs."""
    raw = OrderedDict()
    chrom, span, step, pos, fixed = None, 1, 1, 0, False
    with open(path) as fh:
        for line in fh:
            if line.startswith(("variableStep", "fixedStep")):
                kv = dict(t.split("=", 1) for t in line.split()[1:])
                chrom, span = kv["chrom"], int(kv.get("span", 1))
                fixed = line.startswith("fixedStep")
                if fixed:
                    pos, step = int(kv["start"]) - 1, int(kv.get("step", 1))
                continue
            if not line.strip() or line.startswith(_HEADER_PREFIXES):
                continue
            f = line.split()
            if fixed:
                if _is_one(f[0]):
                    raw.setdefault(chrom, []).append((pos, pos + span))
                pos += step
            elif _is_one(f[1]):
                p = int(f[0]) - 1
                raw.setdefault(chrom, []).append((p, p + span))
    lengths = OrderedDict(fai_lengths or {})
    sizes = re.sub(r"\.wig$", ".chrom.sizes", path)
    if not lengths and os.path.exists(sizes):
        lengths = read_fai(sizes)
    t = IntervalTrack(path, K, E, _finish_intervals(raw), lengths)
    t.fmt = "wig"
    return t


# --------------------------------------------------------------------------------------------
# discovery of files and K/E
# --------------------------------------------------------------------------------------------

def _fmt_of(path):
    """Return the track format of a file name, or None if it is not a recognised track."""
    p = path.lower()
    if p.endswith(".mask.npz") or p.endswith(".npz"):
        return "npz"
    return _EXT.get(os.path.splitext(p)[1])


def is_track_name(name):
    """True for file names found by directory scans: *.freq8, *.bedgraph, *.bg, *.wig and packed
    *.mask.npz (other .npz files, e.g. marthe bundles cached next to the tracks, are ignored)."""
    f = _fmt_of(name)
    return f is not None and (f != "npz" or name.lower().endswith(".mask.npz"))


def _parse_ke(path):
    """Extract (K, E) from 'K35'/'E1' tokens in the file name or its parent directory."""
    K = E = None
    for part in (os.path.basename(path), os.path.basename(os.path.dirname(os.path.abspath(path)))):
        if K is None:
            m = re.search(r"(?:^|[^A-Za-z0-9])K(\d+)", part) or re.search(r"K(\d+)", part)
            K = int(m.group(1)) if m else None
        if E is None:
            m = re.search(r"(?:^|[^A-Za-z0-9])E(\d+)", part) or re.search(r"_E(\d+)", part)
            E = int(m.group(1)) if m else None
    return K, E


def _expand(spec):
    """Turn one user spec (path, dir, 'K=path', (K, path)) into a list of (K or None, file)."""
    K = None
    if isinstance(spec, (tuple, list)):
        K, spec = int(spec[0]), spec[1]
    elif isinstance(spec, str) and re.match(r"^K?\d+=", spec):
        k, spec = spec.split("=", 1)
        K = int(k.lstrip("K"))
    if os.path.isdir(spec):
        files = sorted(os.path.join(spec, f) for f in os.listdir(spec) if is_track_name(f))
        if not files:
            raise ValueError("no GenMap output (*.freq8, *.bedgraph, *.wig, *.npz) in %s" % spec)
        return [(K, f) for f in files]
    if not os.path.exists(spec):
        raise FileNotFoundError(spec)
    return [(K, spec)]


def open_track(path, K=None, fai_lengths=None):
    """Open a single track file of any supported format."""
    fmt = _fmt_of(path)
    k2, E = _parse_ke(path)
    K = K if K is not None else k2
    if fmt == "npz":
        return NpzTrack(path, K, E)
    if K is None:
        raise ValueError("cannot infer K from %s; pass it as K=path" % path)
    if fmt == "freq8":
        if fai_lengths is None:
            raise ValueError("freq8 input needs the FASTA index")
        return Freq8Track(path, K, E, fai_lengths)
    if fmt == "bedgraph":
        return read_bedgraph(path, K, E, fai_lengths)
    if fmt == "wig":
        return read_wig(path, K, E, fai_lengths)
    raise ValueError("unsupported mappability file: %s" % path)


# --------------------------------------------------------------------------------------------
# public container
# --------------------------------------------------------------------------------------------

class MappabilityTracks:
    """A set of GenMap tracks, one per K.

    Attributes: ``ks`` (sorted list of K), ``es`` (K -> E or None), ``tracks`` (K -> track),
    ``contigs`` (FASTA contig -> length), ``aliases`` (extra name -> contig, e.g. canonical
    names; set by the caller after build detection).
    """

    def __init__(self, tracks, contigs):
        self.tracks = OrderedDict(sorted(tracks.items()))
        self.ks = list(self.tracks)
        self.es = {k: t.E for k, t in self.tracks.items()}
        self.contigs = OrderedDict(contigs)
        self.aliases = {}
        self._detected = False

    def describe(self):
        """List of dicts (K, E, format, path) for the bundle header."""
        return [dict(K=k, E=t.E, format=t.fmt, path=os.path.abspath(t.path))
                for k, t in self.tracks.items()]

    def resolve(self, name):
        """Map a canonical or aliased contig name to the FASTA contig name used by the tracks.

        Tries explicit ``aliases``, chr-prefix variants, then (once) genome.detect_build on the
        FASTA index so that canonical names work for any naming scheme (e.g. T2T GenBank)."""
        if name in self.aliases:
            return self.aliases[name]
        for c in _alias_candidates(name):
            if c in self.contigs:
                return c
        if not self._detected:
            self._detected = True
            try:
                from . import genome
                _, nm = genome.detect_build(dict(self.contigs))
                for contig, canon in nm.items():
                    self.aliases.setdefault(canon, contig)
            except Exception:   # noqa: BLE001 - unknown/partial reference: no canonical aliases
                pass
            if name in self.aliases:
                return self.aliases[name]
        raise KeyError("contig %r not in the mappability tracks / FASTA index" % name)

    def k_for_length(self, L):
        """Largest K <= L, or None if no track is short enough."""
        ks = [k for k in self.ks if k <= L]
        return ks[-1] if ks else None

    def is_unique(self, name, K, start=0, end=None):
        """Bool array: K-mer starting at each position of [start, end) of the contig is unique.

        Positions not covered by the track (e.g. a contig absent from a bedgraph) are False.
        """
        c = self.resolve(name)
        n = self.contigs[c]
        end = n if end is None else min(end, n)
        if start >= end:
            return np.zeros(0, dtype=bool)
        t = self.tracks[int(K)]
        if t.fmt == "npz" and c not in t.lengths:
            return np.zeros(end - start, dtype=bool)
        if t.lengths and c in t.lengths and t.lengths[c] != n:
            raise ValueError("contig %s length %d in %s != %d in the FASTA index"
                             % (c, t.lengths[c], t.path, n))
        return t.unique(c, start, end)


def load_tracks(paths, fai):
    """Open GenMap outputs and return a MappabilityTracks.

    ``paths``: list of files/directories, each optionally as ``K=path`` or ``(K, path)``.
    ``fai``: path to the FASTA index of the indexed reference (or a dict contig -> length).
    When several files give the same K, the preferred format (npz > freq8 > bedgraph > wig) wins.
    """
    contigs = read_fai(fai) if isinstance(fai, str) else OrderedDict(fai)
    if isinstance(paths, str):
        paths = [paths]
    found = {}
    for spec in paths:
        for K, f in _expand(spec):
            t = open_track(f, K, contigs)
            prev = found.get(t.K)
            if prev is not None:
                if prev.E is not None and t.E is not None and prev.E != t.E:
                    raise ValueError("two tracks for K=%d with different E (%s, %s)"
                                     % (t.K, prev.path, t.path))
                if FORMAT_PREFERENCE.index(prev.fmt) <= FORMAT_PREFERENCE.index(t.fmt):
                    continue
            found[t.K] = t
    if not found:
        raise ValueError("no mappability tracks found in %s" % (paths,))
    return MappabilityTracks(found, contigs)

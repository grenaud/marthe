"""Genome builds, cytobands, sex-chromosome masks and region expressions.

All coordinates are 0-based half-open unless stated otherwise; canonical
chromosome names are ``"1".."22", "X", "Y"``.

Shipped data (``code/data``):

* ``builds.tsv``          canonical chromosome lengths per build (from the FASTA .fai files)
* ``contig_aliases.tsv``  alias table (chrN, N, GenBank, RefSeq) used only as a tie-break /
                          sanity check, build detection itself is by length
* ``cytobands/<build>.tsv`` UCSC cytoBand (hg19, hg38, hs1 = T2T-CHM13v2.0 annotation)
* ``sexchrom_masks.tsv``  PAR1, PAR2 and XTR intervals on X and Y
* ``exclude/<build>.tsv``  per-build exclusion table: hypervariable sequence (acrocentric short
                          arms; CHM13 satellite arrays from T2T CenSat) removed from the mappable
                          positions at prepare time, without creating segment breakpoints

Public API
----------
``load_build(name) -> Build``
``detect_build(sq) -> (Build, name_map)``
``resolve_region(build, expr) -> (canon, start, end)``
"""
import os
import re
from collections import OrderedDict

CANON = [str(i) for i in range(1, 23)] + ["X", "Y"]
BUILD_NAMES = ("GRCh37", "GRCh38", "CHM13")

_DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

_BUILD_ALIASES = {
    "grch37": "GRCh37", "hg19": "GRCh37", "hs37d5": "GRCh37", "b37": "GRCh37", "hs37": "GRCh37",
    "grch38": "GRCh38", "hg38": "GRCh38", "b38": "GRCh38",
    "chm13": "CHM13", "t2t": "CHM13", "hs1": "CHM13", "t2t-chm13": "CHM13",
    "chm13v2": "CHM13", "chm13v2.0": "CHM13", "t2t-chm13v2.0": "CHM13",
}


class GenomeError(ValueError):
    """Raised for unknown builds, unmatched headers or unparsable regions."""


# ---------------------------------------------------------------------------
# data classes
# ---------------------------------------------------------------------------
class Build(object):
    """A reference build.

    Attributes
    ----------
    name : "GRCh37" | "GRCh38" | "CHM13"
    lengths : {canon: int}
    fasta_names : {canon: str}  names used in the .fai the lengths were taken from
    cytobands : list of (canon, start, end, band, stain), sorted by chromosome order then start
    masks : list of (canon, start, end, label), label in {"PAR1","PAR2","XTR"}
    arms : {canon: {"p": (start, end), "q": (start, end)}}
    aliases : {alias_name: canon}  (chrN, N, GenBank, RefSeq names of this build)
    exclusions : list of (canon, start, end, class) from ``exclude/<build>.tsv`` (may overlap;
                 empty when the build has no table), see :func:`read_exclusions`
    exclusions_source : dict(path, md5) of the table, or None
    """

    def __init__(self, name, lengths, fasta_names, cytobands, masks, aliases, exclusions=None,
                 exclusions_source=None):
        self.name = name
        self.lengths = lengths
        self.fasta_names = fasta_names
        self.cytobands = cytobands
        self.masks = masks
        self.aliases = aliases
        self.exclusions = list(exclusions or [])
        self.exclusions_source = exclusions_source
        self._by_chrom = {}
        for row in cytobands:
            self._by_chrom.setdefault(row[0], []).append(row)
        self.arms = self._compute_arms()

    def __repr__(self):
        return "Build(%s)" % self.name

    # -- cytoband helpers --------------------------------------------------
    def bands(self, canon):
        """Cytoband rows of one chromosome."""
        return self._by_chrom[canon]

    def centromere(self, canon):
        """(start, end) of the union of the ``acen`` bands of ``canon``."""
        acen = [r for r in self._by_chrom[canon] if r[4] == "acen"]
        if not acen:
            raise GenomeError("no acen band for chromosome %s in %s" % (canon, self.name))
        return (min(r[1] for r in acen), max(r[2] for r in acen))

    def _compute_arms(self):
        arms = {}
        for c in CANON:
            cs, ce = self.centromere(c)
            arms[c] = {"p": (0, cs), "q": (ce, self.lengths[c])}
        return arms

    def arm_of(self, canon, pos):
        """'p', 'q' or 'cen' for a 0-based position."""
        cs, ce = self.centromere(canon)
        if pos < cs:
            return "p"
        return "cen" if pos < ce else "q"

    def mask_intervals(self, canon, labels=None):
        """Mask intervals (start, end, label) on ``canon``, optionally filtered by label."""
        return [(s, e, l) for (c, s, e, l) in self.masks
                if c == canon and (labels is None or l in labels)]


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------
def _read_tsv(path):
    with open(path) as fh:
        for line in fh:
            if not line.strip() or line.startswith("#"):
                continue
            yield line.rstrip("\n").split("\t")


def normalize_build_name(name):
    """Map user spellings (hg19, hs37d5, b37, hg38, t2t, ...) to a canonical build name."""
    key = str(name).strip().lower()
    if key in _BUILD_ALIASES:
        return _BUILD_ALIASES[key]
    raise GenomeError("unknown build %r (expected one of %s or an alias such as hg19/hg38/t2t)"
                      % (name, ", ".join(BUILD_NAMES)))


_CACHE = {}


def load_build(name, data_dir=None):
    """Load (and cache) a :class:`Build` from the shipped data tables."""
    name = normalize_build_name(name)
    d = data_dir or _DATA
    key = (name, d)
    if key in _CACHE:
        return _CACHE[key]
    lengths, fnames = {}, {}
    for f in _read_tsv(os.path.join(d, "builds.tsv")):
        if f[0] == name:
            lengths[f[1]] = int(f[2])
            fnames[f[1]] = f[3]
    if sorted(lengths) != sorted(CANON):
        raise GenomeError("builds.tsv lacks some chromosomes for %s" % name)
    cyto = [(f[0], int(f[1]), int(f[2]), f[3], f[4])
            for f in _read_tsv(os.path.join(d, "cytobands", name + ".tsv"))]
    order = {c: i for i, c in enumerate(CANON)}
    cyto.sort(key=lambda r: (order[r[0]], r[1]))
    masks = [(f[1], int(f[2]), int(f[3]), f[4])
             for f in _read_tsv(os.path.join(d, "sexchrom_masks.tsv")) if f[0] == name]
    masks.sort(key=lambda r: (order[r[0]], r[1]))
    aliases = {f[1]: f[2] for f in _read_tsv(os.path.join(d, "contig_aliases.tsv")) if f[0] == name}
    xpath = os.path.join(d, "exclude", name + ".tsv")
    excl, xsrc = [], None
    if os.path.exists(xpath):
        excl = read_exclusions(xpath, lengths)
        xsrc = exclusion_source(xpath)
    b = Build(name, lengths, fnames, cyto, masks, aliases, excl, xsrc)
    _CACHE[key] = b
    return b


def read_exclusions(path, lengths=None):
    """Read an exclusion table: ``chrom start end class [detail]`` (tab separated, ``#``
    comments, 0-based half-open, canonical or chr-prefixed names).  Returns a list of
    (canon, start, end, class) sorted by chromosome order and start.  Raises GenomeError on
    unknown chromosomes, empty/negative intervals or intervals beyond ``lengths``."""
    order = {c: i for i, c in enumerate(CANON)}
    out = []
    try:
        rows = list(_read_tsv(path))
    except OSError as exc:
        raise GenomeError("cannot read exclusion table %s: %s" % (path, exc))
    for f in rows:
        if len(f) < 4:
            raise GenomeError("exclusion table %s: need chrom, start, end, class in %r" % (path, f))
        c = canon_chrom(f[0])
        try:
            s, e = int(f[1]), int(f[2])
        except ValueError:
            raise GenomeError("exclusion table %s: bad coordinates in %r" % (path, f))
        if c not in order:
            raise GenomeError("exclusion table %s: unknown chromosome %r" % (path, f[0]))
        if s < 0 or e <= s or (lengths is not None and e > int(lengths[c])):
            raise GenomeError("exclusion table %s: invalid interval %s:%d-%d" % (path, c, s, e))
        out.append((c, s, e, f[3]))
    out.sort(key=lambda r: (order[r[0]], r[1], r[2]))
    return out


def exclusion_source(path):
    """dict(path, md5) identifying an exclusion table (path relative to the shipped data
    directory when it lies inside it)."""
    import hashlib
    with open(path, "rb") as fh:
        md5 = hashlib.md5(fh.read()).hexdigest()
    ap = os.path.abspath(path)
    rel = os.path.relpath(ap, _DATA)
    return dict(path=("data/" + rel) if not rel.startswith("..") else ap, md5=md5)


def merge_intervals(intervals):
    """Union of (start, end) intervals as a sorted list of disjoint (start, end)."""
    out = []
    for s, e in sorted((int(s), int(e)) for s, e in intervals):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def all_builds(data_dir=None):
    """The three shipped builds as an ordered dict name -> Build."""
    return OrderedDict((n, load_build(n, data_dir)) for n in BUILD_NAMES)


def centromere_bins(build, chrom, start, end):
    """Boolean numpy array: True for the intervals [start, end) (bins) that lie inside the
    centromere span ``build.centromere(chrom)`` (union of the ``acen`` cytobands) of their
    chromosome.  Bundle segments are cut at the centromere edges, so a bin is either wholly
    inside or wholly outside.  Chromosomes without acen bands, and build objects without a
    ``centromere`` method (test stubs), give False."""
    import numpy as np
    chrom = np.asarray(chrom).astype(str)
    start, end = np.asarray(start), np.asarray(end)
    out = np.zeros(chrom.size, dtype=bool)
    cen = getattr(build, "centromere", None)
    if cen is None:
        return out
    for c in np.unique(chrom):
        try:
            cs, ce = cen(str(c))
        except (GenomeError, KeyError):
            continue
        m = chrom == c
        out[m] = (start[m] >= cs) & (end[m] <= ce)
    return out


# ---------------------------------------------------------------------------
# build detection
# ---------------------------------------------------------------------------
def _length_table(build):
    """{length: canon}; lengths are unique per build (checked at shipping time)."""
    return {l: c for c, l in build.lengths.items()}


def _match_build(build, sq):
    """Try to map the 24 canonical chromosomes of ``build`` onto ``sq`` by length.

    Returns (name_map, missing, ambiguous) where name_map is {contig: canon}.
    """
    by_len = {}
    for contig, length in sq.items():
        by_len.setdefault(int(length), []).append(contig)
    name_map, missing, ambiguous = {}, [], []
    for canon in CANON:
        cands = by_len.get(build.lengths[canon], [])
        if not cands:
            missing.append(canon)
            continue
        if len(cands) > 1:
            # tie-break by name aliases; refuse to guess otherwise
            good = [c for c in cands if build.aliases.get(c) == canon]
            if len(good) != 1:
                ambiguous.append((canon, cands))
                continue
            cands = good
        name_map[cands[0]] = canon
    return name_map, missing, ambiguous


def detect_build(sq, data_dir=None):
    """Identify the build from @SQ lengths, independent of contig naming.

    Parameters
    ----------
    sq : dict contig name -> length (e.g. from a BAM header or a .fai)

    Returns
    -------
    (Build, name_map) with name_map {contig name in the file: canonical name}
    containing exactly the 24 canonical chromosomes (other contigs - alts,
    decoys, unplaced, chrM - are ignored).

    Raises
    ------
    GenomeError if no shipped build matches all 24 canonical lengths, if two
    contigs share a canonical length and cannot be told apart by name, or if a
    contig name contradicts its length (e.g. a contig called chr2 that has the
    length of chr1).
    """
    sq = {str(k): int(v) for k, v in dict(sq).items()}
    if not sq:
        raise GenomeError("empty sequence dictionary: cannot detect the genome build")
    best = None
    for name in BUILD_NAMES:
        b = load_build(name, data_dir)
        name_map, missing, ambiguous = _match_build(b, sq)
        if not missing and not ambiguous:
            _check_names(b, name_map)
            return b, name_map
        score = len(CANON) - len(missing) - len(ambiguous)
        if best is None or score > best[0]:
            best = (score, b, missing, ambiguous)
    score, b, missing, ambiguous = best
    if ambiguous:
        raise GenomeError("%s-like header but ambiguous contigs: %s" % (
            b.name, "; ".join("canonical %s matches %s" % (c, ", ".join(cs)) for c, cs in ambiguous)))
    msg = ("sequence dictionary matches none of the supported builds (%s). Closest: %s with %d/24 "
           "canonical chromosomes matched by length; no contig has the expected length for: %s."
           % (", ".join(BUILD_NAMES), b.name, score,
              ", ".join("%s (%d)" % (c, b.lengths[c]) for c in missing)))
    if b.name == "CHM13" and missing == ["Y"]:
        msg += " T2T-CHM13 v1.x has no chrY; use CHM13v2.0."
    raise GenomeError(msg)


def _check_names(build, name_map):
    """Sanity check: a recognisable contig name must agree with its length."""
    for contig, canon in name_map.items():
        other = build.aliases.get(contig)
        if other is not None and other != canon:
            raise GenomeError("contig %r has the length of chromosome %s (%s) but is named like "
                              "chromosome %s: inconsistent header" % (contig, canon, build.name, other))


# ---------------------------------------------------------------------------
# region expressions
# ---------------------------------------------------------------------------
_CHROM_RE = r"(?:chr)?(?:[1-9]|1[0-9]|2[0-2]|[XxYy])"
_COORD_RE = re.compile(r"^(?P<c>%s):(?P<s>[0-9][0-9,]*)-(?P<e>[0-9][0-9,]*)$" % _CHROM_RE)
_COLON_RE = re.compile(r"^(?P<c>%s):(?P<b>.+)$" % _CHROM_RE)
_COMPACT_RE = re.compile(r"^(?P<c>%s)(?P<b>[pq].*)$" % _CHROM_RE)
_WHOLE_RE = re.compile(r"^(?P<c>%s)$" % _CHROM_RE)
_BAND_RE = re.compile(r"^(?:[pq](?:[0-9]+(?:\.[0-9]+)?)?|[pq]ter|cen)$")


def canon_chrom(text):
    """'chr7' / '7' / 'x' -> '7' / '7' / 'X'."""
    t = text[3:] if text.lower().startswith("chr") else text
    return t.upper() if t.upper() in ("X", "Y") else t


def _band_span(build, canon, tok):
    """(start, end) of one band token (pter, qter, cen, p, q, p15.2, q11 ...)."""
    L = build.lengths[canon]
    if tok == "pter":
        return (0, 0)
    if tok == "qter":
        return (L, L)
    if tok == "cen":
        return build.centromere(canon)
    if tok in ("p", "q"):
        return build.arms[canon][tok]
    rows = [r for r in build.bands(canon) if r[3] == tok or r[3].startswith(tok)]
    # prefix matching is hierarchical: p15 -> p15.1, p15.2 ...; q1 -> q11 ... q1x
    if not rows:
        raise GenomeError("no cytoband %r on chromosome %s of %s" % (tok, canon, build.name))
    return (min(r[1] for r in rows), max(r[2] for r in rows))


def resolve_region(build, expr):
    """Resolve a region expression to ``(canon, start, end)`` (0-based half-open).

    Accepted forms
    --------------
    ``21``, ``chrX``              whole chromosome
    ``5p``, ``22q``, ``Xp``       chromosome arm (arms are delimited by the ``acen`` bands)
    ``7q11.23``, ``17p13.3``      cytoband; a band covers all sub-bands (q11.2 -> q11.21..q11.23)
    ``5:pter-p15.2``              band range, start of the first through end of the second
                                  (``pter``/``qter`` = chromosome ends, ``cen`` = centromere);
                                  ranges may be written in either order
    ``5:p15.2``                   same as ``5p15.2``
    ``1:142600001-147000000``     explicit coordinates, 1-based inclusive in the text
    """
    if isinstance(build, str):
        build = load_build(build)
    text = str(expr).strip()
    if not text:
        raise GenomeError("empty region expression")
    m = _COORD_RE.match(text)
    if m:
        c = canon_chrom(m.group("c"))
        s = int(m.group("s").replace(",", ""))
        e = int(m.group("e").replace(",", ""))
        if s < 1 or e < s:
            raise GenomeError("invalid coordinates in %r (1-based inclusive, start <= end)" % text)
        if e > build.lengths[c]:
            raise GenomeError("region %r extends beyond chromosome %s (%d bp in %s)"
                              % (text, c, build.lengths[c], build.name))
        return (c, s - 1, e)
    m = _WHOLE_RE.match(text)
    if m:
        c = canon_chrom(m.group("c"))
        return (c, 0, build.lengths[c])
    m = _COLON_RE.match(text) or _COMPACT_RE.match(text)
    if not m:
        raise GenomeError("cannot parse region %r" % text)
    c = canon_chrom(m.group("c"))
    return (c,) + _resolve_band_expr(build, c, m.group("b"), text)


def _resolve_band_expr(build, c, bexpr, whole):
    parts = bexpr.split("-")
    if len(parts) > 2 or not all(_BAND_RE.match(p) for p in parts):
        raise GenomeError("cannot parse band expression %r in %r" % (bexpr, whole))
    spans = [_band_span(build, c, p) for p in parts]
    start = min(s for s, _ in spans)
    end = max(e for _, e in spans)
    if end <= start:
        raise GenomeError("region %r is empty" % whole)
    return (start, end)


_SUFFIX_RE = re.compile(r"^(?P<r>.+?)(?P<d>d+|D+)$")


def split_dosage_suffix(token):
    """Split ``'22qDD'`` into ``('22q', +2)`` and ``'5pd'`` into ``('5p', -1)``.

    A token without suffix returns ``(token, 0)``.  Band names never contain the
    letters d/D, so the split is unambiguous (``XD`` -> ``('X', +1)``).
    """
    m = _SUFFIX_RE.match(token)
    if not m:
        return token, 0
    n = len(m.group("d"))
    return m.group("r"), (n if m.group("d")[0] == "D" else -n)

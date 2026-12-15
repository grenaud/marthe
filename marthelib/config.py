"""Karyotype configuration: parser, prior construction, arm scan, dosage matrix.

The grammar is the one of the old karyokan/marthe tool (see notes/oldcode.md
section 2), with the parser rewritten and extended:

    build: GRCh37                       # optional; required for explicit chr:start-end
    autosomes: 1 2 ... 22               # optional (default 1..22)
    sex: X Y                            # optional (default X Y)
    unaffectedfemale: X X 0.5           # sex-chromosome copies + prior
    unaffectedmale: X Y 0.5
    Name: a|M|F <region><suffix> [<region><suffix> ...] <prior>   # comment

* Header lines are recognised by their key, in any order, anywhere before or
  between conditions; comments (``#`` to end of line) and blank lines are
  allowed everywhere (the old parser looped forever on a leading comment and
  kept the comment text instead of stripping it).
* ``a`` = autosomal condition, expanded into ``<name>_m`` and ``<name>_f``;
  ``M``/``F`` = sex-chromosome condition of one sex.
* Suffix = a run of ``d`` (one copy lost per letter) or ``D`` (one copy gained
  per letter): ``d`` = -1, ``D`` = +1, ``DD`` = +2, ``DDD`` = +3.
* Regions are passed to ``genome.resolve_region(build, expr)``: whole
  chromosome (``21``), arm (``5p``), band ranges (``5:pter-p15.2``), single
  bands (``7q11.23``) or explicit 1-based inclusive ``chr:start-end``.
* Priors: the unaffected priors are rescaled to sum to one (P(sex)); an autosomal
  condition of incidence q (per birth) gives ``_m`` prior q*P(male) and ``_f`` prior
  q*P(female); an M/F condition's incidence is per birth OF ITS SEX, so its prior is
  q*P(sex) as well (until 2026-12-15 it was q, as in the old code: twice its share of
  births at P(sex) = 0.5).  Every condition's prior is subtracted from the unaffected
  karyotype of its sex.  Other karyotype prior policies (``marthe.py call --sex-prior`` /
  ``--sex-aneuploidy-scale`` / ``--x-aneuploidy-scale``): recompute_priors.

All coordinates are 0-based half-open; canonical chromosome names are
``"1".."22","X","Y"``.
"""

import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

log = logging.getLogger(__name__)

AUTOSOMES = tuple(str(i) for i in range(1, 23))
SEX_CHROMS = ("X", "Y")
HEADER_KEYS = ("build", "autosomes", "sex", "unaffectedfemale", "unaffectedmale")
UNAFFECTED_NAMES = {"F": "unaffectedfemale", "M": "unaffectedmale"}

# Accepted spellings of each build in the ``build:`` header line.
BUILD_ALIASES = {
    "GRCh37": {"grch37", "hg19", "hs37d5", "b37", "hs37"},
    "GRCh38": {"grch38", "hg38"},
    "CHM13": {"chm13", "t2t", "t2t-chm13", "chm13v2", "chm13v2.0", "hs1"},
}

_EXPLICIT_RE = re.compile(r"^[^:]+:[\d,]+-[\d,]+$")
_SUFFIX_RE = re.compile(r"^(?P<region>.+?)(?P<suffix>d+|D+)$")


class ConfigError(ValueError):
    """Raised for any syntax or semantic error in a karyotype config file."""


@dataclass
class Condition:
    """One karyotype hypothesis.

    ``changes`` are copy-number changes relative to the unaffected karyotype of
    the same sex: tuples (canon, start, end, delta_copies), 0-based half-open.
    ``base_copies`` gives the copies of the sex chromosomes in the unaffected
    karyotype of this sex (from the ``unaffected*`` lines); autosomes have 2.
    """

    name: str
    sex: str
    prior: float
    changes: List[Tuple[str, int, int, int]]
    is_unaffected: bool
    kind: str
    base_copies: Dict[str, int] = field(default_factory=dict)
    # prior construction (see recompute_priors): config class "a" / "M" / "F" (None for the
    # unaffected karyotypes and the arm scan) and the raw incidence: the config's incidence of
    # a condition, the --arm-prior of an arm event, the sex fraction P(sex) of the header for
    # an unaffected karyotype (None: unknown, e.g. a Condition built by hand)
    cls: Optional[str] = None
    incidence: Optional[float] = None

    def __post_init__(self):
        if self.sex not in ("M", "F"):
            raise ValueError("sex must be 'M' or 'F', got %r" % (self.sex,))
        if self.kind not in ("config", "arm"):
            raise ValueError("kind must be 'config' or 'arm', got %r" % (self.kind,))
        if not self.base_copies:
            self.base_copies = default_base_copies(self.sex)


def default_base_copies(sex: str) -> Dict[str, int]:
    """Sex-chromosome copies of the unaffected karyotype: XX or XY."""
    return {"X": 2, "Y": 0} if sex == "F" else {"X": 1, "Y": 1}


# --------------------------------------------------------------------------
# Line-level parsing
# --------------------------------------------------------------------------

def _strip_comment(line: str) -> str:
    """Remove a trailing ``#`` comment and surrounding white space."""
    pos = line.find("#")
    if pos >= 0:
        line = line[:pos]
    return line.strip()


def _canon_chrom(token: str) -> str:
    """Canonical chromosome name from a config token (``chr`` prefix removed)."""
    t = token.strip()
    if t.lower().startswith("chr"):
        t = t[3:]
    if t.upper() in SEX_CHROMS:
        t = t.upper()
    return t


def _sanitize_name(name: str) -> str:
    """Old-code name sanitising: every non-alphanumeric character becomes ``_``."""
    return "".join(c if c.isalnum() else "_" for c in name.strip())


def _parse_prob(text: str, where: str) -> float:
    """Parse a probability in [0, 1]."""
    try:
        p = float(text)
    except ValueError:
        raise ConfigError("%s: last field %r is not a probability" % (where, text))
    if not (0.0 <= p <= 1.0) or p != p:
        raise ConfigError("%s: prior %r is not in [0, 1]" % (where, text))
    return p


def _split_suffix(token: str, where: str) -> Tuple[str, int]:
    """Split ``<region><d..|D..>`` into (region, delta_copies)."""
    m = _SUFFIX_RE.match(token)
    if not m:
        raise ConfigError(
            "%s: region %r must end with d (deletion), D (duplication) or a run "
            "of them (DD = two extra copies)" % (where, token))
    suffix = m.group("suffix")
    if m.group("region")[-1] in "dD":
        raise ConfigError("%s: region %r must end with d (deletion) or D (duplication), "
                          "not a mix of both" % (where, token))
    delta = len(suffix) if suffix[0] == "D" else -len(suffix)
    return m.group("region"), delta


def _is_explicit(region: str) -> bool:
    """True for explicit numeric coordinates ``chr:start-end``."""
    return bool(_EXPLICIT_RE.match(region.strip()))


def _normalise_region_expr(region: str) -> str:
    """Strip a ``chr`` prefix so the resolver sees canonical names."""
    if ":" in region:
        chrom, rest = region.split(":", 1)
        return _canon_chrom(chrom) + ":" + rest
    r = region.strip()
    if r.lower().startswith("chr"):
        r = r[3:]
    return r


def _build_matches(header_build: str, build_name: str) -> bool:
    """Compare a ``build:`` header value with a Build name (alias-aware)."""
    h = header_build.strip().lower()
    if h == build_name.lower():
        return True
    return h in BUILD_ALIASES.get(build_name, set())


# --------------------------------------------------------------------------
# Raw parse (file -> header dict + raw condition records)
# --------------------------------------------------------------------------

@dataclass
class _RawCondition:
    name: str
    cls: str          # "a", "M" or "F"
    regions: List[Tuple[str, int]]
    incidence: float
    lineno: int


def _read_lines(path: str):
    """Yield (lineno, stripped content) for non-empty, comment-free lines."""
    with open(path) as fh:
        for i, raw in enumerate(fh, start=1):
            line = _strip_comment(raw)
            if line:
                yield i, line


def _parse_header(key: str, value: str, header: dict, where: str):
    """Store one header line into ``header``."""
    if key in header:
        raise ConfigError("%s: header %r given twice" % (where, key))
    fields = value.split()
    if key == "build":
        if len(fields) != 1:
            raise ConfigError("%s: 'build:' takes exactly one value" % where)
        header[key] = fields[0]
    elif key in ("autosomes", "sex"):
        if not fields:
            raise ConfigError("%s: %r needs a list of chromosomes" % (where, key))
        header[key] = [_canon_chrom(f) for f in fields]
    else:
        if len(fields) < 2:
            raise ConfigError(
                "%s: %s needs sex chromosomes and a prior, e.g. '%s: X X 0.5'"
                % (where, key, key))
        header[key] = ([_canon_chrom(f) for f in fields[:-1]],
                       _parse_prob(fields[-1], where))


def _parse_condition_line(name_raw: str, value: str, where: str, lineno: int) -> _RawCondition:
    """Parse ``a|M|F region... prior`` of one condition line."""
    fields = value.split()
    if len(fields) < 3:
        raise ConfigError(
            "%s: a condition needs a class (a/M/F), at least one region and a "
            "prior, e.g. 'Down: a 21D 0.001'" % where)
    cls = fields[0]
    if cls.lower() == "a":
        cls = "a"
    elif cls.upper() in ("M", "F"):
        cls = cls.upper()
    else:
        raise ConfigError("%s: class must be a, M or F, found %r" % (where, fields[0]))
    regions = [_split_suffix(tok, where) for tok in fields[1:-1]]
    name = _sanitize_name(name_raw)
    if not name:
        raise ConfigError("%s: empty condition name" % where)
    return _RawCondition(name, cls, regions, _parse_prob(fields[-1], where), lineno)


def read_config(path: str) -> Tuple[dict, List[_RawCondition]]:
    """Read a config file into (header dict, raw conditions) without a build."""
    header: dict = {}
    raws: List[_RawCondition] = []
    for lineno, line in _read_lines(path):
        where = "%s:%d" % (path, lineno)
        if ":" not in line:
            raise ConfigError("%s: no colon found; expected 'name: ...'" % where)
        key, value = line.split(":", 1)
        key = key.strip()
        if key.lower() in HEADER_KEYS:
            _parse_header(key.lower(), value, header, where)
        else:
            raws.append(_parse_condition_line(key, value, where, lineno))
    return header, raws


# --------------------------------------------------------------------------
# Semantic checks, region resolution, priors
# --------------------------------------------------------------------------

def _check_header(header: dict, build, path: str) -> Tuple[List[str], List[str]]:
    """Validate autosome / sex lists against the build and each other."""
    autos = header.get("autosomes", list(AUTOSOMES))
    sexes = header.get("sex", list(SEX_CHROMS))
    for c in list(autos) + list(sexes):
        if c not in build.lengths:
            raise ConfigError("%s: chromosome %r is not in build %s" % (path, c, build.name))
    both = set(autos) & set(sexes)
    if both:
        raise ConfigError("%s: %s defined both as autosome and sex chromosome"
                          % (path, ",".join(sorted(both))))
    for key, default in (("unaffectedfemale", (["X", "X"], 0.5)),
                         ("unaffectedmale", (["X", "Y"], 0.5))):
        chroms, _ = header.setdefault(key, default)
        for c in chroms:
            if c not in sexes:
                raise ConfigError("%s: %s lists %r, which is not a sex chromosome"
                                  % (path, key, c))
    return list(autos), list(sexes)


def _resolve(region: str, delta: int, build, resolver, header: dict, where: str):
    """Resolve one region token to (canon, start, end, delta)."""
    if _is_explicit(region):
        hb = header.get("build")
        if hb is None:
            raise ConfigError(
                "%s: explicit coordinates %r need a 'build:' header line" % (where, region))
        if not _build_matches(hb, build.name):
            raise ConfigError(
                "%s: config coordinates are for build %r but the data are %s"
                % (where, hb, build.name))
    expr = _normalise_region_expr(region)
    try:
        canon, start, end = resolver(build, expr)
    except ConfigError:
        raise
    except Exception as exc:  # resolver errors become config errors with context
        raise ConfigError("%s: cannot resolve region %r: %s" % (where, region, exc))
    if not (0 <= start < end <= build.lengths[canon]):
        raise ConfigError("%s: region %r resolves to an empty or out-of-range "
                          "interval %s:%d-%d" % (where, region, canon, start, end))
    return (canon, int(start), int(end), int(delta))


def _check_chrom_class(raw: _RawCondition, changes, autos, sexes, where):
    """Autosomal conditions touch autosomes only; M/F conditions sex chromosomes only."""
    allowed = autos if raw.cls == "a" else sexes
    what = "an autosome" if raw.cls == "a" else "a sex chromosome"
    for canon, _, _, _ in changes:
        if canon not in allowed:
            raise ConfigError("%s: condition %s (class %s) uses %r, which is not %s"
                              % (where, raw.name, raw.cls, canon, what))


def _check_copies(cond: Condition, where: str):
    """Fail if any position would get a negative copy number."""
    for canon in sorted({c[0] for c in cond.changes}):
        base = cond.base_copies.get(canon, 2)
        ivs = [(s, e, d) for c, s, e, d in cond.changes if c == canon]
        pts = sorted({p for s, e, _ in ivs for p in (s, e)})
        for a, b in zip(pts[:-1], pts[1:]):
            tot = base + sum(d for s, e, d in ivs if s <= a and e >= b)
            if tot < 0:
                raise ConfigError("%s: condition %s gives %d copies on %s:%d-%d"
                                  % (where, cond.name, tot, canon, a, b))


def _sex_fractions(header: dict) -> Dict[str, float]:
    """Unaffected priors rescaled to sum to one (old-code behaviour)."""
    pf = header["unaffectedfemale"][1]
    pm = header["unaffectedmale"][1]
    if pf + pm <= 0:
        raise ConfigError("unaffected priors sum to zero")
    if abs(pf + pm - 1.0) > 1e-12:
        log.warning("unaffected male/female priors do not sum to 1; rescaling")
    return {"F": pf / (pf + pm), "M": pm / (pf + pm)}


def parse_config(path: str, build, resolver=None) -> List[Condition]:
    """Parse a karyotype config into conditions with final priors.

    Returns ``[unaffectedfemale, unaffectedmale, <conditions in file order>]``
    where every autosomal condition ``X`` becomes ``X_m`` then ``X_f``.  The
    priors sum to one.  ``resolver`` defaults to ``genome.resolve_region``.
    """
    if resolver is None:
        from . import genome
        resolver = genome.resolve_region
    header, raws = read_config(path)
    autos, sexes = _check_header(header, build, path)
    frac = _sex_fractions(header)
    base = {s: _base_from_header(header[UNAFFECTED_NAMES[s]][0], sexes) for s in "FM"}

    conds: List[Condition] = []
    for raw in raws:
        where = "%s:%d" % (path, raw.lineno)
        changes = [_resolve(r, d, build, resolver, header, where) for r, d in raw.regions]
        _check_chrom_class(raw, changes, autos, sexes, where)
        if raw.cls == "a":
            for sex, suffix in (("M", "_m"), ("F", "_f")):
                conds.append(Condition(raw.name + suffix, sex, raw.incidence * frac[sex],
                                       list(changes), False, "config", dict(base[sex]),
                                       cls="a", incidence=raw.incidence))
        else:
            # M/F incidences are per birth of that sex: prior = incidence x P(sex)
            conds.append(Condition(raw.name, raw.cls, raw.incidence * frac[raw.cls], list(changes),
                                   False, "config", dict(base[raw.cls]),
                                   cls=raw.cls, incidence=raw.incidence))
        for c in conds[-2 if raw.cls == "a" else -1:]:
            _check_copies(c, where)

    unaff = [Condition(UNAFFECTED_NAMES[s], s, 0.0, [], True, "config", dict(base[s]),
                       incidence=frac[s])
             for s in "FM"]
    all_conds = unaff + conds
    _check_unique_names(all_conds, path)
    _set_unaffected_priors(all_conds, frac)
    return all_conds


def _base_from_header(chroms: Sequence[str], sexes: Sequence[str]) -> Dict[str, int]:
    """Copies of each sex chromosome from an ``unaffected*`` line."""
    return {s: list(chroms).count(s) for s in sexes}


def _check_unique_names(conds: Sequence[Condition], path: str):
    """Condition names (after sanitising and sex split) must be unique."""
    seen = set()
    for c in conds:
        if c.name in seen:
            raise ConfigError("%s: duplicate condition name %r" % (path, c.name))
        seen.add(c.name)


def _set_unaffected_priors(conds: List[Condition], frac: Dict[str, float]):
    """Unaffected prior of each sex = sex fraction minus that sex's conditions."""
    for sex in "FM":
        others = sum(c.prior for c in conds if c.sex == sex and not c.is_unaffected)
        p = frac[sex] - others
        if p <= 0:
            raise ConfigError("condition priors of sex %s sum to %.4g, leaving no "
                              "prior mass for the unaffected karyotype" % (sex, others))
        for c in conds:
            if c.is_unaffected and c.sex == sex:
                c.prior = p


# --------------------------------------------------------------------------
# Karyotype prior policies (marthe.py call --sex-prior / --sex-aneuploidy-scale)
# --------------------------------------------------------------------------

SEX_PRIORS = ("incidence", "equal")


def condition_role(c: Condition) -> str:
    """Prior class of a condition: 'unaffected', 'sexchrom' (config class M/F), 'autosomal'
    (config class a) or 'arm' (arm scan).  Conditions without a recorded class (built by
    hand) are classified by the chromosomes they change."""
    if c.is_unaffected:
        return "unaffected"
    if c.kind == "arm":
        return "arm"
    if c.cls in ("M", "F"):
        return "sexchrom"
    if c.cls == "a":
        return "autosomal"
    chroms = {ch for ch, _, _, _ in c.changes}
    return "sexchrom" if chroms and chroms <= set(SEX_CHROMS) else "autosomal"


def check_sex_prior(policy: str, scale: float, x_scale: float = 1.0):
    """Validate a karyotype prior policy (ConfigError).  ``x_scale`` (--x-aneuploidy-scale):
    finite >= 1; != 1 only with the incidence prior at scale 1 (the two scales are
    alternatives)."""
    if policy not in SEX_PRIORS:
        raise ConfigError("unknown sex prior %r (known: %s)" % (policy, ", ".join(SEX_PRIORS)))
    try:
        s = float(scale)
    except (TypeError, ValueError):
        raise ConfigError("sex-aneuploidy scale %r is not a number" % (scale,))
    if not (np.isfinite(s) and s >= 1.0):
        raise ConfigError("sex-aneuploidy scale must be a finite number >= 1, got %r" % (scale,))
    if policy == "equal" and s != 1.0:
        raise ConfigError("the sex-aneuploidy scale applies to the incidence prior only "
                          "(the equal prior fixes the sex-chromosome karyotype priors)")
    try:
        xs = float(x_scale)
    except (TypeError, ValueError):
        raise ConfigError("X-aneuploidy scale %r is not a number" % (x_scale,))
    if not (np.isfinite(xs) and xs >= 1.0):
        raise ConfigError("X-aneuploidy scale must be a finite number >= 1, got %r" % (x_scale,))
    if xs != 1.0 and (policy != "incidence" or s != 1.0):
        raise ConfigError("the X-aneuploidy scale applies to the incidence prior with a "
                          "sex-aneuploidy scale of 1 only (not with the equal prior or another "
                          "sex-aneuploidy scale)")


def is_default_sex_prior(policy: str, scale: float, x_scale: float = 1.0) -> bool:
    """True for the config's own priors: incidence priors with scale 1 and X-aneuploidy scale 1
    (the legacy default of marthe.py call; its default since 2026-12-13 has X-aneuploidy scale
    10, see marthe.DEFAULT_X_ANEUPLOIDY_SCALE)."""
    return policy == "incidence" and float(scale) == 1.0 and float(x_scale) == 1.0


def is_x_aneuploidy(c: Condition) -> bool:
    """A sex-chromosome condition (config class M/F) that changes the copy number of X and of
    no other chromosome (in the human config: klinefelter, Turner, XXX; not Jacobs (Y) or
    XXYY (X and Y)).  Decided from the condition's copy-number changes, not its name."""
    return condition_role(c) == "sexchrom" and {ch for ch, _, _, _ in c.changes} == {"X"}


def sex_copy_ranges(D: np.ndarray, chrom) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Per karyotype (rows of the dosage matrix D (K, B), dosage = copies / 2) the lowest and
    highest copy number of X and of Y over the bins of that chromosome (``chrom`` (B,)
    canonical names): {"X": (lo, hi), "Y": (lo, hi)} of (K,) integer arrays, -1 without bins."""
    chrom = np.asarray(chrom).astype(str)
    D = np.asarray(D, dtype=float)
    out = {}
    for c in SEX_CHROMS:
        on = chrom == c
        if not on.any():
            out[c] = (np.full(D.shape[0], -1), np.full(D.shape[0], -1))
            continue
        cop = np.rint(2.0 * D[:, on]).astype(np.int64)
        out[c] = (cop.min(axis=1), cop.max(axis=1))
    return out


def has_y(D: np.ndarray, chrom) -> np.ndarray:
    """(K,) bool: the karyotype has a Y chromosome, i.e. at least one copy of Y in some
    chromosome-Y bin of its dosage (sex_copy_ranges)."""
    return sex_copy_ranges(D, chrom)["Y"][1] > 0


def recompute_priors(conds: Sequence[Condition], policy: str = "incidence",
                     scale: float = 1.0, x_scale: float = 1.0,
                     per_sex: bool = True) -> List[Condition]:
    """Copies of ``conds`` with the priors of a karyotype prior policy.

    ``conds``: a parse_config list, optionally followed by the arm scan of add_arm_conditions
    (as Setup.conds); every condition must carry its ``incidence`` (parse_config and
    add_arm_conditions set it).  n = number of sex-chromosome conditions (config class M or
    F), n_sex those of one sex, P0(sex) = the header's sex fraction.

    * ``incidence`` with scale S >= 1: every sex-chromosome condition gets prior
      incidence x S x P0(sex) (its incidence is per birth of its sex); P(sex) = P0(sex).
      S = 1 gives parse_config's priors, bit for bit.
    * ``equal``: the 2 + n sex-chromosome karyotypes (unaffectedfemale, unaffectedmale and
      every M/F condition) get the same total mass m = 1 / (2 + n): each M/F condition has
      prior m and P(sex) = m (1 + n_sex).
    * ``x_scale`` X >= 1 (incidence prior, S = 1 only; --x-aneuploidy-scale): the X
      aneuploidies (is_x_aneuploidy: klinefelter, Turner, XXX) get incidence x X x P0(sex),
      the other sex-chromosome conditions incidence x P0(sex); P(sex) = P0(sex), so the extra
      mass is taken from the unaffected karyotype of the condition's own sex, as with S.
    * ``per_sex`` False: the construction before the 2026-12-15 fix, where a sex-chromosome
      condition got incidence x S (x X) WITHOUT the factor P0(sex), twice its share of births
      at P0 = 0.5.  Only to check inferences made before the fix (rescore.py: the stored log
      prior of older evidence sidecars); ignored by ``equal``.

    Then, exactly as parse_config: an autosomal condition of incidence q gets q x P(sex) and
    the unaffected karyotype of each sex P(sex) minus the priors of that sex's conditions (so
    under ``equal`` it keeps m minus its autosomal conditions); and, when arm conditions
    follow, exactly as add_arm_conditions: P'(sex) = total prior of the sex, every arm event
    gets incidence x P'(sex), subtracted from the unaffected karyotype of its sex.
    ConfigError if an unaffected prior would be <= 0."""
    check_sex_prior(policy, scale, x_scale)
    out = [_copy_condition(c) for c in conds]
    if any(c.incidence is None for c in out):
        raise ConfigError("conditions without an incidence (not made by parse_config): "
                          "cannot recompute their priors")
    kinds = [c.kind == "arm" for c in out]
    n_cfg = kinds.index(True) if any(kinds) else len(out)
    if any(not a for a in kinds[n_cfg:]):
        raise ConfigError("arm conditions must follow the config conditions")
    cfg, arms = out[:n_cfg], out[n_cfg:]
    sexc = [c for c in cfg if condition_role(c) == "sexchrom"]
    if policy == "equal":
        m = 1.0 / (2 + len(sexc))
        frac = {s: m * (1 + sum(1 for c in sexc if c.sex == s)) for s in "FM"}
    else:
        frac = {s: _unaffected_of(cfg, s).incidence for s in "FM"}
    for c in cfg:
        role = condition_role(c)
        if role == "sexchrom":
            # incidence per birth of the condition's sex: x P0(sex) (per_sex False: the
            # pre-fix construction, without it)
            share = frac[c.sex] if per_sex else 1.0
            c.prior = m if policy == "equal" else c.incidence * float(scale) * share
            if float(x_scale) != 1.0 and is_x_aneuploidy(c):
                c.prior = c.incidence * float(x_scale) * share
        elif role == "autosomal":
            c.prior = c.incidence * frac[c.sex]
    _set_unaffected_priors(cfg, frac)
    if arms:
        frac2 = {s: sum(c.prior for c in cfg if c.sex == s) for s in "FM"}
        for c in arms:
            c.prior = c.incidence * frac2[c.sex]
        _set_unaffected_priors(out, frac2)
    return out


# --------------------------------------------------------------------------
# Arm-level scan
# --------------------------------------------------------------------------

def add_arm_conditions(conds: List[Condition], build, prior: float,
                       arm_mappable: Dict[Tuple[str, str], int],
                       min_mappable: int = 5_000_000) -> List[Condition]:
    """Add gain and loss of every autosomal arm with enough mappable sequence.

    Each arm event has incidence ``prior`` and is sex-split like an ``a``
    condition (``_m``/``_f`` at prior*P(sex)); the unaffected priors are reduced
    accordingly.  P(sex) is recovered as the total prior of that sex.
    An arm event is skipped when an existing condition of the same sex has the
    same dosage on the mappable genome, i.e. the same change list, or a
    whole-chromosome change of the same size when the other arm has fewer than
    ``min_mappable`` mappable positions (acrocentric chromosomes: 21q gain is
    Down syndrome).  Returns a new list; the input is not modified.
    """
    out = [_copy_condition(c) for c in conds]
    frac = {s: sum(c.prior for c in out if c.sex == s) for s in "FM"}
    base = {s: _unaffected_of(out, s).base_copies for s in "FM"}
    autos = [c for c in AUTOSOMES if c in build.arms]
    for canon in autos:
        for arm in ("p", "q"):
            if arm_mappable.get((canon, arm), 0) < min_mappable:
                continue
            s, e = build.arms[canon][arm]
            for delta, word in ((1, "gain"), (-1, "loss")):
                change = (canon, int(s), int(e), delta)
                for sex, suffix in (("M", "_m"), ("F", "_f")):
                    if _arm_redundant(out, sex, change, build, arm_mappable, min_mappable):
                        log.info("arm scan: %s%s %s (%s) duplicates a config condition; "
                                 "skipped", canon, arm, word, sex)
                        continue
                    name = "arm_%s%s_%s%s" % (canon, arm, word, suffix)
                    out.append(Condition(name, sex, prior * frac[sex], [change], False,
                                         "arm", dict(base[sex]), incidence=prior))
    _check_unique_names(out, "arm scan")
    _set_unaffected_priors(out, frac)
    return out


def _copy_condition(c: Condition) -> Condition:
    """Shallow-safe copy of a Condition."""
    return Condition(c.name, c.sex, c.prior, list(c.changes), c.is_unaffected, c.kind,
                     dict(c.base_copies), c.cls, c.incidence)


def _unaffected_of(conds: Sequence[Condition], sex: str) -> Condition:
    """The unaffected condition of one sex."""
    for c in conds:
        if c.is_unaffected and c.sex == sex:
            return c
    raise ValueError("no unaffected condition for sex %s" % sex)


def _arm_redundant(conds, sex, change, build, arm_mappable, min_mappable) -> bool:
    """True if an existing condition of ``sex`` already has this arm's dosage."""
    canon, s, e, delta = change
    other = "q" if (s, e) == tuple(build.arms[canon]["p"]) else "p"
    whole = (canon, 0, int(build.lengths[canon]), delta)
    other_tiny = arm_mappable.get((canon, other), 0) < min_mappable
    for c in conds:
        if c.sex != sex or c.is_unaffected:
            continue
        if c.changes == [change] or (other_tiny and c.changes == [whole]):
            return True
    return False


# --------------------------------------------------------------------------
# Breakpoints and dosage
# --------------------------------------------------------------------------

def breakpoints(conds: Sequence[Condition], build) -> Dict[str, List[int]]:
    """Positions where some condition's dosage may change, per canonical chromosome.

    Includes chromosome ends, arm boundaries (centromeres), sex-chromosome mask
    edges and every condition boundary.  Sorted, unique, within [0, length].
    """
    pts: Dict[str, set] = {c: {0, int(n)} for c, n in build.lengths.items()}
    for canon, arms in getattr(build, "arms", {}).items():
        for s, e in arms.values():
            pts[canon].update((int(s), int(e)))
    for canon, s, e, _label in getattr(build, "masks", []):
        pts[canon].update((int(s), int(e)))
    for cond in conds:
        for canon, s, e, _ in cond.changes:
            pts[canon].update((int(s), int(e)))
    return {c: sorted(p for p in v if 0 <= p <= build.lengths[c]) for c, v in pts.items()}


def _baseline(cond: Condition, chrom: np.ndarray) -> np.ndarray:
    """Copy number of every bin in the unaffected karyotype of ``cond.sex``."""
    copies = np.full(chrom.shape[0], 2.0)
    for sc, n in cond.base_copies.items():
        copies[chrom == sc] = n
    for sc in SEX_CHROMS:
        if sc not in cond.base_copies:
            copies[chrom == sc] = default_base_copies(cond.sex)[sc]
    return copies


def dosage_matrix(conds: Sequence[Condition], bins) -> np.ndarray:
    """(K, B) dosage = copies / 2 of every condition in every bin.

    ``bins`` is a mapping with arrays ``chrom`` (canonical names), ``start`` and
    ``end``.  Raises AssertionError when a change covers a bin only partly
    (bins must never straddle a breakpoint; see ``breakpoints``).
    """
    chrom = np.asarray(bins["chrom"]).astype(str)
    start = np.asarray(bins["start"], dtype=np.int64)
    end = np.asarray(bins["end"], dtype=np.int64)
    D = np.empty((len(conds), chrom.shape[0]))
    for k, cond in enumerate(conds):
        copies = _baseline(cond, chrom)
        for canon, cs, ce, delta in cond.changes:
            on = chrom == canon
            overlap = on & (start < ce) & (end > cs)
            inside = on & (start >= cs) & (end <= ce)
            if np.any(overlap & ~inside):
                b = int(np.flatnonzero(overlap & ~inside)[0])
                raise AssertionError(
                    "bin %s:%d-%d straddles a breakpoint of condition %s (%s:%d-%d)"
                    % (chrom[b], start[b], end[b], cond.name, canon, cs, ce))
            copies[inside] += delta
        if np.any(copies < 0):
            raise AssertionError("negative copy number in condition %s" % cond.name)
        D[k] = copies / 2.0
    return D


# --------------------------------------------------------------------------
# Helpers for model.infer
# --------------------------------------------------------------------------

def unaffected_indices(conds: Sequence[Condition]) -> Tuple[int, int]:
    """Indices of (unaffected female, unaffected male) in ``conds``."""
    idx = {c.sex: i for i, c in enumerate(conds) if c.is_unaffected}
    if set(idx) != {"F", "M"}:
        raise ValueError("need exactly one unaffected female and one unaffected male")
    return idx["F"], idx["M"]


def reference_indices(conds: Sequence[Condition]) -> np.ndarray:
    """For each condition, the index of the karyotype it is tested against.

    A condition is compared with the unaffected karyotype of its own sex; an
    unaffected karyotype with the unaffected karyotype of the other sex.
    """
    i_f, i_m = unaffected_indices(conds)
    own = {"F": i_f, "M": i_m}
    other = {"F": i_m, "M": i_f}
    return np.array([other[c.sex] if c.is_unaffected else own[c.sex] for c in conds],
                    dtype=np.int64)


def log_priors(conds: Sequence[Condition]) -> np.ndarray:
    """Natural-log priors (−inf for a zero prior)."""
    p = np.array([c.prior for c in conds], dtype=float)
    with np.errstate(divide="ignore"):
        return np.log(p)

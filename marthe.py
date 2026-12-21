#!/usr/bin/env python3
"""marthe: karyotype inference from (ultra-)low-coverage shotgun BAM/CRAM files.

Subcommands (see README.md):

    marthe.py prepare --ref REF.fa --genmap GENMAP_OUT [--genmap ...] [--out BUNDLE] [-t N]
    marthe.py call    --ref REF.fa (--bundle BUNDLE | --genmap GENMAP_OUT) [options] BAM [BAM ...]
    marthe.py dump    --ref REF.fa (--bundle BUNDLE | --genmap GENMAP_OUT) [options] BAM [BAM ...]
    marthe.py baseline --bundle BUNDLE [-o FILE] [--sex SAMPLE=F|M ...] COUNTS [COUNTS ...]

``prepare`` computes the reference bundle (bins, strata, mappable-position tables M) from the
reference FASTA and GenMap mappability tracks.  ``call`` counts fragments per (stratum, bin) and
returns the posterior of every karyotype of the config.  ``dump`` writes the per-fragment table
used by the benchmark harness.  ``baseline`` learns the per-bin baseline correction of a bundle
from saved counts (``call --save-counts``) of euploid libraries.
"""

import os
import stat
import sys


def _closed_fds(n=256):
    """The descriptors < n that are not open."""
    out = []
    for fd in range(n):
        try:
            os.fstat(fd)
        except OSError:
            out.append(fd)
    return out


# descriptors not inherited from the caller (e.g. stdin closed with '<&-', or /dev/fd/3 without
# '3<file') may be taken by the imports below (/dev/urandom is kept open): remember them so
# that '-' or /dev/fd/N naming such a descriptor is refused instead of read or written
_CLOSED_AT_START = _closed_fds()

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import multiprocessing  # noqa: E402  (it opens /dev/urandom)
import time  # noqa: E402
import warnings  # noqa: E402
from collections import OrderedDict  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

from marthelib import baseline as baseline_mod  # noqa: E402
from marthelib import config, fragments, genmap, genome, model, output, prepare  # noqa: E402
from marthelib import screen as screen_mod  # noqa: E402
from marthelib import streams  # noqa: E402

streams.note_taken(_CLOSED_AT_START)

__version__ = "2.0.1"
DEFAULT_CONFIG = os.path.join(HERE, "data", "homo_sapiens.cfg")
GENMAP_BIN = "/home/ctools/GenMap-v1.3.0/genmap"

GENMAP_HELP = """\
marthe needs GenMap mappability tracks computed on the exact reference FASTA
({ref}), including every decoy/alt contig the reads were aligned against.
Make them once (the index is reused for every K; E=1 tolerates one damage/sequencing mismatch):

  G=genmap   # GenMap >= 1.3, e.g. {genmap_bin}
  $G index --version-check 0 -F {ref} -I GENMAP_INDEX
  for K in 35 50 75 100; do
    $G map --version-check 0 -I GENMAP_INDEX -O GENMAP_OUT/K${{K}}_E1 -K $K -E 1 -r -fs -T {threads}
  done

then either build the bundle once
  marthe.py prepare --ref {ref} --genmap GENMAP_OUT -t {threads}
or let 'call' build and cache it on first use
  marthe.py call --ref {ref} --genmap GENMAP_OUT sample.bam

Notes: always pass --version-check 0 (GenMap otherwise contacts the network and may hang);
the human-genome index needs ~32 GB RAM and ~10 GB disk (30-50 min); each map run needs
~15 GB RAM (E=1, K=35: ~1 h at -T 6).  Only '-r -fs' raw output (*.freq8) is practical for whole
genomes; bedgraph/wig and packed *.mask.npz files are also accepted.  The smallest K is the
minimum usable fragment length."""


class UserError(Exception):
    """An error caused by the user's inputs; printed without a traceback (exit code 2)."""


# ------------------------------------------------------------------------------------------------
# logging
# ------------------------------------------------------------------------------------------------

_QUIET = [False]
_T0 = time.time()


def log(msg):
    """Progress message on stderr (suppressed by --quiet)."""
    if not _QUIET[0]:
        sys.stderr.write("[marthe %6.1fs] %s\n" % (time.time() - _T0, msg))
        sys.stderr.flush()


def warn(msg):
    """Warning on stderr (always shown)."""
    sys.stderr.write("[marthe] WARNING: %s\n" % msg)
    sys.stderr.flush()


def check_writable_prefix(prefix, what="-o/--out"):
    """Create the directory of an output prefix and test-write a file there, before any long
    computation; UserError if impossible or if the prefix ends with a path separator (which
    would write hidden files such as DIR/.summary.tsv)."""
    if not prefix or prefix.endswith((os.sep, "/")) or os.path.basename(prefix) in (".", ".."):
        raise UserError("%s %r must be a file prefix (e.g. results/run1), not a directory"
                        % (what, prefix))
    check_writable_dir(os.path.dirname(os.path.abspath(prefix)), what)


def check_writable_dir(d, what):
    """Create directory ``d`` if needed and check that a file can be written in it."""
    try:
        if not os.path.isdir(d):
            os.makedirs(d)
        probe = os.path.join(d, ".marthe_write_test.%d" % os.getpid())
        with open(probe, "w"):
            pass
        os.remove(probe)
    except OSError as exc:
        raise UserError("%s: cannot write into %s (%s)" % (what, d, exc.strerror or exc))


# ------------------------------------------------------------------------------------------------
# reference, build and mappability inputs
# ------------------------------------------------------------------------------------------------

def check_ref(ref):
    """Return the reference's .fai contents (contig -> length); friendly errors if missing."""
    if not ref:
        raise UserError("--ref is required: the reference FASTA the reads were aligned to")
    if not os.path.exists(ref):
        raise UserError("reference FASTA not found: %s" % ref)
    if not os.path.exists(ref + ".fai"):
        raise UserError("reference index %s.fai not found: run 'samtools faidx %s'" % (ref, ref))
    return genmap.read_fai(ref + ".fai")


def detect_partial(sq):
    """Best partial match of a sequence dictionary to a shipped build (testing only).

    Returns (Build, name_map) restricted to the canonical chromosomes found by length."""
    best = None
    for b in genome.all_builds().values():
        name_map, missing, ambiguous = genome._match_build(b, sq)
        if ambiguous:
            continue
        if name_map and (best is None or len(name_map) > len(best[1])):
            best = (b, name_map)
    if best is None:
        raise UserError("no canonical chromosome of any supported build (%s) found by length"
                        % ", ".join(genome.BUILD_NAMES))
    return best


def detect(sq, what, allow_partial=False):
    """genome.detect_build with friendly errors; ``allow_partial`` accepts chromosome subsets."""
    try:
        return genome.detect_build(sq)
    except genome.GenomeError as exc:
        if not allow_partial:
            raise UserError("%s: %s" % (what, exc))
    return detect_partial(sq)


def _has_tracks(path):
    """True if a directory directly contains GenMap output files."""
    return any(genmap.is_track_name(f) for f in os.listdir(path))


def expand_genmap(specs, ref, threads=1):
    """Expand --genmap arguments: a directory without track files directly inside is searched one
    level deep (GENMAP_OUT/K35_E1/...).  Missing inputs raise a UserError with the GenMap recipe."""
    if not specs:
        raise UserError("no mappability track given (--genmap or --bundle).\n\n"
                        + GENMAP_HELP.format(ref=ref, threads=threads, genmap_bin=GENMAP_BIN))
    out = []
    for spec in specs:
        k, path = (spec.split("=", 1) if "=" in spec and not os.path.exists(spec) else (None, spec))
        if not os.path.exists(path):
            raise UserError("mappability input not found: %s\n\n%s" % (path, GENMAP_HELP.format(
                ref=ref, threads=threads, genmap_bin=GENMAP_BIN)))
        if os.path.isdir(path) and not _has_tracks(path):
            subs = sorted(os.path.join(path, d) for d in os.listdir(path)
                          if os.path.isdir(os.path.join(path, d))
                          and _has_tracks(os.path.join(path, d)))
            if not subs:
                raise UserError("no GenMap output (*.freq8, *.bedgraph, *.wig, *.mask.npz) in %s"
                                "\n\n%s" % (path, GENMAP_HELP.format(ref=ref, threads=threads,
                                                                    genmap_bin=GENMAP_BIN)))
            out += subs
        else:
            out.append(spec)
    return out


def load_tracks(specs, ref):
    """Open the mappability tracks for ``ref`` with friendly errors."""
    try:
        tracks = genmap.load_tracks(specs, ref + ".fai")
    except (ValueError, FileNotFoundError) as exc:
        raise UserError("cannot use the mappability tracks: %s\n(the tracks must be computed by "
                        "GenMap on this exact FASTA, %s)" % (exc, ref))
    log("mappability tracks: %s" % ", ".join("K=%d E=%s %s" % (d["K"], d["E"], d["format"])
                                             for d in tracks.describe()))
    return tracks


def load_conditions(path, build):
    """Parse the karyotype config with friendly errors."""
    try:
        return config.parse_config(path, build)
    except (config.ConfigError, genome.GenomeError) as exc:
        raise UserError("config %s: %s" % (path, exc))
    except OSError as exc:
        raise UserError("cannot read config %s: %s" % (path, exc))


# ------------------------------------------------------------------------------------------------
# bundle: prepare, cache, load
# ------------------------------------------------------------------------------------------------

def bundle_key(ref, tracks, build, conds, binsize, max_len, chroms, excl=None):
    """Hash of everything a bundle depends on (reference index, track files, config breakpoints,
    bin size, maximum length, chromosomes, exclusion table, bundle format)."""
    tr = []
    for d in tracks.describe():
        st = os.stat(d["path"])
        tr.append([d["K"], d["E"], d["path"], st.st_size, int(st.st_mtime)])
    payload = dict(v=prepare.BUNDLE_VERSION, fai=prepare.file_md5(ref + ".fai"), tracks=tr,
                   build=build.name, binsize=int(binsize), max_len=int(max_len),
                   chroms=sorted(chroms), bps=config.breakpoints(conds, build))
    _, entry = prepare.exclusion_plan(build, sorted(chroms), **(excl or {}))
    if entry is not None:          # builds without an exclusion table keep their old keys
        payload["exclusions"] = [entry["enabled"], (entry.get("source") or {}).get("md5"),
                                 entry.get("intervals")]
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]


def cache_dir_for(specs, cache):
    """Directory for cached bundles: --cache, else the common directory of the --genmap inputs."""
    if cache:
        return cache
    dirs = [os.path.abspath(s.split("=", 1)[1] if ("=" in s and not os.path.exists(s)) else s)
            for s in specs]
    dirs = [d if os.path.isdir(d) else os.path.dirname(d) for d in dirs]
    return os.path.commonpath(dirs)


def exclusion_args(args, build):
    """build_bundle keywords for --no-exclude / --exclude-table."""
    path = getattr(args, "exclude_table", None)
    if getattr(args, "no_exclude", False):
        if path:
            raise UserError("--no-exclude and --exclude-table are mutually exclusive")
        return dict(exclude=False)
    if not path:
        return {}
    try:
        rows = genome.read_exclusions(path, build.lengths)
        return dict(exclusions=rows, exclusions_source=genome.exclusion_source(path))
    except genome.GenomeError as exc:
        raise UserError(str(exc))


def make_bundle(ref, tracks, build, name_map, conds, out, threads, binsize, max_len, excl=None):
    """Run prepare.build_bundle for the canonical chromosomes in ``name_map``."""
    chroms = [c for c in genome.CANON if c in set(name_map.values())]
    log("preparing bundle %s (%s, %d chromosomes, %d thread(s)); a human genome takes ~1.5 h on "
        "one thread" % (out, build.name, len(chroms), threads))
    check_writable_dir(os.path.dirname(os.path.abspath(out)),
                       "bundle %s (give --out for prepare or --cache for call)" % out)
    return prepare.build_bundle(ref, tracks, build, conds, out, threads=threads, binsize=binsize,
                                chroms=chroms, name_map=name_map, max_len=max_len, log=log,
                                **(excl or {}))


def bundle_from_genmap(args, ref, fai, conds_fn):
    """Bundle for ``call --genmap``: load it from the cache or build and cache it."""
    specs = expand_genmap(args.genmap, ref, args.threads)
    tracks = load_tracks(specs, ref)
    build, name_map = detect(fai, "reference %s" % ref, args.allow_partial)
    conds = conds_fn(build)
    binsize, max_len = int(args.binsize), int(args.maxlen or 1000)
    excl = exclusion_args(args, build)
    key = bundle_key(ref, tracks, build, conds, binsize, max_len, set(name_map.values()), excl)
    base = os.path.join(cache_dir_for(args.genmap, args.cache), "marthe_bundle.%s.%s" % (build.name, key))
    if os.path.exists(base + ".npz") and os.path.exists(base + ".json"):
        log("using cached bundle %s" % base)
        return prepare.load_bundle(base), build
    return make_bundle(ref, tracks, build, name_map, conds, base, args.threads, binsize,
                       max_len, excl), build


def get_bundle(args, conds_fn):
    """(Bundle, Build, ref) for call/dump from --bundle or --genmap."""
    if args.bundle:
        npz, js = prepare._bundle_paths(args.bundle)
        if not (os.path.exists(npz) and os.path.exists(js)):
            raise UserError("bundle not found: %s(.npz/.json)" % args.bundle)
        bundle = prepare.load_bundle(args.bundle)
        ref = args.ref or bundle.header.get("ref_fa")
        check_ref(ref)
        return bundle, genome.load_build(bundle.build), ref
    ref = args.ref
    fai = check_ref(ref)
    bundle, build = bundle_from_genmap(args, ref, fai, conds_fn)
    return bundle, build, ref


# ------------------------------------------------------------------------------------------------
# model setup
# ------------------------------------------------------------------------------------------------

class Setup(object):
    """Karyotypes and their model arrays for one bundle."""

    def __init__(self, conds, D, bins, grids, keep=None):
        self.conds = conds
        self.D = D
        self.bins = bins                # the bins the model uses (bundle bins, or a subset)
        self.keep = keep                # their indices in the bundle (None: all bundle bins)
        self.log_prior = config.log_priors(conds)
        i_f, i_m = config.unaffected_indices(conds)
        self.unaff = {"F": i_f, "M": i_m}
        self.partner_D = D[[i_f, i_m]]
        self.is_Y = np.asarray(bins["chrom"]).astype(str) == "Y"
        self.ref_index = config.reference_indices(conds)
        self.is_unaff = np.array([c.is_unaffected for c in conds])
        self.testable = output.testable(D, self.ref_index)
        self.grids = grids
        self.regions = None             # per-bin region (segment) labels: region dispersion
        self.region_var = None          # baseline omega_r^2 (R,)
        self.log_b = None               # baseline log b (B,)
        self.baseline_path = None
        self.screen = None              # aberrant-bin/region screen options (dict) or None
        self.screen_labels = model.full_regions(np.asarray(bins["segment"]))  # (B,) its regions
        self.screen_region_names = None     # names of the screen regions / bins (outputs)
        self.screen_bin_names = None
        self.epsY_prior_k = None        # (K, Y) per-karyotype epsY prior weights (--epsY-prior-noY)
        self.rule_out = None            # karyotypes of the rule-out of euploid calls (--rule-out;
                                        # None: output.RULE_OUT_DEFAULT)


# sigma_c is a variance across regions: with fewer autosomal regions (partial genomes) it
# is not identifiable and a single trisomic region would be absorbed by it
MIN_DISPERSION_REGIONS = 20


def autosomal_regions(bins):
    """Number of distinct segments holding autosomal bins."""
    auto = screen_mod.autosomal_mask(bins["chrom"])          # not X, Y or M/MT
    return int(np.unique(np.asarray(bins["segment"])[auto]).size)


def subset_bins(bins, keep):
    """Bins table restricted to the bundle bin indices ``keep`` (None: unchanged)."""
    if keep is None:
        return bins
    return {k: np.asarray(v)[keep] for k, v in bins.items()}


def model_bin_set(bundle, build, args):
    """Index array of the bundle bins the model uses, or None for all of them.

    By default the bins inside the centromere (``acen`` band) span of each chromosome are left
    out: their coverage depends on the centromere model of the reference and on the reads'
    origin (alpha satellite), not on copy number, and they are the most variable bins of real
    libraries.  ``--keep-centromeres`` keeps them.  The subset is applied at load time (counts,
    M, bins table, segments, baseline), so bundles and counts caches need no rebuild."""
    if getattr(args, "keep_centromeres", False):
        return None
    b = bundle.bins
    cen = genome.centromere_bins(build, b["chrom"], b["start"], b["end"])
    if not cen.any():
        return None
    return np.flatnonzero(~cen)


# Default karyotype / epsY prior policy of 'call': the policy SX10_wnoY1,1,0.3,0 chosen by the
# pre-registered re-scoring of the full_v1 benchmark (work/bench/results/full_v1_evid/rescore:
# +9.0 pp aneuploid accuracy at <= 1e5 reads, every safety clause passed): the X aneuploidies
# (klinefelter, Turner, XXX) at 10 x incidence and epsY weights 1,1,0.3,0 for the karyotypes
# without a Y.  --x-aneuploidy-scale has no fixed default: None resolves to
# DEFAULT_X_ANEUPLOIDY_SCALE with the incidence prior at --sex-aneuploidy-scale 1 (the only
# combination it applies to) and to 1 otherwise.  LEGACY_PRIOR_ARGS give the earlier default
# POLICY (the config's incidences with X-aneuploidy scale 1, equal epsY weights for every
# karyotype) with the corrected per-sex scaling of 2026-12-15 (an M/F condition's incidence is
# per birth of its sex: prior incidence x P(sex); before, its prior was the incidence itself),
# so they reproduce earlier outputs bit for bit only for configs without M/F conditions.
DEFAULT_X_ANEUPLOIDY_SCALE = 10.0
DEFAULT_EPSY_PRIOR_NOY = (1.0, 1.0, 0.3, 0.0)
LEGACY_PRIOR_ARGS = ("--x-aneuploidy-scale", "1", "--epsY-prior-noY", "1,1,1,1")


def prior_options(args):
    """(sex prior policy, sex-aneuploidy scale, epsY prior weights or None) of the call options
    (defaults for an ``args`` without them); UserError if invalid."""
    policy = getattr(args, "sex_prior", None) or "incidence"
    scale = getattr(args, "sex_aneuploidy_scale", None)
    scale = 1.0 if scale is None else scale
    try:
        config.check_sex_prior(policy, scale)
    except config.ConfigError as exc:
        raise UserError("--sex-prior / --sex-aneuploidy-scale: %s" % exc)
    w = getattr(args, "epsY_prior", None)
    if w is not None:
        w = [float(x) for x in w]
        n = len(model.DEFAULT_GRIDS["epsY"])
        if len(w) != n or not all(math.isfinite(x) and x >= 0 for x in w) or sum(w) <= 0:
            raise UserError("--epsY-prior needs %d finite weights >= 0, not all 0 (one per epsY "
                            "grid value %s), got %s" % (n, ",".join("%g" % y for y in
                                                                    model.DEFAULT_GRIDS["epsY"]),
                                                       ",".join("%g" % x for x in w)))
    x_prior_options(args)
    return policy, float(scale), w


def default_x_aneuploidy_scale(policy, scale):
    """The --x-aneuploidy-scale a call without that option uses: DEFAULT_X_ANEUPLOIDY_SCALE
    with --sex-prior incidence at --sex-aneuploidy-scale 1, else 1 (the X-aneuploidy scale
    applies to that combination only)."""
    return DEFAULT_X_ANEUPLOIDY_SCALE if (policy == "incidence" and float(scale) == 1.0) \
        else 1.0


def x_prior_options(args):
    """(X-aneuploidy scale, epsY prior weights of the karyotypes without a Y) of the call
    options --x-aneuploidy-scale / --epsY-prior-noY; UserError if invalid.  Unset (None, or an
    ``args`` without them): the scale is default_x_aneuploidy_scale of the sex prior policy and
    the weights are DEFAULT_EPSY_PRIOR_NOY (see noY_weights_explicit)."""
    policy = getattr(args, "sex_prior", None) or "incidence"
    scale = getattr(args, "sex_aneuploidy_scale", None)
    scale = 1.0 if scale is None else scale
    xs = getattr(args, "x_aneuploidy_scale", None)
    if xs is None:
        try:
            xs = default_x_aneuploidy_scale(policy, scale)
        except (TypeError, ValueError):
            xs = 1.0                    # invalid scale: check_sex_prior reports it
    try:
        config.check_sex_prior(policy, scale, xs)
    except config.ConfigError as exc:
        raise UserError("--x-aneuploidy-scale: %s" % exc)
    w = getattr(args, "epsY_prior_noY", None)
    if w is None:
        return float(xs), [float(x) for x in DEFAULT_EPSY_PRIOR_NOY]
    w = [float(x) for x in w]
    n = len(model.DEFAULT_GRIDS["epsY"])
    if len(w) != n or not all(math.isfinite(x) and x >= 0 for x in w) or sum(w) <= 0:
        raise UserError("--epsY-prior-noY needs %d finite weights >= 0, not all 0 (one per "
                        "epsY grid value %s), got %s"
                        % (n, ",".join("%g" % y for y in model.DEFAULT_GRIDS["epsY"]),
                           ",".join("%g" % x for x in w)))
    return float(xs), w


def noY_weights_explicit(args):
    """True if --epsY-prior-noY was given (not its default DEFAULT_EPSY_PRIOR_NOY)."""
    return getattr(args, "epsY_prior_noY", None) is not None


def setup_model(bundle, build, conds, args):
    """Add the arm scan, compute the dosage matrix and the model arrays.

    Karyotype priors other than the config's own incidences (--sex-prior /
    --sex-aneuploidy-scale / --x-aneuploidy-scale, whose default 10 makes the default prior
    one of them) are applied to the config conditions before the arm scan
    (config.recompute_priors); --epsY-prior sets the prior weights of the epsY grid.
    --x-aneuploidy-scale scales the X aneuploidies only (config.recompute_priors x_scale);
    --epsY-prior-noY (default DEFAULT_EPSY_PRIOR_NOY) sets the epsY prior weights of the
    karyotypes without a Y chromosome (no Y copy in their dosage; Setup.epsY_prior_k, the
    others keep --epsY-prior).  noY weights equal to the others (normalised; e.g. the legacy
    --epsY-prior-noY 1,1,1,1 with the default --epsY-prior) leave Setup.epsY_prior_k None:
    the single-weights inference, bit for bit.  Without chromosome-Y bins the default noY
    weights are not applied (an explicit --epsY-prior-noY that differs is a UserError)."""
    policy, scale, epsY_w = prior_options(args)
    x_scale, noY_w = x_prior_options(args)
    if not config.is_default_sex_prior(policy, scale, x_scale):
        try:
            if x_scale == 1.0:
                conds = config.recompute_priors(conds, policy, scale)
            else:
                conds = config.recompute_priors(conds, policy, scale, x_scale)
        except config.ConfigError as exc:
            hint = ""
            if x_scale != 1.0 and getattr(args, "x_aneuploidy_scale", None) is None:
                hint = (" (%g is the default X-aneuploidy scale; --x-aneuploidy-scale 1 keeps "
                        "the config's incidences)" % x_scale)
            raise UserError("--sex-prior %s --sex-aneuploidy-scale %g%s: %s%s"
                            % (policy, scale, "" if x_scale == 1.0 else
                               " --x-aneuploidy-scale %g" % x_scale, exc, hint))
        if x_scale != 1.0:
            log("karyotype prior: X aneuploidies (%s) at %g x incidence"
                % (", ".join(c.name for c in conds if config.is_x_aneuploidy(c)), x_scale))
        else:
            log("karyotype prior: %s" % ("equal sex-chromosome karyotypes" if policy == "equal"
                                         else "sex-chromosome aneuploidies at %g x incidence"
                                         % scale))
        for sx in ("F", "M"):
            un = [c for c in conds if c.sex == sx and c.is_unaffected]
            top = max((c for c in conds if c.sex == sx and not c.is_unaffected),
                      key=lambda c: c.prior, default=None)
            if un and top is not None and top.prior > un[0].prior:
                warn("karyotype prior: %s (%.3g) is below the prior of %s (%.3g): the euploid "
                     "karyotype is no longer the most probable one of its sex a priori"
                     % (un[0].name, un[0].prior, top.name, top.prior))
    keep = model_bin_set(bundle, build, args)
    bins = subset_bins(bundle.bins, keep)
    if keep is not None:
        log("%d bin(s) inside centromere (acen) bands left out (--keep-centromeres keeps them)"
            % (bundle.n_bins - keep.size))
    if not args.no_arms and not 0.0 < args.arm_prior < 1.0:
        raise UserError("--arm-prior must be in (0, 1) (use --no-arms to switch the arm scan off)")
    if not args.no_arms:
        try:
            conds = config.add_arm_conditions(conds, build, args.arm_prior, bundle.arm_mappable)
        except (config.ConfigError, genome.GenomeError) as exc:
            raise UserError("--arm-prior %g: %s (use a smaller --arm-prior or --no-arms)"
                            % (args.arm_prior, exc))
    try:
        D = config.dosage_matrix(conds, bins)
    except AssertionError as exc:
        raise UserError("the bundle's bins do not respect the breakpoints of the config (%s).\n"
                        "The bundle was prepared with another config: run 'marthe.py prepare "
                        "--config %s ...' or use 'call --genmap' (bundles are cached per config)"
                        % (exc, args.config))
    dispersion = not getattr(args, "no_dispersion", False)
    n_auto = autosomal_regions(bins)
    few_regions = n_auto < MIN_DISPERSION_REGIONS
    if dispersion and few_regions:
        warn("only %d autosomal segments with bins: the region dispersion sigma_c cannot be "
             "estimated and is switched off (as --no-dispersion)" % n_auto)
        dispersion = False
    grids = dict(model.DISPERSION_GRIDS) if dispersion else None
    if args.contamination is not None:
        if not 0.0 <= args.contamination < 1.0:
            raise UserError("--contamination must be in [0, 1)")
        grids = dict(grids or {})
        grids["c"] = [float(args.contamination)]
    if epsY_w is not None:
        grids = dict(grids or {})
        grids["epsY_prior"] = list(epsY_w)
        log("epsY prior weights %s on the grid %s" % (
            ",".join("%g" % x for x in epsY_w),
            ",".join("%g" % y for y in model.DEFAULT_GRIDS["epsY"])))
    s = Setup(conds, D, bins, grids, keep)
    wy = [float(x) for x in epsY_w] if epsY_w is not None else \
        [1.0] * len(model.DEFAULT_GRIDS["epsY"])
    grid_y = model.DEFAULT_GRIDS["epsY"]
    if np.array_equal(model._norm_log_weights(grid_y, noY_w),
                      model._norm_log_weights(grid_y, wy)):
        noY_w = None                    # same weights for every karyotype
    elif np.all(config.sex_copy_ranges(D, bins["chrom"])["Y"][1] < 0):
        if noY_weights_explicit(args):
            raise UserError("--epsY-prior-noY: this bundle has no chromosome-Y bins, so the "
                            "karyotypes with a Y chromosome cannot be told apart")
        log("no chromosome-Y bins: the default epsY weights of the karyotypes without a Y "
            "(--epsY-prior-noY %s) are not applied" % ",".join("%g" % x for x in noY_w))
        noY_w = None
    if noY_w is not None:
        hy = config.has_y(D, bins["chrom"])
        s.epsY_prior_k = np.array([wy if h else noY_w for h in hy], dtype=float)
        log("epsY prior weights %s for the %d karyotypes without a Y chromosome, %s for the %d "
            "with one" % (",".join("%g" % x for x in noY_w), int((~hy).sum()),
                          ",".join("%g" % x for x in wy), int(hy.sum())))
    bl = find_baseline(args, bundle, keep)
    if bl is not None:
        s.log_b, s.region_var, s.baseline_path = bl["log_b"], bl["omega2"], bl["path"]
        log("baseline correction %s (learned from %d libraries)"
            % (bl["path"], len(bl["meta"].get("libraries", []))))
    if dispersion or (bl is not None and not few_regions):
        s.regions = np.asarray(bins["segment"])
    s.screen = screen_options(args, bins, grids, n_auto)
    if s.screen is not None:
        s.screen_region_names = output.region_names(bins, s.screen_labels)
        s.screen_bin_names = output.bin_names(bins)
    s.rule_out = rule_out_indices(conds, args)
    bad = [c.name for c, t in zip(conds, s.testable) if not t]
    if bad:
        log("%d karyotype(s) change no bin of this bundle and are not testable: %s"
            % (len(bad), ", ".join(bad[:12]) + (" ..." if len(bad) > 12 else "")))
    log("%d karyotypes, %d bins" % (len(conds), D.shape[1]))
    return s


def rule_out_indices(conds, args):
    """Indices of the karyotypes of the rule-out of euploid calls (output.rule_out): --rule-out
    names (UserError for an unknown or unaffected name), 'none' (empty), default
    output.RULE_OUT_DEFAULT (the names the config has)."""
    names = getattr(args, "rule_out", None)
    try:
        idx = output.resolve_rule_out(conds, names)
    except ValueError as exc:
        raise UserError("--rule-out: %s" % exc)
    if names is not None or idx.size:
        log("rule-out of euploid calls: %s" % (", ".join(conds[i].name for i in idx) or "none"))
    return idx


def screen_options(args, bins, grids, n_auto):
    """Options of the aberrant-bin/region screen (marthelib/screen.py) for ``call``, or None
    when it is off: --no-screen, or fewer than MIN_DISPERSION_REGIONS autosomal segments
    (the robust medians need a euploid-like majority of regions)."""
    if getattr(args, "no_screen", False):
        log("aberrant-bin/region screen off (--no-screen)")
        return None
    if n_auto < MIN_DISPERSION_REGIONS:
        log("aberrant-bin/region screen off: only %d autosomal segments with bins (needs %d)"
            % (n_auto, MIN_DISPERSION_REGIONS))
        return None
    G = model.make_grids(grids)
    z = getattr(args, "screen_z", None)
    delta = getattr(args, "screen_delta", None)
    delta_bin = getattr(args, "bin_screen_delta", None)
    return dict(z=screen_mod.Z if z is None else float(z),
                delta=screen_mod.DELTA if delta is None else float(delta),
                delta_bin=screen_mod.DELTA_BIN if delta_bin is None else float(delta_bin),
                bin_stage=not getattr(args, "no_bin_screen", False),
                mix_c=np.unique(np.r_[0.0, G.mix_c]))


def find_baseline(args, bundle, keep=None):
    """The baseline correction for ``bundle``: --baseline FILE, else <bundle>.baseline.npz if it
    exists; None with --no-baseline or when there is none.  A baseline of another bundle, or
    learned on another set of model bins (``keep``, see model_bin_set), is refused
    (UserError)."""
    if getattr(args, "no_baseline", False):
        return None
    path = getattr(args, "baseline", None)
    if path is None:
        path = baseline_mod.default_path(bundle.path)
        if not os.path.exists(path):
            return None
    elif not os.path.exists(path):
        raise UserError("baseline file not found: %s" % path)
    try:
        bl = baseline_mod.load(path, bundle, keep)
    except baseline_mod.BaselineError as exc:
        raise UserError("%s (or call with --no-baseline)" % exc)
    bl["path"] = path
    return bl


def apply_baseline(mi, S):
    """Scale the M columns of model inputs ``mi`` by the baseline b (in place)."""
    if S.log_b is not None:
        mi["M"] = mi["M"] * np.exp(S.log_b)[None, :]
    return mi


# ------------------------------------------------------------------------------------------------
# BAM checks and per-BAM work
# ------------------------------------------------------------------------------------------------

def _unique_names(names):
    """Keep the first occurrence of every name, reserving explicit suffixes."""
    reserved = set(names)
    counts, result = {}, []
    for name in names:
        n = counts.get(name, 0) + 1
        if n == 1:
            result.append(name)
        else:
            while "%s_%d" % (name, n) in reserved:
                n += 1
            result.append("%s_%d" % (name, n))
        counts[name] = n
    return result


def _sample_name(path):
    name = streams.default_name(path) or os.path.basename(path)
    for ext in (".bam", ".cram", ".sam"):
        if name.endswith(ext):
            name = name[:-len(ext)]
    return name


def sample_names(bams):
    """Unique sample names from BAM file names ('stdin' / 'fdN' for descriptor inputs)."""
    return _unique_names([_sample_name(b) for b in bams])


def is_counts_file(path):
    """True for a saved counts file (``call --save-counts``) given instead of a BAM."""
    return str(path).endswith(fragments.COUNTS_SUFFIX)


def input_labels(args):
    """(sample names, displayed input paths) of ``args.bams``: BAM/CRAM inputs are named by
    file name; saved counts files keep the sample name and BAM path stored in them; stream
    inputs are named by their @RG SM (if all read groups share one) or 'stdin' / 'fdN';
    --sample names the single input."""
    names, shown = [_sample_name(b) for b in args.bams], list(args.bams)
    meta = getattr(args, "_counts_meta", {})
    for i in meta:
        names[i], shown[i] = meta[i]["sample"], meta[i]["bam"]
    for i, n in getattr(args, "_names", {}).items():
        names[i] = n
    return _unique_names(names), shown


def check_header(af, bam, ref, bundle, allow_partial=False):
    """Header checks of an opened BAM/CRAM/SAM (CRAM needs --ref, @SQ lines, build of the
    bundle); raises UserError."""
    if af.is_cram and not ref:
        raise UserError("%s: CRAM input needs --ref (the reference it was compressed against)" % bam)
    sq = OrderedDict(zip(af.references, af.lengths))
    if not sq:
        raise UserError("%s has no @SQ lines: unaligned input?" % bam)
    b, _ = detect(sq, "BAM %s" % bam, allow_partial)
    if b.name != bundle.build:
        raise UserError("%s is aligned to %s but the bundle is for %s (%s): use a reference and "
                        "mappability tracks of the same build" % (bam, b.name, bundle.build,
                                                                 bundle.header.get("ref_fa")))


def _is_devnull(fd):
    """True if descriptor ``fd`` is /dev/null (e.g. stdin closed with '<&-' or not attached)."""
    try:
        a, b = os.fstat(fd), os.stat(os.devnull)
        return stat.S_ISCHR(a.st_mode) and a.st_rdev == b.st_rdev
    except OSError:
        return False


def open_input(bam, ref, ignore_truncation=False):
    """streams.open_alignment with friendly errors (UserError).  ``ignore_truncation``: accept
    a seekable BGZF input without its EOF block (re-read from its start)."""
    fd = streams.descriptor(bam)
    try:
        if fd is not None:
            streams.check_descriptor(fd, bam)
        elif not os.path.exists(bam):
            raise UserError("file not found: %s" % bam)
        elif os.path.isdir(bam):
            raise UserError("cannot open %s: it is a directory" % bam)
        if ignore_truncation and not streams.rewind(bam):
            raise ValueError("no BGZF EOF marker; file may be truncated")
        return streams.open_alignment(bam, ref, ignore_truncation=ignore_truncation)
    except (ValueError, OSError) as exc:
        if fd is not None and _is_devnull(fd):
            raise UserError("cannot open %s: it is /dev/null (empty input; standard input not "
                            "attached or closed?)" % bam)
        hint = "" if "truncated" in str(exc) else " (not a SAM/BAM/CRAM file or stream?)"
        raise UserError("cannot open %s: %s%s" % (bam, exc, hint))


def check_bam(bam, ref, bundle, allow_partial=False):
    """Pre-flight checks of one BAM/CRAM file; returns a list of warnings, raises UserError."""
    if not os.path.exists(bam):
        raise UserError("file not found: %s" % bam)
    if bam.endswith(".cram") and not ref:
        raise UserError("%s: CRAM input needs --ref (the reference it was compressed against)" % bam)
    with open_input(bam, ref) as af:
        check_header(af, bam, ref, bundle, allow_partial)
        indexed = af.has_index()
    warns = []
    if not indexed:
        warns.append("%s has no index: the whole file is streamed and subset on the fly (slow "
                     "for deep files; run 'samtools index %s')" % (bam, bam))
    return warns


_G = {}


def _worker_init():
    """Give each forked worker its own file handle on the bundle's npz."""
    b = _G.get("bundle")
    if b is not None:
        b._z = np.load(b.path)


def _friendly(exc):
    """One-line description of an exception."""
    return "%s: %s" % (type(exc).__name__, exc) if not isinstance(exc, UserError) else str(exc)


def _count_task(i):
    """Count fragments of BAM i (worker; stream inputs: their opened handle, main process)."""
    bam = _G.get("handles", {}).get(i) or _G["bams"][i]
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            sc = _G["count_fn"](bam, _G["ref"], _G["bundle"], _G["opts"])
        return i, sc, [str(w.message) for w in caught], None
    except streams.OutputError:
        raise                       # the --bam-out output failed: fatal
    except Exception as exc:  # noqa: BLE001 - reported per BAM
        return i, None, [], _friendly(exc)


def _count_handle(i):
    """_count_task for an opened stream input (main process).  If counting fails, the records
    not read yet are still copied to the --bam-out output; the input is closed."""
    h = _G["handles"][i]
    try:
        res = _count_task(i)
        if res[3] is None and getattr(h, "truncated", False):
            res = (i, None, res[2], "the input is truncated (no BGZF EOF block at its end)")
            if h.passthrough is not None:
                h.passthrough.close()
                warn("--bam-out: %s is truncated; %s holds the %d records it contains"
                     % (h, h.passthrough.label, h.passthrough.n))
        elif res[3] is not None and h.passthrough is not None:
            try:
                if h.salvage():
                    warn("--bam-out: counting %s failed, but all its records were copied to %s"
                         % (h, h.passthrough.label))
            except streams.OutputError:
                raise
            except Exception as exc:  # noqa: BLE001 - e.g. truncated input
                warn("%s: %s" % (h, _friendly(exc)))
            if h.passthrough.input_error is not None:
                warn("--bam-out: %s could not be read to its end; %s holds the %d records read "
                     "before the error" % (h, h.passthrough.label, h.passthrough.n))
        return res
    finally:
        pt = h.passthrough
        h.close()
        if pt is not None and pt.failed is None:
            log("--bam-out: %d records written to %s" % (pt.n, pt.label))


def count_inputs(ok, threads):
    """[(i, result, warnings, error)] of _count_task for the inputs ``ok``, in that order:
    stream inputs (opened by preflight) serially in this process, the others with
    ``threads`` worker processes."""
    handles = _G.get("handles") or {}
    res = {}
    for i in ok:
        if i in handles:
            res[i] = _count_handle(i)
    rest = [i for i in ok if i not in handles]
    for r in _pool_map(_count_task, rest, threads, _count_crashed):
        res[r[0]] = r
    return [res[i] for i in ok]


def infer_counts(sc, S, bundle, ref, cache=None, evidence=None):
    """Model inputs + inference for one sample's SampleCounts ``sc`` under Setup ``S`` (the
    code path of ``call``; also used by the benchmark harness).  Returns (InferenceResult,
    model-input dict).

    With the screen on (S.screen), the aberrant bins and regions of the sample
    (marthelib/screen.py) are removed from the data of every karyotype and the unchanged model
    runs on the kept bins; res.screen holds the ScreenResult.  The returned model inputs
    always cover every model bin.  Nothing excluded: bit-identical to the model without the
    screen.  ``evidence`` (model.infer): also the marginal log likelihood split by epsY value
    (res.evidence); every other result is unchanged."""
    mi = apply_baseline(fragments.model_inputs(sc, bundle, ref, cache, keep=S.keep), S)
    scr = None
    if getattr(S, "screen", None) is not None:
        o = S.screen
        scr = screen_mod.screen_sample(mi["n_sb"], mi["Ns"], mi["M"], S.D, S.partner_D, S.is_Y,
                                       S.screen_labels, S.bins["chrom"], o["mix_c"], z=o["z"],
                                       delta=o["delta"], delta_bin=o["delta_bin"],
                                       bin_stage_on=o["bin_stage"])
        scr.region_names, scr.bin_names = S.screen_region_names, S.screen_bin_names
    if scr is None or not scr.any_excluded:
        res = model.infer(mi["Ns"], mi["n_b"], mi["M"], S.D, S.log_prior, S.partner_D, S.is_Y,
                          S.grids, S.ref_index, S.is_unaff, regions=S.regions,
                          region_var=S.region_var, evidence=evidence,
                          epsY_prior_k=getattr(S, "epsY_prior_k", None))
    else:
        res = _infer_kept(mi, S, scr, evidence)
    if not np.all(np.isfinite(res.post)):
        raise ValueError("non-finite posterior (invalid priors or inputs)")
    res.screen = scr
    return res, mi


def _infer_kept(mi, S, scr, evidence=None):
    """model.infer on the bins kept by the screen ``scr``: n_sb and M subset (strata without
    M dropped, Ns recomputed), D, partner_D, is_Y, regions and the baseline omega_r^2 of the
    kept regions; region_z mapped back to every region (excluded: NaN).  Fewer than
    MIN_DISPERSION_REGIONS autosomal regions left: no region dispersion for this sample (flag
    dispersion_off_after_screen)."""
    keep = scr.keep_bins
    n_sb, Ns, n_b, M = fragments.subset_inputs(mi["n_sb"], mi["M"], keep)
    regions, rv, grids = None, None, S.grids
    if S.regions is not None:
        full = model.full_regions(S.regions)
        ulab = np.unique(full)
        kept_lab = np.isin(ulab, full[keep])
        regions = full[keep]
        if S.region_var is not None:
            om = np.zeros(ulab.size)                 # as model._RegionDispersion pads it
            o = np.asarray(S.region_var, dtype=float).ravel()
            om[:min(ulab.size, o.size)] = o[:ulab.size]
            rv = om[kept_lab]
        n_auto = screen_mod.autosomal_region_count(regions, np.asarray(S.bins["chrom"])[keep])
        if n_auto < MIN_DISPERSION_REGIONS:
            scr.flags.append("dispersion_off_after_screen")
            regions, rv = None, None
            if grids is not None:
                grids = dict(grids, sigma=[0.0], sigma_prior=None)
    res = model.infer(Ns, n_b, M, S.D[:, keep], S.log_prior, S.partner_D[:, keep],
                      S.is_Y[keep], grids, S.ref_index, S.is_unaff, regions=regions,
                      region_var=rv, evidence=evidence,
                      epsY_prior_k=getattr(S, "epsY_prior_k", None))
    if res.region_z is not None:
        z = np.full(ulab.size, np.nan)
        z[kept_lab] = res.region_z
        res.region_z = z
    return res


def _infer_task(i):
    """Model inputs + inference + expected counts for BAM i (worker)."""
    sc, S, bundle = _G["counts"][i], _G["setup"], _G["bundle"]
    try:
        res, mi = infer_counts(sc, S, bundle, _G["ref"], _G["cache"])
        k = int(res.map_index)
        kr = S.unaff[S.conds[k].sex]
        keep = res.screen.keep_bins if (res.screen is not None and res.screen.any_excluded) \
            else None
        exp = expected_counts(res, mi, S, [k, kr], keep)
        z = np.asarray(res.chi2["z"], dtype=float)
        if keep is not None:
            z = np.full(S.D.shape[1], np.nan)
            z[keep] = res.chi2["z"]
        small = dict(dropped_fragments=mi["dropped_fragments"], dropped_strata=mi["dropped_strata"],
                     screen_excluded_fragments=(int(np.asarray(mi["n_b"])[~keep].sum())
                                                if keep is not None else 0))
        return i, dict(res=res, mi=small, n_b=np.asarray(mi["n_b"]), exp_call=exp[0],
                       exp_ref=exp[1], exp_uniform=exp[2], z=z, keep=keep), None
    except Exception as exc:  # noqa: BLE001
        return i, None, _friendly(exc)


def expected_counts(res, mi, S, ks, keep=None):
    """(3, B) expected fragments per model bin under karyotypes ks = [call, reference] and
    uniform dosage, at the call's MAP nuisance values.  With screen exclusions (``keep``) the
    kept bins get the model's own expectation (fragments and strata of the kept bins) and the
    excluded bins that of all bins, rescaled to the same total over the kept bins: what a
    clean bin would hold."""
    B = S.D.shape[1]
    if res.N <= 0:
        return np.zeros((3, B))
    th = res.map_nuisance
    rows = np.vstack([S.D[ks], np.ones((1, B))])
    full = model.expected_shares(mi["Ns"], mi["M"], rows, S.is_Y, th["eps"], th["epsY"],
                                 th["mixture"], S.partner_D[th["partner"]])
    if keep is None:
        return res.N * full
    _, Ns, _, M = fragments.subset_inputs(mi["n_sb"], mi["M"], keep)
    kept = res.N * model.expected_shares(Ns, M, rows[:, keep], S.is_Y[keep], th["eps"],
                                         th["epsY"], th["mixture"],
                                         S.partner_D[th["partner"]][keep])
    tot = full[:, keep].sum(axis=1)
    scale = np.where(tot > 0, kept.sum(axis=1) / np.where(tot > 0, tot, 1.0), 1.0)
    out = full * scale[:, None]
    out[:, keep] = kept
    return out


def fragment_opts(args, dump=False):
    """Options for fragments.count / dump from the command line."""
    o = dict(min_mapq=args.minmapq if args.minmapq is not None else (0 if dump else 30),
             min_len=args.minlen, max_len=args.maxlen, target=float(args.target),
             level=args.level if args.level is not None else (0 if dump else None),
             dedup={"auto": "auto", "yes": True, "no": False}[args.dedup])
    if args.cache:
        o["cache_dir"] = args.cache
    if dump and getattr(args, "all_reads", False):
        o.update(all_reads=True, gc_ref=args.gc_ref or None, level=0)
        if args.minmapq is None:
            o["min_mapq"] = 30
    return o


def preflight(args, bams, ref, bundle):
    """Check every BAM; returns (ok indices, {i: error}).  Raises if none is usable.

    Stream inputs (and the input of --bam-out) are opened here once and kept open for the
    counting (_G["handles"]); their sample name defaults to the @RG SM (args._names)."""
    ok, errors = [], {}
    handles = _G.setdefault("handles", {})
    args._names = {}
    for i, b in enumerate(bams):
        try:
            if is_counts_file(b):
                if not os.path.exists(b):
                    raise UserError("file not found: %s" % b)
                ok.append(i)
                continue
            if streams.is_stream(b) or (i == 0 and getattr(args, "bam_out", None)):
                handles[i] = open_stream(args, i, b, ref, bundle)
                ok.append(i)
                continue
            for w in check_bam(b, ref, bundle, args.allow_partial):
                warn(w)
            ok.append(i)
        except UserError as exc:
            errors[i] = str(exc)
            if getattr(args, "bam_out", None):
                raise              # the pass-through input failed: exit 2 (after copying it)
    if not ok:
        raise UserError("\n".join(errors[i] for i in sorted(errors)))
    for i in sorted(errors):
        warn(errors[i])
    if getattr(args, "sample", None):
        for i in ok:                    # the single input (file, stream or saved counts)
            args._names[i] = args.sample
    return ok, errors


def open_stream(args, i, b, ref, bundle):
    """Open input ``b`` (a stream, or the --bam-out input) once, check its header and set up
    the pass-through output; returns the streams.Input.  With --bam-out the output is created
    even if the header checks fail, so that cmd_call can still copy the whole input."""
    truncated = False
    try:
        af = open_input(b, ref)
    except UserError as exc:
        # a seekable input without its BGZF EOF block: with --bam-out, copy what can be read
        # (as from a pipe) and report the truncation after the copy (exit 1)
        if not (getattr(args, "bam_out", None) and streams.is_truncation_error(exc)):
            raise
        af = open_input(b, ref, ignore_truncation=True)
        truncated = True
    h = streams.Input(b, af)
    h.truncated = truncated
    try:
        if getattr(args, "bam_out", None):
            h.passthrough = make_passthrough(args, af)
        check_header(af, b, ref, bundle, args.allow_partial)
    except UserError:
        if h.passthrough is None:
            h.close()
        else:
            _G.setdefault("handles", {})[i] = h        # cmd_call copies it to --bam-out
        raise
    name = getattr(args, "sample", None) or (streams.sample_from_header(af)
                                             if streams.is_stream(b) else None)
    if name:
        args._names[i] = name
    if not streams.is_stream(b):
        log("--bam-out: %s is read sequentially in full (fragments counted as for an unindexed "
            "file)" % b)
    return h


def make_passthrough(args, af):
    """The --bam-out output for input ``af``: its header + a marthe @PG line (unless --no-PG)."""
    text = "".join(line + "\n" for line in str(af.header).splitlines() if line.strip())
    if not args.no_PG:
        cl = " ".join(["marthe.py"] + list(getattr(args, "_argv", None) or sys.argv[1:]))
        text = streams.add_pg(text, __version__, cl)
    dest = getattr(args, "_bam_out_fd", None)
    if dest is None:
        dest = streams.output_descriptor(args.bam_out)
    label = "stdout" if streams.output_descriptor(args.bam_out) == 1 else args.bam_out
    try:
        return streams.PassThrough(args.bam_out if dest is None else dest, text, args.ubam,
                                   args.bam_out_threads, label=label)
    except streams.OutputError as exc:
        raise UserError(str(exc))


def check_reference_matches(bundle, ref):
    """The FASTA given to call/dump must have the bundle's canonical contigs (by name + length)."""
    try:
        if not prepare.check_reference(bundle, ref):
            log("note: %s.fai differs from the one the bundle was built from (same canonical "
                "lengths, so accepted)" % ref)
    except (ValueError, KeyError) as exc:
        raise UserError("reference %s does not match the bundle (%s): %s" % (ref, bundle.path, exc))


# ------------------------------------------------------------------------------------------------
# subcommands
# ------------------------------------------------------------------------------------------------

def cmd_prepare(args):
    """marthe.py prepare."""
    fai = check_ref(args.ref)
    specs = expand_genmap(args.genmap, args.ref, args.threads)
    tracks = load_tracks(specs, args.ref)
    build, name_map = detect(fai, "reference %s" % args.ref, args.allow_partial)
    conds = load_conditions(args.config, build)
    binsize, max_len = int(args.binsize), int(args.maxlen or 1000)
    excl = exclusion_args(args, build)
    out = args.out
    if not out:
        key = bundle_key(args.ref, tracks, build, conds, binsize, max_len, set(name_map.values()),
                         excl)
        out = os.path.join(cache_dir_for(args.genmap, args.cache),
                           "marthe_bundle.%s.%s" % (build.name, key))
    bundle = make_bundle(args.ref, tracks, build, name_map, conds, out, args.threads, binsize,
                         max_len, excl)
    xe = bundle.header.get("exclusions")
    if xe:
        print("exclusion table %s: %s (%d bp; %s)"
              % ((xe.get("source") or {}).get("path", "?"),
                 "applied" if xe["enabled"] else "DISABLED (--no-exclude)", xe["bp_total"],
                 ", ".join("%s %d bp" % kv for kv in sorted(xe["bp_by_class"].items()))))
    for s in bundle.header["segments"]:
        if s.get("excluded"):
            print("  segment removed by the exclusion table: %s:%d-%d" % (s["chrom"], s["start"], s["end"]))
    dropped = bundle.header.get("dropped_segments", [])
    print("bundle written: %s.npz / .json (%s, %d bins, K=%s)"
          % (prepare._bundle_paths(out)[0][:-4], bundle.build, bundle.n_bins,
             ",".join(map(str, bundle.ks))))
    for s in dropped:
        print("  segment without bins (too little mappable sequence): %s:%d-%d (%d positions)"
              % (s["chrom"], s["start"], s["end"], s.get("mappable_kbin", 0)))
    return 0


def _conds_fn(args):
    """Callable build -> parsed config conditions (memoised)."""
    memo = {}

    def fn(build):
        if build.name not in memo:
            memo[build.name] = load_conditions(args.config, build)
        return memo[build.name]
    return fn


def check_length_limits(args, bundle):
    """--maxlen / --minlen against the bundle's length grid."""
    mx = int(bundle.header["max_len"])
    if args.maxlen is not None and args.maxlen > mx:
        raise UserError("--maxlen %d exceeds the bundle's length grid (max %d): longer fragments "
                        "have no M table; rebuild the bundle with 'prepare --maxlen %d'"
                        % (args.maxlen, mx, args.maxlen))
    if args.minlen is not None and args.minlen > mx:
        raise UserError("--minlen %d exceeds the bundle's maximum length %d" % (args.minlen, mx))


def _common_start(args, dump):
    """Shared start of call/dump: bundle, build, ref, BAM pre-flight, fragment options."""
    conds_fn = _conds_fn(args)
    _G["handles"] = {}
    bundle, build, ref = get_bundle(args, conds_fn)
    check_length_limits(args, bundle)
    check_reference_matches(bundle, ref)
    ok, errors = preflight(args, args.bams, ref, bundle)
    return bundle, build, ref, conds_fn, ok, errors


def _count_crashed(i, msg):
    """Result tuple of _count_task for a BAM whose worker process died."""
    return i, None, [], msg


def _infer_crashed(i, msg):
    """Result tuple of _infer_task for a BAM whose worker process died."""
    return i, None, msg


def count_all(ok, threads):
    """Count fragments of the BAMs with indices ``ok``; returns ({i: SampleCounts}, {i: error})."""
    _G["count_fn"] = fragments.count
    log("counting fragments in %d BAM(s) with %d process(es)" % (len(ok), threads))
    res = count_inputs(ok, threads)
    counts, errors = {}, {}
    for i, sc, msgs, err in res:
        for m in msgs:
            warn(m)
        if err:
            errors[i] = err
            warn("%s: %s" % (_G["bams"][i], err))
        else:
            counts[i] = sc
            log("%s: N=%d fragments kept (level %d, truncated R=%s)"
                % (_G["bams"][i], sc.N, sc.level, sc.trunc_R))
            report_drops(_G["bams"][i], sc)
    return counts, errors


_FORCE_POOL = [False]          # tests: use a (1-process) pool even for one thread


WORKER_DIED = ("worker process died (killed by the system, e.g. out of memory, or crashed in "
               "htslib); rerun this BAM alone or with fewer -t")


def _executor_map(fn, items, workers):
    """{item: result} from a forked ProcessPoolExecutor; items whose worker died (or that were
    lost when the pool broke) are left out."""
    from concurrent.futures import ProcessPoolExecutor
    from concurrent.futures.process import BrokenProcessPool
    ctx = multiprocessing.get_context("fork")
    done = {}
    with ProcessPoolExecutor(workers, mp_context=ctx, initializer=_worker_init) as ex:
        futs = [(i, ex.submit(fn, i)) for i in items]
        for i, f in futs:
            try:
                done[i] = f.result()
            except BrokenProcessPool:
                pass
    return done


def _pool_map(fn, items, threads, on_crash):
    """Map fn over items with ``threads`` forked worker processes (in-process for one).

    A worker that dies (OOM kill, segfault) breaks the pool; the unfinished items are then rerun
    one per fresh process, so only the item that really kills its worker gets
    ``on_crash(item, message)`` and the others still complete."""
    if not _FORCE_POOL[0] and (threads <= 1 or len(items) <= 1):
        return [fn(i) for i in items]
    if not items:
        return []
    done = _executor_map(fn, items, min(threads, len(items)))
    for i in [i for i in items if i not in done]:
        done.update(_executor_map(fn, [i], 1))
        if i not in done:
            warn("%s: %s" % (_G["bams"][i], WORKER_DIED))
            done[i] = on_crash(i, WORKER_DIED)
    return [done[i] for i in items]


def precompute_truncated(bundle, counts, ref, cache):
    """Compute (and cache) the truncated-class M of every read length needed, once."""
    for R in sorted({sc.trunc_R for sc in counts.values()
                     if sc.trunc_R is not None and np.any(sc.strata >= bundle.n_complete)}):
        lev = next(sc.level for sc in counts.values() if sc.trunc_R == R)
        log("truncated-read M for read length %d (computed once, cached next to the bundle)" % R)
        bundle.truncated_M(R, lev, ref, cache)


def cmd_call(args):
    """marthe.py call.  With --bam-out, any failure before the input is exhausted still copies
    the whole input to the output before the error is reported."""
    try:
        bundle, build, ref, conds_fn, ok, errors = _common_start(args, dump=False)
        return run_call(args, bundle, build, ref, conds_fn(build), ok, errors)
    except Exception:
        salvage_handles()
        raise
    finally:
        close_handles()


def salvage_handles():
    """After a fatal error: copy what is left of the --bam-out input to the output."""
    for h in (_G.get("handles") or {}).values():
        if h.passthrough is None or h.passthrough.closed or h.af is None:
            continue
        try:
            if h.salvage():
                warn("--bam-out: %d records written to %s (whole input copied despite the error)"
                     % (h.passthrough.n, h.passthrough.label))
            elif getattr(h, "truncated", False) and h.passthrough.failed is None:
                warn("--bam-out: %s is truncated (no BGZF EOF block); %s holds the %d records "
                     "it contains" % (h, h.passthrough.label, h.passthrough.n))
        except streams.OutputError as exc:
            warn(str(exc))
        except Exception as exc:  # noqa: BLE001 - e.g. truncated input
            warn("--bam-out: copying %s stopped: %s" % (h, _friendly(exc)))


def close_handles():
    """Close every stream input left open (errors are reported, not raised)."""
    for h in list((_G.pop("handles", None) or {}).values()):
        try:
            h.close()
        except streams.OutputError as exc:
            warn(str(exc))
        except Exception:  # noqa: BLE001
            pass


def run_call(args, bundle, build, ref, conds, ok, errors):
    """Count, infer and write outputs for the BAMs ``args.bams[i]``, i in ``ok``.

    ``conds``: config conditions (the arm scan is added here unless --no-arms); ``errors``:
    {i: message} of BAMs that already failed.  Returns the exit code."""
    _QUIET[0] = bool(getattr(args, "quiet", False))
    _G.update(bundle=bundle, ref=ref, bams=args.bams, opts=fragment_opts(args), cache=args.cache)
    setup = setup_model(bundle, build, conds, args)
    loaded, lerr = load_saved_counts(args, ok, bundle)
    errors.update(lerr)
    counts, cerr = count_all([i for i in ok if not is_counts_file(args.bams[i])], args.threads)
    errors.update(cerr)
    if getattr(args, "save_counts", None):
        save_all_counts(args, bundle, counts)
    counts.update(loaded)
    precompute_truncated(bundle, counts, ref, args.cache)
    _G.update(counts=counts, setup=setup)
    idx = sorted(counts)
    log("inference for %d sample(s)" % len(idx))
    results = {}
    for i, r, err in _pool_map(_infer_task, idx, args.threads, _infer_crashed):
        if err:
            errors[i] = err
            warn("%s: %s" % (args.bams[i], err))
        else:
            results[i] = r
    write_call_outputs(args, bundle, setup, counts, results, errors)
    empty = [i for i in results if results[i]["res"].N <= 0]
    return 1 if (errors or empty) else 0


def load_saved_counts(args, ok, bundle):
    """SampleCounts of the inputs that are saved counts files: ({i: sc}, {i: error}); the
    stored sample names / BAM paths go to ``args._counts_meta``."""
    counts, errors = {}, {}
    args._counts_meta = {}
    for i in ok:
        if not is_counts_file(args.bams[i]):
            continue
        try:
            sc, meta = fragments.load_counts(args.bams[i], bundle)
        except (ValueError, OSError, KeyError) as exc:
            errors[i] = _friendly(exc)
            warn("%s: %s" % (args.bams[i], errors[i]))
            continue
        counts[i], args._counts_meta[i] = sc, meta
        log("%s: N=%d fragments (saved counts of %s)" % (args.bams[i], sc.N, meta["bam"]))
    return counts, errors


def save_all_counts(args, bundle, counts):
    """call --save-counts DIR: write DIR/<sample>.counts.npz for every counted BAM."""
    check_writable_dir(os.path.abspath(args.save_counts), "--save-counts")
    names, _ = input_labels(args)
    for i in sorted(counts):
        path = os.path.join(args.save_counts, names[i] + fragments.COUNTS_SUFFIX)
        b = args.bams[i]
        fragments.save_counts(path, counts[i], bundle, names[i],
                              b if streams.descriptor(b) is not None else os.path.abspath(b))
        log("saved counts %s" % path)


def report_drops(bam, sc):
    """Main drop reasons: a warning when a BAM gives no fragments, a log line when it loses
    most of its reads."""
    reasons = output.drop_reasons(sc.stats)
    dropped = sum(n for _, n in reasons)
    if sc.N == 0 or dropped > sc.N:
        (warn if sc.N == 0 else log)(
            "%s: %d fragments kept, %d reads/fragments dropped; main reasons: %s"
            % (bam, sc.N, dropped, output.format_reasons(reasons) or "no reads in the file"))


def write_call_outputs(args, bundle, setup, counts, results, errors):
    """Write PREFIX.marthe.tsv, PREFIX.summary.tsv, optional bins and plots; print a summary."""
    names, shown = input_labels(args)
    check_writable_prefix(args.out)
    krows, srows, brows = [], [], []
    rnames = (output.region_names(setup.bins, setup.regions)
              if getattr(setup, "regions", None) is not None else None)
    for i, bam in enumerate(shown):
        if i not in results:
            srows.append(output.error_row(names[i], bam, errors.get(i, "not processed")))
            continue
        r, res = results[i], results[i]["res"]
        keep = r.get("keep")
        # testable / equivalent karyotypes on the data the model used (screen: kept bins)
        D_used = setup.D if keep is None else setup.D[:, keep]
        testable = setup.testable if keep is None else output.testable(D_used, setup.ref_index)
        krows += output.karyotype_rows(names[i], setup.conds, res, testable)
        srows.append(output.summary_row(names[i], bam, bundle.build, setup.conds, res, D_used,
                                        counts[i].stats, r["mi"], rnames,
                                        getattr(setup, "rule_out", None)))
        srows[-1]["baseline"] = (os.path.basename(setup.baseline_path) if setup.baseline_path
                                 else "-")
        if output.small_event_without_baseline(res, setup.conds, setup.D, r["exp_ref"],
                                               screen_mod.autosomal_mask(setup.bins["chrom"]),
                                               setup.baseline_path):
            q = srows[-1].get("qc_flags") or "-"
            srows[-1]["qc_flags"] = ("" if q == "-" else q + ",") + "small_event_without_baseline"
        if res.N > 0:                   # output only: unexplained_cnv (appended last)
            cf, mb, segs = output.unexplained_cnv(
                res.screen, setup.screen_labels, setup.bins,
                getattr(args, "cnv_flag_mb", screen_mod.CNV_FLAG_MB))
            srows[-1]["unexplained_cnv_mb"] = mb
            if cf:
                q = srows[-1].get("qc_flags") or "-"
                srows[-1]["qc_flags"] = ("" if q == "-" else q + ",") + ",".join(cf)
                warn("%s: the screen removed %s: a copy-number change that no karyotype of the "
                     "set fits (e.g. an interstitial deletion or duplication); the call (%s) "
                     "ignores it. Inspect it (flag unexplained_cnv)"
                     % (names[i], "; ".join("%s:%.1f-%.1f Mb at x%.2f" % (
                         g["chrom"], g["start"] / 1e6, g["end"] / 1e6, g["ratio"])
                         for g in segs), setup.conds[res.map_index].name))
        if args.bins:
            brows += output.bin_rows(names[i], setup.bins, r["n_b"], r["exp_call"], r["exp_ref"],
                                     r["z"], r["exp_uniform"], setup.D[res.map_index],
                                     output.screen_status(res.screen, setup.screen_labels))
        if args.plot:
            p = output.plot_sample("%s.%s.png" % (args.out, names[i]), names[i], setup.bins,
                                   r["n_b"], r["exp_call"], r["exp_uniform"],
                                   setup.D[res.map_index], setup.conds, res.post,
                                   setup.conds[res.map_index].name)
            if p is None:
                warn("matplotlib is not installed: --plot ignored")
    files = [output.write_tsv(args.out + ".marthe.tsv", krows, output.KARYO_COLUMNS),
             output.write_tsv(args.out + ".summary.tsv", srows, output.SUMMARY_COLUMNS)]
    if args.bins:
        files.append(output.write_tsv(args.out + ".bins.tsv", brows, output.BIN_COLUMNS))
    print("#sample\tcall\tposterior\tP(male)\tN\tqc")
    for s in srows:
        if s.get("status") == "ok":
            print("%s\t%s\t%.4g\t%.4g\t%d\t%s" % (s["sample"], s["call"], s["posterior"],
                                                  s["p_male"], s["N"], s["qc_flags"]))
        elif s.get("status") == "no_fragments":
            print("%s\tNA\tNA\tNA\t0\tno_fragments (%s)" % (s["sample"], s["dropped_reasons"]))
        else:
            print("%s\tNA\tNA\tNA\tNA\t%s" % (s["sample"], s["status"]))
    log("wrote %s" % ", ".join(files))


def cmd_dump(args):
    """marthe.py dump: per-fragment arrays, no inference."""
    try:
        bundle, build, ref, conds_fn, ok, errors = _common_start(args, dump=True)
        _G.update(bundle=bundle, ref=ref, bams=args.bams, opts=fragment_opts(args, True),
                  cache=args.cache, count_fn=fragments.dump)
        names, _ = input_labels(args)
        res = count_inputs(ok, args.threads)
    finally:
        close_handles()
    for i, arrays, msgs, err in res:
        for m in msgs:
            warn(m)
        if err:
            errors[i] = err
            warn("%s: %s" % (args.bams[i], err))
            continue
        path = output.write_dump("%s.%s.fragments.npz" % (args.out, names[i]), arrays,
                                 bundle.chroms)
        print("%s\t%d fragments\t%s" % (names[i], arrays["start"].size, path))
    return 1 if errors else 0


# ------------------------------------------------------------------------------------------------
# argument parsing
# ------------------------------------------------------------------------------------------------

def _add_bundle_args(p, for_call=True):
    """Arguments shared by prepare / call / dump."""
    p.add_argument("--ref", help="reference FASTA (indexed with samtools faidx); for call/dump the "
                   "one the reads were aligned to (default for call: the bundle's)")
    p.add_argument("--genmap", action="append", default=[], metavar="PATH",
                   help="GenMap output: directory, file, or K=path (repeatable; one track per K)")
    p.add_argument("--config", default=DEFAULT_CONFIG,
                   help="karyotype config (default: %(default)s)")
    p.add_argument("--binsize", type=float, default=3e6,
                   help="target mappable positions per bin when building a bundle (default 3e6)")
    p.add_argument("--maxlen", type=int, default=None,
                   help="maximum fragment length (bundle length grid when building, default 1000; "
                   "fragment filter in call/dump, default: the bundle's)")
    p.add_argument("--cache", default=None, metavar="DIR",
                   help="directory for cached bundles and truncated-read tables (default: next "
                   "to the --genmap input / the bundle)")
    p.add_argument("-t", "--threads", type=int, default=1,
                   help="processes: chromosomes in prepare, BAMs in call/dump (default 1)")
    p.add_argument("--no-exclude", action="store_true",
                   help="when building a bundle: do not apply the build's exclusion table "
                   "(data/exclude/<build>.tsv: acrocentric short arms, CHM13 satellite arrays)")
    p.add_argument("--exclude-table", metavar="TSV", default=None,
                   help="when building a bundle: use this exclusion table (chrom, start, end, "
                   "class; 0-based half-open) instead of the shipped one")
    p.add_argument("--allow-partial", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("-q", "--quiet", action="store_true", help="no progress messages")
    p.add_argument("--debug", action="store_true", help="show tracebacks of unexpected errors")


def _add_sample_args(p, dump=False):
    """Arguments of call and dump."""
    stream_help = ("; '-' or /dev/stdin reads standard input, /dev/fd/N an open descriptor "
                   "(e.g. <(samtools view -u x.bam)), a named FIFO is read as a stream (once, "
                   "in full, unindexed path); BAM, uncompressed BAM, SAM and CRAM are detected "
                   "from the content")
    if dump:
        p.add_argument("bams", nargs="+", metavar="BAM", help="BAM or CRAM files (sorted; indexed "
                       "for subsetting at high coverage)" + stream_help)
    else:
        p.add_argument("bams", nargs="*", metavar="BAM", help="BAM or CRAM files (sorted; indexed "
                       "for subsetting at high coverage), or saved *%s files"
                       % fragments.COUNTS_SUFFIX + stream_help)
    p.add_argument("--bundle", help="bundle prepared with 'marthe.py prepare' (path with or "
                   "without .npz)")
    p.add_argument("-o", "--out", default="marthe", help="output prefix (default: %(default)s)")
    p.add_argument("--minmapq", type=int, default=None,
                   help="minimum MAPQ (default %s)" % (0 if dump else 30))
    p.add_argument("--minlen", type=int, default=None,
                   help="minimum fragment length (default and lower bound: smallest GenMap K)")
    p.add_argument("--target", type=float, default=3e6,
                   help="fragments wanted when choosing a genome subset at high coverage "
                   "(default 3e6)")
    p.add_argument("--level", type=int, default=None, choices=list(prepare.LEVELS),
                   help="force the genome subset level j (fraction 2^-j) instead of choosing it")
    p.add_argument("--dedup", choices=("auto", "yes", "no"), default="auto",
                   help="5'-position deduplication: auto = only for single-end data without "
                   "duplicate flags (default)")


def _weights(text):
    """argparse type of --epsY-prior: comma-separated finite numbers >= 0."""
    try:
        w = [float(x) for x in text.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError("expected comma-separated numbers, got %r" % text)
    if not w or not all(math.isfinite(x) and x >= 0 for x in w) or sum(w) <= 0:
        raise argparse.ArgumentTypeError("weights must be finite, >= 0 and not all 0: %r" % text)
    return w


def _names(text):
    """argparse type of --rule-out: comma-separated karyotype names, or 'none' (empty list)."""
    names = [x.strip() for x in text.split(",") if x.strip()]
    if not names:
        raise argparse.ArgumentTypeError("expected karyotype names or 'none', got %r" % text)
    if [n.lower() for n in names] == ["none"]:
        return []
    return names


def build_parser():
    """The argparse parser of marthe.py."""
    ap = argparse.ArgumentParser(prog="marthe.py", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version="marthe " + __version__)
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("prepare", help="build the reference bundle from FASTA + GenMap tracks")
    _add_bundle_args(p)
    p.add_argument("--out", help="bundle path prefix (default: cache next to the --genmap input)")
    p.set_defaults(func=cmd_prepare)

    c = sub.add_parser("call", help="karyotype posterior for BAM/CRAM files")
    _add_bundle_args(c)
    _add_sample_args(c)
    c.add_argument("--save-counts", metavar="DIR", default=None,
                   help="also write DIR/<sample>%s (fragment counts, subset level, truncated read "
                   "length, dedup decision) so that later calls need not read the BAM again"
                   % fragments.COUNTS_SUFFIX)
    c.add_argument("--from-counts", nargs="+", default=[], metavar="FILE",
                   help="saved counts files to call (same results as calling the BAMs; the "
                   "counting options are those stored in the file); needs --bundle")
    g = c.add_argument_group("streaming / pass-through (README 'Streaming and pipelines')")
    g.add_argument("--bam-out", metavar="PATH", default=None,
                   help="also write every record of the (single) input, unchanged and in input "
                   "order, as BAM to PATH: '-' or /dev/stdout = standard output (nothing else is "
                   "then written to stdout: the summary table goes to stderr), /dev/fd/N = that "
                   "open descriptor. The input is read once, sequentially and in full (counts "
                   "as for an unindexed file, even if it is indexed); the output is closed as "
                   "soon as the input ends, before inference. All records are copied: unmapped, "
                   "secondary, supplementary, QC-fail, duplicates, other contigs, and the reads "
                   "skipped by the genome subset")
    g.add_argument("--ubam", action="store_true",
                   help="with --bam-out: uncompressed BAM (BGZF level 0, as 'samtools view -u'), "
                   "for a downstream 'samtools sort'/'view' in the same pipeline")
    g.add_argument("--bam-out-threads", type=int, default=0, metavar="N",
                   help="with --bam-out: extra BGZF compression threads (default 0)")
    g.add_argument("--no-PG", dest="no_PG", action="store_true",
                   help="with --bam-out: do not add a @PG line for marthe to the output header")
    g.add_argument("--sample", metavar="NAME", default=None,
                   help="sample name of the single input (a file, stream or saved counts; "
                   "default: the file name; for stdin/descriptor/FIFO streams the @RG SM if all "
                   "read groups share one, else 'stdin' or 'fdN')")
    c.add_argument("--no-arms", action="store_true", help="no arm-level gain/loss scan")
    c.add_argument("--arm-prior", type=float, default=1e-5,
                   help="prior of each arm gain/loss (default 1e-5)")
    c.add_argument("--contamination", type=float, default=None, metavar="C",
                   help="fix the mixture fraction (contamination or mosaicism) to an external "
                   "estimate instead of integrating over a grid")
    c.add_argument("--sex-prior", choices=config.SEX_PRIORS, default="incidence",
                   help="karyotype prior of the sex-chromosome karyotypes. incidence (default): "
                   "the config's incidences (per birth of the condition's sex) x P(sex) (the X "
                   "aneuploidies then get --x-aneuploidy-scale, "
                   "default 10 with --sex-aneuploidy-scale 1). equal: unaffectedfemale, unaffectedmale and "
                   "every sex-chromosome condition (class M/F) get the same mass 1/(2+n) "
                   "(n = number of M/F conditions), so P(sex) = (1+n_sex)/(2+n); autosomal and "
                   "arm conditions keep incidence x P(sex), taken from the unaffected karyotype "
                   "of their sex")
    c.add_argument("--sex-aneuploidy-scale", type=float, default=1.0, metavar="S",
                   help="with --sex-prior incidence: multiply the prior of every sex-chromosome "
                   "condition (class M/F; incidence x P(sex)) by S >= 1, taken from the "
                   "unaffected karyotype of its sex (P(sex) unchanged; error if that leaves it no "
                   "mass); default 1 = the config's incidences (then the X aneuploidies get "
                   "--x-aneuploidy-scale)")
    c.add_argument("--epsY-prior", type=_weights, default=None, metavar="W1,W2,...",
                   help="prior weights of the Y-stray grid epsY = %s (normalised; >= 0, a 0 "
                   "drops the value; default: equal weights; the karyotypes without a Y get "
                   "--epsY-prior-noY)"
                   % ",".join("%g" % y for y in model.DEFAULT_GRIDS["epsY"]))
    c.add_argument("--epsY-prior-noY", type=_weights, default=None, metavar="W1,W2,...",
                   help="prior weights of the epsY grid for the karyotypes without a Y chromosome "
                   "(no Y copy in their dosage: unaffectedfemale, Turner, XXX and every _f "
                   "condition); the karyotypes with a Y keep --epsY-prior. Default %s, whatever "
                   "--epsY-prior is (not applied to a bundle without chromosome-Y bins). The "
                   "legacy default (the --epsY-prior weights for all karyotypes) is "
                   "--epsY-prior-noY 1,1,1,1 (with the default --epsY-prior); the legacy prior "
                   "policy as a whole: %s"
                   % (",".join("%g" % x for x in DEFAULT_EPSY_PRIOR_NOY),
                      " ".join(LEGACY_PRIOR_ARGS)))
    c.add_argument("--x-aneuploidy-scale", type=float, default=None, metavar="S",
                   help="with --sex-prior incidence and --sex-aneuploidy-scale 1: multiply the "
                   "prior of the X aneuploidies only (sex-chromosome conditions changing X and "
                   "no other chromosome: klinefelter, Turner, XXX; not Jacobs or XXYY) by S >= 1, "
                   "taken from the unaffected karyotype of its sex. Default %g with --sex-prior "
                   "incidence and --sex-aneuploidy-scale 1, else 1 (an explicit S != 1 with "
                   "another --sex-prior / --sex-aneuploidy-scale is an error). The legacy "
                   "default prior (the config's incidences, equal epsY weights): %s"
                   % (DEFAULT_X_ANEUPLOIDY_SCALE, " ".join(LEGACY_PRIOR_ARGS)))
    c.add_argument("--no-dispersion", action="store_true",
                   help="no chromosome-scale (region-level) dispersion sigma_c: the bin-level "
                   "Dirichlet-multinomial only")
    c.add_argument("--baseline", default=None, metavar="FILE",
                   help="baseline correction learned with 'marthe.py baseline' (default: "
                   "<bundle>%s if it exists)" % baseline_mod.SUFFIX)
    c.add_argument("--no-baseline", action="store_true",
                   help="do not apply a baseline correction even if the bundle has one")
    c.add_argument("--keep-centromeres", action="store_true",
                   help="also use the bins inside the centromere (acen) bands (left out by "
                        "default; a baseline must be learned with the same setting)")
    c.add_argument("--no-screen", action="store_true",
                   help="no aberrant-bin/region screen: every model bin is used (the model "
                   "without the screen, exactly)")
    c.add_argument("--no-bin-screen", action="store_true",
                   help="screen regions only (no within-segment bin screen)")
    c.add_argument("--screen-z", type=float, default=screen_mod.Z, metavar="Z",
                   help="robust z threshold of the bin and region screens (default %(default)g)")
    c.add_argument("--screen-delta", type=float, default=screen_mod.DELTA, metavar="D",
                   help="region screen: never exclude a region within D (log ratio) of a "
                   "dosage some karyotype explains (default %(default)g)")
    c.add_argument("--bin-screen-delta", type=float, default=screen_mod.DELTA_BIN, metavar="D",
                   help="bin screen: never exclude a bin within D (log ratio) of its segment's "
                   "level (default %(default)g)")
    c.add_argument("--cnv-flag-mb", type=float, default=screen_mod.CNV_FLAG_MB, metavar="MB",
                   help="output only: flag unexplained_cnv (summary column unexplained_cnv_mb) "
                   "for a stretch of contiguous bins removed by the screen that holds at least "
                   "MB Mb of mappable sequence at a coverage ratio <= %g or >= %g: a "
                   "copy-number change no karyotype of the set fits, which the call ignores "
                   "(default %%(default)g; 0: off)" % (screen_mod.CNV_FLAG_LOSS,
                                                      screen_mod.CNV_FLAG_GAIN))
    c.add_argument("--rule-out", type=_names, default=None, metavar="NAME[,NAME...]|none",
                   help="common aneuploidies a euploid call is checked against (summary columns "
                   "not_excluded, log10_bf_vs_ruleout, ruleout_alternative, n_needed_euploid "
                   "(retained fragments, from an approximate expected log BF), "
                   "flag euploid_not_established; excluded: the data favor the call by at least "
                   "20:1, prior removed): karyotype "
                   "names of the config, a name without _m/_f standing for both sexes of an "
                   "autosomal condition; a euploid call is checked against the listed "
                   "karyotypes of its own sex; 'none': no check. Default: %s (those the config "
                   "has). Output only: calls and posteriors do not change"
                   % ",".join(output.RULE_OUT_DEFAULT))
    c.add_argument("--bins", action="store_true", help="write PREFIX.bins.tsv")
    c.add_argument("--plot", action="store_true", help="write PREFIX.<sample>.png (matplotlib)")
    c.set_defaults(func=cmd_call)

    d = sub.add_parser("dump", help="per-fragment table for benchmarking (no inference)")
    _add_bundle_args(d)
    _add_sample_args(d, dump=True)
    d.add_argument("--all-reads", action="store_true",
                   help="record every primary mapped read on every contig, with marthe's verdict "
                   "at --minmapq (default 30 then) and reference GC (indexed BAM needed)")
    d.add_argument("--gc-ref", default=None, metavar="FASTA",
                   help="with --all-reads: FASTA holding the non-bundle contigs, for their GC")
    d.set_defaults(func=cmd_dump)

    b = sub.add_parser("baseline", help="learn the bundle's baseline correction from saved counts "
                       "of euploid libraries")
    b.add_argument("counts", nargs="+", metavar="COUNTS",
                   help="saved counts (call --save-counts) of euploid (XX or XY) libraries")
    b.add_argument("--bundle", required=True, help="the bundle the counts were made with")
    b.add_argument("-o", "--out", default=None, metavar="FILE",
                   help="baseline file (default: <bundle>%s, used automatically by call)"
                   % baseline_mod.SUFFIX)
    b.add_argument("--sex", action="append", default=[], metavar="SAMPLE=F|M",
                   help="karyotype of a library given explicitly (XX: F, XY: M); otherwise it is "
                   "taken from the library's own call, which must be unaffectedfemale or "
                   "unaffectedmale (other libraries are skipped)")
    b.add_argument("--keep-centromeres", action="store_true",
                   help="learn the baseline with the bins inside the centromere (acen) bands "
                        "(for 'call --keep-centromeres')")
    b.add_argument("--min-libs", type=int, default=2,
                   help="bins informed by fewer libraries keep b = 1 (default 2)")
    b.add_argument("--config", default=DEFAULT_CONFIG,
                   help="karyotype config used for the libraries' own calls (default: %(default)s)")
    b.add_argument("--ref", default=None, help=argparse.SUPPRESS)
    b.add_argument("--cache", default=None, help=argparse.SUPPRESS)
    b.add_argument("-q", "--quiet", action="store_true", help="no progress messages")
    b.add_argument("--debug", action="store_true", help="show tracebacks of unexpected errors")
    b.set_defaults(func=cmd_baseline, threads=1, binsize=1.0, maxlen=None)
    return ap


def check_stream_args(args):
    """Checks of stream inputs and of the --bam-out options (UserError)."""
    fds = [streams.descriptor(b) for b in args.bams]
    fds = [fd for fd in fds if fd is not None]
    if fds.count(0) > 1:
        raise UserError("at most one input can be read from standard input ('-' / /dev/stdin)")
    if len(set(fds)) < len(fds):
        raise UserError("the same file descriptor is given twice as input: a stream can be read "
                        "only once")
    for b in args.bams:
        fd = streams.descriptor(b)
        if fd is not None:
            try:
                streams.check_descriptor(fd, b)
            except ValueError as exc:
                raise UserError(str(exc))
    if args.cmd != "call":
        if getattr(args, "all_reads", False) and any(streams.is_stream(b) for b in args.bams):
            raise UserError("dump --all-reads needs indexed BAM files: it cannot read a stream "
                            "(stdin, /dev/fd/N, FIFO)")
        return
    if args.sample is not None and (len(args.bams) != 1 or not args.sample.strip()
                                    or any(c in args.sample for c in "\t\n/")):
        raise UserError("--sample names the single input: give exactly one input and a name "
                        "without tabs, newlines or '/'")
    if args.bam_out is None:
        for opt, on in (("--ubam", args.ubam), ("--bam-out-threads", args.bam_out_threads),
                        ("--no-PG", args.no_PG)):
            if on:
                raise UserError("%s needs --bam-out" % opt)
        return
    if len(args.bams) != 1 or is_counts_file(args.bams[0]):
        raise UserError("--bam-out needs exactly one BAM/SAM/CRAM input (not a saved counts "
                        "file): it copies that input's records")
    if args.bam_out_threads < 0:
        raise UserError("--bam-out-threads must be >= 0")
    ofd = streams.output_descriptor(args.bam_out)
    if ofd == 2:
        raise UserError("--bam-out cannot be standard error (marthe's messages go there)")
    if ofd is not None:
        if ofd == 1 and os.isatty(1):
            raise UserError("--bam-out -: refusing to write BAM to a terminal (redirect or pipe "
                            "standard output)")
        if ofd == 0 or ofd in fds:
            raise UserError("--bam-out: descriptor %d is the input" % ofd)
        try:
            streams.check_descriptor(ofd, "--bam-out " + args.bam_out)
        except ValueError as exc:
            raise UserError(str(exc))
        return
    b = args.bams[0]
    if streams.descriptor(b) is None and os.path.exists(b) and os.path.exists(args.bam_out) \
            and os.path.samefile(b, args.bam_out):
        raise UserError("--bam-out %s is the input file" % args.bam_out)
    if args.bam_out.endswith((os.sep, "/")) or os.path.isdir(args.bam_out):
        raise UserError("--bam-out %r must be a file path, not a directory" % args.bam_out)
    if os.path.exists(args.bam_out) and not os.path.isfile(args.bam_out):
        return                  # a named FIFO or a device (/dev/null): opened as it is
    check_writable_dir(os.path.dirname(os.path.abspath(args.bam_out)), "--bam-out")


def take_stdout():
    """For --bam-out to standard output: return a private duplicate of descriptor 1 (for the
    BAM) and point descriptor 1 at standard error, so that no other output (print, C-level
    writes) can reach the BAM stream.  Not undone (the process ends after the command)."""
    try:
        sys.stdout.flush()
    except (OSError, ValueError, AttributeError):
        pass
    fd = os.dup(1)
    os.dup2(2, 1)
    return fd


def validate_args(args):
    """Range checks of the numeric options (UserError with the option name)."""
    def need(ok, msg):
        if not ok:
            raise UserError(msg)
    need(args.threads >= 1, "-t/--threads must be >= 1")
    need(args.binsize > 0, "--binsize must be > 0")
    need(args.maxlen is None or args.maxlen > 0, "--maxlen must be > 0")
    if args.cmd in ("call", "dump"):
        need(args.minlen is None or args.minlen > 0, "--minlen must be > 0")
        need(args.maxlen is None or args.minlen is None or args.minlen <= args.maxlen,
             "--minlen must be <= --maxlen")
        need(args.minmapq is None or args.minmapq >= 0, "--minmapq must be >= 0")
        need(args.target > 0, "--target must be > 0")
        check_writable_prefix(args.out)
    if args.cmd == "call":
        args.bams = list(args.bams) + list(args.from_counts)
        need(len(args.bams) > 0, "no input: give BAM/CRAM files or --from-counts FILE ...")
        check_stream_args(args)
        need(args.bundle or not any(is_counts_file(b) for b in args.bams),
             "saved counts files need --bundle (the bundle they were counted with)")
        if args.save_counts:
            check_writable_dir(os.path.abspath(args.save_counts), "--save-counts")
        need(args.no_arms or 0.0 < args.arm_prior < 1.0,
             "--arm-prior must be in (0, 1) (use --no-arms to switch the arm scan off)")
        need(args.contamination is None or 0.0 <= args.contamination < 1.0,
             "--contamination must be in [0, 1)")
        prior_options(args)
        need(math.isfinite(args.screen_z) and args.screen_z > 2,
             "--screen-z must be a finite number > 2 (use --no-screen to switch the screen off)")
        need(math.isfinite(args.screen_delta) and 0 <= args.screen_delta <= 1,
             "--screen-delta must be in [0, 1] (use --no-screen to switch the screen off)")
        need(math.isfinite(args.bin_screen_delta) and 0 <= args.bin_screen_delta <= 2,
             "--bin-screen-delta must be in [0, 2] (use --no-bin-screen to switch it off)")
        need(math.isfinite(args.cnv_flag_mb) and args.cnv_flag_mb >= 0,
             "--cnv-flag-mb must be a finite number >= 0 (0 switches the check off)")
    if args.cmd == "dump":
        check_stream_args(args)
    if args.cmd == "prepare" and args.out:
        check_writable_prefix(args.out, "--out")
    if args.cache:
        check_writable_dir(os.path.abspath(args.cache), "--cache")


# ------------------------------------------------------------------------------------------------
# baseline
# ------------------------------------------------------------------------------------------------

def euploid_fit(sc, S, bundle, ref, cache=None, sex=None):
    """(call name, sex, expected fragments per model bin (B',), n_b (B',), f) of one library
    (B' = the bins of Setup S, see model_bin_set), f the
    DM variance inflation (N + tau) / (1 + tau) at its MAP concentration tau.

    The library is called with the full model (Setup S, no baseline); ``sex`` "F"/"M" fixes
    its euploid karyotype, otherwise it is the call if that is unaffectedfemale or
    unaffectedmale (else sex None: not usable).  The expectation is that of the euploid
    karyotype of that sex at its MAP nuisance values."""
    mi = fragments.model_inputs(sc, bundle, ref, cache, keep=S.keep)
    res = model.infer(mi["Ns"], mi["n_b"], mi["M"], S.D, S.log_prior, S.partner_D, S.is_Y,
                      S.grids, S.ref_index, S.is_unaff, regions=S.regions)
    k = int(res.map_index)
    call = S.conds[k].name
    if sex is None and S.conds[k].is_unaffected:
        sex = S.conds[k].sex
    if sex is None or res.N <= 0:
        return call, None, None, np.asarray(mi["n_b"], float), None
    ku = S.unaff[sex]
    r1 = model.infer(mi["Ns"], mi["n_b"], mi["M"], S.D[[ku]], np.zeros(1), S.partner_D, S.is_Y,
                     S.grids, np.zeros(1, int), np.ones(1, bool), regions=S.regions)
    th = r1.map_nuisance
    E = res.N * model.expected_shares(mi["Ns"], mi["M"], S.D[[ku]], S.is_Y, th["eps"],
                                      th["epsY"], th["mixture"], S.partner_D[th["partner"]])[0]
    tau = float(th["tau"])
    f = 1.0 if not np.isfinite(tau) else (res.N + tau) / (1.0 + tau)
    return call, sex, E, np.asarray(mi["n_b"], float), f


# Karyotype / epsY prior of baseline learning, pinned to the config's incidences and equal epsY
# weights for every karyotype (the legacy call default, LEGACY_PRIOR_ARGS) whatever the call
# defaults are: a baseline (and the euploid assignment and variance inflation it learns) then
# does not change when the call defaults of --sex-prior, --sex-aneuploidy-scale, --epsY-prior,
# --x-aneuploidy-scale or --epsY-prior-noY change (they did: X-aneuploidy scale 10, noY epsY
# weights 1,1,0.3,0), and existing baselines stay valid.  Explicit values: None would now mean
# the call defaults for the last two.  (The 2026-12-15 per-sex correction of the M/F condition
# priors and the new 1q21.1 deletion incidence do change this prior; they can only change which
# training library is called euploid without --sex (logged by the learner), not the fit of a
# used library, whose expectation is that of the unaffected karyotype of its sex: euploid_fit.)
BASELINE_PRIOR = dict(sex_prior="incidence", sex_aneuploidy_scale=1.0, epsY_prior=None,
                      x_aneuploidy_scale=1.0,
                      epsY_prior_noY=[1.0] * len(model.DEFAULT_GRIDS["epsY"]))


def cmd_baseline(args):
    """marthe.py baseline: learn <bundle>.baseline.npz from saved counts of euploid libraries."""
    npz, js = prepare._bundle_paths(args.bundle)
    if not (os.path.exists(npz) and os.path.exists(js)):
        raise UserError("bundle not found: %s(.npz/.json)" % args.bundle)
    bundle = prepare.load_bundle(args.bundle)
    build = genome.load_build(bundle.build)
    ref = args.ref or bundle.header.get("ref_fa")
    sexes = {}
    for item in args.sex:
        name, _, sx = item.partition("=")
        if sx.upper() not in ("F", "M") or not name:
            raise UserError("--sex %r: expected SAMPLE=F or SAMPLE=M" % item)
        sexes[name] = sx.upper()
    out = args.out or baseline_mod.default_path(bundle.path)
    check_writable_dir(os.path.dirname(os.path.abspath(out)), "-o/--out")
    # no aberrant-bin/region screen when learning a baseline: it must learn the reproducible
    # build artefacts, not drop them (training libraries are curated euploids)
    cargs = build_parser().parse_args(["call", "--bundle", args.bundle, "--no-baseline",
                                       "--no-screen", "--config", args.config, "x"]
                                      + (["--keep-centromeres"] if args.keep_centromeres else []))
    for k, v in BASELINE_PRIOR.items():
        setattr(cargs, k, v)
    S = setup_model(bundle, build, load_conditions(args.config, build), cargs)
    libs = []
    for path in args.counts:
        try:
            sc, meta = fragments.load_counts(path, bundle)
        except (ValueError, OSError, KeyError) as exc:
            raise UserError("%s: %s" % (path, _friendly(exc)))
        name = meta["sample"]
        call, sex, E, n_b, f = euploid_fit(sc, S, bundle, ref, args.cache, sexes.get(name))
        if sex is None:
            warn("%s: called %s, not euploid; skipped (give --sex %s=F|M to use it)"
                 % (name, call, name))
            continue
        log("%s: call %s, used as %s (N=%d)" % (name, call, "XY" if sex == "M" else "XX", sc.N))
        libs.append(dict(name=name, sex=sex, n_b=n_b, E_b=E, f=f))
    unknown = set(sexes) - {lib["name"] for lib in libs}
    if unknown:
        warn("--sex given for samples not among the counts: %s" % ", ".join(sorted(unknown)))
    if len(libs) < args.min_libs:
        raise UserError("only %d usable euploid libraries; need at least --min-libs %d"
                        % (len(libs), args.min_libs))
    learned = baseline_mod.learn(libs, S.bins, S.bins["segment"], min_libs=args.min_libs)
    baseline_mod.save(out, learned, bundle, dict(config=os.path.abspath(args.config),
                                                 created=time.strftime("%Y-%m-%d %H:%M:%S"),
                                                 marthe_version=__version__), keep=S.keep)
    lb = learned["log_b"]
    print("baseline written: %s (%d libraries: %d XX, %d XY; %d bins with |log b| > 0.1, "
          "max b %.3g, min b %.3g; %d regions with omega > 0.05)"
          % (out, len(libs), sum(lib["sex"] == "F" for lib in libs),
             sum(lib["sex"] == "M" for lib in libs), int((np.abs(lb) > 0.1).sum()),
             float(np.exp(lb.max())), float(np.exp(lb.min())),
             int((learned["omega2"] > 0.05 ** 2).sum())))
    return 0


def main(argv=None):
    """Entry point; returns the exit code (0 ok, 1 some BAM failed or the --bam-out output
    failed, 2 usage/input error)."""
    ap = build_parser()
    args = ap.parse_args(argv)
    if not getattr(args, "cmd", None):
        ap.print_help()
        return 2
    _QUIET[0] = args.quiet
    args._argv = list(sys.argv[1:] if argv is None else argv)
    try:
        import pysam  # noqa: F401
    except ImportError:
        sys.stderr.write("marthe: pysam is required (pip install pysam)\n")
        return 2
    try:
        validate_args(args)
        if getattr(args, "bam_out", None) and streams.output_descriptor(args.bam_out) == 1:
            args._bam_out_fd = take_stdout()
        return args.func(args)
    except UserError as exc:
        sys.stderr.write("marthe: error: %s\n" % exc)
        return 2
    except streams.OutputError as exc:
        sys.stderr.write("marthe: error: %s\n" % exc)
        return 1
    except (OSError, ValueError, config.ConfigError, genome.GenomeError) as exc:
        if getattr(args, "debug", False):
            raise
        sys.stderr.write("marthe: error: %s: %s\n(run with --debug for a traceback)\n"
                         % (type(exc).__name__, exc))
        return 2


if __name__ == "__main__":
    sys.exit(main())

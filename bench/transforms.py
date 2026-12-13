"""Truth transforms and read draws.

A CASE is (source, transform, gc): the source's read table is thinned read by read
(independent Bernoulli trials, seeded) by the transform's keep probability times the
imposed-GC-bias weight, and a draw of N reads is then taken uniformly without replacement from
the surviving POOL reads (mapped, primary, not duplicate-flagged, not QC-fail; any MAPQ, any
contig).  Thinning and drawing are redone for every replicate with seed
seed_of(dataset, case, N, rep), so all methods see identical draws and replicates are
independent.

Transforms (keep probability per read; ``others`` = every other contig, MT/decoys included):

  identity  1                                     truth = the source's own truth
  T21/T18/T13  chromosome kept, others x 2/3      needs a euploid (XX/XY) source -> SEX+T21 ...
  XXY       X kept, autosomes + Y + others x 1/2  needs XY -> XXY
  XYY       Y kept, autosomes + X + others x 1/2  needs XY -> XYY
  X0        X x 1/2                               needs XX -> X0
  XXX       X kept, everything else x 2/3         needs XX -> XXX
  del5p     chr5 p arm (before the centromere) x 1/2   needs no autosomal event -> SEX+del5p

Imposed GC bias (``gc``): ``none``; ``bump`` (Gaussian w(g) = exp(-(g-mu)^2 / 2 sd^2), mu in
[0.35, 0.55], sd in [0.05, 0.12]); ``exp`` (w(g) = exp(slope (g - 0.4)), |slope| <= 8);
``random`` (bump or exp with probability 1/2).  Parameters are drawn per replicate; w is
normalised to a maximum of 1 over the 0.1-99.9 % GC range of the pool reads and clipped to
[0, 1]; reads without a GC value (window entirely N) get the mean weight.  The covariate g
(``gc_cov`` of a case):

  window  G+C fraction of the fragment window on the reference (source column ``gc``): the GC
          that marthe's strata condition on (complete fragments: span GC; truncated reads:
          read GC) -- "covariate-matched" bias, it tests model-assumption match;
  ext     G+C fraction of that window extended by GC_EXT_PAD bp on each side (source column
          ``gc_ext``, make_source.py): a covariate marthe does not model exactly (GC of the whole
          molecule and its surroundings, including the unseen part of a truncated fragment).

Replicates are independent draws only while N is small relative to the thinned pool: the
draw's ``n_candidates`` (thinned pool size) is returned and recorded so that cells with
N / pool > 0.2 can be flagged as dependent replicates (report.py).

``half`` (0 / 1): draw from the reads whose name hash has that parity only (both mates of a
pair share it).  run_bench.py uses it to keep a ChASM panel's reads disjoint from the test
draws of the same source.
"""
import numpy as np

import common as C

TRANSFORMS = ("identity", "T21", "T18", "T13", "XXY", "XYY", "X0", "XXX", "del5p")
GC_MODES = ("none", "bump", "exp", "random")
GC_COVS = ("window", "ext")
GC_COL = {"window": "gc", "ext": "gc_ext"}
GC_EXT_PAD = 150


def transform_truth(src_truth, transform):
    """Truth label after a transform; raises ValueError if the source does not qualify."""
    sex, ev = C.split_label(src_truth)
    if transform == "identity":
        return src_truth
    if transform in ("T21", "T18", "T13"):
        if sex not in C.EUPLOID or ev:
            raise ValueError("%s needs a euploid source, not %s" % (transform, src_truth))
        return C.make_label(sex, transform)
    if transform in ("XXY", "XYY"):
        if sex != "XY":
            raise ValueError("%s needs an XY source, not %s" % (transform, src_truth))
        return C.make_label(transform, ev)
    if transform in ("X0", "XXX"):
        if sex != "XX":
            raise ValueError("%s needs an XX source, not %s" % (transform, src_truth))
        return C.make_label(transform, ev)
    if transform == "del5p":
        if ev:
            raise ValueError("del5p needs a source without autosomal event, not %s" % src_truth)
        return C.make_label(sex, "del5p")
    raise ValueError("unknown transform %r (known: %s)" % (transform, ", ".join(TRANSFORMS)))


def _chr5_p_end(build_name):
    from marthelib import genome
    return genome.load_build(build_name).centromere("5")[0]


def keep_prob(src, idx, transform):
    """(len(idx),) keep probabilities of the transform for source reads ``idx`` (None = all 1)."""
    if transform == "identity":
        return None
    canon = src.cols["canon"][idx]
    p = np.ones(idx.size)
    if transform in ("T21", "T18", "T13"):
        p[:] = 2.0 / 3.0
        p[canon == C.CANON_INDEX[transform[1:]]] = 1.0
    elif transform == "XXY":
        p[:] = 0.5
        p[canon == C.I_X] = 1.0
    elif transform == "XYY":
        p[:] = 0.5
        p[canon == C.I_Y] = 1.0
    elif transform == "X0":
        p[canon == C.I_X] = 0.5
    elif transform == "XXX":
        p[:] = 2.0 / 3.0
        p[canon == C.I_X] = 1.0
    elif transform == "del5p":
        cen = _chr5_p_end(src.meta["build"])
        p[(canon == C.CANON_INDEX["5"]) & (src.cols["pos"][idx] < cen)] = 0.5
    else:
        raise ValueError("unknown transform %r" % transform)
    return p


def sample_gc_params(rng, mode):
    """Random GC-bias parameters for one replicate (None for mode 'none')."""
    if mode == "none":
        return None
    if mode == "random":
        mode = "bump" if rng.random() < 0.5 else "exp"
    if mode == "bump":
        return dict(family="bump", mu=float(rng.uniform(0.35, 0.55)), sd=float(rng.uniform(0.05, 0.12)))
    if mode == "exp":
        return dict(family="exp", slope=float(rng.uniform(-8.0, 8.0)))
    raise ValueError("unknown gc mode %r (known: %s)" % (mode, ", ".join(GC_MODES)))


def gc_weight_raw(g, par):
    g = np.asarray(g, dtype=float)
    if par["family"] == "bump":
        return np.exp(-0.5 * ((g - par["mu"]) / par["sd"]) ** 2)
    return np.exp(par["slope"] * (g - 0.4))


def gc_weights(g, par):
    """Thinning weights in [0, 1] (max 1 over the 0.1-99.9 % range of the finite g)."""
    g = np.asarray(g, dtype=float)
    ok = np.isfinite(g)
    w = np.empty(g.shape)
    if not ok.any():
        w[:] = 1.0
        return w
    lo, hi = np.quantile(g[ok], [0.001, 0.999])
    grid = np.linspace(lo, hi, 201)
    top = float(gc_weight_raw(grid, par).max())
    w[ok] = np.clip(gc_weight_raw(g[ok], par) / top, 0.0, 1.0)
    w[~ok] = w[ok].mean()
    return w


def gc_values(src, idx, gc_cov="window"):
    """GC covariate of the imposed bias for source reads ``idx``."""
    col = GC_COL.get(gc_cov)
    if col is None:
        raise ValueError("unknown gc_cov %r (known: %s)" % (gc_cov, ", ".join(GC_COVS)))
    if col not in src.cols:
        raise ValueError("source %s has no %r column (gc_cov=%s): remake it or run "
                         "make_source.py --add-gc-ext" % (src.name, col, gc_cov))
    return src.cols[col][idx]


def draw(src, transform, gc_mode, N, seed, half=None, gc_cov="window"):
    """One replicate: thin + draw.  Returns (sorted source indices or None if the thinned pool
    has fewer than N reads, info dict with n_candidates = thinned pool size)."""
    rng = np.random.default_rng(seed)
    pool = src.pool if half is None else src.half_pool(half)
    p = keep_prob(src, pool, transform)
    par = sample_gc_params(rng, gc_mode)
    if par is not None:
        w = gc_weights(gc_values(src, pool, gc_cov), par)
        p = w if p is None else p * w
    info = dict(seed=seed, gc=par)
    if par is not None and gc_cov != "window":
        par["cov"] = gc_cov
    if p is not None:
        cand = pool[rng.random(pool.size) < p]
        info["expected_kept_fraction"] = float(p.mean())
    else:
        cand = pool
    info["n_candidates"] = int(cand.size)
    if cand.size < N:
        return None, info
    idx = np.sort(rng.choice(cand, size=int(N), replace=False))
    return idx, info


def gc_desc(par):
    """Short text of GC-bias parameters for the flags column."""
    if not par:
        return ""
    cov = "" if par.get("cov", "window") == "window" else ",cov=%s" % par["cov"]
    if par["family"] == "bump":
        return "gc_bump(mu=%.3f,sd=%.3f%s)" % (par["mu"], par["sd"], cov)
    return "gc_exp(slope=%.2f%s)" % (par["slope"], cov)


def expected_fraction(src, transform):
    """Expected fraction of the pool kept by the transform alone (for planning)."""
    p = keep_prob(src, src.pool, transform)
    return 1.0 if p is None else float(p.mean())

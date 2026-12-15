#!/home/ctools/bin/python3
"""Benchmark runner: marthe, ChASM, KaryoRxRy (+ recalibrated), Ry and Rx on identical read draws.

    run_bench.py SPEC.(json|yaml) [--out DIR] [--threads N] [--only-methods ...] [--dry]

The spec lists sources (make_source.py tables), datasets (a protocol label, a ChASM euploid
panel and the cases = source x transform x imposed GC bias), depths and replicates; see
README.md.  Work is split into chunk files under OUT (default work/bench/results/<spec name>):

  <dataset>/N<N>/<case>.r<a>-<b>.tsv          marthe / KaryoRxRy(_cal) / Ry / Rx rows of reps a..b-1
  <dataset>/N<N>/<case>.r<a>-<b>.counts.tsv   ChASM input counts of the same draws
  <dataset>/N<N>/<case>.r<a>-<b>.evid.npz     method marthe_evid: evidence split of the marthe
                                              inference of every draw (rescore.py)
  <dataset>/N<N>/panel_<XX|XY>.N<Np>.p<P>.counts.tsv   ChASM counts of the euploid panel draws
  <dataset>/N<N>/chasm_<mode>.tsv             ChASM rows (cohort / external designs)
  <dataset>/N<N>/chasm_<mode>.batches.tsv     composition of every ChASM run (batch)

Resuming: a chunk is skipped when it exists and holds every requested method (a chunk lacking
a method gets only the missing method computed and merged); a ChASM result is redone when its
inputs changed (``.sig`` file).  Replicates, depths, methods, cases and the ChASM settings may
change between runs into the same OUT (new chunk files); everything else must equal OUT/spec.json
(else refused, --force-spec to override); so must marthe's CLI default prior recorded there
(key marthe_default_prior) when marthe / marthe_nobl / marthe_noscreen rows depend on it, so a
resumed OUT never mixes rows made under two default priors.  All chunks of the current spec are concatenated into
OUT/bench.tsv (long format, one row per draw x method):

  dataset source transform gc case truth N rep method call raw_call correct correct_sex
  confident posterior_of_call posterior_truth n_used n_pool seed flags

(n_pool = size of the thinned pool the draw was taken from; N / n_pool > 0.2 = dependent
replicates, flagged by report.py.)
"""
import argparse
import json
import multiprocessing
import os
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import methods as Me  # noqa: E402
import transforms as T  # noqa: E402

COLUMNS = ("dataset", "source", "transform", "gc", "case", "truth", "N", "rep", "method", "call",
           "raw_call", "correct", "correct_sex", "confident", "posterior_of_call",
           "posterior_truth", "n_used", "n_pool", "seed", "flags")
DRAW_METHODS = ("marthe", "marthe_nobl", "marthe_noscreen", "marthe_evid", "KaryoRxRy",
                "KaryoRxRy_cal", "Ry", "Rx")
# marthe_nobl: marthe with --no-baseline; marthe_noscreen: with --no-screen (ablation);
# marthe_evid: marthe under the legacy prior D (marthe.LEGACY_PRIOR_ARGS, the reference policy of
# rescore.py) plus the evidence sidecar <chunk>.evid.npz (rescore.py)
MARTHE_METHODS = ("marthe", "marthe_nobl", "marthe_noscreen", "marthe_evid")
BASELINE_ARGS = ("--baseline", "--no-baseline")
ALL_METHODS = DRAW_METHODS + ("ChASM",)
DEFAULT_DEPTHS = [1000, 2000, 5000, 10000, 20000, 50000, 100000, 300000, 1000000]
COUNT_COLS = ["chr%d" % i for i in range(1, 23)] + ["X", "Y"]

_W = {}            # worker globals (inherited through fork)


def log(msg):
    sys.stderr.write("[%s] %s\n" % (time.strftime("%H:%M:%S"), msg))
    sys.stderr.flush()


# ---------------------------------------------------------------------------------------------
# spec
# ---------------------------------------------------------------------------------------------

def case_id(case):
    gc = case.get("gc", "none")
    if case.get("gc_cov", "window") != "window":
        gc = "%s+%s" % (gc, case["gc_cov"])
    return "%s~%s~%s" % (case["source"], case.get("transform", "identity"), gc)


def _norm_case(c, sources):
    c = dict(c) if isinstance(c, dict) else dict(source=c)
    c.setdefault("transform", "identity")
    c.setdefault("gc", "none")
    c.setdefault("gc_cov", "window")
    if c["source"] not in sources:
        raise ValueError("unknown source %r" % c["source"])
    if c["gc"] not in T.GC_MODES:
        raise ValueError("unknown gc mode %r" % c["gc"])
    if c["gc_cov"] not in T.GC_COVS:
        raise ValueError("unknown gc_cov %r (known: %s)" % (c["gc_cov"], ", ".join(T.GC_COVS)))
    c["id"] = case_id(c)
    return c


def normalise_spec(spec, spec_path=None):
    """Fill defaults, resolve paths, compute case ids and truths."""
    s = dict(spec)
    base = os.path.dirname(os.path.abspath(spec_path)) if spec_path else os.getcwd()

    def path(p):
        return p if (p is None or os.path.isabs(p)) else os.path.normpath(os.path.join(base, p))
    s.setdefault("name", os.path.splitext(os.path.basename(spec_path or "bench"))[0])
    s["depths"] = [int(float(n)) for n in s.get("depths", DEFAULT_DEPTHS)]
    s["reps"] = int(s.get("reps", 50))
    s["methods"] = list(s.get("methods", ALL_METHODS))
    bad = [m for m in s["methods"] if m not in ALL_METHODS]
    if bad:
        raise ValueError("unknown methods %s (known: %s)" % (bad, ", ".join(ALL_METHODS)))
    s["bundle"] = path(s.get("bundle"))
    s["ref"] = path(s.get("ref"))
    s["cache"] = path(s.get("cache"))
    s["marthe_args"] = list(s.get("marthe_args", []))
    s["chunk_reps"] = int(s.get("chunk_reps", 10))
    s["dedup"] = s.get("dedup", "auto")
    if s["dedup"] not in ("auto", "none"):
        raise ValueError("dedup must be auto or none")
    ch = dict(modes=["cohort"], panel_per_sex=50, batch=5, max_per_type=1, external_protocol=None,
              panel_depth=None)
    ch.update(s.get("chasm") or {})
    ch["batch"], ch["max_per_type"] = int(ch["batch"]), int(ch["max_per_type"])
    if ch["batch"] < 1 or ch["max_per_type"] < 1:
        raise ValueError("chasm.batch and chasm.max_per_type must be >= 1")
    s["chasm"] = ch
    s["sources"] = {k: path(v) for k, v in s["sources"].items()}
    for ds in s["datasets"]:
        ds.setdefault("protocol", ds["name"])
        if "chasm_y_noise" in ds:
            raise ValueError("dataset %s: chasm_y_noise was replaced by y_mismap (simulated "
                             "Y-mismapped reads added to every method's draw, see README)" % ds["name"])
        ym = ds.get("y_mismap", 0.0)
        ds["y_mismap"] = ym if ym == "empirical" else float(ym)
        ds["marthe_args"] = list(ds.get("marthe_args") or [])
        ds["baseline"] = _norm_baseline(ds, s, path)
        ds["panel_reads"] = ds.get("panel_reads", "disjoint")
        if ds["panel_reads"] not in ("disjoint", "shared"):
            raise ValueError("dataset %s: panel_reads must be disjoint or shared" % ds["name"])
        try:
            ds["cases"] = [_norm_case(c, s["sources"]) for c in ds["cases"]]
            panel = {}
            for sex, pcs in (ds.get("panel") or {}).items():
                pcs = pcs if isinstance(pcs, list) else [pcs]
                if not pcs:
                    raise ValueError("empty panel %s" % sex)
                panel[sex] = [_norm_case(pc, s["sources"]) for pc in pcs]
        except ValueError as e:
            raise ValueError("dataset %s: %s" % (ds["name"], e))
        ds["panel"] = panel
        # sources both in the panel and in the test cases: their pool is split in two halves by
        # read-name hash (panel half 1, test half 0) unless panel_reads: shared
        both = {pc["source"] for v in panel.values() for pc in v} & {c["source"] for c in ds["cases"]}
        ds["split_sources"] = sorted(both) if ds["panel_reads"] == "disjoint" else []
    return s


def _norm_baseline(ds, s, path):
    """Dataset ``baseline`` -> {source name or '*': 'default' | 'none' | absolute path}.

    ``baseline`` of a dataset is either one value for every source or a mapping
    ``{source: value, '*': fallback}``; a value is ``default`` (the CLI's own choice: the bundle's
    sidecar <bundle>.baseline.npz if it exists), ``none`` (``--no-baseline``) or a baseline file
    (``--baseline FILE``, relative to the spec).  The baseline of a draw is the value of its
    case's source (e.g. a leave-one-out baseline learned without that library).  Absent:
    {'*': 'default'}."""
    b = ds.get("baseline", "default")
    b = dict(b) if isinstance(b, dict) else {"*": b}
    b.setdefault("*", "default")
    out = {}
    for k, v in b.items():
        if k != "*" and k not in s["sources"]:
            raise ValueError("dataset %s: baseline of unknown source %r" % (ds["name"], k))
        if v is None or str(v).lower() == "none":
            out[k] = "none"
        elif str(v) == "default":
            out[k] = "default"
        else:
            out[k] = path(str(v))
            if not os.path.exists(out[k]):
                raise ValueError("dataset %s: baseline file not found: %s" % (ds["name"], out[k]))
    other = [a for a in s["marthe_args"] + ds["marthe_args"] if a in BASELINE_ARGS]
    if other and set(out.values()) != {"default"}:
        raise ValueError("dataset %s: %s in marthe_args and a baseline key: give one of them"
                         % (ds["name"], "/".join(other)))
    return out


def legacy_prior_args():
    """``marthe.py call`` options of the legacy default prior (marthe.LEGACY_PRIOR_ARGS: the
    config's incidences with X-aneuploidy scale 1, equal epsY weights for every karyotype; with
    the per-sex M/F prior scaling of the current code since 2026-12-15), the policy D that
    rescore.py re-scores evidence sidecars from."""
    import marthe
    return list(marthe.LEGACY_PRIOR_ARGS)


def marthe_args_of(spec, ds, source, method="marthe"):
    """Extra ``marthe.py call`` options of a draw of ``source`` in dataset ``ds``: the spec's
    marthe_args, the dataset's marthe_args, then the source's baseline (dataset key
    ``baseline``).  ``method`` marthe_nobl: the same without any baseline (--no-baseline);
    marthe_noscreen: the same options plus --no-screen (no aberrant-bin/region screen);
    marthe_evid: the legacy prior options (legacy_prior_args) first, then those of marthe
    (spec options can still override them): its sidecars are made under the reference
    policy D of rescore.py, not under the current CLI default prior."""
    if method == "marthe_evid":
        return legacy_prior_args() + marthe_args_of(spec, ds, source, "marthe")
    args = list(spec["marthe_args"]) + list(ds.get("marthe_args") or [])
    if method == "marthe_noscreen":
        return marthe_args_of(spec, ds, source, "marthe") + ["--no-screen"]
    if method == "marthe_nobl":
        out, i = [], 0
        while i < len(args):                        # drop baseline options, then --no-baseline
            if args[i] == "--baseline":
                i += 2
                continue
            if args[i] != "--no-baseline":
                out.append(args[i])
            i += 1
        return out + ["--no-baseline"]
    bl = ds.get("baseline") or {"*": "default"}
    v = bl.get(source, bl.get("*", "default"))
    if v == "none":
        return args + ["--no-baseline"]
    if v != "default":
        return args + ["--baseline", v]
    return args


# methods whose rows depend on marthe's CLI default prior (marthe_evid pins the legacy prior)
DEFAULT_PRIOR_METHODS = ("marthe", "marthe_nobl", "marthe_noscreen")
# OUT/spec.json key recording that default (written by main; not part of invariant_spec)
DEFAULT_PRIOR_KEY = "marthe_default_prior"
_PRIOR_OPTIONS = ("--x-aneuploidy-scale", "--epsY-prior-noY")


def default_prior_tag():
    """The ``marthe.py call`` default prior policy of this code (the options a draw without
    explicit prior options gets), e.g. ``x_aneuploidy_scale=10;epsY_prior_noY=1,1,0.3,0``."""
    import marthe
    return "x_aneuploidy_scale=%g;epsY_prior_noY=%s" % (
        marthe.DEFAULT_X_ANEUPLOIDY_SCALE,
        ",".join("%g" % x for x in marthe.DEFAULT_EPSY_PRIOR_NOY))


def uses_default_prior(spec):
    """True if a requested marthe method (DEFAULT_PRIOR_METHODS) runs some draw without both
    --x-aneuploidy-scale and --epsY-prior-noY, i.e. its rows depend on the CLI default prior."""
    for ds in spec["datasets"]:
        for c in ds["cases"]:
            for m in DEFAULT_PRIOR_METHODS:
                if m in spec["methods"]:
                    given = {a.split("=", 1)[0] for a in marthe_args_of(spec, ds, c["source"], m)}
                    if not all(o in given for o in _PRIOR_OPTIONS):
                        return True
    return False


def check_default_prior(old, spec):
    """Resuming into an OUT whose spec.json is ``old``: an error message if the requested marthe
    rows depend on the CLI default prior and ``old`` records another one (an OUT written before
    the key existed, i.e. under the legacy default, records none), else None.  The marthe rows
    of OUT would otherwise mix two default priors (existing chunks are not recomputed)."""
    if not uses_default_prior(spec):
        return None
    have, want = old.get(DEFAULT_PRIOR_KEY), default_prior_tag()
    if have == want:
        return None
    return ("%s was written under marthe's default prior %s, this code's default is %s: the "
            "rows of %s would mix two priors (use another --out, give the prior options "
            "explicitly in marthe_args, e.g. marthe.LEGACY_PRIOR_ARGS, or --force-spec)"
            % ("OUT/spec.json", have or "(not recorded: the legacy default "
               "x_aneuploidy_scale=1;epsY_prior_noY=1,1,1,1 or older)", want,
               "/".join(m for m in DEFAULT_PRIOR_METHODS if m in spec["methods"])))


def marthe_arg_sets(spec):
    """Every distinct option tuple the spec's marthe methods need (to build their Setups once,
    before forking)."""
    out = []
    for ds in spec["datasets"]:
        for c in ds["cases"]:
            for m in MARTHE_METHODS:
                if m in spec["methods"]:
                    a = tuple(marthe_args_of(spec, ds, c["source"], m))
                    if a not in out:
                        out.append(a)
    return out


# spec keys that may change between runs into the same OUT (they only add or select chunk files;
# ChASM results carry their own input signature)
GROWABLE = ("reps", "depths", "methods", "chunk_reps", "chasm")


def invariant_spec(spec):
    s = {k: v for k, v in spec.items() if k not in GROWABLE and k != DEFAULT_PRIOR_KEY}
    s["datasets"] = [{k: v for k, v in ds.items() if k != "cases"} for ds in spec["datasets"]]
    return s


def load_sources(spec):
    out = {}
    for name, p in spec["sources"].items():
        out[name] = C.Source(p)
    for ds in spec["datasets"]:
        pcs = [pc for v in ds["panel"].values() for pc in v]
        for c in list(ds["cases"]) + pcs:
            c["truth"] = T.transform_truth(out[c["source"]].meta["truth"], c["transform"])
        for sex, v in ds["panel"].items():
            for pc in v:
                if pc["truth"] != sex:
                    raise ValueError("dataset %s: panel %s case %s has truth %s"
                                     % (ds["name"], sex, pc["id"], pc["truth"]))
        if "KaryoRxRy_cal" in spec["methods"]:
            ds["karyo_cal"] = karyo_calibration(ds, out)
    return out


def karyo_calibration(ds, sources):
    """KaryoRxRy_cal thresholds of a dataset: statistics of its euploid panel sources (their
    whole panel pool: the half kept for the panel when the pool is split, so the test draws are
    not used), see methods.karyo_calibration."""
    if not ("XX" in ds["panel"] and "XY" in ds["panel"]):
        raise ValueError("dataset %s: KaryoRxRy_cal needs panel XX and XY (its euploids)" % ds["name"])
    st = {}
    for sex in ("XX", "XY"):
        st[sex] = []
        for pc in ds["panel"][sex]:
            src = sources[pc["source"]]
            half = 1 if pc["source"] in ds["split_sources"] else None
            pool = src.pool if half is None else src.half_pool(half)
            p = T.keep_prob(src, pool, pc["transform"])
            st[sex].append(Me.karyo_stats(src, pool if p is None else pool[p >= 1.0]))
    return Me.karyo_calibration(st["XX"], st["XY"])


# ---------------------------------------------------------------------------------------------
# tasks
# ---------------------------------------------------------------------------------------------

def _fmt(v):
    if isinstance(v, (bool, np.bool_)):
        return "1" if v else "0"
    if isinstance(v, (float, np.floating)):
        return "NA" if not np.isfinite(v) else "%.6g" % v
    if v is None:
        return "NA"
    return str(v)


def write_rows(path, rows, columns=COLUMNS):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        fh.write("\t".join(columns) + "\n")
        for r in rows:
            fh.write("\t".join(_fmt(r.get(c)) for c in columns) + "\n")
    os.replace(tmp, path)


def read_rows(path):
    with open(path) as fh:
        head = fh.readline().rstrip("\n").split("\t")
        return [dict(zip(head, ln.rstrip("\n").split("\t"))) for ln in fh if ln.strip()]


def finish_row(base, res, truth):
    r = dict(base)
    r.update(res)
    call = r["call"]
    r["correct"] = call == truth
    r["correct_sex"] = (C.label_sex(call) == C.label_sex(truth)) if call != "NA" else False
    return r


def chunk_dir(out, ds, N):
    return os.path.join(out, ds, "N%d" % N)


def panel_path(out, ds, N, sex, Np, P):
    return os.path.join(chunk_dir(out, ds, N), "panel_%s.N%d.p%d.counts.tsv" % (sex, Np, P))


def draw_tasks(spec, out):
    t = []
    for ds in spec["datasets"]:
        for N in spec["depths"]:
            for c in ds["cases"]:
                for r0 in range(0, spec["reps"], spec["chunk_reps"]):
                    r1 = min(spec["reps"], r0 + spec["chunk_reps"])
                    p = os.path.join(chunk_dir(out, ds["name"], N), "%s.r%03d-%03d.tsv" % (c["id"], r0, r1))
                    t.append(("draw", ds["name"], c["id"], N, r0, r1, p))
            if "ChASM" in spec["methods"] and "cohort" in spec["chasm"]["modes"]:
                Np, P = panel_n(spec, N), spec["chasm"]["panel_per_sex"]
                for sex in ("XX", "XY"):
                    if sex not in ds["panel"]:
                        raise ValueError("dataset %s: ChASM cohort mode needs panel XX and XY" % ds["name"])
                    t.append(("panel", ds["name"], sex, Np, 0, P, panel_path(out, ds["name"], N, sex, Np, P)))
    return t


def panel_n(spec, N):
    """Depth of the ChASM panel draws for test depth N (chasm.panel_depth, default N)."""
    return int(spec["chasm"].get("panel_depth") or N)


def _dataset(name):
    return next(d for d in _W["spec"]["datasets"] if d["name"] == name)


def _case(ds, cid):
    for c in ds["cases"]:
        if c["id"] == cid:
            return c
    raise KeyError(cid)


def _base(ds, c, N, rep, seed, n_pool=None):
    return dict(dataset=ds["name"], source=c["source"], transform=c["transform"], gc=case_gc(c),
                case=c["id"], truth=c["truth"], N=N, rep=rep, seed=seed, n_pool=n_pool)


def case_gc(c):
    return c["gc"] if c.get("gc_cov", "window") == "window" else "%s+%s" % (c["gc"], c["gc_cov"])


def panel_draw(ds, sex, rep):
    """(panel case, seed key parts, half) of panel replicate ``rep`` of one sex: the panel's
    sources are used in turn; the seed carries a 'panel' tag (never a test draw) and the
    reads come from the panel half of a split source."""
    pcs = ds["panel"][sex]
    pc = pcs[rep % len(pcs)]
    half = 1 if pc["source"] in ds["split_sources"] else None
    return pc, half


def test_half(ds, c):
    return 0 if c["source"] in ds["split_sources"] else None


def _y_extra(rate, N, seed):
    """Number of simulated Y-mismapped reads of a draw (dataset option y_mismap): Poisson(rate x
    N); rate 'empirical' = per draw, a rate resampled from the Y / total read fractions of the
    female shotgun libraries of ChASM_empirical.tsv (C.female_y_rates)."""
    if rate == "empirical":
        rng = np.random.default_rng(C.seed_of("y_mismap", seed))
        return int(rng.poisson(rng.choice(C.female_y_rates()) * N))
    if rate <= 0:
        return 0
    return int(np.random.default_rng(C.seed_of("y_mismap", seed)).poisson(rate * N))


def _has_y_mismap(ds):
    return ds["y_mismap"] == "empirical" or ds["y_mismap"] > 0


def _chunk_methods(path):
    """Methods present in an existing draw chunk (None if the file does not exist); marthe_evid
    counts only with its evidence sidecar."""
    if not os.path.exists(path):
        return None
    have = {r["method"] for r in read_rows(path)}
    if "marthe_evid" in have and not os.path.exists(evid_path(path)):
        have.discard("marthe_evid")
    return have


def evid_path(chunk):
    """Evidence sidecar of a draw chunk (method marthe_evid)."""
    return chunk[:-4] + ".evid.npz"


EVID_FORMAT = 2      # 2: + the rule-out keys of methods.ruleout_evidence (format 1 sidecars
                     # lack them; rescore.py reads both)


def evid_record(row, ev):
    """One draw of an evidence sidecar: the finished marthe_evid row and its evidence (None
    without fragments or with an insufficient pool)."""
    status = "ok" if ev is not None else ("insufficient_pool" if "insufficient_pool" in
                                          str(row.get("raw_call")) else "no_fragments")
    return dict(row=row, ev=ev, status=status)


RULEOUT_KEYS = ("equiv_class", "ruleout_set", "euploid_index", "elbf_euploid", "n_needed_k",
                "n_needed_euploid")


def write_evidence(path, recs, table, marthe_args):
    """Write the evidence sidecar of a chunk: draw identifiers (dataset, source, transform, gc,
    case, truth, N, rep, seed, n_pool), status (ok / no_fragments / insufficient_pool), the
    marthe_evid row values (call, posterior_of_call, posterior_truth, n_used), the karyotypes
    once (Marthe.condition_table: name, harness label, prior role, sex, kind, class,
    incidence, unaffected) and per draw the log prior used, marginal_loglik, post, map_index,
    L_epsY (R, K, Y) with epsY (Y,) / epsY_lp (R, Y), and L_mix (R, K, J) with mix_c,
    mix_partner (J,) / mix_lp (R, K, J) (NaN for draws without evidence); format 2 also
    methods.ruleout_evidence per draw: equiv_class (R, K) (-1 without evidence), ruleout_set
    (R, K), euploid_index (R, 2) (-1), elbf_euploid (R, 2, K), n_needed_k (R, 2, K),
    n_needed_euploid (R, 2) (NaN without evidence) (bench/ruleout.py)."""
    R = len(recs)
    K = table["cond_name"].size
    ok = [r["ev"] for r in recs if r["ev"] is not None]
    Y = ok[0]["epsY"].size if ok else 0
    J = ok[0]["mix_c"].size if ok else 0
    out = dict(table)
    for k in ("dataset", "source", "transform", "gc", "case", "truth", "call", "raw_call"):
        out[k] = np.array([str(r["row"][k]) for r in recs])
    out["status"] = np.array([r["status"] for r in recs])
    out["N"] = np.array([int(r["row"]["N"]) for r in recs], dtype=np.int64)
    out["rep"] = np.array([int(r["row"]["rep"]) for r in recs], dtype=np.int64)
    out["seed"] = np.array([int(r["row"]["seed"]) for r in recs], dtype=np.int64)
    out["n_pool"] = np.array([-1 if r["row"].get("n_pool") is None else int(r["row"]["n_pool"])
                              for r in recs], dtype=np.int64)
    for k in ("posterior_of_call", "posterior_truth", "n_used"):
        out[k] = np.array([float(r["row"][k]) for r in recs], dtype=float)
    out["confident"] = np.array([bool(r["row"]["confident"]) for r in recs])
    nan = np.full
    arrs = dict(log_prior=nan((R, K), np.nan), marginal_loglik=nan((R, K), np.nan),
                post=nan((R, K), np.nan), map_index=nan(R, -1, dtype=np.int64),
                N_used=nan(R, np.nan), L_epsY=nan((R, K, Y), np.nan), epsY_lp=nan((R, Y), np.nan),
                L_mix=nan((R, K, J), np.nan), mix_lp=nan((R, K, J), np.nan),
                equiv_class=nan((R, K), -1, dtype=np.int64), ruleout_set=nan((R, K), False),
                euploid_index=nan((R, 2), -1, dtype=np.int64),
                elbf_euploid=nan((R, 2, K), np.nan), n_needed_k=nan((R, 2, K), np.nan),
                n_needed_euploid=nan((R, 2), np.nan))
    for i, r in enumerate(recs):
        ev = r["ev"]
        if ev is None:
            continue
        for k in arrs:
            if k in RULEOUT_KEYS and k not in ev:     # an evidence dict without them
                continue
            arrs[k][i] = ev[k]
    out.update(arrs)
    out["epsY"] = ok[0]["epsY"] if ok else np.zeros(0)
    out["mix_c"] = ok[0]["mix_c"] if ok else np.zeros(0)
    out["mix_partner"] = ok[0]["mix_partner"] if ok else np.zeros(0, dtype=np.int64)
    out["marthe_args"] = np.array(" ".join(marthe_args))
    out["format"] = np.array(EVID_FORMAT)
    tmp = path[:-4] + ".tmp.npz"
    np.savez_compressed(tmp, **out)
    os.replace(tmp, path)


def read_evidence(path):
    """An evidence sidecar as a dict of arrays."""
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _draw_methods():
    return [m for m in _W["spec"]["methods"] if m in DRAW_METHODS]


def run_task(task):
    """Worker entry: returns (path, error or None)."""
    kind, dsn, key, N, r0, r1, path = task
    try:
        if task_done(task, _W["spec"], _W["out"]):
            return path, None
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if kind == "chasm":
            run_chasm_task(dsn, N, key, path)
            return path, None
        spec = _W["spec"]
        ds = _dataset(dsn)
        old_rows = []
        if kind == "draw":
            have = _chunk_methods(path) or set()
            methods = [m for m in _draw_methods() if m not in have]
            if have:
                old_rows = [r for r in read_rows(path) if r["method"] in have]
        else:
            methods = []
        evid_recs = []
        cpath = path[:-4] + ".counts.tsv" if kind == "draw" else path
        need_counts = not os.path.exists(cpath)
        rows, crows = [], []
        rate = ds["y_mismap"]
        for rep in range(r0, r1):
            if kind == "panel":
                c, half = panel_draw(ds, key, rep)
                seed = C.seed_of(dsn, "panel", key, c["id"], N, rep)
            else:
                c, half = _case(ds, key), test_half(ds, _case(ds, key))
                seed = C.seed_of(dsn, c["id"], N, rep)
            src = _W["sources"][c["source"]]
            idx, info = T.draw(src, c["transform"], c["gc"], N, seed, half=half, gc_cov=c["gc_cov"])
            npool = info["n_candidates"]
            base = _base(ds, c, N, rep, seed, npool)
            gcf = T.gc_desc(info["gc"])
            fl0 = [gcf] + (["pool_half=%d" % half] if half is not None else [])
            if idx is None:
                fl = "insufficient_pool(%d<%d)" % (npool, N)
                crows.append(dict(case=c["id"], rep=rep, seed=seed, ok=0, n_pool=npool,
                                  flags=";".join(x for x in fl0 + [fl] if x)))
                for m in methods:
                    rows.append(finish_row(base, Me._row(m, "NA", "insufficient_pool", False,
                                                         flags=fl0 + [fl]), c["truth"]))
                    if m == "marthe_evid":
                        evid_recs.append(evid_record(rows[-1], None))
                continue
            dedup = spec["dedup"] == "auto" and bool(src.meta.get("marthe_dedup_auto"))
            cidx, ndup = Me.competitor_reads(src, idx) if dedup else (idx, 0)
            ky = _y_extra(rate, N, seed)
            fl1 = fl0 + (["y_mismap=%d" % ky] if _has_y_mismap(ds) else [])
            cc = Me.chasm_counts(src, cidx)
            cc[C.I_Y] += ky
            cr = dict(case=c["id"], rep=rep, seed=seed, ok=1, n_pool=npool,
                      flags=";".join(x for x in fl1 + (["dedup_removed=%d" % ndup] if dedup else []) if x))
            cr.update(zip(COUNT_COLS, cc.tolist()))
            crows.append(cr)
            if not methods:
                continue
            counts30 = Me.contig_counts(src, cidx, Me.RXRY_MINQ)
            if ky:
                yc = Me.y_contig(src)
                counts30[yc] = counts30.get(yc, 0) + ky
            done_marthe = {}
            evid_margs = (tuple(marthe_args_of(spec, ds, c["source"], "marthe_evid"))
                          if "marthe_evid" in methods else None)
            ev = None
            for m in methods:
                if m in MARTHE_METHODS:
                    margs = tuple(marthe_args_of(spec, ds, c["source"], m))
                    if margs in done_marthe:        # same options (e.g. a dataset without
                        res = dict(done_marthe[margs], method=m)    # baseline): same result
                    else:
                        want = margs == evid_margs  # one inference serves marthe and marthe_evid
                        kw = dict(evidence=True) if want else {}
                        res = _W["marthe"].run(src, idx, c["truth"], extra_y=ky, seed=seed,
                                               dedup=dedup, extra_args=margs, method=m, **kw)
                        e = res.pop("_evidence", None)
                        if want:
                            ev = e
                        done_marthe[margs] = dict(res)
                    extra = fl1
                else:
                    fn = {"KaryoRxRy": Me.run_karyo, "KaryoRxRy_cal": Me.run_karyo,
                          "Ry": Me.run_ry, "Rx": Me.run_rx}[m]
                    kw = dict(cal=ds["karyo_cal"]) if m == "KaryoRxRy_cal" else {}
                    res = fn(src, cidx, c["truth"], counts=counts30, **kw)
                    extra = fl1 + (["dedup_removed=%d" % ndup] if dedup else [])
                res["flags"] = ";".join(x for x in [res["flags"]] + extra if x)
                rows.append(finish_row(base, res, c["truth"]))
                if m == "marthe_evid":
                    evid_recs.append(evid_record(rows[-1], ev))
        if need_counts or kind == "panel":
            write_rows(cpath, crows, ("case", "rep", "seed", "ok", "n_pool") + tuple(COUNT_COLS) + ("flags",))
        if evid_recs:
            margs = marthe_args_of(spec, ds, _case(ds, key)["source"], "marthe_evid")
            write_evidence(evid_path(path), evid_recs,
                           _W["marthe"].condition_table(tuple(margs)), margs)
        if kind == "draw":
            order = {m: i for i, m in enumerate(DRAW_METHODS)}
            allr = old_rows + [{k: _fmt(v) for k, v in r.items()} for r in rows]
            allr.sort(key=lambda r: (int(r["rep"]), order.get(r["method"], 99)))
            write_rows(path, allr)
        return path, None
    except Exception:  # noqa: BLE001 - reported, the other chunks continue
        return path, traceback.format_exc()


def _read_counts(path):
    out = []
    for r in read_rows(path):
        r["rep"] = int(r["rep"])
        r["ok"] = r["ok"] == "1"
        if r["ok"]:
            r["counts"] = np.array([int(r[k]) for k in COUNT_COLS])
        out.append(r)
    return out


def chasm_tasks(spec, out):
    t = []
    if "ChASM" not in spec["methods"]:
        return t
    for ds in spec["datasets"]:
        for N in spec["depths"]:
            for mode in spec["chasm"]["modes"]:
                p = os.path.join(chunk_dir(out, ds["name"], N), "chasm_%s.tsv" % mode)
                t.append(("chasm", ds["name"], mode, N, 0, 0, p))
    return t


def _test_count_paths(spec, ds, N, out):
    d = chunk_dir(out, ds["name"], N)
    ps = []
    for c in ds["cases"]:
        for r0 in range(0, spec["reps"], spec["chunk_reps"]):
            r1 = min(spec["reps"], r0 + spec["chunk_reps"])
            ps.append(os.path.join(d, "%s.r%03d-%03d.counts.tsv" % (c["id"], r0, r1)))
    return ps


def chasm_signature(spec, ds, N, mode, out):
    """Everything a ChASM result depends on (beyond the invariant spec): its input files."""
    ch = spec["chasm"]
    sig = dict(mode=mode, batch=ch["batch"], max_per_type=ch["max_per_type"],
               tests=[os.path.basename(p) for p in _test_count_paths(spec, ds, N, out)])
    if mode == "cohort":
        Np, P = panel_n(spec, N), ch["panel_per_sex"]
        sig["panel"] = [os.path.basename(panel_path(out, ds["name"], N, sex, Np, P)) for sex in ("XX", "XY")]
    else:
        sig["external_protocol"] = ch.get("external_protocol")
    return json.dumps(sig, sort_keys=True)


def make_batches(todo, batch, max_per_type, seed):
    """Split the test draws into ChASM runs (each run = panel + one batch).  The draws are
    shuffled (seeded) and grouped by aneuploidy type (truth label; every euploid draw is its own
    group), and each group's draws are dealt to consecutive runs, round robin over n_runs runs:
    a run holds at most ``batch`` draws and at most ``max_per_type`` draws of one aneuploid
    truth, and types are mixed.  n_runs = max(ceil(n / batch), ceil(largest aneuploid group /
    max_per_type)).  Draws are dicts with keys case, rep and truth."""
    if not todo:
        return []
    rng = np.random.default_rng(seed)
    groups = {}
    for i, t in enumerate(todo):
        key = t["truth"] if not C.is_euploid(t["truth"]) else ("euploid", i)
        groups.setdefault(key, []).append(t)
    keys = sorted(groups, key=str)
    keys = [keys[i] for i in rng.permutation(len(keys))]
    nb = max(-(-len(todo) // batch), max(-(-len(g) // max_per_type) for g in groups.values()))
    runs = [[] for _ in range(nb)]
    k = 0
    for key in keys:
        g = groups[key]
        for i in rng.permutation(len(g)):
            runs[k % nb].append(g[i])
            k += 1
    return [r for r in runs if r]


def run_chasm_task(dsn, N, mode, path):
    import chasm as CH
    spec, out = _W["spec"], _W["out"]
    ds = _dataset(dsn)
    d = chunk_dir(out, dsn, N)
    tests = []
    for p in _test_count_paths(spec, ds, N, out):
        tests += _read_counts(p)
    ch = spec["chasm"]
    method = "ChASM" if mode == "cohort" else "ChASM_ext"
    runs, where = [], {}
    todo = [t for t in tests if t["ok"]]
    for t in tests:
        t["truth"] = _case(ds, t["case"])["truth"]
    if mode == "cohort":
        panel = []
        Np, P = panel_n(spec, N), ch["panel_per_sex"]
        for sex in ("XX", "XY"):
            panel += [r for r in _read_counts(panel_path(out, dsn, N, sex, Np, P)) if r["ok"]]
        panel_error = None
        if len(panel) < 30:        # thinned pools too small for the panel depth: ChASM not run
            panel_error = "panel_too_small(%d_draws)" % len(panel)
        prows = [("panel:%s|r%d" % (r["case"], r["rep"]), ds["protocol"], r["counts"]) for r in panel]
        fmr = CH.fit_min_reads([int(r["counts"].sum()) for r in panel])
        nsrc = {sex: len({pc["source"] for pc in ds["panel"][sex]}) for sex in ("XX", "XY")}
        flags0 = ["chasm_fit_min_reads=%d" % fmr, "panel=%dx%d" % (len(panel), Np),
                  "panel_sources=XX:%d,XY:%d" % (nsrc["XX"], nsrc["XY"]),
                  "panel_reads=%s" % ds["panel_reads"]]
        if min(nsrc.values()) < 2:
            flags0.append("single_individual_panel")
        if min(nsrc.values()) < 30:          # ChASM's recommendation: >= 30 individuals per protocol
            flags0.append("panel_individuals_below_30")
        label = ds["protocol"]
    else:
        ext = CH.load_external_panel(ch.get("external_protocol"))
        prows = [(s, "ext", cnt) for s, cnt in ext]
        fmr = CH.DEFAULT_MIN_READS
        flags0 = ["external_panel(%s,n=%d)" % (ch.get("external_protocol") or "all_shotgun", len(ext)),
                  "chasm_fit_min_reads=%d" % fmr]
        label = "ext"
        panel_error = None
    if _has_y_mismap(ds):
        flags0.append("y_mismap_rate=%s" % ds["y_mismap"])
    batches = make_batches(todo, ch["batch"], ch["max_per_type"], C.seed_of(dsn, N, mode, "batches"))
    comp = []
    for chunk in batches:
        rid = str(len(runs) + 1)
        rows = prows + [("%s|r%d" % (t["case"], t["rep"]), label, t["counts"]) for t in chunk]
        runs.append(dict(run=rid, fit_min_reads=fmr, rows=rows))
        naneu = sum(not C.is_euploid(t["truth"]) for t in chunk)
        comp.append(dict(run=rid, n_panel=len(prows), n_tests=len(chunk), n_aneuploid=naneu,
                         draws=",".join("%s|r%d" % (t["case"], t["rep"]) for t in chunk)))
        for t in chunk:
            where[(t["case"], t["rep"])] = (rid, len(chunk), naneu)
    if panel_error:
        res = {(r["run"], s): dict(error=panel_error) for r in runs for s, _, _ in r["rows"]}
    else:
        res = CH.run_cohorts(runs, os.path.join(d, "chasm_%s_work" % mode)) if runs else {}
    rows = []
    for t in tests:
        c = _case(ds, t["case"])
        npool = int(t["n_pool"]) if t.get("n_pool") not in (None, "", "NA") else None
        base = _base(ds, c, N, t["rep"], int(t["seed"]), npool)
        tf = [x for x in (t.get("flags") or "").split(";") if x and x != "NA"]
        if not t["ok"]:
            r = Me._row(method, "NA", "insufficient_pool", False, flags=tf)
        else:
            rid, nb, na = where[(t["case"], t["rep"])]
            r = Me.chasm_row(res.get((rid, "%s|r%d" % (t["case"], t["rep"]))), c["truth"], method,
                             flags0 + ["run=%s" % rid, "batch=%d(aneuploid=%d)" % (nb, na)] + tf)
        rows.append(finish_row(base, r, c["truth"]))
    write_rows(path[:-4] + ".batches.tsv", comp, ("run", "n_panel", "n_tests", "n_aneuploid", "draws"))
    write_rows(path, rows)
    with open(path + ".sig", "w") as fh:
        fh.write(chasm_signature(spec, ds, N, mode, out))


def task_done(task, spec, out):
    """True if the task's output exists and is complete for the current spec."""
    kind, dsn, key, N, r0, r1, path = task
    if not os.path.exists(path):
        return False
    if kind == "draw":
        need = {m for m in spec["methods"] if m in DRAW_METHODS}
        return need <= (_chunk_methods(path) or set()) and os.path.exists(path[:-4] + ".counts.tsv")
    if kind == "chasm":
        ds = next(d for d in spec["datasets"] if d["name"] == dsn)
        sp = path + ".sig"
        return os.path.exists(sp) and open(sp).read() == chasm_signature(spec, ds, N, key, out)
    return True


# ---------------------------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------------------------

def _init_worker():
    m = _W.get("marthe")
    if m is not None:
        m.reopen()


def run_pool(tasks, threads):
    todo = [t for t in tasks if not task_done(t, _W["spec"], _W["out"])]
    log("%d task(s), %d already done" % (len(tasks), len(tasks) - len(todo)))
    errors = []
    if threads <= 1:
        it = map(run_task, todo)
        pool = None
    else:
        pool = multiprocessing.get_context("fork").Pool(threads, initializer=_init_worker)
        it = pool.imap_unordered(run_task, todo)
    for i, (p, err) in enumerate(it):
        if err:
            errors.append((p, err))
            log("FAILED %s\n%s" % (p, err))
        elif (i + 1) % 10 == 0 or i + 1 == len(todo):
            log("%d/%d done" % (i + 1, len(todo)))
    if pool is not None:
        pool.close()
        pool.join()
    return errors


def collect(spec, out, tasks):
    rows = []
    keep = set(spec["methods"]) | ({"ChASM_ext"} if "ChASM" in spec["methods"] else set())
    for t in tasks:
        if t[0] in ("draw", "chasm") and os.path.exists(t[-1]):
            rows += [r for r in read_rows(t[-1]) if r["method"] in keep]
    path = os.path.join(out, "bench.tsv")
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        fh.write("\t".join(COLUMNS) + "\n")
        for r in rows:
            fh.write("\t".join(r.get(c, "NA") for c in COLUMNS) + "\n")
    os.replace(tmp, path)
    return path, len(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec")
    ap.add_argument("--out", help="result directory (default work/bench/results/<spec name> "
                    "next to this code directory)")
    ap.add_argument("--threads", type=int, default=1, help="worker processes (default 1)")
    ap.add_argument("--reps", type=int, help="override the spec's replicates")
    ap.add_argument("--depths", help="override the spec's depths (comma separated)")
    ap.add_argument("--methods", help="override the spec's methods (comma separated)")
    ap.add_argument("--datasets", help="only compute these datasets (comma separated; e.g. to run "
                    "datasets in order of importance); bench.tsv still collects every finished "
                    "chunk of the spec")
    ap.add_argument("--dry", action="store_true", help="list the tasks and exit")
    ap.add_argument("--force-spec", action="store_true",
                    help="allow resuming into OUT although the spec differs from OUT/spec.json")
    a = ap.parse_args(argv)
    spec = C.load_spec(a.spec)
    if a.reps:
        spec["reps"] = a.reps
    if a.depths:
        spec["depths"] = [int(float(x)) for x in a.depths.split(",")]
    if a.methods:
        spec["methods"] = a.methods.split(",")
    spec = normalise_spec(spec, a.spec)
    out = a.out or os.path.join(C.RESULTS, spec["name"])
    tasks = draw_tasks(spec, out)
    ctasks = chasm_tasks(spec, out)
    run_tasks, run_ctasks = tasks, ctasks
    if a.datasets:
        want = a.datasets.split(",")
        bad = [x for x in want if x not in {d["name"] for d in spec["datasets"]}]
        if bad:
            ap.error("unknown dataset(s) %s" % ", ".join(bad))
        run_tasks = [t for t in tasks if t[1] in want]
        run_ctasks = [t for t in ctasks if t[1] in want]
    if a.dry:
        for t in run_tasks + run_ctasks:
            print("\t".join(map(str, t)))
        return 0
    os.makedirs(out, exist_ok=True)
    sp = os.path.join(out, "spec.json")
    old = None
    if os.path.exists(sp):
        with open(sp) as fh:
            old = json.load(fh)
    if old is not None and not a.force_spec:
        if json.dumps(invariant_spec(old), sort_keys=True) != json.dumps(invariant_spec(spec), sort_keys=True):
            sys.stderr.write("error: %s exists with a different spec (only %s and the cases may "
                             "change; use another --out or --force-spec)\n" % (sp, ", ".join(GROWABLE)))
            return 2
        err = check_default_prior(old, spec)
        if err:
            sys.stderr.write("error: %s\n" % err)
            return 2
    # record marthe's default prior when the rows of this run depend on it; otherwise keep what
    # OUT recorded (its existing marthe rows were made under that prior)
    if uses_default_prior(spec) or old is None:
        spec[DEFAULT_PRIOR_KEY] = default_prior_tag()
    elif DEFAULT_PRIOR_KEY in old:
        spec[DEFAULT_PRIOR_KEY] = old[DEFAULT_PRIOR_KEY]
    js = json.dumps(spec, indent=1, sort_keys=True)
    with open(sp, "w") as fh:
        fh.write(js)
    sources = load_sources(spec)
    _W.update(spec=spec, out=out, sources=sources)
    if any(m in spec["methods"] for m in MARTHE_METHODS):
        m = Me.Marthe(spec["bundle"], spec["ref"], spec["cache"], spec["marthe_args"],
                      spec.get("config"))
        for margs in marthe_arg_sets(spec):      # one Setup per option set, shared by workers
            S = m.setup_for(margs)[1]
            log("marthe options %s: baseline %s" % (" ".join(margs) or "(none)",
                                                    S.baseline_path or "none"))
        for name, s in sources.items():
            if s.meta.get("bundle_fingerprint") != m.bundle.fingerprint:
                raise SystemExit("source %s was made with another bundle (%s) than the spec's (%s)"
                                 % (name, s.meta.get("bundle"), spec["bundle"]))
            m.prepare_truncated(s.meta.get("trunc_R"))
        _W["marthe"] = m
    log("spec %s: %d dataset(s), depths %s, %d reps, methods %s -> %s"
        % (spec["name"], len(spec["datasets"]), spec["depths"], spec["reps"],
           ",".join(spec["methods"]), out))
    errors = run_pool(run_tasks, a.threads)
    errors += run_pool(run_ctasks, a.threads)
    path, n = collect(spec, out, tasks + ctasks)
    log("wrote %s (%d rows)%s" % (path, n, "; %d task(s) FAILED" % len(errors) if errors else ""))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())

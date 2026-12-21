"""Method adapters: each consumes one draw (indices into a Source table) and returns a result row.

Result dict keys: method, call (label, see common.py; 'NA' = no call), raw_call (the method's
own output), confident (bool: the method's own confidence rule), posterior_of_call,
posterior_truth (NaN for methods without posteriors), n_used (reads/fragments the method used),
flags (';'-separated).

* marthe     reads with ``passes`` (marthe's filters at MAPQ 30), position-deduplicated inside the
             draw when marthe would do so on this library (``dedup=auto``), counted per
             (stratum, bin) and passed through the CLI's own setup and inference code
             (marthe.setup_model / marthe.infer_counts / output.summary_row) with the CLI's
             default options (plus ``marthe_args`` of the spec; since 2026-12-13 the default
             prior is SX10_wnoY1,1,0.3,0, so marthe rows of earlier runs used the legacy prior,
             as marthe_evid does).  confident: posterior of the
             called label >= 0.9.
* marthe_evid  marthe on the same draw under the legacy prior D (call options
             marthe.LEGACY_PRIOR_ARGS before the spec's: the config's incidences, equal epsY
             weights; the reference policy of rescore.py, the CLI default until 2026-12-13, so
             its rows equal the marthe rows of runs made before the default change and before
             the per-sex M/F prior fix of 2026-12-15 for configs without M/F conditions only),
             plus the
             evidence split of the inference (model.infer evidence="epsY+mix": marginal log likelihood of every
             karyotype per epsY grid value and per mixture state, with the log prior used and
             the harness label of every karyotype), written by run_bench.py into a sidecar
             <chunk>.evid.npz for offline re-scoring of prior policies (rescore.py).
* KaryoRxRy  reads with MAPQ >= 30 counted per contig (the originals take ``samtools view -q 30``
             output and count every line; no length filter), rxry.karyo_rxry_call with the
             shotgun thresholds + the R21 > 0.02 trisomy-21 rule (ChASM paper).  confident: a
             definitive assignment (XX XY XXX XXY XYY X0).
* KaryoRxRy_cal  the same with its windows and R21 cut rescaled to a dataset's own euploids
             (karyo_calibration: whole-pool Rx, Ry, R21 of the dataset's panel sources).
* Ry         same counts, rxry.ry_call (XX/XY).  confident: 'XX' or 'XY' (not 'consistent with').
* Rx         same counts on the first 24 header contigs with their lengths (idxstats of the
             q30 BAM), rxry.rx_call.  confident: 'Female' / 'Male'.
* ChASM      counts per chromosome of reads with MAPQ >= 25 and SEQ length >= 35 (CHASM_input.sh:
             ``samtools view -q 25`` + ``length($SEQ) >= 35``, contigs named exactly 1..22,X,Y)
             -- the cohort runs are in chasm.py.

Deduplication is the same for every method: when marthe would deduplicate the library
(``dedup=auto``: single-end, no duplicate flags; source meta ``marthe_dedup_auto``) the 5'
position / strand / span-length rule (fragments.position_duplicates, the CLI's rule) is applied
to the single-end reads of each draw (dedup_mask): marthe on its passing reads (as the CLI),
the competitors on all reads of the draw before their own filters (``competitor_reads``).
Paired reads are never deduplicated (the CLI only deduplicates fragments with qlen >= 0).
"""
import math
import os
import warnings

import numpy as np

import common as C
import rxry

CHASM_MINQ, CHASM_MINLEN = 25, 35
RXRY_MINQ = 30
MARTHE_CONF, CHASM_CONF = 0.9, 0.95


def dedup_mask(src, sel):
    """(len(sel),) bool: True for the position duplicates among the source reads ``sel`` (the
    CLI's single-end rule: 5' position, strand and span length per contig, the first read of a
    group kept); paired-end reads are never marked."""
    c = src.cols
    dup = np.zeros(sel.size, dtype=bool)
    if sel.size == 0:
        return dup
    se = ~src.paired[sel]
    ct = c["contig"][sel]
    for k in np.unique(ct[se]):
        m = np.flatnonzero(se & (ct == k))
        dup[m] = fragments_position_duplicates(c["ref_start"][sel[m]], c["ref_len"][sel[m]],
                                               c["minus"][sel[m]])
    return dup


def fragments_position_duplicates(start, length, minus):
    from marthelib import fragments
    return fragments.position_duplicates(start, length, minus)


def competitor_reads(src, idx):
    """(reads of the draw seen by the count-based methods, number removed as duplicates):
    the draw position-deduplicated with marthe's rule when marthe deduplicates this library."""
    if not src.meta.get("marthe_dedup_auto") or idx.size == 0:
        return idx, 0
    dup = dedup_mask(src, idx)
    return idx[~dup], int(dup.sum())


def y_contig(src):
    """BAM contig name of chromosome Y."""
    for n in src.contig_names:
        if rxry._norm_chr(n) == "Y":
            return n
    raise ValueError("source %s has no Y contig" % src.name)


def contig_counts(src, idx, minq):
    """{contig name: reads with MAPQ >= minq} over the draw."""
    sel = idx[src.cols["mapq"][idx] >= minq]
    cnt = np.bincount(src.cols["contig"][sel], minlength=len(src.contig_names))
    return {n: int(c) for n, c in zip(src.contig_names, cnt) if c}


def chasm_counts(src, idx):
    """(24,) counts chr1..22, X, Y as CHASM_input.sh would give on this draw."""
    c = src.cols
    sel = idx[(c["mapq"][idx] >= CHASM_MINQ) & (c["seq_len"][idx] >= CHASM_MINLEN)]
    cn = c["canon"][sel]
    return np.bincount(cn[cn < C.OTHER], minlength=24)[:24]


def chasm_names_ok(src):
    """True if the canonical chromosomes are named exactly 1..22, X, Y (else CHASM_input.sh would
    output zeros: the harness counts them anyway and flags it)."""
    names = set(src.contig_names)
    return all(c in names for c in C.CANON)


def _row(method, call, raw, confident, pcall=float("nan"), ptruth=float("nan"), n_used=0, flags=()):
    return dict(method=method, call=call or "NA", raw_call=raw, confident=bool(confident),
                posterior_of_call=pcall, posterior_truth=ptruth, n_used=int(n_used),
                flags=";".join(f for f in flags if f))


# ---------------------------------------------------------------------------------------------
# KaryoRxRy / Ry / Rx
# ---------------------------------------------------------------------------------------------
KARYO_DEFINITIVE = ("XX", "XY", "XXX", "XXY", "XYY", "X0")


# centres of the original shotgun windows and the euploid R21 the 0.02 cut was set for
# (notes/skoglund_rx_ry.md: R21 ~ 0.0143 in euploid samples)
KARYO_REF = dict(Rx_XX=0.055, Rx_XY=0.0285, Ry_XY=0.00255, R21=0.0143)


def karyo_stats(src, idx):
    """KaryoRxRy's Rx, Ry, R21 on source reads ``idx`` (MAPQ >= 30)."""
    r = rxry.karyo_rxry_call(rxry.karyo_rxry_counts_from_contigs(contig_counts(src, idx, RXRY_MINQ)))
    return dict(Rx=r["Rx"], Ry=r["Ry"], R21=r["R21"])


def karyo_calibration(xx, xy):
    """Recalibrated KaryoRxRy thresholds from a dataset's euploid statistics (dicts of
    karyo_stats, or lists of them averaged): every original shotgun window is rescaled by the
    ratio of the dataset's euploid value to the window's original centre (XX Rx windows by
    Rx_XX, XY Rx windows by Rx_XY, Ry windows by Ry_XY) and the R21 cut by R21 / 0.0143 (mean
    R21 of the XX and XY sources).  Returns dict(thresh, r21, scale)."""
    def mean(v, k):
        v = v if isinstance(v, (list, tuple)) else [v]
        return float(np.mean([d[k] for d in v]))
    sx = mean(xx, "Rx") / KARYO_REF["Rx_XX"]
    sxy = mean(xy, "Rx") / KARYO_REF["Rx_XY"]
    sy = mean(xy, "Ry") / KARYO_REF["Ry_XY"]
    s21 = 0.5 * (mean(xx, "R21") + mean(xy, "R21")) / KARYO_REF["R21"]
    t = dict(rxry.THRESH_SHOTGUN)
    for k in ("XYlowerRy", "XYupperRy", "XXlowerRy", "XXupperRy"):
        t[k] *= sy
    for k in ("XYlowerRx", "XYupperRx"):
        t[k] *= sxy
    for k in ("XXlowerRx", "XXupperRx", "XXXlowerRx", "XXXupperRx"):
        t[k] *= sx
    return dict(thresh=t, r21=rxry.R21_THRESHOLD * s21,
                scale=dict(Rx_XX=sx, Rx_XY=sxy, Ry_XY=sy, R21=s21))


def run_karyo(src, idx, truth=None, counts=None, cal=None):
    """KaryoRxRy (``cal`` = karyo_calibration(...): the recalibrated variant KaryoRxRy_cal)."""
    counts = counts if counts is not None else contig_counts(src, idx, RXRY_MINQ)
    kw = dict(thresh=cal["thresh"], r21_threshold=cal["r21"]) if cal else {}
    r = rxry.karyo_rxry_call(rxry.karyo_rxry_counts_from_contigs(counts), **kw)
    a = r["Assignment"]
    sex = a if a in KARYO_DEFINITIVE else {"Consistent_with_XX": "XX",
                                           "Consistent_with_XY": "XY"}.get(a)
    t21 = r["Assignment_T21"] == "Trisomy 21"
    call = C.make_label(sex, "T21" if t21 else None) if sex else "NA"
    flags = ["Rx=%.5g" % r["Rx"], "Ry=%.5g" % r["Ry"], "R21=%.5g" % r["R21"]]
    if cal:
        flags.append("cal_scale=Rx_XX:%.3f,Rx_XY:%.3f,Ry_XY:%.3f,R21:%.3f" % tuple(
            cal["scale"][k] for k in ("Rx_XX", "Rx_XY", "Ry_XY", "R21")))
    return _row("KaryoRxRy_cal" if cal else "KaryoRxRy", call, "%s|%s" % (a, r["Assignment_T21"]),
                a in KARYO_DEFINITIVE, n_used=r["Na"], flags=flags)


RY_MAP = {"XX": ("XX", True), "XY": ("XY", True), "consistent with XX": ("XX", False),
          "consistent with XX but not XY": ("XX", False),
          "consistent with XY but not XX": ("XY", False)}


def run_ry(src, idx, truth=None, counts=None):
    counts = counts if counts is not None else contig_counts(src, idx, RXRY_MINQ)
    nX, nY, _ = rxry.ry_counts_from_contigs(counts)
    r = rxry.ry_call(nX, nY)
    call, conf = RY_MAP.get(r["Assignment"], ("NA", False))
    return _row("Ry", call, r["Assignment"], conf, n_used=r["n"], flags=["Ry=%.5g" % r["Ry"]])


RX_MAP = {"Female": ("XX", True), "Male": ("XY", True), "consistent with XX but not XY": ("XX", False),
          "consistent with XY but not XX": ("XY", False)}


def run_rx(src, idx, truth=None, counts=None):
    counts = counts if counts is not None else contig_counts(src, idx, RXRY_MINQ)
    names, lengths = src.contig_names[:24], src.contig_lengths[:24]
    flags = []
    if [rxry._norm_chr(n) for n in names] != C.CANON:
        flags.append("rx_first24_not_1-22XY")
    cnt = {rxry._norm_chr(n): counts.get(n, 0) for n in names}
    ln = {rxry._norm_chr(n): l for n, l in zip(names, lengths)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = rxry.rx_call(cnt, ln)
    a = r["Assignment"]
    key = next((k for k in RX_MAP if a.endswith("assigned as " + k) or a.endswith(k)), None)
    call, conf = RX_MAP.get(key, ("NA", False)) if key else ("NA", False)
    return _row("Rx", call, a.replace("Sex assignment:", ""), conf, n_used=sum(cnt.values()),
                flags=flags + ["Rx=%.5g" % r["Rx"]])


# ---------------------------------------------------------------------------------------------
# marthe
# ---------------------------------------------------------------------------------------------

def marthe_label_stats(post, map_index, labels, truth):
    """(called label, posterior of the called label, posterior of the truth label) of a marthe
    posterior ``post`` over karyotypes with harness labels ``labels`` (common.marthe_label):
    the call is the label of the MAP karyotype, its posterior the summed posterior of every
    karyotype with that label (the marthe rows of the benchmark; also rescore.py)."""
    post = np.asarray(post)
    lab = labels[int(map_index)]
    p_lab = float(post[labels == lab].sum())
    p_truth = float(post[labels == truth].sum()) if truth else float("nan")
    return lab, p_lab, p_truth


EVIDENCE_MODE = "epsY+mix"     # model.infer evidence split of marthe_evid


def _old_qc(q):
    """The summary's qc_flags without the output-only rule-out flag euploid_not_established:
    the rows of bench.tsv stay those of the code before the rule-out columns (the frozen runs
    compare equal); the rule-out of a draw is in the marthe_evid sidecar (ruleout_evidence,
    bench/ruleout.py)."""
    return ",".join(f for f in q.split(",") if f != "euploid_not_established") or "-"


def ruleout_evidence(res, S, D_used):
    """Sidecar keys (marthe_evid) for recomputing log10_bf_vs_second and the rule-out of euploid
    calls under any prior policy (bench/ruleout.py; the evidence columns not_excluded,
    log10_bf_vs_ruleout, ruleout_alternative need only the marginals and the equivalence, and
    are recomputed from format 1 sidecars too; the power column n_needed_euploid needs
    elbf_euploid / n_needed_*): ``equiv_class`` (K,) the smallest index of a karyotype with
    identical dosage on the bins the model used (output.equivalents); ``ruleout_set`` (K,) bool the
    karyotypes of the rule-out (Setup.rule_out, default output.RULE_OUT_DEFAULT);
    ``euploid_index`` (2,) [unaffectedfemale, unaffectedmale]; ``elbf_euploid`` (2, K) the
    expected log BF (nats) of every karyotype against each of them if it were true, at the
    draw's N and that euploid's own MAP nuisance values (model.elbf_vs_euploid; power, not
    evidence); ``n_needed_k`` (2, K) per rule-out karyotype of that
    euploid's sex the smallest N reaching ln 20 against it (NaN for the others; inf: never);
    ``n_needed_euploid`` (2,) the same for all of them together (the summary's
    n_needed_euploid when that euploid is the call; NaN without rule-out karyotypes)."""
    from marthelib import model, output
    conds = S.conds
    K = len(conds)
    st = res.elbf_state
    eu = np.array([S.unaff["F"], S.unaff["M"]], dtype=np.int64)
    ro = S.rule_out if getattr(S, "rule_out", None) is not None else \
        output.resolve_rule_out(conds)
    rset = np.zeros(K, dtype=bool)
    rset[np.asarray(ro, dtype=np.int64)] = True
    _, first = np.unique(np.asarray(D_used), axis=0, return_index=True)
    _, inv = np.unique(np.asarray(D_used), axis=0, return_inverse=True)
    equiv = first[np.asarray(inv).ravel()].astype(np.int64)
    elbf = np.full((2, K), np.nan)
    nk = np.full((2, K), np.nan)
    nset = np.full(2, np.nan)
    if st is not None:
        ref = np.asarray(res.ref_index)
        for r, e in enumerate(eu):
            elbf[r] = model.elbf_vs_euploid(st, e)
            ks = [int(k) for k in np.flatnonzero(rset) if ref[k] == e and
                  not conds[k].is_unaffected]
            for k in ks:
                nk[r, k] = model.n_needed_vs_euploid(st, e, [k])[0]
            nset[r] = model.n_needed_vs_euploid(st, e, ks)[0]
    return dict(equiv_class=equiv, ruleout_set=rset, euploid_index=eu, elbf_euploid=elbf,
                n_needed_k=nk, n_needed_euploid=nset)


class Marthe(object):
    """marthe through the CLI's own code path, for many draws of sources sharing one bundle."""

    def __init__(self, bundle_path, ref=None, cache=None, extra_args=(), config=None):
        import marthe as M
        from marthelib import genome, prepare
        self.M = M
        M._QUIET[0] = True
        self.bundle_path, self.ref_arg, self.config = bundle_path, ref, config
        self.extra_args = tuple(extra_args)
        self.bundle = prepare.load_bundle(bundle_path)
        self.ref = ref or self.bundle.header.get("ref_fa")
        self.cache = cache
        self.build = genome.load_build(self.bundle.build)
        self._setups = {}
        self.args, self.setup, self.labels = self.setup_for(self.extra_args)
        self.B = self.bundle.n_bins
        self.bundle.M(0)

    def setup_for(self, extra_args):
        """(parsed CLI args, Setup, karyotype labels) of ``marthe.py call`` with the options
        ``extra_args`` (e.g. a dataset's --baseline FILE / --no-baseline), cached: every option
        set gets the Setup the CLI would build (setup_model), so per-dataset / per-source
        options (spec ``marthe_args`` and ``baseline`` of a dataset) follow the CLI exactly.
        Build every needed setup before forking workers (shared, not rebuilt per worker)."""
        key = tuple(extra_args)
        if key not in self._setups:
            M = self.M
            argv = ["call", "--bundle", self.bundle_path, "-q"] + \
                (["--ref", self.ref_arg] if self.ref_arg else []) + \
                (["--config", self.config] if self.config else []) + list(key) + \
                (["--cache", self.cache] if self.cache else []) + ["draw.bam"]
            args = M.build_parser().parse_args(argv)
            conds = M.load_conditions(args.config, self.build)
            setup = M.setup_model(self.bundle, self.build, conds, args)
            labels = np.array([C.marthe_label(c.name) for c in setup.conds])
            self._setups[key] = (args, setup, labels)
        return self._setups[key]

    def reopen(self):
        """Fresh npz handle (call in forked workers)."""
        self.bundle._z = np.load(self.bundle.path)

    def prepare_truncated(self, R):
        if R:
            self.bundle.truncated_M(int(R), 0, self.ref, self.cache)

    def counts(self, src, idx, extra_y=0, seed=0, dedup=None):
        """SampleCounts of a draw (marthe's filters + automatic deduplication of the single-end
        passing reads, as the CLI).  ``extra_y``: number of simulated Y-mismapped reads added
        (dataset option y_mismap): each gets the stratum of a random passing read of the draw
        and a chromosome-Y bin drawn in proportion to that stratum's M (a uniformly random
        mappable Y position for a read of that length / GC).  ``dedup``: None = the library's
        automatic decision (source meta marthe_dedup_auto), else forced on / off."""
        from marthelib import fragments
        c = src.cols
        sel = idx[c["passes"][idx]]
        ndup = 0
        dedup = bool(src.meta.get("marthe_dedup_auto")) if dedup is None else bool(dedup)
        if dedup and sel.size:
            dup = dedup_mask(src, sel)
            ndup = int(dup.sum())
            sel = sel[~dup]
        st_all = c["stratum"][sel].astype(np.int64)
        bin_all = c["bin"][sel].astype(np.int64)
        if extra_y and sel.size:
            es, eb = self._y_reads(st_all, int(extra_y), src.meta.get("trunc_R"), seed)
            st_all, bin_all = np.r_[st_all, es], np.r_[bin_all, eb]
        strata, inv = np.unique(st_all, return_inverse=True)
        n_sb = np.bincount(inv * self.B + bin_all,
                           minlength=strata.size * self.B).reshape(strata.size, self.B)
        st = dict(level=0, truncated_R=src.meta.get("trunc_R"),
                  truncated_fraction=src.meta.get("truncated_fraction"),
                  dedup_applied=dedup, dedup_removed=ndup,
                  y_mismap_added=int(extra_y) if sel.size else 0,
                  ref_fai_md5_match=True, read_filters={}, fragment_filters={})
        return fragments.SampleCounts(strata=strata, n_sb=n_sb, Ns=n_sb.sum(axis=1),
                                      n_b=n_sb.sum(axis=0), level=0, trunc_R=src.meta.get("trunc_R"),
                                      stats=st)

    def _y_reads(self, strata, k, trunc_R, seed):
        """(strata, bins) of k simulated Y-mismapped reads (see counts)."""
        rng = np.random.default_rng(C.seed_of("y_mismap_marthe", seed))
        ybins = self.bundle.chrom_bins("Y")[0]
        if ybins.size == 0:
            raise ValueError("y_mismap: the bundle has no chromosome-Y bins")
        es = rng.choice(strata, size=k, replace=True)
        eb = np.empty(k, dtype=np.int64)
        nc = self.bundle.n_complete
        for s in np.unique(es):
            if s < nc:
                Mrow = np.asarray(self.bundle.M(0)[s], dtype=float)
            else:
                Mrow = np.asarray(self.bundle.truncated_M(int(trunc_R), 0, self.ref, self.cache)[s - nc],
                                  dtype=float)
            w = Mrow[ybins]
            m = es == s
            eb[m] = rng.choice(ybins, size=int(m.sum()), p=w / w.sum()) if w.sum() > 0 else \
                rng.choice(ybins, size=int(m.sum()))
        return es, eb

    def condition_table(self, extra_args=None):
        """Per-karyotype arrays of the Setup of ``extra_args`` (see setup_for): name, harness
        label, prior role (config.condition_role), sex, kind, config class, incidence,
        unaffected flag (what rescore.py needs to rebuild the priors of a policy)."""
        from marthelib import config
        _, S, labels = self.setup_for(self.extra_args if extra_args is None else extra_args)
        cs = S.conds
        return dict(cond_name=np.array([c.name for c in cs]), cond_label=np.asarray(labels),
                    cond_role=np.array([config.condition_role(c) for c in cs]),
                    cond_sex=np.array([c.sex for c in cs]), cond_kind=np.array([c.kind for c in cs]),
                    cond_cls=np.array([c.cls or "" for c in cs]),
                    cond_incidence=np.array([np.nan if c.incidence is None else c.incidence
                                             for c in cs], dtype=float),
                    cond_unaffected=np.array([c.is_unaffected for c in cs], dtype=bool))

    def run(self, src, idx, truth, extra_y=0, seed=0, dedup=None, extra_args=None, method="marthe",
            evidence=False):
        """One draw through the CLI code path.  ``extra_args``: the call options of this draw
        (None: the adapter's own ``extra_args``), see setup_for; ``method``: name of the result
        row (e.g. marthe_nobl for the variant without baseline, marthe_noscreen for the one
        without the aberrant-bin/region screen).  ``evidence``: also the evidence split of the
        inference (marthe_evid), returned in the row under the key ``_evidence`` (a dict of
        arrays; absent without fragments); the row itself is unchanged."""
        sc = self.counts(src, idx, extra_y, seed, dedup)
        return self.run_counts(sc, truth, extra_args, method, evidence)

    def run_counts(self, sc, truth, extra_args=None, method="marthe", evidence=False):
        """The inference part of run() on SampleCounts ``sc`` (a draw's, or a saved counts
        file's: bench/evid_cli.py)."""
        from marthelib import output
        _, S, labels = self.setup_for(self.extra_args if extra_args is None else extra_args)
        bl = "baseline=%s" % (os.path.basename(S.baseline_path) if S.baseline_path else "none")
        if sc.N == 0:
            return _row(method, "NA", "no_fragments", False, n_used=0, flags=["no_fragments", bl])
        res, mi = self.M.infer_counts(sc, S, self.bundle, self.ref, self.cache,
                                      evidence=EVIDENCE_MODE if evidence else None)
        small = dict(dropped_fragments=mi["dropped_fragments"], dropped_strata=mi["dropped_strata"])
        scr = res.screen
        D_used = S.D
        if scr is not None and scr.any_excluded:
            D_used = S.D[:, scr.keep_bins]
            small["screen_excluded_fragments"] = int(np.asarray(mi["n_b"])[~scr.keep_bins].sum())
        row = output.summary_row("draw", "", self.bundle.build, S.conds, res, D_used, sc.stats,
                                 small, rule_out_idx=getattr(S, "rule_out", None))
        lab, p_lab, p_truth = marthe_label_stats(res.post, res.map_index, labels, truth)
        flags = ["map=%s" % row["call"], "p_map=%.4g" % row["posterior"],
                 "log10bf=%.3g" % row["log10_bf_call"], "p_male=%.4g" % row["p_male"],
                 "callable=%s" % ("yes" if row["call_callable"] else "no"),
                 "qc=%s" % _old_qc(row["qc_flags"]), bl]
        if scr is not None:            # the CLI's aberrant-bin/region screen (marthelib/screen.py)
            flags.append("screen=bins:%s,regions:%s,N_excl:%s" % (
                row["screen_excluded_bins"], row["screen_excluded_regions"],
                row["N_excluded_screen"]))
        else:
            flags.append("screen=off")
        # fragments the model used (the CLI's N: without those in bins left out, e.g. acen)
        out = _row(method, lab, row["call"], p_lab >= MARTHE_CONF, p_lab, p_truth,
                   int(round(res.N)), flags)
        if evidence:
            ev = res.evidence
            out["_evidence"] = dict(
                log_prior=np.asarray(S.log_prior, dtype=float).copy(),
                marginal_loglik=np.asarray(res.marginal_loglik, dtype=float).copy(),
                post=np.asarray(res.post, dtype=float).copy(), map_index=int(res.map_index),
                N_used=float(res.N), L_epsY=ev["L_epsY"], epsY=ev["epsY"], epsY_lp=ev["epsY_lp"],
                L_mix=ev["L_mix"], mix_c=ev["mix_c"], mix_partner=ev["mix_partner"],
                mix_lp=ev["mix_lp"], **ruleout_evidence(res, S, D_used))
        return out


# ---------------------------------------------------------------------------------------------
# ChASM result -> row (the cohort runs themselves are in chasm.py)
# ---------------------------------------------------------------------------------------------
CHASM_AUTO = {"No Aneuploidy": None, "Trisomy 21": "T21", "Trisomy 18": "T18", "Trisomy 13": "T13"}
CHASM_SEX_POST = {"XX": "Posterior_XX", "XY": "Posterior_XY", "XXY": "Posterior_XXY",
                  "X0": "Posterior_X", "XXX": "Posterior_XXX", "XYY": "Posterior_XYY"}
CHASM_AUTO_POST = {None: "Posterior_N", "T21": "Posterior_21", "T18": "Posterior_18",
                   "T13": "Posterior_13"}
CHASM_MIN_READS = 6e4


def _f(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return v


def chasm_row(r, truth, method="ChASM", extra_flags=()):
    """Result row from one sample's line of chasm_runner.R output (dict of strings)."""
    flags = list(extra_flags)
    if r is None or (r.get("error") not in (None, "", "NA")):
        msg = "missing" if r is None else " ".join(str(r["error"]).split())[:120]
        return _row(method, "NA", "error", False, n_used=0, flags=flags + ["chasm_error=" + msg])
    sca, auto = r.get("sca_call"), r.get("autosomal_call")
    if sca in (None, "", "NA") or auto in (None, "", "NA"):
        return _row(method, "NA", "%s|%s" % (sca, auto), False, n_used=_f(r.get("sca_total")) or 0,
                    flags=flags + ["chasm_no_call"])
    ev = CHASM_AUTO.get(auto, auto)
    call = C.make_label(sca, ev)
    pa, ps = _f(r.get("automsomal_maxP")), _f(r.get("sca_maxP"))
    tsex, tev = C.split_label(truth) if truth else (None, None)
    pt = float("nan")
    if truth:
        cs, ca = CHASM_SEX_POST.get(tsex), CHASM_AUTO_POST.get(tev, "unsupported") if tev else "Posterior_N"
        pt = (_f(r.get(cs)) if cs else 0.0) * (_f(r.get(ca)) if ca in r else 0.0)
    tot = _f(r.get("sca_total"))
    if not tot >= CHASM_MIN_READS:
        flags.append("below_chasm_min_reads_6e4")
    if not (pa >= CHASM_CONF and ps >= CHASM_CONF):
        flags.append("maxP_below_0.95")
    if str(r.get("unusual")).upper() == "TRUE":
        flags.append("unusual")
    if r.get("C_call") == "Possible Contamination":
        flags.append("possible_contamination")
    # paper/analysis/chasm_threshold.py reuses these values for thresholding.
    flags += ["autoP=%r" % pa, "scaP=%r" % ps]
    return _row(method, call, "%s|%s" % (sca, auto), pa >= CHASM_CONF and ps >= CHASM_CONF,
                pa * ps, pt, 0 if math.isnan(tot) else tot, flags)

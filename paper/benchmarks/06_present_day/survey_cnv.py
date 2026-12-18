#!/usr/bin/env python3
"""False-positive survey of the unexplained_cnv flag on the existing CLI calls, without inference.

For every existing call (${MARTHE_WORK}/runs/xbuild_all: hs37d5/hg38/t2t calls of the empirical
libraries; ${MARTHE_WORK}/runs/brewery_calls/<ref>/<lib>; the present-day calls
${MARTHE_WORK}/manuscript/modern_wgs/calls/bwa_<S> of run.sh), the screen is re-run
exactly as ``call`` runs it (same bundle, same baseline as the call's log reports, saved counts,
default screen options; marthe.setup_model + fragments.model_inputs + apply_baseline +
screen.screen_sample: no model.infer), the result is checked against the summary.tsv of the call
(screen_excluded_bins / _regions and every screen qc flag must match), and then the excluded
stretches (screen.excluded_segments) and the unexplained_cnv flag (screen.unexplained_cnv) are
computed.  The summary qc_flags alone do not suffice: they list at most 5 bins and 8 regions,
and bins.tsv exists only for some calls (the screen's per-unit ratios are not in it).

Usage: survey_cnv.py CODE_DIR OUT_PREFIX [--min-mb X] [--loss Y] [--gain Z]
Writes OUT_PREFIX.calls.tsv (one row per call) and OUT_PREFIX.stretches.tsv (every excluded
stretch of every call).  The paper's survey (113 calls, unexplained_cnv; NA16595 paragraph):
    survey_cnv.py $MARTHE_CODE ${MARTHE_WORK}/manuscript/modern_wgs/cnv_survey/default
Call sets that do not exist are skipped."""
import argparse
import csv
import glob
import os
import re
import sys

W = os.environ.get("MARTHE_WORK")
if not W:
    raise SystemExit("set MARTHE_WORK (paper/env.example.sh)")
W = W.rstrip("/")
BUNDLES = {"hs37d5": W + "/bundles/hs37d5_E1", "hg38": W + "/bundles/hg38_E1",
           "t2t": W + "/bundles/t2tv2_E1x", "t2tv2": W + "/bundles/t2tv2_E1x"}


def baseline_from_log(log):
    if not os.path.exists(log):
        return None
    for ln in open(log):
        m = re.search(r"baseline correction (\S+) \(learned", ln)
        if m:
            return m.group(1)
    return None


def jobs():
    out = []
    # xbuild_all
    cmds = W + "/runs/xbuild_all/cmds.txt"
    for ln in (open(cmds) if os.path.exists(cmds) else []):
        t = ln.split()
        get = lambda o: t[t.index(o) + 1] if o in t else None   # noqa: E731
        o = get("-o")
        build, lib = os.path.basename(o).split("_", 1)
        out.append(dict(set="xbuild_all", build=build, lib=lib, bundle=get("--bundle"),
                        baseline=baseline_from_log(o + ".log"), counts=get("--from-counts"),
                        summary=o + ".summary.tsv", cache=None))
    # brewery_calls
    for s in sorted(glob.glob(W + "/runs/brewery_calls/*/*.summary.tsv")):
        ref = os.path.basename(os.path.dirname(s))
        lib = os.path.basename(s)[:-len(".summary.tsv")]
        out.append(dict(set="brewery", build=ref, lib=lib, bundle=BUNDLES[ref],
                        baseline=baseline_from_log(s[:-len(".summary.tsv")] + ".log"),
                        counts=W + "/counts/brewery_%s/%s.counts.npz" % (ref, lib), summary=s,
                        cache=None))
    # present-day aneuploid genomes
    md = W + "/manuscript/modern_wgs"
    for s in sorted(glob.glob(md + "/calls/bwa_*.summary.tsv")):
        lib = os.path.basename(s)[len("bwa_"):-len(".summary.tsv")]
        out.append(dict(set="modern", build="hs37d5", lib=lib, bundle=BUNDLES["hs37d5"],
                        baseline=baseline_from_log(md + "/logs/call_%s.log" % lib),
                        counts=md + "/calls/counts/%s.counts.npz" % lib, summary=s,
                        cache=md + "/cache"))
    return out


def read_summary(path):
    with open(path) as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    return rows[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("code")
    ap.add_argument("out")
    ap.add_argument("--min-mb", type=float, default=None)
    ap.add_argument("--loss", type=float, default=None)
    ap.add_argument("--gain", type=float, default=None)
    a = ap.parse_args()
    sys.path.insert(0, a.code)
    import marthe
    from marthelib import fragments, output, screen
    marthe._QUIET[0] = True
    min_mb = screen.CNV_FLAG_MB if a.min_mb is None else a.min_mb
    loss = screen.CNV_FLAG_LOSS if a.loss is None else a.loss
    gain = screen.CNV_FLAG_GAIN if a.gain is None else a.gain
    setups = {}
    crow, srow = [], []
    for j in jobs():
        summ = read_summary(j["summary"])
        rec = dict(set=j["set"], build=j["build"], lib=j["lib"], call=summ.get("call"),
                   N=summ.get("N"), baseline=os.path.basename(j["baseline"] or "-"))
        if not os.path.exists(j["counts"]):
            rec.update(status="no_counts")
            crow.append(rec)
            continue
        key = (j["bundle"], j["baseline"])
        if key not in setups:
            argv = ["call", "--bundle", j["bundle"], "-q", "-o", "/nonexistent/x"]
            argv += ["--baseline", j["baseline"]] if j["baseline"] else ["--no-baseline"]
            args = marthe.build_parser().parse_args(argv + [j["counts"]])
            conds_fn = marthe._conds_fn(args)
            bundle, build, ref = marthe.get_bundle(args, conds_fn)
            S = marthe.setup_model(bundle, build, conds_fn(build), args)
            setups[key] = (bundle, S)
        bundle, S = setups[key]
        sc, _ = fragments.load_counts(j["counts"], bundle)
        if sc.trunc_R is not None:
            base = os.path.basename(bundle.path)[:-4]
            cdir = j["cache"] or os.path.dirname(os.path.abspath(bundle.path))
            if not os.path.exists(os.path.join(cdir, "%s.trunc_R%d.npz" % (base, sc.trunc_R))):
                rec.update(status="no_trunc_cache")      # never compute (no writes there)
                crow.append(rec)
                continue
        mi = marthe.apply_baseline(fragments.model_inputs(sc, bundle, None, j["cache"],
                                                          keep=S.keep), S)
        o = S.screen
        scr = screen.screen_sample(mi["n_sb"], mi["Ns"], mi["M"], S.D, S.partner_D, S.is_Y,
                                   S.screen_labels, S.bins["chrom"], o["mix_c"], z=o["z"],
                                   delta=o["delta"], delta_bin=o["delta_bin"],
                                   bin_stage_on=o["bin_stage"])
        scr.region_names, scr.bin_names = S.screen_region_names, S.screen_bin_names
        # check against the call's own summary
        sf = set(output.screen_flags(scr)) - {"dispersion_off_after_screen"}
        qf = set((summ.get("qc_flags") or "-").split(","))
        ok = (str(scr.n_excluded_bins) == summ["screen_excluded_bins"]
              and str(scr.n_excluded_regions) == summ["screen_excluded_regions"]
              and sf <= qf)
        segs = screen.excluded_segments(scr, S.screen_labels, S.bins["chrom"], S.bins["start"],
                                        S.bins["end"], S.bins["mappable"])
        fl = screen.unexplained_cnv(segs, min_mb, loss, gain)
        # the CLI's own function gives the same flags
        assert output.unexplained_cnv(scr, S.screen_labels, S.bins, min_mb)[0] == \
            output.unexplained_cnv_flags(fl) or (loss, gain) != (screen.CNV_FLAG_LOSS,
                                                                  screen.CNV_FLAG_GAIN)
        for s in segs:
            srow.append(dict(set=j["set"], build=j["build"], lib=j["lib"], call=rec["call"],
                             chrom=s["chrom"], start=s["start"], end=s["end"],
                             length_mb="%.2f" % (s["length"] / 1e6),
                             mappable_mb="%.2f" % (s["span"] / 1e6), ratio="%.3g" % s["ratio"],
                             n_bins=s["n_bins"], flagged="yes" if s in fl else "no"))
        big = segs[0] if segs else None
        rec.update(status="ok" if ok else "MISMATCH", excl_bins=scr.n_excluded_bins,
                   excl_regions=scr.n_excluded_regions, n_stretches=len(segs),
                   largest=("%s:%d-%d(x%.3g,%.2f/%.2fMb)" % (
                       big["chrom"], big["start"], big["end"], big["ratio"], big["span"] / 1e6,
                       big["length"] / 1e6)
                            if big else "-"),
                   fires="yes" if fl else "no",
                   unexplained_cnv_mb="%.2f" % (sum(s["span"] for s in fl) / 1e6),
                   flags=",".join(output.unexplained_cnv_flags(fl)) or "-")
        crow.append(rec)
        sys.stderr.write("%s %s %s %s %s\n" % (j["set"], j["build"], j["lib"], rec["status"],
                                               rec["flags"]))
    cols = ["set", "build", "lib", "call", "N", "baseline", "status", "excl_bins",
            "excl_regions", "n_stretches", "largest", "fires", "unexplained_cnv_mb", "flags"]
    with open(a.out + ".calls.tsv", "w") as fh:
        fh.write("\t".join(cols) + "\n")
        for r in crow:
            fh.write("\t".join(str(r.get(c, "NA")) for c in cols) + "\n")
    scols = ["set", "build", "lib", "call", "chrom", "start", "end", "length_mb", "mappable_mb",
             "ratio", "n_bins", "flagged"]
    with open(a.out + ".stretches.tsv", "w") as fh:
        fh.write("\t".join(scols) + "\n")
        for r in srow:
            fh.write("\t".join(str(r[c]) for c in scols) + "\n")


if __name__ == "__main__":
    main()

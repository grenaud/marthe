"""Brewery-trained baselines for bundle hs37d5_E1: ALL + leave-one-out, the brewery analogue of
the BWA-trained leave-one-out baselines ${MARTHE_WORK}/runs/acen/loo/bl/*.baseline.npz.

    python3 learn_brewery_loo.py OUTDIR       (writes OUTDIR/<lib>.baseline.npz, OUTDIR/ALL..., fits.json)

Training libraries = the 15 euploid libraries of the bwa baseline (all empirical libraries of
the BWA training set minus 22994 = XXY and prs012WGC = soft truth), from their brewery
alignments (counts: marthe.py call --save-counts, see learn_brewery_baselines.sh).  Libraries
whose counts are missing are left out and listed (ATP2 and irk034 come from the ATP2_s0.11 /
irk034_s0.06 lines of ../align_queue.tsv).  Euploid fits as marthe.py
baseline (cmd_baseline: BASELINE_PRIOR, --no-baseline --no-screen; acen bins excluded), sex
fixed as in acen/loo/fits.py.  Held-out files are written for every training library and for
22994 / prs012WGC (never trained on: = ALL, as in the bwa set)."""
import json, os, sys
CODE = os.environ.get("MARTHE_CODE") or os.path.abspath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
sys.path.insert(0, CODE)
import numpy as np
import marthe
from marthelib import baseline, fragments, genome, prepare

W = os.environ.get("MARTHE_WORK")
if not W:
    raise SystemExit("set MARTHE_WORK (paper/env.example.sh)")
W = W.rstrip("/")
BR = W + "/manuscript/brewery"
BUNDLE = W + "/bundles/hs37d5_E1"
OLD = W + "/counts/brewery_hs37d5"          # counts of the full-depth brewery calls
NEW = BR + "/baseline/counts"               # counts made by learn_brewery_baselines.sh
# library -> (counts file, sex); depth notes: SS6004475 / JHM06 / sf12 = ~30 M-read subsamples,
# Ajv58 ... HGDP00545 = the benchmark pools (bwa pool BAMs realigned), the rest whole libraries
TRAIN = {
    "BC25": (OLD + "/BC25.counts.npz", "F"),
    "sf12": (OLD + "/sf12.counts.npz", "F"),
    "JHM06": (OLD + "/JHM06.counts.npz", "M"),
    "Oase": (OLD + "/Oase.counts.npz", "M"),
    "RISE580": (OLD + "/RISE580.counts.npz", "M"),
    "SS6004475": (OLD + "/SS6004475.counts.npz", "M"),
    "cth842": (NEW + "/cth842.counts.npz", "F"),
    "HGDP01224": (NEW + "/HGDP01224.counts.npz", "M"),
    "Ajv58": (NEW + "/wg_Ajv58_s0.22.counts.npz", "M"),
    "Labrana": (NEW + "/wg_Labrana_s0.08.counts.npz", "M"),
    "Bichon": (NEW + "/wg_Bichon_s0.04.counts.npz", "M"),
    "HGDP00868": (NEW + "/wg_HGDP00868_s0.07.counts.npz", "F"),
    "HGDP00545": (NEW + "/wg_HGDP00545_s0.03.counts.npz", "M"),
    "ATP2": (NEW + "/ATP2_s0.11.counts.npz", "M"),
    "irk034": (NEW + "/irk034_s0.06.counts.npz", "M"),
}
NEVER = ("22994", "prs012WGC")


def main(out):
    os.makedirs(out, exist_ok=True)
    b = prepare.load_bundle(BUNDLE)
    build = genome.load_build(b.build)
    cfg = marthe.DEFAULT_CONFIG
    cargs = marthe.build_parser().parse_args(["call", "--bundle", BUNDLE, "--no-baseline",
                                              "--no-screen", "--config", cfg, "x"])
    for k, v in marthe.BASELINE_PRIOR.items():
        setattr(cargs, k, v)
    S = marthe.setup_model(b, build, marthe.load_conditions(cfg, build), cargs)
    ref = b.header["ref_fa"]
    fits, missing = {}, []
    for lib, (path, sex) in TRAIN.items():
        if not os.path.exists(path):
            missing.append(lib)
            continue
        sc, meta = fragments.load_counts(path, b)
        call, sx, E, n_b, f = marthe.euploid_fit(sc, S, b, ref, None, sex)
        print("fit %s %s call=%s N=%d f=%.3f" % (lib, sex, call, sc.N, f), flush=True)
        fits[lib] = dict(name=meta["sample"], sex=sex, n_b=n_b, E_b=E, f=f, call=call, N=int(sc.N),
                         counts=path)
    if missing:
        print("MISSING training libraries (left out): %s" % ", ".join(missing), flush=True)
    fj = {k: {kk: v[kk] for kk in ("name", "sex", "f", "call", "N", "counts")} for k, v in fits.items()}
    fj["_missing"] = missing
    json.dump(fj, open(os.path.join(out, "fits.json"), "w"), indent=1)
    held = list(fits) + list(NEVER) + ["ALL"]
    for h in held:
        train = [v for k, v in fits.items() if k != h]
        L = baseline.learn(train, S.bins, S.bins["segment"], min_libs=2)
        baseline.save(os.path.join(out, "%s.baseline.npz" % h), L, b,
                      dict(held_out=h, aligner="brewery", libraries=[v["name"] for v in train],
                           missing=missing), keep=S.keep)
        lb = L["log_b"]
        print("%s: %d libs, A=%.4f, |log b|>0.1: %d, omega>0.05: %d"
              % (h, len(train), L["prior_var"], int((np.abs(lb) > 0.1).sum()),
                 int((L["omega2"] > 0.0025).sum())), flush=True)
    # agreement with the bwa-trained ALL baseline
    bw = baseline.load(W + "/runs/acen/loo/bl/ALL.baseline.npz", b, S.keep)["log_b"]
    br = baseline.load(os.path.join(out, "ALL.baseline.npz"), b, S.keep)["log_b"]
    d = br - bw
    o = np.argsort(-np.abs(d))[:15]
    chrom = np.asarray(b.bins["chrom"]).astype(str)[S.keep]
    start = np.asarray(b.bins["start"])[S.keep]
    print("ALL brewery vs bwa: corr(log b) %.3f, max |diff| %.3f, bins |diff|>0.05: %d"
          % (np.corrcoef(bw, br)[0, 1], np.abs(d).max(), int((np.abs(d) > 0.05).sum())))
    for i in o:
        print("  %s:%d bwa %.3f brewery %.3f" % (chrom[i], start[i], bw[i], br[i]))


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        sys.exit(0 if len(sys.argv) == 2 else 1)
    main(sys.argv[1])

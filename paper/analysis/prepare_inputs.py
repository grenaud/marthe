#!/usr/bin/env python3
"""Build the brewery input layout expected by analysis.py / headline.py / figures.py (--lowN/--realds/--full)
and by concordance.py (realds_blbwa), from the re-scored brewery tree.

    prepare_inputs.py --brewery RESCORED --out INPUTS [--link-bench BREWERY_BENCH]

RESCORED is the re-scored brewery tree (paper/rerun, stage 3): lowN/blbrew/draws_*.tsv,
full/blbrew/draws_*.tsv, full/bench_blbrew/bench.tsv, realds/blbrew/{draws_*,competitors,libraries}.tsv
(brewery-trained baselines) and realds/{draws_*,competitors,libraries}.tsv (bwa-trained baselines).

Writes only under INPUTS:
  lowN/draws_{new,legacy}.tsv  = RESCORED/lowN/blbrew/draws_*.tsv (N = 10..300)
                                 + RESCORED/full/blbrew/draws_*.tsv (N = 1e3..1e6)
                                 (the bwa lowN/draws_*.tsv likewise span N = 10..1e6)
  full/bench.tsv               = RESCORED/full/bench_blbrew/bench.tsv with method marthe_evid
                                 relabelled 'marthe' (marthe_evid runs under the legacy prior
                                 S1_weq; the bwa full_v1 'marthe' rows are the legacy-prior calls)
  realds/libraries.tsv, realds_blbwa/libraries.tsv  (see below)
With --link-bench BREWERY_BENCH (the brewery benchmark tree with lowN/bench_blbrew, realds/bench_blbrew
and realds/bench), also the symbolic links of the published run (paper/rerun, stage 9):
  lowN/bench/bench.tsv  -> BREWERY_BENCH/lowN/bench_blbrew/bench.tsv     (Rx / Ry rows)
  realds/bench          -> BREWERY_BENCH/realds/bench_blbrew              (n_used / n_pool)
  realds_blbwa/bench    -> BREWERY_BENCH/realds/bench
  realds/{competitors,draws_legacy,draws_new}.tsv       -> RESCORED/realds/blbrew/
  realds_blbwa/{competitors,draws_legacy,draws_new}.tsv -> RESCORED/realds/
"""
import argparse
import os
import pandas as pd

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--brewery", required=True, help="re-scored brewery tree (RESCORED)")
ap.add_argument("--out", required=True, help="input layout to write (INPUTS)")
ap.add_argument("--link-bench", help="brewery benchmark tree; also make the bench / realds symlinks")
args = ap.parse_args()
B = os.path.abspath(args.brewery)
O = os.path.abspath(args.out)
KW = dict(sep="\t", dtype=str, keep_default_na=False)


def link(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.islink(dst):
        os.remove(dst)
    os.symlink(src, dst)


for sub in ("lowN", "full", "realds", "realds_blbwa"):
    os.makedirs(os.path.join(O, sub), exist_ok=True)
if args.link_bench:
    BR = os.path.abspath(args.link_bench)
    link(os.path.join(BR, "lowN/bench_blbrew/bench.tsv"), os.path.join(O, "lowN/bench/bench.tsv"))
    link(os.path.join(BR, "realds/bench_blbrew"), os.path.join(O, "realds/bench"))
    link(os.path.join(BR, "realds/bench"), os.path.join(O, "realds_blbwa/bench"))
    for f in ("competitors.tsv", "draws_legacy.tsv", "draws_new.tsv"):
        link(os.path.join(B, "realds/blbrew", f), os.path.join(O, "realds", f))
        link(os.path.join(B, "realds", f), os.path.join(O, "realds_blbwa", f))

for pol in ("new", "legacy"):
    a = pd.read_csv(os.path.join(B, "lowN/blbrew/draws_%s.tsv" % pol), **KW)
    b = pd.read_csv(os.path.join(B, "full/blbrew/draws_%s.tsv" % pol), **KW)
    assert list(a.columns) == list(b.columns)
    assert a["N"].astype(int).max() < 1000 <= b["N"].astype(int).min()
    d = pd.concat([a, b], ignore_index=True)
    key = ["dataset", "case", "N", "rep"]
    assert not d.duplicated(key).any()
    d.to_csv(os.path.join(O, "lowN/draws_%s.tsv" % pol), sep="\t", index=False)
    print("lowN draws_%s: %d + %d = %d rows" % (pol, len(a), len(b), len(d)))

f = pd.read_csv(os.path.join(B, "full/bench_blbrew/bench.tsv"), **KW)
print("full methods:", f["method"].value_counts().to_dict())
f["method"] = f["method"].replace({"marthe_evid": "marthe"})
f.to_csv(os.path.join(O, "full/bench.tsv"), sep="\t", index=False)
print("full bench: %d rows" % len(f))

# libraries.tsv: the brewery file (libraries.py) words two pools as
# "... samtools -s 7.6 (frac 0.6)"; summary.py extracts "frac=<x>" from the pool text, so the copy used
# here rewrites "(frac 0.6)" as "(frac=0.6)" and changes nothing else.
for sub, src in (("realds", "realds/blbrew/libraries.tsv"), ("realds_blbwa", "realds/libraries.tsv")):
    L = pd.read_csv(os.path.join(B, src), **KW)
    L["pool"] = L["pool"].str.replace(r"\(frac ([0-9.]+)\)", r"(frac=\1)", regex=True)
    out = os.path.join(O, sub, "libraries.tsv")
    if os.path.islink(out):
        os.remove(out)
    L.to_csv(out, sep="\t", index=False)
    print(sub, "libraries.tsv:", "; ".join(L.loc[L["pool"].str.contains("frac"), "pool"]))

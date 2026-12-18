#!/usr/bin/env python3
"""libraries.tsv of a BREWERY realds run (same columns as the bwa realds libraries.tsv written by
paper/benchmarks/04_realds/check_top.py, plus `aligner`, `full_depth_aligner` and `brewery_bam`).

    libraries.py --bwa-libs BWA_LIBRARIES_TSV --spec SPEC -o DIR
                 [--subfrac LIB=FRAC ...] [--queue QUEUE_TSV] [--partial]

Needed by the manuscript analysis (paper/analysis/lib.py: libraries() reads
<realds>/libraries.tsv for soft_truth and kind).  That loader also renames the dataset id
real_karyotypes (kept here because the draw seeds are derived from it) to known_karyotype, which is
displayed as "Empirical, known karyotype"; no output of the analysis carries the input id.

Per source: truth, soft_truth, kind and the full-depth call columns are copied from the bwa
libraries.tsv (--bwa-libs; in the rerun, the one with the full-depth calls remade by stage 6;
full_depth_* is the bwa whole-library call, labeled full_depth_aligner=bwa); pool, n_pool_reads,
n_pool_marthe_passing, baseline, depths_run, source_npz and source_bam describe the brewery pool,
read from the pool metadata <pool>.json next to each <pool>.npz of the spec's sources (${VAR} in
the spec paths is expanded from the environment).  pool records a read-name subsample applied
before brewery alignment (samtools -s 7<frac>): --subfrac (default CRU013=0.6 PN07=0.45, the
published run) or column 4 of the brewery alignment queue --queue (library, BAM, single-stranded
flag, subsample fraction or -).  depths_run is taken from DIR/draws_new.tsv when it exists, else
from the bwa libraries.tsv.
"""
import argparse
import csv
import json
import os

SUBFRAC = ["CRU013=0.6", "PN07=0.45"]


def tsv(path):
    with open(path) as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", required=True, help="output directory (libraries.tsv; draws_new.tsv read from here)")
    ap.add_argument("--spec", required=True,
                    help="realds spec (spec_blbrew.json for the brewery-baseline run)")
    ap.add_argument("--bwa-libs", required=True, help="bwa realds libraries.tsv")
    ap.add_argument("--subfrac", nargs="*", default=None, metavar="LIB=FRAC",
                    help="read-name subsample fractions applied before brewery alignment "
                         "(default: %s unless --queue is given)" % " ".join(SUBFRAC))
    ap.add_argument("--queue", help="brewery alignment queue TSV (column 1 library, column 4 fraction or -)")
    ap.add_argument("--partial", action="store_true", help="skip sources whose pool is not built yet (test only)")
    a = ap.parse_args()
    spec = json.load(open(a.spec))
    ds = spec["datasets"][0]
    bwa = {r["source"]: r for r in tsv(a.bwa_libs)}
    subfrac = {}
    if a.queue:
        with open(a.queue) as fh:
            for line in fh:
                f = line.rstrip("\n").split("\t")
                if len(f) >= 4 and f[3] not in ("", "-"):
                    subfrac[f[0]] = f[3]
    if a.subfrac is not None or not a.queue:
        for kv in (a.subfrac if a.subfrac is not None else SUBFRAC):
            k, v = kv.split("=", 1)
            subfrac[k] = v
    dpath = os.path.join(a.o, "draws_new.tsv")
    draws = tsv(dpath) if os.path.exists(dpath) else None
    rows = []
    for lib, npz in spec["sources"].items():
        npz = os.path.expandvars(npz)
        b = bwa[lib]
        if a.partial and not os.path.exists(npz[:-4] + ".json"):
            continue
        meta = json.load(open(npz[:-4] + ".json"))
        if lib in subfrac:
            pool = "read-name subsample before brewery alignment, samtools -s 7%s (frac %s)" % (
                subfrac[lib].lstrip("0"), subfrac[lib])
        elif b["pool"] == "whole library":
            pool = "whole library"
        else:   # brewery realignment of the bwa pool BAM: the same reads as the bwa pool
            pool = "brewery realignment of the bwa pool (%s)" % b["pool"]
        bl = ds["baseline"].get(lib, ds["baseline"]["*"])
        if draws is not None:
            ns = sorted({int(r["N"]) for r in draws if r["source"] == lib})
        else:
            ns = b["depths_run"].split(",")   # the bwa run's depths (same pools up to alignment)
        rows.append(dict(
            source=lib, truth=b["truth"], soft_truth=b["soft_truth"], kind=b["kind"], pool=pool,
            n_pool_reads=meta["n_pool"], n_pool_marthe_passing=meta["n_passes"],
            full_depth_N=b["full_depth_N"], full_depth_call=b["full_depth_call"],
            full_depth_label=b["full_depth_label"], full_depth_posterior=b["full_depth_posterior"],
            baseline=os.path.basename(bl) if bl not in ("default", "none") else
            "bundle default (hs37d5_E1.baseline.npz)" if bl == "default" else bl,
            depths_run=",".join(str(n) for n in ns), source_npz=npz, source_bam=b["source_bam"],
            aligner="brewery", full_depth_aligner="bwa", brewery_bam=meta["source_bam"]))
        if meta.get("truth") and meta["truth"] != b["truth"]:
            print("WARNING %s: brewery pool truth %s != bwa %s" % (lib, meta["truth"], b["truth"]))
    out = os.path.join(a.o, "libraries.tsv")
    with open(out, "w") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print("%s: %d libraries" % (out, len(rows)))


if __name__ == "__main__":
    main()

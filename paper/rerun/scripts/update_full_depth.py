#!/usr/bin/env python3
"""libraries.tsv with the full-depth call columns taken from re-made whole-library calls.

    update_full_depth.py LIBRARIES_TSV CALLS_DIR -o OUT_TSV [--prefix hs37d5_]

The realds libraries.tsv (paper/benchmarks/04_realds/check_top.py) copies full_depth_N /
full_depth_call / full_depth_label / full_depth_posterior from ${MARTHE_WORK}/runs/xbuild_all/hs37d5_<lib>.summary.tsv,
calls made before the prior fix of 2026-12-15.  This writes the same table with these four columns
from CALLS_DIR/<prefix><source>.summary.tsv (paper/rerun/scripts/recall_full.sh), everything
else unchanged.  Every library must have a new call.
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.join(os.environ.get("MARTHE_CODE") or os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")), "bench"))
import common as C  # noqa: E402


def tsv(path):
    with open(path) as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("libraries")
    ap.add_argument("calls")
    ap.add_argument("-o", required=True)
    ap.add_argument("--prefix", default="hs37d5_")
    a = ap.parse_args()
    rows = tsv(a.libraries)
    head = list(rows[0])
    for r in rows:
        p = os.path.join(a.calls, "%s%s.summary.tsv" % (a.prefix, r["source"]))
        if not os.path.exists(p):
            raise SystemExit("no new full-depth call %s" % p)
        s = tsv(p)[0]
        old = (r["full_depth_call"], r["full_depth_posterior"])
        r.update(full_depth_N=s["N"], full_depth_call=s["call"],
                 full_depth_label=C.marthe_label(s["call"]), full_depth_posterior=s["posterior"])
        print("%-10s %s %s -> %s %s" % (r["source"], old[0], old[1], s["call"], s["posterior"]))
    with open(a.o + ".tmp", "w") as fh:
        w = csv.DictWriter(fh, fieldnames=head, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    os.replace(a.o + ".tmp", a.o)


if __name__ == "__main__":
    main()

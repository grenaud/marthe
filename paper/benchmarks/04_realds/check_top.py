"""Libraries table + sanity check of the realds experiment (BWA run).

    python3 check_top.py [--dir DIR]       (DIR default: ${MARTHE_WORK}/manuscript/realds)

Reads DIR/spec.json, DIR/draws_new.tsv and DIR/draws_legacy.tsv (make_draws.py) and the
full-depth calls of ${MARTHE_WORK}/runs/xbuild_all (consolidated.tsv, hs37d5_<lib>.summary.tsv;
made outside paper/benchmarks); writes DIR/libraries.tsv and DIR/top_depth_check.tsv.

libraries.tsv: per source its library, truth, soft-truth flag, kind, pool (whole library or
uniform subsample), pool size (reads), marthe-passing reads of the pool, the full-depth call of
runs/xbuild_all (hs37d5, marthe.py call from the whole library's counts) with its N and
posterior, the baseline used, and the depths run.
top_depth_check.tsv: at the largest depth run for every library, the calls of every replicate
under the new default (draws_new.tsv) and the legacy D (draws_legacy.tsv) vs the full-depth
call of consolidated.tsv (mapped to the harness label).
"""
import argparse
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.environ.get("MARTHE_CODE") or os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(CODE, "bench"))
import common as C          # noqa: E402

sys.path.insert(0, HERE)
from make_spec import LIBS, W  # noqa: E402

X = os.path.join(W, "runs", "xbuild_all")
SOFT = ("Oase", "prs012WGC")


def tsv(path):
    with open(path) as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(W, "manuscript", "realds"))
    D = ap.parse_args().dir
    spec = json.load(open(os.path.join(D, "spec.json")))
    ds = spec["datasets"][0]
    full = {r["lib"]: r["hs37d5"] for r in tsv(os.path.join(X, "consolidated.tsv"))}
    draws = {t: tsv(os.path.join(D, "draws_%s.tsv" % t)) for t in ("new", "legacy")}
    libs, checks = [], []
    ok_all = True
    for lib, npz in spec["sources"].items():
        meta = json.load(open(npz[:-4] + ".json"))
        summ = tsv(os.path.join(X, "hs37d5_%s.summary.tsv" % lib))[0]
        fcall = full[lib].split(" ")[0]
        flab = C.marthe_label(fcall)
        bl = ds["baseline"].get(lib, ds["baseline"]["*"])
        ns = sorted({int(r["N"]) for r in draws["new"] if r["source"] == lib})
        sub = meta.get("subsample")
        libs.append(dict(
            source=lib, truth=meta["truth"], soft_truth=int(lib in SOFT), kind=LIBS[lib][2],
            pool="whole library" if not sub else "samtools -s subsample frac=%g seed=%d"
            % (sub["frac"], sub["seed"]),
            n_pool_reads=meta["n_pool"], n_pool_marthe_passing=meta["n_passes"],
            full_depth_N=summ["N"], full_depth_call=fcall, full_depth_label=flab,
            full_depth_posterior=summ["posterior"],
            baseline=os.path.basename(bl) if bl not in ("default", "none") else
            "bundle default (hs37d5_E1.baseline.npz)" if bl == "default" else bl,
            depths_run=",".join(str(n) for n in ns), source_npz=npz, source_bam=meta["source_bam"]))
        top = max(ns)
        for t in ("new", "legacy"):
            rows = [r for r in draws[t] if r["source"] == lib and int(r["N"]) == top]
            calls = [r["call"] for r in rows]
            agree = sum(c == flab for c in calls)
            ok = agree == len(calls) and len(calls) > 0
            ok_all &= ok
            checks.append(dict(source=lib, policy=t, top_N=top, n_reps=len(calls),
                               full_depth_label=flab, n_agree=agree,
                               calls=",".join(sorted(set(calls))),
                               min_posterior_of_call=min(float(r["posterior_of_call"]) for r in rows)
                               if rows else "NA", ok=int(ok)))
    for name, rows in (("libraries.tsv", libs), ("top_depth_check.tsv", checks)):
        with open(os.path.join(D, name), "w") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    for r in checks:
        print("%-10s %-6s N=%-8d %d/%d agree with full-depth %s (calls %s, min p %.4g)%s" % (
            r["source"], r["policy"], r["top_N"], r["n_agree"], r["n_reps"],
            r["full_depth_label"], r["calls"], float(r["min_posterior_of_call"]),
            "" if r["ok"] else "   <-- MISMATCH"))
    print("ALL OK" if ok_all else "MISMATCHES PRESENT")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Brewery versions of the three bwa specs: identical (datasets, cases, truths, panels, seeds --
seeds are C.seed_of(dataset name, case id, N, rep), independent of the spec name and of the
methods --, reps, chunk_reps, depths, y_mismap, baselines, ChASM settings) except the source
pools, which point at ${MARTHE_WORK}/manuscript/brewery/sources/<same basename>.npz, and the
spec name.

    python3 make_specs.py [--baseline-dir DIR] [--out-dir DIR] [--template]

  full/spec.json   <- ${MARTHE_WORK}/bench/results/full_v1_evid/spec.json (the normalized
                      full_v1_evid spec that run_bench wrote, ../02_full_v1); methods
                      marthe_evid + KaryoRxRy, KaryoRxRy_cal, Ry, Rx, ChASM (one spec: run_bench
                      draws every method on the same draw; ChASM rows = ChASM (cohort) and
                      ChASM_ext (external)); marthe = rescore of the marthe_evid sidecars
  lowN/spec.json   <- ${MARTHE_WORK}/manuscript/lowN/spec_lowN.json (../03_lowN; marthe_evid,
                      Rx, Ry; N 10..300)
  realds/spec.json <- ${MARTHE_WORK}/manuscript/realds/spec.json (../04_realds; marthe_evid,
                      KaryoRxRy, Ry, Rx, ChASM external; 15 libraries, N 10..1e6, 8 reps)

--baseline-dir DIR: replace the bwa-trained LOO baselines (${MARTHE_WORK}/runs/acen/loo/bl/
<lib>.baseline.npz) by DIR/<lib>.baseline.npz and the '*' default (bundle sidecar) of realds by
DIR/ALL.baseline.npz (brewery-trained baselines, baseline/learn_brewery_baselines.sh); writes
spec_blbrew.json instead.  --out-dir: default ${MARTHE_WORK}/manuscript/brewery.  --template:
write ${MARTHE_WORK} instead of its value (the files under specs/ here were made this way; they
are the published specs).
"""
import argparse
import copy
import json
import os

W = os.environ.get("MARTHE_WORK")
if not W:
    raise SystemExit("set MARTHE_WORK (paper/env.example.sh)")
W = W.rstrip("/")
BR = os.path.join(W, "manuscript", "brewery")
SRC = os.path.join(BR, "sources")
BASES = {
    "full": (W + "/bench/results/full_v1_evid/spec.json", "full_v1_brewery",
             ["marthe_evid", "KaryoRxRy", "KaryoRxRy_cal", "Ry", "Rx", "ChASM"]),
    "lowN": (W + "/manuscript/lowN/spec_lowN.json", "full_v1_lowN_brewery", None),
    "realds": (W + "/manuscript/realds/spec.json", "realds_brewery", None),
}
# keys run_bench writes into OUT/spec.json that are not spec input
DROP = ("marthe_default_prior",)


def brewery_spec(path, name, methods, bl_dir=None):
    s = json.load(open(path))
    s = {k: v for k, v in s.items() if k not in DROP}
    old = copy.deepcopy(s)
    s["name"] = name
    if methods:
        s["methods"] = methods
    s["sources"] = {k: os.path.join(SRC, os.path.basename(v)) for k, v in s["sources"].items()}
    if bl_dir:
        for ds in s["datasets"]:
            bl = ds.get("baseline")
            if not isinstance(bl, dict):
                continue
            for k, v in list(bl.items()):
                if v not in ("none", "default"):
                    bl[k] = os.path.join(bl_dir, os.path.basename(v))
                elif k == "*" and v == "default":
                    bl[k] = os.path.join(bl_dir, "ALL.baseline.npz")
    return old, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline-dir")
    ap.add_argument("--out-dir", default=BR)
    ap.add_argument("--template", action="store_true")
    a = ap.parse_args()
    bl_dir = os.path.abspath(a.baseline_dir) if a.baseline_dir else None
    for sub, (path, name, methods) in BASES.items():
        old, new = brewery_spec(path, name, methods, bl_dir)
        os.makedirs(os.path.join(a.out_dir, sub), exist_ok=True)
        out = os.path.join(a.out_dir, sub, "spec_blbrew.json" if bl_dir else "spec.json")
        text = json.dumps(new, indent=1, sort_keys=True)
        if a.template:
            text = text.replace('"' + W + "/", '"${MARTHE_WORK}/')
        with open(out, "w") as fh:
            fh.write(text)
        diff = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
        print("%s <- %s: top-level keys differing: %s" % (out, path, ", ".join(diff)))


if __name__ == "__main__":
    main()

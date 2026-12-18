"""Write the downsampling-benchmark spec of the present-day aneuploid genomes (dataset id
modern_known: empirical samples with known karyotypes), bwa alignments.

    python3 make_spec.py [--root DIR] [--samples TSV] [--reps R] [--depths a,b,...] [-o SPEC]
                         [--template]

DIR: default ${MARTHE_WORK}/manuscript/modern_wgs (pools DIR/sources/bwa/wg_<SAMPLE>.npz, spec
DIR/bwa/spec.json); --template writes ${MARTHE_WORK} instead of its value (spec.json beside this
script is the published spec, made with --template).
As ../04_realds (make_spec.py --chasm): identity transform for every source, truth =
the source's truth (checked against samples.tsv), methods marthe_evid, KaryoRxRy, Ry, Rx and
ChASM (external panel 'dsLibrary UDG half 2015' -> rows ChASM_ext), dedup auto, chunks of 4
reps.  These samples are not training libraries of any baseline, so they get what realds gave
its non-training libraries: the bundle default baseline ("*": "default").  Depths above a pool
are drawn as insufficient_pool by run_bench (dropped by make_draws).  "cache" points to
DIR/cache (truncated-read tables of new read lengths are written there, never next to the
bundle).
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
W = os.environ.get("MARTHE_WORK")
if not W:
    raise SystemExit("set MARTHE_WORK (paper/env.example.sh)")
W = W.rstrip("/")
MD = os.path.join(W, "manuscript", "modern_wgs")
DEPTHS = [10, 30, 100, 300, 1000, 3000, 10000, 30000, 100000, 300000, 1000000]


def samples(path):
    out = {}
    for ln in open(path):
        if ln.startswith("#") or not ln.strip():
            continue
        f = ln.rstrip("\n").split("\t")
        out[f[0]] = f[4]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=MD, help="tree holding sources/bwa (sanity: sanity/)")
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--depths", default=",".join(str(d) for d in DEPTHS))
    ap.add_argument("--samples", default=os.path.join(HERE, "samples.tsv"))
    ap.add_argument("-o")
    ap.add_argument("--template", action="store_true")
    a = ap.parse_args()
    sources = {}
    for s, truth in samples(a.samples).items():
        npz = os.path.join(a.root, "sources", "bwa", "wg_%s.npz" % s)
        meta = json.load(open(npz[:-4] + ".json"))
        if meta["truth"] != truth:
            raise SystemExit("%s: source truth %s != %s" % (s, meta["truth"], truth))
        sources[s] = npz
    spec = dict(
        name="modern_known_bwa", bundle=os.path.join(W, "bundles", "hs37d5_E1"), ref=None,
        cache=os.path.join(a.root, "cache"), marthe_args=[], sources=sources,
        depths=[int(float(x)) for x in a.depths.split(",")], reps=a.reps, chunk_reps=4,
        methods=["marthe_evid", "KaryoRxRy", "Ry", "Rx", "ChASM"], dedup="auto",
        chasm=dict(modes=["external"], external_protocol="dsLibrary UDG half 2015", batch=5,
                   max_per_type=1, panel_per_sex=50, panel_depth=None),
        datasets=[dict(name="modern_known", protocol="modern_known", y_mismap=0.0,
                       baseline={"*": "default"}, marthe_args=[], panel_reads="disjoint",
                       cases=[dict(source=s) for s in sources])])
    o = a.o or os.path.join(a.root, "bwa", "spec.json")
    os.makedirs(os.path.dirname(o), exist_ok=True)
    text = json.dumps(spec, indent=1)
    if a.template:
        text = text.replace('"' + W + "/", '"${MARTHE_WORK}/')
    with open(o, "w") as fh:
        fh.write(text)
    print("wrote %s: %d sources, depths %s, %d reps, baseline default"
          % (o, len(sources), spec["depths"], a.reps))


if __name__ == "__main__":
    main()

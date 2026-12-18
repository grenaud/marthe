"""Write spec.json of the downsampling experiment on empirical libraries with known karyotypes
(realds; Methods sec:realds): one dataset real_karyotypes (an internal id, displayed as
"Empirical, known karyotype"), identity transform for every source, truth = the library's known
karyotype (the source's truth), per-source baselines = the BWA-trained leave-one-out baseline
where one exists (${MARTHE_WORK}/runs/acen/loo/bl/<lib>.baseline.npz), else the bundle default;
methods marthe_evid, KaryoRxRy, Ry, Rx (+ ChASM with the external panel with --chasm).

    python3 make_spec.py [--reps R] [--depths a,b,...] [--libs L1,L2,...] [--chasm]
                         [-o SPEC] [--template]

The published spec (spec.json beside this script, paths as ${MARTHE_WORK}/...) is

    python3 make_spec.py --reps 8 --chasm --template -o spec.json

(default --libs: the 15 libraries of the paper). Pools: ${MARTHE_WORK}/manuscript/realds/sources
(../01_pools_bwa pools_realds.jobs) and ${MARTHE_WORK}/bench/sources (pools_full_v1.jobs); their
.json must exist (the truth is checked against them). --template writes ${MARTHE_WORK} instead
of its value. Default output: ${MARTHE_WORK}/manuscript/realds/spec.json.
"""
import argparse
import json
import os

W = os.environ.get("MARTHE_WORK")
if not W:
    raise SystemExit("set MARTHE_WORK (paper/env.example.sh)")
W = W.rstrip("/")
NEW = os.path.join(W, "manuscript", "realds", "sources")
OLD = os.path.join(W, "bench", "sources")
LOO = os.path.join(W, "runs", "acen", "loo", "bl")

# library -> (source npz, truth, kind); truths come from the source json (checked below)
LIBS = {
    # abnormal karyotypes (whole libraries)
    "CRU001": (NEW + "/wg_CRU001.npz", "XY+T21", "aDNA"),
    "CRU024": (NEW + "/wg_CRU024.npz", "XX+T21", "aDNA"),
    "ERE004": (NEW + "/wg_ERE004.npz", "XY+T21", "aDNA"),
    "HKI002": (NEW + "/wg_HKI002.npz", "XY+T21", "aDNA"),
    "LAZ019": (NEW + "/wg_LAZ019.npz", "XX+T21", "aDNA"),
    "YUN039": (NEW + "/wg_YUN039.npz", "XX+T21", "aDNA"),
    "PN07": (NEW + "/wg_PN07.npz", "XY+T21", "ENA (kind not checked)"),
    "CRU013": (NEW + "/wg_CRU013.npz", "XX+T18", "aDNA"),
    "22994": (OLD + "/wg_22994.npz", "XXY", "not checked (adna_empirical in full_v1)"),
    # euploid controls
    "cth842": (OLD + "/wg_cth842.npz", "XX", "aDNA"),
    "BC25": (OLD + "/wg_BC25.npz", "XX", "aDNA"),
    "HGDP00868": (OLD + "/wg_HGDP00868_s0.07.npz", "XX", "modern"),
    "Ajv58": (OLD + "/wg_Ajv58_s0.22.npz", "XY", "aDNA"),
    "Labrana": (OLD + "/wg_Labrana_s0.08.npz", "XY", "aDNA"),
    "Bichon": (OLD + "/wg_Bichon_s0.04.npz", "XY", "aDNA"),
    "RISE580": (NEW + "/wg_RISE580.npz", "XY", "aDNA"),
    "SS6004475": (OLD + "/wg_SS6004475_s0.012.npz", "XY", "modern"),
    "HGDP01224": (OLD + "/wg_HGDP01224_s0.3.npz", "XY", "modern"),
    "HGDP00545": (OLD + "/wg_HGDP00545_s0.03.npz", "XY", "modern"),
    "Oase": (NEW + "/wg_Oase.npz", "XY", "aDNA"),            # soft truth
    "prs012WGC": (NEW + "/wg_prs012WGC.npz", "XY", "aDNA"),  # soft truth
}
# the libraries of the published spec (Table tab:libs, experiment R)
PUBLISHED = ["CRU001", "CRU024", "ERE004", "HKI002", "LAZ019", "YUN039", "PN07", "CRU013", "22994",
             "cth842", "HGDP00868", "Ajv58", "SS6004475", "Oase", "prs012WGC"]
DEPTHS = [10, 30, 100, 300, 1000, 3000, 10000, 30000, 100000, 300000, 1000000]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--depths", default=",".join(str(d) for d in DEPTHS))
    ap.add_argument("--libs", default=",".join(PUBLISHED))
    ap.add_argument("--chasm", action="store_true")
    ap.add_argument("--chunk-reps", type=int, default=4)
    ap.add_argument("-o", default=os.path.join(W, "manuscript", "realds", "spec.json"))
    ap.add_argument("--template", action="store_true",
                    help="write ${MARTHE_WORK} instead of its value (the spec.json of the repository)")
    a = ap.parse_args()
    libs = a.libs.split(",")
    sources, baseline = {}, {"*": "default"}
    for lib in libs:
        npz, truth, _ = LIBS[lib]
        meta = json.load(open(npz[:-4] + ".json"))
        if meta["truth"] != truth:
            raise SystemExit("%s: source truth %s != %s" % (lib, meta["truth"], truth))
        sources[lib] = npz
        bl = os.path.join(LOO, lib + ".baseline.npz")
        if os.path.exists(bl):
            baseline[lib] = bl
    methods = ["marthe_evid", "KaryoRxRy", "Ry", "Rx"] + (["ChASM"] if a.chasm else [])
    spec = dict(
        name="realds", bundle=os.path.join(W, "bundles", "hs37d5_E1"), ref=None, cache=None, marthe_args=[],
        sources=sources, depths=[int(float(x)) for x in a.depths.split(",")], reps=a.reps,
        chunk_reps=a.chunk_reps, methods=methods, dedup="auto",
        chasm=dict(modes=["external"], external_protocol="dsLibrary UDG half 2015", batch=5,
                   max_per_type=1, panel_per_sex=50, panel_depth=None),
        datasets=[dict(name="real_karyotypes", protocol="real_karyotypes", y_mismap=0.0,
                       baseline=baseline, marthe_args=[], panel_reads="disjoint",
                       cases=[dict(source=lib) for lib in libs])])
    text = json.dumps(spec, indent=1)
    if a.template:
        text = text.replace('"' + W + "/", '"${MARTHE_WORK}/')
    os.makedirs(os.path.dirname(os.path.abspath(a.o)), exist_ok=True)
    with open(a.o, "w") as fh:
        fh.write(text)
    print("wrote %s: %d sources, %d depths, %d reps, methods %s; LOO baselines for %s"
          % (a.o, len(sources), len(spec["depths"]), a.reps, ",".join(methods),
             ",".join(k for k in baseline if k != "*")))


if __name__ == "__main__":
    main()

"""Write the call outputs of a fixed set of synthetic samples with the code in CODE_DIR (used by
tests/test_cnvflag.py to compare this code with an unmodified one, in a subprocess each).

    python _cnv_identity.py CODE_DIR OUT_PREFIX [CALL_OPTION ...]

The synthetic genome, samples and code path are those of tests/test_screen.py of CODE_DIR
(stand-in bundle; marthe._infer_task + marthe.write_call_outputs, the CLI's code path): an
interstitial loss of two bins inside a large segment (bin stage), a sub-arm segment at x0.5
(region stage), a duplication of two bins at x1.5, a euploid and a trisomy 21 with a gross
bin artefact.  Writes OUT_PREFIX.summary.tsv / .marthe.tsv / .bins.tsv."""
import os
import sys

code, out, extra = sys.argv[1], sys.argv[2], sys.argv[3:]
sys.path.insert(0, os.path.join(code, "tests"))
sys.path.insert(0, code)

import numpy as np  # noqa: E402

import marthe  # noqa: E402
import test_screen as T  # noqa: E402


def factors(S, kind):
    f = np.ones(S.D.shape[1])
    if kind == "del":
        idx = T.seg_bins(S, T.big_segments(S, min_bins=8)[0])
        f[idx[3:5]] = 0.5
    elif kind == "dup":
        idx = T.seg_bins(S, T.big_segments(S, min_bins=8)[1])
        f[idx[2:4]] = 1.5
    elif kind == "seg":
        f[T.seg_bins(S, T._minor_segment(S))] = 0.5
    elif kind == "art":
        f[T.seg_bins(S, T.big_segments(S, min_bins=8)[2])[4]] = 5.0
    return f


def main():
    env = T.make_genome()
    build, conds, bundle = env
    S = T.make_setup(env, extra)
    samples = [("unaffectedfemale", "del", 3e5, 101), ("unaffectedmale", "seg", 3e5, 102),
               ("unaffectedfemale", "dup", 3e5, 103), ("unaffectedmale", None, 3e5, 104),
               ("Down_f", "art", 3e5, 105)]
    scs = [T.simulate(S, bundle, name, n, seed, factor=factors(S, kind))
           for name, kind, n, seed in samples]
    args = T.call_args(["-o", out, "--bins"] + extra)
    args.bams = ["s%d.bam" % i for i in range(len(scs))]
    args._counts_meta = {}
    counts = dict(enumerate(scs))
    marthe._G.update(counts=counts, setup=S, bundle=bundle, ref=None, cache=None, bams=args.bams)
    results = {}
    for i in counts:
        _, r, err = marthe._infer_task(i)
        assert err is None, err
        results[i] = r
    marthe.write_call_outputs(args, bundle, S, counts, results, {})


if __name__ == "__main__":
    main()

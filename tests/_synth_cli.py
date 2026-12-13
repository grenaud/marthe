"""Run ``marthe.main`` on the synthetic genome of pipeline_synth (used by test_streams, in a
subprocess for the stdin/stdout/descriptor tests).

The synthetic contigs match no human build, so the build detection accepts the stub build TEST
for sequence dictionaries holding every pipeline_synth chromosome at its length (other contigs,
e.g. decoys, may be present); anything else goes to the real detection (and fails there).  The
config given with --config is parsed with whole-chromosome breakpoints.

    python _synth_cli.py call --bundle B --ref tiny.fa --config synth.cfg ... BAM
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import marthe  # noqa: E402  (first: it notes the descriptors not given by the caller)
import pipeline_synth as S  # noqa: E402
from marthelib import config  # noqa: E402

BUILD = S.StubBuild()


def whole_chrom(build, expr):
    """Resolver for the synthetic genome: whole chromosomes only."""
    return expr, 0, build.lengths[expr]


def patch(target=marthe):
    """Make ``target`` (the marthe module) accept the synthetic build; returns the undo list."""
    orig_detect, orig_load = target.detect, target.genome.load_build

    def detect(sq, what, allow_partial=False):
        if all(sq.get(c) == n for c, n in S.CHROMS.items()):
            return BUILD, {c: c for c in S.CHROMS}
        return orig_detect(sq, what, allow_partial)

    def load_build(name, *a, **k):
        return BUILD if name == BUILD.name else orig_load(name, *a, **k)

    def load_conditions(path, build):
        return config.parse_config(path, build, resolver=whole_chrom)

    return [("detect", detect), ("load_conditions", load_conditions)], load_build


def install():
    """Apply the patches globally (subprocess use)."""
    attrs, load_build = patch()
    for k, v in attrs:
        setattr(marthe, k, v)
    marthe.genome.load_build = load_build


if __name__ == "__main__":
    install()
    sys.exit(marthe.main(sys.argv[1:]))

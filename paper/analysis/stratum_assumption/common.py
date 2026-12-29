"""Paths and options shared by the stratum-assumption scripts (no server paths).

Locations, each a command-line option with an environment-variable default:

  --code    marthe repository root (marthelib is imported from it); $MARTHE_CODE, else the
            repository this file belongs to (paper/analysis/stratum_assumption/../../..)
  --inputs  the staged input folder (see stage_inputs.sh and README.md); $MARTHE_STRATA_INPUTS
  --bundle  the hs37d5 marthe bundle (hs37d5_E1.npz + .json, path without extension); $BUNDLE
  --out     the output folder; $OUTDIR, else ./stratum_assumption_out

Input folder layout (every library under its short name):

  counts_bwa/<lib>.counts.npz        fragment counts of the BWA-aligned training library
  counts_brewery/<lib>.counts.npz    the same library aligned with brewery
  loo_bwa/<lib>.baseline.npz         leave-one-out baseline (the other 14 libraries), BWA
  loo_brewery/<lib>.baseline.npz     the same, brewery
  baselines/hs37d5_E1.baseline.npz          shipped BWA-trained baseline (Zenodo 25254250)
  baselines/hs37d5_E1.brewery.baseline.npz  shipped brewery-trained baseline (Zenodo 25254250)
  baselines/hs37d5_E1.with_acen.baseline.npz  optional: the earlier BWA baseline that still
                                              had the centromere bins (gc_link.py only)
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))

# the 15 euploid training libraries of the hs37d5 baseline, in the order of the original run
# (the order of the rows of every output table)
LIBS = ["Oase", "RISE580", "BC25", "cth842", "HGDP01224", "Ajv58", "Labrana", "ATP2",
        "HGDP00868", "Bichon", "irk034", "HGDP00545", "JHM06", "SS6004475", "sf12"]
ALIGNERS = ("bwa", "brewery")
SHIPPED = {"bwa": "hs37d5_E1.baseline.npz", "brewery": "hs37d5_E1.brewery.baseline.npz"}
WITH_ACEN = "hs37d5_E1.with_acen.baseline.npz"


def parser(description, inputs=True, bundle=True):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--code", default=os.environ.get("MARTHE_CODE") or REPO,
                   help="marthe repository root (default: $MARTHE_CODE, else this repository)")
    if inputs:
        p.add_argument("--inputs", default=os.environ.get("MARTHE_STRATA_INPUTS"),
                       help="staged input folder (default: $MARTHE_STRATA_INPUTS)")
    if bundle:
        p.add_argument("--bundle", default=os.environ.get("BUNDLE"),
                       help="hs37d5 marthe bundle, path without extension (default: $BUNDLE)")
    p.add_argument("--out", default=os.environ.get("OUTDIR") or "stratum_assumption_out",
                   help="output folder (default: $OUTDIR, else ./stratum_assumption_out)")
    return p


def parse(p, argv=None):
    a = p.parse_args(argv)
    miss = [k for k in ("inputs", "bundle") if hasattr(a, k) and not getattr(a, k)]
    if miss:
        p.error("missing " + ", ".join("--" + k for k in miss)
                + " (or set MARTHE_STRATA_INPUTS / BUNDLE)")
    if a.code not in sys.path:
        sys.path.insert(0, a.code)
    os.makedirs(a.out, exist_ok=True)
    return a


def counts(inputs, aligner, lib):
    return os.path.join(inputs, "counts_" + aligner, lib + ".counts.npz")


def loo(inputs, aligner, lib):
    return os.path.join(inputs, "loo_" + aligner, lib + ".baseline.npz")


def shipped(inputs, aligner):
    return os.path.join(inputs, "baselines", SHIPPED[aligner])


def with_acen(inputs):
    return os.path.join(inputs, "baselines", WITH_ACEN)

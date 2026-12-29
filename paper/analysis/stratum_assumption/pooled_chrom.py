"""Pooled (all complete strata) chromosome-level residuals log(O_c/E_c) on autosomes, LOO
baseline, per library (BWA counts) -- the chromosome-scale departure the model's sigma_c must
absorb.   python3 pooled_chrom.py [--inputs DIR] [--bundle PATH] [--out DIR]
(writes <out>/pooled_chrom.tsv)"""
import os

import numpy as np

import common   # from this script's folder (library list, input layout)

a = common.parse(common.parser(__doc__.splitlines()[0]))
from marthelib import fragments, genome, prepare  # noqa: E402

b = prepare.load_bundle(a.bundle); build = genome.load_build(b.build)
chrom = np.asarray(b.bins["chrom"]).astype(str)
cen = genome.centromere_bins(build, b.bins["chrom"], b.bins["start"], b.bins["end"])
mb = np.flatnonzero(~cen); ap = np.flatnonzero(~np.isin(chrom[mb], ["X", "Y"])); auto = mb[ap]
chs = sorted(np.unique(chrom[auto]), key=int)
with open(os.path.join(a.out, "pooled_chrom.tsv"), "w") as fh:
    print("lib\tN\t" + "\t".join(chs), file=fh)
    for name in common.LIBS:
        sc, meta = fragments.load_counts(common.counts(a.inputs, "bwa", name), b)
        comp = sc.strata < b.n_complete
        n = sc.n_sb[comp][:, auto].astype(float); M = b.M(sc.level)[sc.strata[comp]][:, auto].astype(float)
        ok = M.sum(1) > 0; n, M = n[ok], M[ok]
        lb = np.load(common.loo(a.inputs, "bwa", name))["log_b"][ap]
        Mb = M * np.exp(lb); E = n.sum(1)[:, None] * Mb / Mb.sum(1, keepdims=True)
        y = [np.log(n[:, chrom[auto] == c].sum() / E[:, chrom[auto] == c].sum()) for c in chs]
        print(name + "\t%d\t" % n.sum() + "\t".join("%+.3f" % v for v in y), file=fh)

"""Per library: correlation of the pooled chromosome residuals (pooled_chrom.tsv) with chromosome
GC (gc_link.json), their SD and max |.|.   python3 pooled_chrom_gc.py [--out DIR]
(reads <out>/pooled_chrom.tsv and <out>/gc_link.json; writes <out>/pooled_chrom_gc.tsv)"""
import json
import os

import numpy as np

import common

a = common.parse(common.parser(__doc__.splitlines()[0], inputs=False, bundle=False))
gc = json.load(open(os.path.join(a.out, "gc_link.json")))["chrom_gc"]
L = [l.split("\t") for l in open(os.path.join(a.out, "pooled_chrom.tsv")).read().splitlines()]
chs = L[0][2:]
g = np.array([gc[c] for c in chs])
with open(os.path.join(a.out, "pooled_chrom_gc.tsv"), "w") as fh:
    print("lib\tN\tsd\tmax_abs\tcorr_gc\tslope_per_10pct_gc", file=fh)
    r = []
    for row in L[1:]:
        y = np.array([float(v) for v in row[2:]])
        c = np.corrcoef(y, g)[0, 1]; s = np.polyfit(g, y, 1)[0] * 10
        print("%s\t%s\t%.4f\t%.4f\t%.2f\t%+.4f" % (row[0], row[1], y.std(), np.abs(y).max(), c, s),
              file=fh)
        if int(row[1]) >= 4e6: r.append((y.std(), np.abs(y).max(), abs(c)))
    r = np.array(r)
    print("median_over_13_libs\t-\t%.4f\t%.4f\t|%.2f|\t-" % tuple(np.median(r, 0)), file=fh)

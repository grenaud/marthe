#!/usr/bin/env python3
"""Realistic synthetic inputs for marthelib.model.infer and a timing harness.

Whole-genome-like problem (GRCh37 lengths): ~650 bins (autosomal arms tiled at
~4.7 Mb, plus small microdeletion-region bins), ~200 karyotypes (unaffected,
trisomies, microdeletions/duplications, sex aneuploidies and the arm scan), the
complete-fragment strata (Lgrid x 101 GC bins) with a GC x length structured M,
an aDNA-like fragment length distribution, a GC bias, strays and DM
overdispersion.  Only the observed strata (Ns > 0) are passed to infer, as in
fragments.model_inputs.

    python3 bench/model_speed.py [--N 1e3 1e4 1e5 1e6] [--reps 3] [--tau 1e4] [--reference]

Times are CPU seconds (time.process_time; single-threaded).  ``--reference``
times tests/_reference_model.py (the frozen pre-optimisation implementation)
instead of marthelib.model.  OpenBLAS <= 0.3.18 does not recognise recent Xeons
(threadpoolctl reports architecture 'Prescott') and runs its GEMM ~3.7x slower;
OPENBLAS_CORETYPE=SkylakeX (on AVX-512 CPUs) fixes that.
"""

import argparse
import os
import sys
import time

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

# GRCh37 lengths (Mb) and approximate centromere positions (Mb)
CHROMS = [str(i) for i in range(1, 23)] + ["X", "Y"]
LEN_MB = [249.3, 243.2, 198.0, 191.2, 180.9, 171.1, 159.1, 146.4, 141.2, 135.5, 135.0, 133.9,
          115.2, 107.3, 102.5, 90.4, 81.2, 78.1, 59.1, 63.0, 48.1, 51.3, 155.3, 59.4]
CEN_MB = [125.0, 93.3, 91.0, 50.4, 48.4, 61.0, 59.9, 45.6, 49.0, 40.2, 53.7, 35.8, 17.9, 17.6,
          19.0, 36.6, 24.0, 17.2, 26.5, 27.5, 13.2, 14.7, 60.6, 12.5]
GC_MEAN = [.417, .402, .397, .382, .395, .396, .407, .401, .413, .416, .416, .408, .385,
           .409, .422, .448, .455, .398, .483, .441, .408, .480, .395, .390]
ACRO = {"13", "14", "15", "21", "22"}
# named microdeletion / duplication regions: (name, chrom, start Mb, end Mb, delta)
MICRO = [("del1q21", "1", 145.0, 148.0, -1), ("dup1q21", "1", 145.0, 148.0, 1),
         ("WHS", "4", 0.0, 4.0, -1), ("CdC", "5", 0.0, 12.0, -1), ("Williams", "7", 72.0, 74.0, -1),
         ("Jacobsen", "11", 120.0, 135.0, -1), ("MDS", "17", 0.0, 2.5, -1),
         ("SMS", "17", 16.5, 20.5, -1), ("DiGeorge", "22", 18.5, 21.5, -1),
         ("dup22q11", "22", 18.5, 21.5, 1), ("del22q13", "22", 49.0, 51.3, -1),
         ("AS_PWS", "15", 22.0, 28.5, -1), ("del18q", "18", 60.0, 78.1, -1),
         ("CatEye", "22", 16.0, 18.5, 2), ("dup15q", "15", 22.0, 28.5, 1)]
TRISOMIES = [("T21", "21", 1), ("T18", "18", 1), ("T13", "13", 1)]
SEXK = [("XXY", 2, 1), ("X0", 1, 0), ("XXX", 3, 0), ("XXYY", 2, 2), ("XYY", 1, 2)]


def lgrid():
    """The complete-fragment length grid (design section 4)."""
    return np.array(list(range(25, 101)) + list(range(105, 201, 5)) + list(range(220, 601, 20))
                    + list(range(650, 1001, 50)), dtype=float)


class Genome:
    """Bins, karyotypes (D, priors, partner, ref, unaffected) and strata table M (S, B)."""

    def __init__(self, seed=1, bin_mb=4.7):
        rng = np.random.RandomState(seed)
        chrom, start, end = [], [], []
        for ci, c in enumerate(CHROMS):
            pts = {0.0, LEN_MB[ci], CEN_MB[ci]}
            for _, mc, s, e, _ in MICRO:
                if mc == c:
                    pts.update((s, e))
            pts = sorted(pts)
            for a, b in zip(pts[:-1], pts[1:]):
                if c in ACRO and b <= CEN_MB[ci]:
                    continue                      # acrocentric p arm: unmappable
                n = max(1, int(round((b - a) / bin_mb)))
                edges = np.linspace(a, b, n + 1)
                chrom += [c] * n
                start += list(edges[:-1])
                end += list(edges[1:])
        self.chrom = np.array(chrom)
        self.start, self.end = np.array(start), np.array(end)
        self.B = B = self.chrom.size
        self.is_Y = self.chrom == "Y"
        size = (self.end - self.start) * 1e6
        gc = np.array([GC_MEAN[CHROMS.index(c)] for c in chrom]) + rng.normal(0, 0.02, B)
        mapf = np.where(self.is_Y, 0.25, np.where(self.chrom == "X", 0.8, 0.9))
        mapf = np.clip(mapf * rng.uniform(0.9, 1.05, B), 0.05, 0.99)
        # strata: Lgrid x 101 GC bins; GC of an L-bp window ~ N(mu_b, iso^2 + mu(1-mu)/L)
        L = lgrid()
        self.s_len = np.repeat(L, 101)
        self.s_gc = np.tile(np.arange(101) / 100.0, L.size)
        Mrows = []
        x = np.arange(101)[:, None] / 100.0
        for li, l in enumerate(L):
            sd = np.sqrt(0.045 ** 2 + gc * (1 - gc) / l)
            dens = np.exp(-0.5 * ((x - gc[None, :]) / sd[None, :]) ** 2)
            dens /= dens.sum(axis=0, keepdims=True)
            mlen = mapf * min(1.0, 0.6 + 0.4 * np.log(l / 25.0) / np.log(4.0))
            Mrows.append(np.round(dens * (size * mlen)[None, :]))
        self.M = np.concatenate(Mrows, axis=0)
        self._karyotypes()

    def dosage(self, x, y, changes=()):
        d = np.ones(self.B)
        d[self.chrom == "X"] = x / 2.0
        d[self.chrom == "Y"] = y / 2.0
        for c, s, e, delta in changes:
            on = (self.chrom == c) & (self.start >= s - 1e-9) & (self.end <= e + 1e-9)
            d[on] += delta / 2.0
        return d

    def _karyotypes(self):
        names, rows, prior, sex = ["XX", "XY"], [self.dosage(2, 0), self.dosage(1, 1)], [0, 0], "FM"
        sex = list(sex)
        conds = [(n, [(c, 0.0, LEN_MB[CHROMS.index(c)], dl)], 3e-4) for n, c, dl in TRISOMIES]
        conds += [(n, [(c, s, e, dl)], 1e-4) for n, c, s, e, dl in MICRO]
        for ci, c in enumerate(CHROMS[:22]):
            for arm, (s, e) in (("p", (0.0, CEN_MB[ci])), ("q", (CEN_MB[ci], LEN_MB[ci]))):
                if c in ACRO and arm == "p":
                    continue
                for dl, w in ((1, "gain"), (-1, "loss")):
                    if c in ACRO and arm == "q" and dl == 1 and c in ("13", "21"):
                        continue                  # same dosage as the trisomy
                    conds.append(("arm_%s%s_%s" % (c, arm, w), [(c, s, e, dl)], 1e-5))
        for n, ch, p in conds:
            for sx, (x, y) in (("F", (2, 0)), ("M", (1, 1))):
                names.append("%s_%s" % (n, sx.lower()))
                rows.append(self.dosage(x, y, ch))
                prior.append(p * 0.5)
                sex.append(sx)
        for n, x, y in SEXK:
            names.append(n)
            rows.append(self.dosage(x, y))
            prior.append(5e-4)
            sex.append("F" if y == 0 else "M")
        prior = np.array(prior, dtype=float)
        sex = np.array(sex)
        for i, s in ((0, "F"), (1, "M")):
            prior[i] = 0.5 - prior[2:][sex[2:] == s].sum()
        self.names = names
        self.D = np.array(rows)
        self.log_prior = np.log(prior)
        self.partner = self.D[:2].copy()
        self.ref = np.array([1, 0] + [0 if s == "F" else 1 for s in sex[2:]])
        self.is_unaff = np.zeros(len(names), bool)
        self.is_unaff[:2] = True
        self.K = len(names)

    def sample(self, N, rng, k=1, eps=1e-3, epsY=0.0, tau=1e4, c=0.0, partner=0,
               gc_bias=True, len_med=55.0):
        """(Ns, n_b, M) restricted to observed strata (Ns > 0)."""
        d = (1 - c) * self.D[k] + c * self.partner[partner]
        w = np.exp(-0.5 * (np.log(self.s_len / len_med) / 0.45) ** 2)
        if gc_bias:
            w = w * (1.0 + 3.0 * np.exp(-0.5 * ((self.s_gc - 0.47) / 0.07) ** 2))
        Ds = self.M @ d
        q = w * Ds
        Ns = rng.multinomial(int(N), q / q.sum()).astype(float)
        keep = Ns > 0
        Ns, M = Ns[keep], self.M[keep]
        Ds, Ms = Ds[keep], M.sum(axis=1)
        MY = M[:, self.is_Y].sum(axis=1)
        pi = np.where(Ds[:, None] > 0, d[None, :] * M / np.where(Ds > 0, Ds, 1)[:, None], 0)
        piY = np.where(MY[:, None] > 0, M * self.is_Y / np.where(MY > 0, MY, 1)[:, None], 0)
        pt = (1 - eps - epsY) * pi + eps * M / Ms[:, None] + epsY * piY
        pt /= pt.sum(axis=1, keepdims=True)
        p = Ns @ pt / Ns.sum()
        if np.isfinite(tau):
            a = np.maximum(tau * p, 1e-300)
            p = rng.gamma(a)
            p /= p.sum()
        n_b = rng.multinomial(int(N), p / p.sum()).astype(float)
        return Ns, n_b, M


def time_infer(mod, g, args, reps):
    Ns, n_b, M = args
    ts = []
    res = None
    for _ in range(reps):
        t0 = time.process_time()
        res = mod.infer(Ns, n_b, M, g.D, g.log_prior, g.partner, g.is_Y, ref_index=g.ref,
                        is_unaffected=g.is_unaff)
        ts.append(time.process_time() - t0)
    return float(np.median(ts)), res


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--N", type=float, nargs="+", default=[1e3, 1e4, 1e5, 1e6])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--reference", action="store_true")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--tau", type=float, default=1e4,
                    help="DM concentration of the simulated data (inf: multinomial)")
    a = ap.parse_args()
    if a.reference:
        sys.path.insert(0, os.path.join(CODE, "tests"))
        import _reference_model as mod
    else:
        from marthelib import model as mod
    g = Genome()
    print("B=%d K=%d strata=%d" % (g.B, g.K, g.M.shape[0]))
    rng = np.random.RandomState(5)
    for N in a.N:
        args = g.sample(N, rng, tau=a.tau)
        if a.profile:
            import cProfile
            import pstats
            pr = cProfile.Profile()
            pr.enable()
            time_infer(mod, g, args, 1)
            pr.disable()
            pstats.Stats(pr).sort_stats("cumulative").print_stats(25)
            continue
        t, res = time_infer(mod, g, args, a.reps)
        print("N=%.0e S=%d median CPU %.3f s  MAP=%s p=%.4f"
              % (N, args[0].size, t, g.names[res.map_index], res.post[res.map_index]), flush=True)


if __name__ == "__main__":
    main()

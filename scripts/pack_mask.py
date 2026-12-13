#!/usr/bin/env python3
"""GenMap raw freq8 (concatenated contigs, FASTA order, value at k-mer START) -> compact per-contig
packed uniqueness masks.  usage: pack_mask.py genome.fa.fai in.freq8 K out.npz [maxfreq=1]
Output npz: for each contig c: c__bits (np.packbits of freq in [1,maxfreq], big-endian bit order),
c__len (int).  Load: np.unpackbits(z[c+'__bits'])[:len]."""
import sys, numpy as np
fai, fq, K, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
mx = int(sys.argv[5]) if len(sys.argv) > 5 else 1
f = np.memmap(fq, dtype=np.uint8, mode='r')
d = {'K': np.array(K), 'maxfreq': np.array(mx)}; off = 0
for line in open(fai):
    c, L = line.split('\t')[:2]; L = int(L)
    seg = np.asarray(f[off:off+L]); off += L
    d[c+'__bits'] = np.packbits((seg >= 1) & (seg <= mx)); d[c+'__len'] = np.array(L)
assert off == len(f), (off, len(f))
np.savez_compressed(out, **d)

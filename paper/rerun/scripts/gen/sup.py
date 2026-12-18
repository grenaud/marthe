#!/usr/bin/env python3
"""In-text numbers of the Results: same-draw comparison of marthe (default prior) with KaryoRxRy
and ChASM_ext at N = 3e3..1e5, per section (simulations, in-silico karyotypes, known karyotypes),
on the draws each competitor supports and without ChASM errors (brewery reads).

    sup.py BREWERY_DIR > sup.txt   (BREWERY_DIR = <rerun out>/brewery, written by run_all.sh stage 3)
"""
import os
import sys

import pandas as pd, numpy as np

if len(sys.argv) == 2 and sys.argv[1] in ("-h", "--help"):
    print(__doc__); sys.exit(0)
if len(sys.argv) != 2:
    sys.exit(__doc__)
B = os.path.join(sys.argv[1], '')
c=pd.concat([pd.read_csv(B+'full/bench_blbrew/bench.tsv',sep='\t'),pd.read_csv(B+'realds/blbrew/competitors.tsv',sep='\t')])
f=pd.read_csv(B+'full/blbrew/draws_new.tsv',sep='\t'); l=pd.read_csv(B+'lowN/blbrew/draws_new.tsv',sep='\t')
r=pd.read_csv(B+'realds/blbrew/draws_new.tsv',sep='\t')
m=pd.concat([f,l,r]); m=m[m.status!='insufficient_pool'] if 'status' in m else m
m['mc']=(m.call==m.truth)
sect=lambda x:'sim' if x.startswith('sim') else ('known' if x=='real_karyotypes' else 'insil')
c['sect']=c.dataset.map(sect); m['sect']=m.dataset.map(sect)
c=c[~c['flags'].fillna('').str.contains('insufficient_pool')]
c['error']=c['flags'].fillna('').str.contains('chasm_error')
c['correct']=c.call==c.truth
print(m.columns.tolist()[:30]); print(c.columns.tolist())
key=['dataset','source','N','rep','truth']
if 'case' in m and 'case' in c: key.append('case')
mm=m[key+['mc']].drop_duplicates()
unsup={'KaryoRxRy':{'XX+T18','XY+T13','XX+T13','XY+del5p','XX+del5p'},'ChASM_ext':{'XY+del5p','XX+del5p'},'ChASM':{'XY+del5p','XX+del5p'}}
for meth in ['KaryoRxRy','ChASM_ext']:
    d=c[c.method==meth].merge(mm,on=key,how='left',indicator=True)
    assert (d._merge=='both').all(), d._merge.value_counts()
    d=d[~d.truth.isin(unsup[meth]) & ~d.error]
    for sct in ['sim','insil','known']:
        for N in [3000,10000,30000,100000]:
            x=d[(d.sect==sct)&(d.N==N)]
            if not len(x): continue
            xa=x[~x.truth.isin(['XX','XY'])]
            xk=x if sct!='known' else x
            print(f"{meth:10s} {sct:6s} {N:>6d} n={len(x):4d} comp={x.correct.mean():.3f} marthe={x.mc.mean():.3f} | aneu n={len(xa)} comp={xa.correct.mean():.3f} marthe={xa.mc.mean():.3f}")
# marthe all truths
for sct in ['sim','insil','known']:
    for N in [3000,10000,30000,100000]:
        x=m[(m.sect==sct)&(m.N==N)]; print('marthe all',sct,N,round(x.mc.mean(),4),'aneu',round(x[~x.truth.isin(['XX','XY'])].mc.mean(),4))

#!/usr/bin/env python3
"""In-text numbers of the Results: wrong-sex calls of the simulated X0 and XXY draws, and the
wrong-sex share of the aneuploid simulated draws at N = 10..300 (brewery reads, default prior).

    s6.py BREWERY_DIR > s6.txt     (BREWERY_DIR = <rerun out>/brewery, written by run_all.sh stage 3)
"""
import os
import sys

import pandas as pd

if len(sys.argv) == 2 and sys.argv[1] in ("-h", "--help"):
    print(__doc__); sys.exit(0)
if len(sys.argv) != 2:
    sys.exit(__doc__)
B = os.path.join(sys.argv[1], '')
m=pd.concat([pd.read_csv(B+'full/blbrew/draws_new.tsv',sep='\t'),pd.read_csv(B+'lowN/blbrew/draws_new.tsv',sep='\t')])
m=m[(m.status!='insufficient_pool')&m.dataset.str.startswith('sim')]
for lo,hi in [(10,300),(10,1e6),(1000,3000)]:
    x=m[m.N.between(lo,hi)]
    for t,w in [('X0','XY'),('XXY','XX')]:
        y=x[x.truth==t]; ws=y[y.call.isin(['XY','XYY','XY+T21','XY+del5p','XXY'] if t=='X0' else ['XX','X0','XXX'])]
        print(lo,hi,t,'wrongsex',len(ws),'as',w,(ws.call==w).sum(), 'n',len(y))
# sex share at 10 reads and 100,300
for N in [10,30,100,300]:
    y=m[(m.N==N)&~m.truth.isin(['XX','XY'])]
    print(N, len(y), 'wrong-sex share', round((~y.correct_sex.astype(bool)).mean(),3))

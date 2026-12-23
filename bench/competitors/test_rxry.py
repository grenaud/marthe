"""pytest for rxry.py.  Run:  nice -n 19 /home/ctools/bin/python3 -m pytest -q test_rxry.py
(single-threaded, tiny inputs).  The differential tests run the ORIGINAL scripts from third_party/
(Python-2 print statements converted mechanically by _py2print.py; no python2 exists here) and the
original RX_identifier.R via Rscript, on synthetic SAM / idxstats built from known counts."""
import math
import os
import random
import shutil
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rxry  # noqa: E402
from _py2print import convert  # noqa: E402

# the project tree (third_party/ holds the original scripts): $MARTHE_PROJECT, else the parent of
# the code directory (as bench/common.py); outside it the differential tests are skipped
ROOT = os.environ.get('MARTHE_PROJECT') or os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
T = ROOT + '/third_party'
RY_ORIG = T + '/skoglund_ry/ry_compute.py'
KARYO_ORIG = T + '/karyorxry/karyo_RxRy_script.py'
RX_ORIG = T + '/mittnik_rx/RX_identifier.R'
PY = sys.executable
SAMTOOLS = os.environ.get('BENCH_SAMTOOLS') or shutil.which('samtools') or '/home/ctools/bin/samtools'
HAVE_SAMTOOLS = os.path.isfile(SAMTOOLS) and os.access(SAMTOOLS, os.X_OK)
RSCRIPT = shutil.which('Rscript') or '/usr/bin/Rscript'
GRCH37 = [249250621, 243199373, 198022430, 191154276, 180915260, 171115067, 159138663, 146364022, 141213431,
          135534747, 135006516, 133851895, 115169878, 107349540, 102531392, 90354753, 81195210, 78077248,
          59128983, 63025520, 48129895, 51304566, 155270560, 59373566]
NAMES = [str(i) for i in range(1, 23)] + ['X', 'Y']


# ------------------------------------------------------------------ helpers
@pytest.fixture(scope='module')
def orig(tmp_path_factory):
    d = tmp_path_factory.mktemp('orig')
    out = {}
    for key, src in (('ry', RY_ORIG), ('karyo', KARYO_ORIG)):
        if not os.path.exists(src):
            pytest.skip('original script missing: ' + src)
        p = str(d / (key + '.py'))
        open(p, 'w').write(convert(open(src).read()))
        out[key] = p
    return out


def sam_text(counts, prefix=''):
    lines = []
    i = 0
    for chrom, n in counts.items():
        for _ in range(n):
            i += 1
            lines.append('r%d\t0\t%s%s\t100\t60\t10M\t*\t0\t0\tACGTACGTAC\tIIIIIIIIII\n' % (i, prefix, chrom))
    return ''.join(lines)


def run_orig(script, args, sam):
    r = subprocess.run(['nice', '-n', '19', PY, script] + args, input=sam, stdout=subprocess.PIPE,
                       universal_newlines=True, check=True)
    return r.stdout.strip().split('\n')


def base_counts(na, nx, ny, n21=None, n13=40, n18=40):
    """autosomal counts summing (excluding 13,18,21) to na"""
    c = {'1': na // 2, '2': na - na // 2, '13': n13, '18': n18, '21': n21 if n21 is not None else int(na * 0.0143),
         'X': nx, 'Y': ny}
    return c


# ------------------------------------------------------------------ Ry unit tests
def test_ry_xx_xy_boundaries():
    assert rxry.ry_call(1000, 0)['Assignment'] == 'consistent with XX'            # Ry == 0
    assert rxry.ry_call(100000, 10)['Assignment'] == 'XX'                          # Ry+CI < 0.016
    assert rxry.ry_call(50, 50)['Assignment'] == 'XY'                              # Ry-CI > 0.075
    assert rxry.ry_call(0, 500)['Assignment'] == 'XY'                              # Ry=1, SE=0
    assert rxry.ry_call(900, 100)['Assignment'] == 'XY'
    assert rxry.ry_call(10, 0)['Assignment'] == 'consistent with XX'
    # few reads, intermediate Ry
    assert rxry.ry_call(200, 4)['Assignment'] == 'consistent with XX but not XY'   # CI .0006-.0386
    assert rxry.ry_call(100, 10)['Assignment'] == 'consistent with XY but not XX'  # CI .037-.145
    assert rxry.ry_call(100, 5)['Assignment'] == 'Not Assigned'                    # CI .0069-.0884 straddles both
    assert rxry.ry_call(30, 3)['Assignment'] == 'Not Assigned'
    assert rxry.ry_call(8, 2)['Assignment'] == 'Not Assigned'
    assert rxry.ry_call(2, 8)['Assignment'] == 'XY'
    assert math.isnan(rxry.ry_call(0, 0)['Ry'])


def test_ry_values():
    r = rxry.ry_call(900, 100)
    assert r['n'] == 1000 and r['nY'] == 100
    assert r['Ry'] == pytest.approx(0.1)
    assert r['SE'] == pytest.approx(math.sqrt(0.1 * 0.9 / 1000))
    assert r['CI_lo'] == pytest.approx(0.1 - 1.96 * r['SE'])


def test_ry_substring_matching():
    # original matches by substring, Y before X
    nX, nY, tot = rxry.ry_counts_from_contigs({'chrX': 5, 'chrY': 3, 'chrX_KI270880v1_alt': 2, '1': 10,
                                               'chrY_KI270740v1_random': 1})
    assert (nX, nY, tot) == (7, 4, 21)


# ------------------------------------------------------------------ Rx unit tests
def _rx_inputs(rx_true, scale=1.0, jitter=0.0, seed=1):
    rnd = random.Random(seed)
    L = dict(zip(NAMES, GRCh37_f))
    cnt = {}
    for c in NAMES:
        cnt[c] = L[c] / 1e6 * scale * (1 + rnd.gauss(0, jitter))
    cnt['X'] = L['X'] / 1e6 * scale * rx_true * (1 + rnd.gauss(0, jitter))
    cnt['Y'] = 0.0
    return {k: round(v) for k, v in cnt.items()}, L


GRCh37_f = [float(x) for x in GRCH37]


def test_rx_calls():
    c, L = _rx_inputs(1.0, 100.0, 0.02)
    assert rxry.rx_call(c, L)['Assignment'].endswith('assigned as Female')
    c, L = _rx_inputs(0.5, 100.0, 0.02)
    assert rxry.rx_call(c, L)['Assignment'].endswith('assigned as Male')
    # CI straddling 0.6 -> consistent with XY but not XX
    c, L = _rx_inputs(0.62, 100.0, 0.12, seed=3)
    r = rxry.rx_call(c, L)
    assert r['CI_lo'] < 0.6 < r['CI_hi'] < 0.8 and r['Assignment'].endswith('consistent with XY but not XX')
    c, L = _rx_inputs(0.78, 100.0, 0.12, seed=4)
    r = rxry.rx_call(c, L)
    assert 0.6 < r['CI_lo'] < 0.8 < r['CI_hi'] and r['Assignment'].endswith('consistent with XX but not XY')
    # both straddling
    c, L = _rx_inputs(0.7, 100.0, 0.5, seed=5)
    r = rxry.rx_call(c, L)
    assert r['CI_lo'] < 0.6 and r['CI_hi'] > 0.8 and r['Assignment'].endswith('could not be assigned')


def test_rx_normalisation_cancels_and_y_irrelevant():
    c, L = _rx_inputs(0.9, 50.0, 0.05)
    a = rxry.rx_call(c, L)
    c2 = dict(c); c2['Y'] = 12345
    b = rxry.rx_call(c2, L)
    assert a['Rx'] == pytest.approx(b['Rx']) and a['SE'] == pytest.approx(b['SE'])
    # chr-prefixed keys accepted
    a2 = rxry.rx_call({'chr' + k: v for k, v in c.items()}, {'chr' + k: v for k, v in L.items()})
    assert a2['Rx'] == pytest.approx(a['Rx'])
    # exactly proportional to length -> Rx = X relative density, SE=0
    cc = {k: L[k] / 1e4 for k in NAMES}; cc['X'] = L['X'] / 1e4 * 0.5
    r = rxry.rx_call(cc, L)
    assert r['Rx'] == pytest.approx(0.5) and r['SE'] == pytest.approx(0, abs=1e-12)


# ------------------------------------------------------------------ KaryoRxRy unit tests
def K(na, nx, ny, cap=False, **kw):
    return rxry.karyo_rxry_call(base_counts(na, nx, ny, **kw), capture1240k=cap)


def test_karyo_basic_assignments_shotgun():
    na = 20000
    assert K(na, int(.028 * na), int(.0026 * na))['Assignment'] == 'XY'
    assert K(na, int(.056 * na), 0)['Assignment'] == 'XX'
    assert K(na, int(.056 * na), int(.0026 * na))['Assignment'] == 'XXY'
    assert K(na, int(.028 * na), int(.0059 * na))['Assignment'] == 'XYY'      # Ry >= 0.0032
    assert K(na, int(.028 * na), 0)['Assignment'] == 'X0'
    assert K(na, int(.085 * na), 0)['Assignment'] == 'XXX'
    assert K(na, int(.01 * na), int(.0026 * na))['Assignment'] == 'Consistent_with_XY'   # Rx<=0.020
    assert K(na, int(.067 * na), 0)['Assignment'] == 'Consistent_with_XX'    # between XX and XXX windows
    assert K(na, int(.12 * na), 0)['Assignment'] == 'Consistent_with_XX'     # above XXX
    assert K(na, int(.056 * na), int(.02 * na))['Assignment'] == 'XYY'       # high Ry takes precedence over Rx
    assert K(na, int(.042 * na), int(.0026 * na))['Assignment'] == 'NA'      # Rx gap 0.037-0.047 w/ Ry in XY window


def test_karyo_low_coverage_gate():
    c = {'1': 100, '2': 5000, 'X': 300, 'Y': 10}
    assert rxry.karyo_rxry_call(c)['Assignment'] == 'Not_Assigned_low_coverage'     # chr1 <= 100
    c['1'] = 101
    assert rxry.karyo_rxry_call(c)['Assignment'] != 'Not_Assigned_low_coverage'
    assert rxry.karyo_rxry_call({})['Assignment'] == 'Not_Assigned_low_coverage'    # original would crash


def test_karyo_se_branches_and_typo():
    na = 2000
    # Ry just below XY window but Ry+SE inside; Rx far from XY window -> original bug leaves 'NA'
    r = K(na, int(.06 * na), 3)
    assert r['Assignment'] == 'NA'
    assert rxry.karyo_rxry_call(base_counts(na, int(.06 * na), 3), faithful_typo=False)['Assignment'] == 'Contamination'
    # same Ry, Rx within XY window -> Consistent_with_XY
    assert K(na, int(.03 * na), 3)['Assignment'] == 'Consistent_with_XY'
    # Ry slightly above XX window (0.0005..0.0019): near-XX branch
    r = K(20000, int(.056 * 20000), 12)      # Ry = .0006: Ry-SE in XX window, Rx in XX window
    assert r['Assignment'] == 'Consistent_with_XX'
    r = K(20000, int(.03 * 20000), 12)       # Ry .0006 near XX window, Rx near XY window -> Contamination
    assert r['Assignment'] == 'Contamination'
    assert K(20000, int(.056 * 20000), 30)['Assignment'] == 'Contamination'   # Ry=.0015, neither window +-SE... 


def test_karyo_capture_thresholds_and_denominator():
    na = 20000
    assert K(na, int(.025 * na), int(.01 * na), cap=True)['Assignment'] == 'XY'      # Ry .01 ok for 1240k
    assert K(na, int(.025 * na), int(.01 * na))['Assignment'] == 'XYY'               # but XYY for shotgun
    assert K(na, int(.07 * na), 0, cap=True)['Assignment'] == 'XXX'
    r = K(na, 560, 52, n21=600)    # chr21 / 13 / 18 excluded from Na
    assert r['Na'] == na
    assert r['Assignment_T21'] == 'Trisomy 21'
    assert K(na, 560, 52, n21=int(0.0199 * na))['Assignment_T21'] == 'No Aneuploidy'
    assert K(na, 560, 52, n21=int(0.0201 * na) + 1)['Assignment_T21'] == 'Trisomy 21'


def test_karyo_name_normalisation_lstrip_rule():
    # original: RNAME.lstrip('chr'): 'chr1'->'1', 'chrX'->'X', 'chrM'->'M'(ignored), 'hr1'->'1' (!), 'rc1'->'1'
    got = rxry.karyo_rxry_counts_from_contigs({'chr1': 5, '1': 3, 'chrX': 2, 'chrM': 9, 'chrUn_x': 4, 'hr2': 1})
    assert got == {'1': 8, 'X': 2, '2': 1}


# ------------------------------------------------------------------ differential tests vs ORIGINAL code
RY_CASES = [(2000, 0), (50000, 5), (900, 100), (100, 5), (30, 3), (400, 2), (1500, 40), (200, 100), (5, 5),
            (3000, 30), (10000, 7), (700, 22), (2, 8)]


@pytest.mark.parametrize('nx,ny', RY_CASES)
@pytest.mark.parametrize('prefix', ['', 'chr'])
def test_ry_vs_original(orig, nx, ny, prefix):
    sam = sam_text({'1': 60, 'X': nx, 'Y': ny, 'MT': 7}, prefix)
    # original takes substring: 'chrX' contains 'X'; chr/no-prefix both fine. 'MT' has neither
    o = run_orig(orig['ry'], [], sam)[1].split('\t')
    o = [x.strip() for x in o]
    r = rxry.ry_call(nx, ny)
    tot = 60 + nx + ny + 7
    mine = rxry.format_ry(r, tot, header=False).split('\t')
    mine = [x.strip() for x in mine]
    assert mine == o


KARYO_CASES = []
_rnd = random.Random(11)
for _na in (3000, 20000):
    for _rx in (0.0, .01, .028, .035, .042, .056, .067, .085, .12):
        for _ry in (0.0, .0004, .0006, .0015, .0026, .004, .0059, .02):
            KARYO_CASES.append((_na, _rx, _ry))
KARYO_CASES = _rnd.sample(KARYO_CASES, 45)


@pytest.mark.parametrize('na,rx,ry', KARYO_CASES)
@pytest.mark.parametrize('cap', [False, True])
def test_karyo_vs_original(orig, na, rx, ry, cap):
    c = base_counts(na, int(rx * na), int(ry * na))
    sam = sam_text(c, prefix='chr' if (na == 3000) else '')
    args = ['--chr21'] + (['--capture1240k'] if cap else [])
    o = run_orig(orig['karyo'], args, sam)
    hdr, row = o[0].split('\t'), o[1].split('\t')
    mine = rxry.karyo_rxry_call(c, capture1240k=cap)
    assert row[5] == mine['Assignment']
    assert int(row[0]) == mine['Na']
    for idx, key in ((1, 'Rx'), (2, 'Rx_SE'), (3, 'Ry'), (4, 'Ry_SE'), (6, 'R21'), (7, 'R21_SE')):
        assert float(row[idx]) == pytest.approx(mine[key], rel=1e-12, abs=0)
    assert rxry.format_karyo(mine, chr21=True).split('\n')[1].split('\t')[5] == row[5]


@pytest.mark.skipif(not os.path.exists(RSCRIPT) or not os.path.exists(RX_ORIG),
                    reason='no Rscript or original RX_identifier.R (third_party/)')
@pytest.mark.parametrize('rx_true,jit,seed', [(1.0, .03, 1), (.5, .03, 2), (.62, .12, 3), (.78, .12, 4), (.7, .5, 5)])
def test_rx_vs_original_R(tmp_path, rx_true, jit, seed):
    c, L = _rx_inputs(rx_true, 100.0, jit, seed)
    pref = str(tmp_path / 's')
    with open(pref + '.idxstats', 'w') as f:
        for n in NAMES:
            f.write('%s\t%d\t%d\t0\n' % (n, int(L[n]), c[n]))
        f.write('MT\t16569\t0\t0\n*\t0\t0\t0\n')
    out = subprocess.run(['nice', '-n', '19', RSCRIPT, RX_ORIG, pref], stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, universal_newlines=True, check=True).stdout
    rx = float([l for l in out.splitlines() if l.startswith('Rx :')][0].split(':')[1])
    ci = [float(x) for x in [l for l in out.splitlines() if l.startswith('95% CI')][0].split(':')[1].split()]
    assg = [l for l in out.splitlines() if l.startswith('[1] "Sex assignment')][0][5:-1]
    mine = rxry.rx_call(c, L)
    assert mine['Rx'] == pytest.approx(rx, rel=1e-6)
    assert mine['CI_lo'] == pytest.approx(ci[0], rel=1e-6) and mine['CI_hi'] == pytest.approx(ci[1], rel=1e-6)
    assert mine['Assignment'] == assg


# ------------------------------------------------------------------ CLI on a tiny BAM
@pytest.mark.skipif(not HAVE_SAMTOOLS, reason='samtools not available ($BENCH_SAMTOOLS or PATH)')
def test_cli_bam(tmp_path, capsys):
    sam = ['@HD\tVN:1.5\tSO:coordinate'] + ['@SQ\tSN:%s\tLN:%d' % (n, l) for n, l in zip(NAMES, GRCH37)]
    body = sam_text(base_counts(20000, 560, 52)).splitlines()
    # add a MAPQ-10 read that --minq 30 must drop and an unmapped read
    body.append('lowq\t0\tY\t200\t10\t10M\t*\t0\t0\tACGTACGTAC\tIIIIIIIIII')
    body = [l.replace('\t100\t60\t', '\t%d\t60\t' % (100 + i)) for i, l in enumerate(body)]
    s = tmp_path / 't.sam'
    s.write_text('\n'.join(sam + body) + '\n')
    bam = str(tmp_path / 't.bam')
    subprocess.run([SAMTOOLS, 'sort', '-o', bam, str(s)], check=True)
    subprocess.run([SAMTOOLS, 'index', bam], check=True)
    rxry.main(['karyo', bam, '--samtools', SAMTOOLS, '--minq', '30', '--chr21'])
    out = capsys.readouterr().out.strip().split('\n')
    assert out[1].split('\t')[0] == '20000' and out[1].split('\t')[5] == 'XY' or out[1].split('\t')[5] == 'XXY'
    rxry.main(['ry', bam, '--samtools', SAMTOOLS, '--minq', '30'])
    row = capsys.readouterr().out.strip().split('\n')[1].split()
    assert row[1] == '612' and row[2] == '52'          # nY+nX, nY ; the MAPQ 10 Y read was dropped
    rxry.main(['rx', bam, '--samtools', SAMTOOLS])
    assert 'Sex assignment' in capsys.readouterr().out

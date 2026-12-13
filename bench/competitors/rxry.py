#!/home/ctools/bin/python3
"""Competitor sex/karyotype callers for the marthe benchmark (Python 3 re-implementations).

Three methods, each reproducing the ORIGINAL decision rules exactly
(originals in third_party/{skoglund_ry,mittnik_rx,karyorxry}; details in
notes/skoglund_rx_ry.md):

  ry_call(nX, nY)                       Skoglund et al. 2013 ry_compute.py v0.4   (XX/XY only)
  rx_call(per_chrom_counts, lengths)    Mittnik et al. 2016 RX_identifier.R       (XX/XY only)
  karyo_rxry_call(counts, ...)          Anastasiadou et al. 2024 karyo_RxRy_script.py
                                        (XX XY XXX XXY XYY X0 + trisomy-21 flag; this is what the
                                        ChASM paper calls "KaryoRxRy")

CLI:  rxry.py {ry,rx,karyo} BAM [--minq 30] [...]   or  samtools view -q 30 x.bam | rxry.py ry -
Output lines are in the format of the original programs.

Quirks of the originals that are reproduced on purpose (see the notes file):
  * ry: chromosome identification is by SUBSTRING ('Y' in RNAME, then 'X' in RNAME).
  * karyo: RNAME.lstrip('chr') (character-set strip) then equality with '1'..'22','X','Y';
    the 'Sex = Contamination' typo (variable never used) leaves Assignment 'NA' in one branch.
  * rx: positional use of the first 24 idxstats rows; sd() with n-1; reference lengths come from the BAM.
"""
import math
import subprocess
import sys

# ----------------------------------------------------------------------------------------------
# Ry  (Skoglund et al. 2013, ry_compute.py v0.4)
# ----------------------------------------------------------------------------------------------
RY_MALELIMIT = 0.075     # script default (--malelimit)
RY_FEMALELIMIT = 0.016   # script default (--femalelimit)


def ry_call(nX, nY, malelimit=RY_MALELIMIT, femalelimit=RY_FEMALELIMIT):
    """Return dict(n, nY, Ry, SE, CI_lo, CI_hi, Assignment). Mirrors ry_compute.py.

    Original crashes (ZeroDivisionError) if nX+nY == 0; here that gives Ry=nan and 'Not Assigned'.
    """
    n = nX + nY
    if n == 0:
        return dict(n=0, nY=nY, Ry=float('nan'), SE=float('nan'), CI_lo=float('nan'),
                    CI_hi=float('nan'), Assignment='Not Assigned')
    Ry = 1.0 * nY / n
    SE = math.sqrt((Ry * (1.0 - Ry)) / n)
    ci = 1.96 * SE
    if (Ry < femalelimit) and (Ry > malelimit):
        g = 'Not Assigned'
    elif Ry == 0.0:
        g = 'consistent with XX'
    elif Ry + ci < femalelimit:
        g = 'XX'
    elif Ry - ci > malelimit:
        g = 'XY'
    elif Ry - ci > femalelimit and Ry + ci > malelimit:
        g = 'consistent with XY but not XX'
    elif Ry - ci < femalelimit and Ry + ci < malelimit:
        g = 'consistent with XX but not XY'
    else:
        g = 'Not Assigned'
    return dict(n=n, nY=nY, Ry=Ry, SE=SE, CI_lo=Ry - ci, CI_hi=Ry + ci, Assignment=g)


def ry_counts_from_contigs(contig_counts, chrXname='X', chrYname='Y'):
    """contig_counts: {RNAME: n_alignments}. Substring matching, Y tested before X (as in the original).
    Returns (nX, nY, total_alignments_in_input)."""
    nX = nY = tot = 0
    for name, c in contig_counts.items():
        tot += c
        if chrYname in name:
            nY += c
        elif chrXname in name:
            nX += c
    return nX, nY, tot


# ----------------------------------------------------------------------------------------------
# Rx  (Mittnik et al. 2016, RX_identifier.R, S1 File)
# ----------------------------------------------------------------------------------------------
AUTOSOMES = [str(i) for i in range(1, 23)]
RX_MALE_UPPER = 0.6      # male if CI upper bound < 0.6
RX_FEMALE_LOWER = 0.8    # female if CI lower bound > 0.8


def _norm_chr(name):
    n = str(name)
    return n[3:] if n.startswith('chr') else n


def rx_call(per_chrom_counts, chrom_lengths):
    """per_chrom_counts, chrom_lengths: dicts keyed by '1'..'22','X'[,'Y'] ('chr' prefix tolerated) giving
    mapped alignments (samtools idxstats col 3) and reference lengths (col 2).  The R script uses the first
    24 idxstats rows (1..22,X,Y); Y only enters the (cancelling) normalising totals.
    Returns dict(Rx, CI_lo, CI_hi, SE, p_lm, Assignment).  p_lm = F-test p-value of lm(len ~ mapped)
    (R prints it; assignment is invalid if there is no correlation) - needs scipy, else None.
    """
    cnt = {_norm_chr(k): float(v) for k, v in per_chrom_counts.items()}
    ln = {_norm_chr(k): float(v) for k, v in chrom_lengths.items()}
    chroms = AUTOSOMES + ['X'] + (['Y'] if 'Y' in cnt and 'Y' in ln else [])
    total_map = sum(cnt[c] for c in chroms)
    total_ref = sum(ln[c] for c in chroms)

    def rt(c):  # (mapped_c/total_map)/(len_c/total_ref); nan/inf on zero like R
        a = cnt[c] / total_map if total_map else float('nan')
        b = ln[c] / total_ref
        return a / b

    rtx = rt('X')
    tot = []
    for c in AUTOSOMES:
        r = rt(c)
        if r == 0:
            tot.append(float('inf') if rtx > 0 else float('nan'))
        else:
            tot.append(rtx / r)
    m = len(tot)
    Rx = sum(tot) / m
    if any(math.isnan(t) or math.isinf(t) for t in tot):
        Rx, sd = float('nan'), float('nan')
    else:
        sd = math.sqrt(sum((t - Rx) ** 2 for t in tot) / (m - 1))
    se = sd / math.sqrt(22)
    ci = 1.96 * se
    lo, hi = Rx - ci, Rx + ci
    if math.isnan(lo) or math.isnan(hi):
        a = 'Sex assignment:The sample could not be assigned (NaN; the R script would error)'
    elif lo > 0.8:
        a = 'Sex assignment:The sample should be assigned as Female'
    elif hi < 0.6:
        a = 'Sex assignment:The sample should be assigned as Male'
    elif lo > 0.6 and hi > 0.8:
        a = 'Sex assignment:The sample is consistent with XX but not XY'
    elif lo < 0.6 and hi < 0.8:
        a = 'Sex assignment:The sample is consistent with XY but not XX'
    else:
        a = 'Sex assignment:The sample could not be assigned'
    return dict(Rx=Rx, CI_lo=lo, CI_hi=hi, SE=se, p_lm=_lm_pvalue(
        [ln[c] for c in chroms], [cnt[c] for c in chroms]), Assignment=a)


def _lm_pvalue(y, x):
    """p-value of the overall F test of lm(y ~ x) (== t-test on the slope); None if scipy is unavailable."""
    try:
        from scipy import stats
        return float(stats.linregress(x, y).pvalue)
    except Exception:
        return None


# ----------------------------------------------------------------------------------------------
# KaryoRxRy  (Anastasiadou et al. 2024, karyo_RxRy_script.py)
# ----------------------------------------------------------------------------------------------
THRESH_SHOTGUN = dict(XYlowerRy=0.0019, XYupperRy=0.0032, XYlowerRx=0.020, XYupperRx=0.037,
                      XXlowerRy=0, XXupperRy=0.0005, XXlowerRx=0.047, XXupperRx=0.063,
                      XXXlowerRx=0.072, XXXupperRx=0.1)
THRESH_1240K = dict(XYlowerRy=0.004, XYupperRy=0.03, XYlowerRx=0.011, XYupperRx=0.034,
                    XXlowerRy=0, XXupperRy=0.0005, XXlowerRx=0.035, XXupperRx=0.058,
                    XXXlowerRx=0.059, XXXupperRx=0.082)
NA_AUTOSOMES_EXCL = ('13', '18', '21')   # excluded from the autosomal baseline Na
R21_THRESHOLD = 0.02                     # README: R21 > 0.02 => extra chr21 (used by ChASM paper)


def _binomial_se(p, n):
    return math.sqrt((p * (1.0 - p)) / n)


def karyo_rxry_assign(Rx, Ry, xSE, ySE, chr1count, capture1240k=False, faithful_typo=True, thresh=None):
    """The assignment cascade of karyo_RxRy_script.py, verbatim.  faithful_typo=True keeps the original bug
    (`Sex = 'Contamination'` assigns a different variable, so the result stays 'NA' in that branch).
    ``thresh`` (not in the original): a dict like THRESH_SHOTGUN replacing the built-in windows
    (benchmark harness: windows recalibrated on a dataset's euploids)."""
    t = thresh if thresh is not None else (THRESH_1240K if capture1240k else THRESH_SHOTGUN)
    XYlowerRy, XYupperRy = t['XYlowerRy'], t['XYupperRy']
    XYlowerRx, XYupperRx = t['XYlowerRx'], t['XYupperRx']
    XXlowerRy, XXupperRy = t['XXlowerRy'], t['XXupperRy']
    XXlowerRx, XXupperRx = t['XXlowerRx'], t['XXupperRx']
    XXXlowerRx, XXXupperRx = t['XXXlowerRx'], t['XXXupperRx']
    sex = 'NA'
    if chr1count <= 100:
        sex = 'Not_Assigned_low_coverage'
    else:
        if XYlowerRy <= Ry <= XYupperRy:
            if XYlowerRx <= Rx <= XYupperRx:
                sex = 'XY'
            elif XXlowerRx <= Rx <= XXupperRx:
                sex = 'XXY'
            elif Rx <= XYlowerRx:
                sex = 'Consistent_with_XY'
        elif Ry >= XYupperRy:
            sex = 'XYY'
        elif XXlowerRy <= Ry <= XXupperRy:
            if XXlowerRx <= Rx <= XXupperRx:
                sex = 'XX'
            elif XYlowerRx <= Rx <= XYupperRx:
                sex = 'X0'
            elif XXXlowerRx <= Rx <= XXXupperRx:
                sex = 'XXX'
            elif Rx <= XXlowerRx or XXupperRx <= Rx:
                sex = 'Consistent_with_XX'
        elif XYlowerRy <= (Ry - ySE) <= XYupperRy or XYlowerRy <= (Ry + ySE) <= XYupperRy:
            if XYlowerRx <= (Rx - xSE) <= XYupperRx or XYlowerRx <= (Rx + xSE) <= XYupperRx:
                sex = 'Consistent_with_XY'
            else:
                if not faithful_typo:
                    sex = 'Contamination'     # intended behaviour; the original assigns `Sex` (typo)
        elif XXlowerRy <= (Ry - ySE) <= XXupperRy or XXlowerRy <= (Ry + ySE) <= XXupperRy:
            if XXlowerRx <= (Rx - xSE) <= XXupperRx or XXlowerRx <= (Rx + xSE) <= XXupperRx:
                sex = 'Consistent_with_XX'
            else:
                sex = 'Contamination'
        else:
            sex = 'Contamination'
    return sex


def karyo_rxry_call(counts, capture1240k=False, faithful_typo=True, thresh=None, r21_threshold=R21_THRESHOLD):
    """counts: dict chromosome -> number of alignments, keys '1'..'22','X','Y' ('chr' prefix tolerated;
    other keys ignored).  Returns dict(Na, Rx, Rx_SE, Ry, Ry_SE, Assignment, R21, R21_SE, Assignment_T21)
    where Assignment_T21 = 'Trisomy 21' if R21 > 0.02 else 'No Aneuploidy' (the ChASM paper's rule).
    ``thresh`` / ``r21_threshold`` (not in the original) replace the windows and the R21 cut."""
    c = {}
    for k, v in counts.items():
        c[_norm_chr_karyo(k)] = c.get(_norm_chr_karyo(k), 0) + v
    na = sum(c.get(str(i), 0) for i in range(1, 23) if str(i) not in NA_AUTOSOMES_EXCL)
    if na == 0:      # original: ZeroDivisionError
        return dict(Na=0, Rx=float('nan'), Rx_SE=float('nan'), Ry=float('nan'), Ry_SE=float('nan'),
                    Assignment='Not_Assigned_low_coverage', R21=float('nan'), R21_SE=float('nan'),
                    Assignment_T21='No Aneuploidy')
    Ry = 1.0 * c.get('Y', 0) / na
    Rx = 1.0 * c.get('X', 0) / na
    R21 = 1.0 * c.get('21', 0) / na
    ySE, xSE, se21 = _binomial_se(Ry, na), _binomial_se(Rx, na), _binomial_se(R21, na)
    sex = karyo_rxry_assign(Rx, Ry, xSE, ySE, c.get('1', 0), capture1240k, faithful_typo, thresh)
    return dict(Na=na, Rx=Rx, Rx_SE=xSE, Ry=Ry, Ry_SE=ySE, Assignment=sex, R21=R21, R21_SE=se21,
                Assignment_T21='Trisomy 21' if R21 > r21_threshold else 'No Aneuploidy')


def _norm_chr_karyo(name):
    # original: col[2].lstrip('chr')  (strips any leading run of the characters c,h,r)
    return str(name).lstrip('chr')


def karyo_rxry_counts_from_contigs(contig_counts):
    """{RNAME: n} -> {normalised chrom: n} using the original's lstrip('chr') rule (only 1..22,X,Y kept)."""
    keep = set(AUTOSOMES) | {'X', 'Y'}
    out = {}
    for name, n in contig_counts.items():
        k = _norm_chr_karyo(name)
        if k in keep:
            out[k] = out.get(k, 0) + n
    return out


# ----------------------------------------------------------------------------------------------
# I/O helpers + CLI
# ----------------------------------------------------------------------------------------------
def count_sam_lines(lines):
    """One pass over SAM text lines. Returns (all_counts, mapped_counts, n_total):
    all_counts[RNAME]    = number of alignment lines with that RNAME (what ry_compute/karyo_RxRy count),
    mapped_counts[RNAME] = same but excluding FLAG&4 (what samtools idxstats 'mapped' counts)."""
    allc, mapc, tot = {}, {}, 0
    for line in lines:
        if line[:1] == '@':
            continue
        col = line.split('\t', 3)
        if len(col) < 3:
            col = line.split()
            if len(col) < 3:
                continue
        tot += 1
        r = col[2]
        allc[r] = allc.get(r, 0) + 1
        try:
            if not int(col[1]) & 4:
                mapc[r] = mapc.get(r, 0) + 1
        except ValueError:
            pass
    return allc, mapc, tot


def bam_lengths(bam, samtools='samtools'):
    """Reference (name, length) in header order from `samtools idxstats` (excludes '*')."""
    out = subprocess.run([samtools, 'idxstats', bam], stdout=subprocess.PIPE, universal_newlines=True,
                         check=True).stdout
    res = []
    for ln in out.splitlines():
        f = ln.split('\t')
        if f[0] != '*':
            res.append((f[0], int(f[1])))
    return res


def count_bam(bam, minq=30, samtools='samtools'):
    """Stream `samtools view -q minq` once; returns (all_counts, mapped_counts, n_total)."""
    p = subprocess.Popen([samtools, 'view', '-q', str(minq), bam], stdout=subprocess.PIPE,
                         universal_newlines=True, bufsize=1 << 20)
    res = count_sam_lines(p.stdout)
    if p.wait() != 0:
        raise RuntimeError('samtools view failed')
    return res


def _g12(x):
    """Python-2 style str(float) (12 significant digits), as printed by the original scripts."""
    if isinstance(x, int):
        return str(x)
    return '%.12g' % x


def format_ry(r, n_total, digits=4, header=True):
    lines = []
    if header:
        lines.append('Nseqs\tNchrY+NchrX\tNchrY\tR_y\tSE\t95% CI\tAssignment')
    # original: print a,'\t',b,... (space-separated around the tabs)
    lines.append(' '.join([str(n_total), '\t', str(r['n']), '\t', str(r['nY']), '\t', str(round(r['Ry'], digits)),
                           '\t', str(round(r['SE'], digits)), '\t',
                           str(round(r['CI_lo'], digits)) + '-' + str(round(r['CI_hi'], digits)), '\t',
                           r['Assignment']]))
    return '\n'.join(lines)


def format_karyo(r, chr21=False, header=True):
    lines = []
    if header:
        lines.append('Na\tRx\tRx_SE\tRy\tRy_SE\tAssignment' + ('\tR21\tR21_SE' if chr21 else ''))
    f = [str(r['Na']), _g12(r['Rx']), _g12(r['Rx_SE']), _g12(r['Ry']), _g12(r['Ry_SE']), r['Assignment']]
    if chr21:
        f += [_g12(r['R21']), _g12(r['R21_SE'])]
    lines.append('\t'.join(f))
    return '\n'.join(lines)


def format_rx(r):
    return 'Rx : %s \n95%% CI : %s %s \n[1] "%s"' % (_g12(r['Rx']), _g12(r['CI_lo']), _g12(r['CI_hi']),
                                                      r['Assignment'])


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('method', choices=['ry', 'rx', 'karyo'])
    ap.add_argument('bam', help="BAM path, or '-' for SAM on stdin (already MAPQ-filtered; rx also needs --lengths)")
    ap.add_argument('--minq', type=int, default=30, help='MAPQ filter applied via samtools view -q (default 30)')
    ap.add_argument('--samtools', default='samtools')
    ap.add_argument('--noheader', action='store_true')
    ap.add_argument('--digits', type=int, default=4, help='ry only')
    ap.add_argument('--capture1240k', '--capture', action='store_true', help='karyo: 1240k thresholds')
    ap.add_argument('--chr21', action='store_true', help='karyo: print R21 columns')
    ap.add_argument('--chrXname', default='X')
    ap.add_argument('--chrYname', default='Y')
    ap.add_argument('--lengths', help="rx with '-' input: file with samtools idxstats of the BAM (col 2 used)")
    a = ap.parse_args(argv)

    if a.bam == '-':
        allc, mapc, tot = count_sam_lines(sys.stdin)
    else:
        allc, mapc, tot = count_bam(a.bam, a.minq, a.samtools)

    if a.method == 'ry':
        nX, nY, tot = ry_counts_from_contigs(allc, a.chrXname, a.chrYname)
        # total = all alignments in input (original: totalcount += 1 for every line)
        tot = sum(allc.values())
        print(format_ry(ry_call(nX, nY), tot, a.digits, not a.noheader))
    elif a.method == 'karyo':
        r = karyo_rxry_call(karyo_rxry_counts_from_contigs(allc), a.capture1240k)
        print(format_karyo(r, a.chr21, not a.noheader))
    else:
        if a.bam == '-':
            if not a.lengths:
                ap.error("rx with '-' needs --lengths idxstats file")
            lens = []
            for ln in open(a.lengths):
                f = ln.split('\t')
                if f[0] != '*':
                    lens.append((f[0], int(f[1])))
        else:
            lens = bam_lengths(a.bam, a.samtools)
        lens = lens[:24]       # the R script reads nrows=24, positional
        names = [_norm_chr(n) for n, _ in lens]
        if names != AUTOSOMES + ['X', 'Y']:
            sys.stderr.write('WARNING: first 24 contigs are not 1..22,X,Y in order (%s ...); RX_identifier.R '
                             'would silently mislabel them\n' % names[:5])
        counts = {_norm_chr(n): mapc.get(n, 0) for n, _ in lens}
        lengths = {_norm_chr(n): l for n, l in lens}
        r = rx_call(counts, lengths)
        print(format_rx(r))
        if r['p_lm'] is not None:
            sys.stderr.write('lm(len ~ mapped) F-test p-value: %g\n' % r['p_lm'])


if __name__ == '__main__':
    main()

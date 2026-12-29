"""Shared definitions of the benchmark harness: paths, karyotype labels, seeds, source tables.

Karyotype labels
----------------
Every method's call and every truth is converted to one vocabulary, ``SEX[+EVENT]``:

* SEX   in XX, XY, XXY, XYY, XXX, X0, XXYY (sex-chromosome complement);
* EVENT in T21, T18, T13, del5p (any cri-du-chat-like 5p deletion) or another marthe condition
  name (e.g. ``DiGeorge``, ``arm_7q_gain``), absent for euploid autosomes.

Examples: ``XY`` (unaffected male), ``XX+T21`` (Down syndrome, female), ``XXY`` (Klinefelter),
``XY+del5p`` (cri du chat, male).  ``NA`` = no call.
"""
import hashlib
import json
import os
import re
import sys

import numpy as np

BENCH = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(BENCH)
# PROJECT: where the benchmark inputs are READ from (work/bench/sources, third_party, work/bundles
# ...): the parent of this code directory, or $MARTHE_PROJECT (a development copy of the code
# elsewhere reads the project's inputs).  Default OUTPUTS never go there: they are written next
# to the code itself (LOCAL_WORK: RESULTS = run_bench.py's default --out, make_source.py's
# default --out-dir), so $MARTHE_PROJECT is only written to through an explicit output option.
# Without $MARTHE_PROJECT, WORK == LOCAL_WORK (the layout of the real tree).
PROJECT = os.environ.get("MARTHE_PROJECT") or os.path.dirname(CODE)
WORK = os.path.join(PROJECT, "work", "bench")
LOCAL_WORK = os.path.join(os.path.dirname(CODE), "work", "bench")
RESULTS = os.path.join(LOCAL_WORK, "results")
for _p in (CODE, os.path.join(BENCH, "competitors")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

SAMTOOLS = os.environ.get("BENCH_SAMTOOLS", "samtools")
RSCRIPT = os.environ.get("BENCH_RSCRIPT", "Rscript")
R_LIBS = os.environ.get("BENCH_R_LIBS", os.path.join(PROJECT, "third_party", "Rlib"))
CHASM_EMPIRICAL = os.path.join(PROJECT, "third_party", "ChASM_RAnalyses", "ChASM_empirical.tsv")

CANON = [str(i) for i in range(1, 23)] + ["X", "Y"]
CANON_INDEX = {c: i for i, c in enumerate(CANON)}
OTHER = len(CANON)                       # canonical code of non-chromosome contigs (MT, decoys)
I_X, I_Y = CANON_INDEX["X"], CANON_INDEX["Y"]

SEXES = ("XX", "XY", "XXY", "XYY", "XXX", "X0", "XXYY")
MALE_SEXES = ("XY", "XXY", "XYY", "XXYY")
EUPLOID = ("XX", "XY")

# ---------------------------------------------------------------------------------------------
# labels
# ---------------------------------------------------------------------------------------------


def make_label(sex, event=None):
    """'XY', 'XY+T21' ..."""
    return sex if not event else "%s+%s" % (sex, event)


def split_label(label):
    """'XY+T21' -> ('XY', 'T21'); 'XX' -> ('XX', None); 'NA' -> (None, None)."""
    if not label or label == "NA":
        return None, None
    s, _, e = label.partition("+")
    return s, (e or None)


def label_sex(label):
    """'M' / 'F' / None (phenotypic sex = presence of a Y)."""
    s, _ = split_label(label)
    if s is None:
        return None
    return "M" if s in MALE_SEXES else "F"


def is_euploid(label):
    s, e = split_label(label)
    return s in EUPLOID and e is None


MARTHE_SEX = {"unaffectedfemale": "XX", "unaffectedmale": "XY", "klinefelter": "XXY",
              "Turner": "X0", "XXX": "XXX", "XXYY": "XXYY", "Jacobs": "XYY"}
MARTHE_EVENT = {"Down": "T21", "Edwards": "T18", "Patau": "T13", "arm_5p_loss": "del5p"}


def marthe_label(name):
    """marthe karyotype name -> label.  Autosomal conditions end in _m / _f (sex XY / XX);
    every cri_du_chat_* variant and the 5p arm loss map to del5p."""
    if name in MARTHE_SEX:
        return MARTHE_SEX[name]
    base, sex = name, None
    if name.endswith("_m"):
        base, sex = name[:-2], "XY"
    elif name.endswith("_f"):
        base, sex = name[:-2], "XX"
    if sex is None:                       # an unknown sex-chromosome condition of the config
        return name
    ev = "del5p" if base.startswith("cri_du_chat") else MARTHE_EVENT.get(base, base)
    return make_label(sex, ev)


# truth of the simKaryo simulations, from the source (BAM) name; {sex} is resolved from the data
SIM_TRUTH = [("criduchat", "XY+del5p"), ("Down", "{sex}+T21"), ("klinefelter", "XXY"),
             ("nonAffectedFemale", "XX"), ("nonAffectedMale", "XY"), ("Turner", "X0"),
             ("XYY", "XYY")]


def truth_from_name(name):
    """Truth label template of a simKaryo source name (None if unknown)."""
    base = os.path.basename(name)
    for key, lab in SIM_TRUTH:
        if base.startswith(key):
            return lab
    return None


# ---------------------------------------------------------------------------------------------
# seeds
# ---------------------------------------------------------------------------------------------


def seed_of(*parts):
    """Deterministic 63-bit seed from any JSON-able parts (dataset, case, N, rep ...)."""
    h = hashlib.sha256(json.dumps([str(p) for p in parts]).encode()).digest()
    return int.from_bytes(h[:8], "little") >> 1


# ---------------------------------------------------------------------------------------------
# source tables
# ---------------------------------------------------------------------------------------------

class Source(object):
    """A source read table (written by make_source.py): ``cols`` dict of equal-length arrays and
    ``meta`` (JSON).  Columns: canon (0..23 = 1..22,X,Y; 24 other), contig, pos (alignment
    start), chrom (bundle chromosome index, 255 if none), mapq, seq_len, length (marthe window
    length), ref_start, ref_len, minus, dup, qcfail, passes (marthe's verdict at MAPQ 30, before
    deduplication), bin, stratum, gc (NaN if unknown), name_hash, paired (FLAG 0x1; absent in
    old sources = single-end), gc_ext (optional: GC of the window +-150 bp)."""

    def __init__(self, path):
        self.path = path
        z = np.load(path, allow_pickle=False)
        self.cols = {k: z[k] for k in z.files}
        with open(meta_path(path)) as fh:
            self.meta = json.load(fh)
        self.name = self.meta["name"]
        self.n = int(self.cols["canon"].size)
        self._pool = None

    @property
    def pool(self):
        """Indices of the reads that can be drawn: mapped primary, not duplicate-flagged, not
        QC-fail (each method applies its own filters afterwards)."""
        if self._pool is None:
            self._pool = np.flatnonzero(~self.cols["dup"] & ~self.cols["qcfail"])
        return self._pool

    def half_pool(self, half):
        """Pool reads whose read-name hash has parity ``half`` (0 or 1; both mates of a pair
        share it): two disjoint halves of the pool."""
        p = self.pool
        return p[(self.cols["name_hash"][p].astype(np.int64) & 1) == int(half)]

    @property
    def paired(self):
        """(n,) bool: read of a paired-end template (FLAG 0x1).  Sources made before this column
        existed are single-end libraries (all simKaryo and the aDNA test data): all False."""
        if "paired" in self.cols:
            return self.cols["paired"]
        return np.zeros(self.n, dtype=bool)

    @property
    def contig_names(self):
        return [c for c, _ in self.meta["bam_contigs"]]

    @property
    def contig_lengths(self):
        return [int(l) for _, l in self.meta["bam_contigs"]]


_FEMALE_Y = []


def female_y_rates(path=None):
    """Y / total read fractions (ChASM counts: MAPQ >= 25, length >= 35) of the female shotgun
    libraries of ChASM_empirical.tsv (Y / X < 0.02): the empirical distribution of mismapped Y
    reads in real XX data (282 libraries; about half have no Y read, mean 2.8e-5)."""
    if not _FEMALE_Y or path:
        import csv
        cols = ["chr%d" % i for i in range(1, 23)] + ["X", "Y"]
        out = []
        with open(path or CHASM_EMPIRICAL) as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                if r["source"] != "shotgun":
                    continue
                c = np.array([float(r[k]) for k in cols])
                if c[23] < 0.02 * max(c[22], 1.0) and c.sum() > 0:
                    out.append(c[23] / c.sum())
        if path:
            return np.array(out)
        _FEMALE_Y.append(np.array(out))
    return _FEMALE_Y[0]


def meta_path(npz):
    return npz[:-4] + ".json" if npz.endswith(".npz") else npz + ".json"


def file_md5(path, block=1 << 22):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(block)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


_SPEC_VAR = re.compile(r"\$(\$)?\{([A-Za-z_][A-Za-z0-9_]*)\}")


def spec_env_defaults():
    """Defaults of the spec variables: MARTHE_WORK = <PROJECT>/work (PROJECT as above)."""
    return {"MARTHE_WORK": os.path.join(PROJECT, "work")}


def expand_spec_vars(text, env=None):
    """Substitute ${NAME} in the text of a spec with the environment variable NAME.

    Same rules as paper/benchmarks/render_spec.py: only the braced form ${NAME} is substituted
    (a bare $NAME is left as it is), $${ writes a literal ${, and every referenced variable must
    be set and non-empty (ValueError listing the missing names otherwise).  MARTHE_WORK
    defaults to <PROJECT>/work when it is unset (spec_env_defaults)."""
    env = dict(os.environ if env is None else env)
    for k, v in spec_env_defaults().items():
        if not env.get(k):
            env[k] = v
    missing = sorted({m.group(2) for m in _SPEC_VAR.finditer(text)
                      if not m.group(1) and not env.get(m.group(2))})
    if missing:
        raise ValueError("spec uses unset environment variable(s): %s" % ", ".join(missing))

    def sub(m):
        return "${%s}" % m.group(2) if m.group(1) else env[m.group(2)]
    return _SPEC_VAR.sub(sub, text)


def load_spec(path):
    """Benchmark spec from JSON or YAML; ${NAME} is expanded first (expand_spec_vars)."""
    with open(path) as fh:
        txt = fh.read()
    try:
        txt = expand_spec_vars(txt)
    except ValueError as e:
        raise ValueError("%s: %s" % (path, e))
    if path.endswith((".yaml", ".yml")):
        import yaml
        return yaml.safe_load(txt)
    return json.loads(txt)

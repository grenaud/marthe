#!/home/ctools/bin/python3
"""Re-score marthe draws offline under other karyotype / epsY prior policies.

    rescore.py [EVID ...] [-o OUTDIR] [--policies all|grid|gridX|default|NAME ...] [--show NAME ...]
               [--real SIDECAR ...] [--require-real DATASET ...] [--soft-truth LIB ...]
               [--compare BENCH_TSV] [--rows] [--incidences config|sidecar|CONFIG]
               [--incidence NAME=Q ...]

EVID: evidence sidecars (*.evid.npz of method marthe_evid, run_bench.py) or directories searched
recursively for them.  A sidecar holds, for every draw, the marginal log likelihood of every
karyotype split by epsY grid value, L[k, y] (model.infer evidence split: exact per block), the
log prior used, and every karyotype's prior class, incidence and harness label.  A policy is

* a karyotype prior: ``S<s>`` = config.recompute_priors(conds, "incidence", s) (sex-chromosome
  conditions at s x incidence x P0(sex); S1 = the config's priors) or ``equal``
  (recompute_priors "equal": every sex-chromosome karyotype 1/(2+n)); arm conditions follow as
  in the CLI;
* epsY prior weights: ``weq`` (equal: the default) or ``w<w1>,<w2>,...`` (normalised; 0 drops
  that epsY value),

named ``<prior>_<weights>``, e.g. ``S10_w1,1,1,0.1``; ``S1_weq`` is the reference D: the
LEGACY default of ``marthe.py call`` (until 2026-12-13; ``--x-aneuploidy-scale 1
--epsY-prior-noY 1,1,1,1`` now), which the pre-registered criterion compares against and which
the sidecars must be made with (method marthe_evid and evid_cli.py pin it).  The current CLI
default is CLI_DEFAULT_NAME = ``SX10_wnoY1,1,0.3,0``, the winner of that comparison.  The
X-aneuploidy family (``marthe.py call --x-aneuploidy-scale / --epsY-prior-noY``):

* prior ``SX<s>`` = config.recompute_priors(conds, "incidence", 1, x_scale=s): only the X
  aneuploidies (sex-chromosome conditions changing X and nothing else: klinefelter, Turner,
  XXX; not Jacobs or XXYY) at s x incidence x P0(sex), taken from the unaffected karyotype of
  their sex;
* weights ``wnoY<w1>,...``: per-karyotype epsY weights, ``w`` (normalised) for the karyotypes
  WITHOUT a Y chromosome (no Y copy in their dosage: unaffectedfemale, Turner, XXX, every _f
  condition), equal weights for those with a Y;

e.g. ``SX3_wnoY1,1,1,0``; ``SX1_wnoY1,1,1,1`` is D.  'Has a Y' and 'X aneuploidy' come from the
karyotypes' sex-chromosome copy numbers: stored in the sidecar by evid_cli.py (cond_X_lo/hi,
cond_Y_lo/hi, from the dosage matrix), else rebuilt from the karyotype config (marthe_args
--config, default data/homo_sapiens.cfg; whole-chromosome sex-chromosome regions only).  For
every draw the posterior is recomputed exactly as model.infer does (log prior + marginal,
normalised; MAP = argmax): every karyotype k with equal epsY weights keeps the inference's own
marginal_loglik[k], every other one gets logsumexp_y(L[k, y] + log w_{k,y}) (w normalised per
karyotype), over the full karyotype set (arm conditions included), and the MAP karyotype is
mapped to the harness label exactly as the marthe rows (methods.marthe_label_stats,
run_bench.finish_row).  Metrics per dataset x truth x N as report.py (accuracy, confident
fraction, confident accuracy; euploid false-positive rate: any / confident aneuploid call).

Pre-registered criterion for a candidate P against the reference D = the legacy default
(criterion.tsv, rescore.md):

* SAFETY (a): in every dataset x N cell, the number of euploid-truth (XX/XY) draws with an
  aneuploid MAP call under P <= that under D + 1;
* SAFETY (b): real libraries (--real sidecars of bench/evid_cli.py, e.g. one per build): every
  library with a truth label (evid_cli --truth) that D calls correctly (MAP harness label ==
  truth) is called correctly under P too; a library without truth whose D call is euploid
  must not get an aneuploid call.  Flips of the --soft-truth libraries (default Oase,
  prs012WGC: probably but not certainly XY) count as well but are listed separately.  'n/a'
  without --real; 'incomplete' when a dataset of --require-real is missing (main default:
  real_hs37d5 real_hg38 real_t2t real_ena_hs37d5);
* GAIN: the mean accuracy over aneuploid truths at N <= 1e5 (mean over the cells of a dataset,
  then over datasets) improves by >= 5 percentage points, and no (dataset, aneuploid truth, N)
  cell loses more than one correct draw.

Verdict: ``pass`` only when every clause was evaluated and passed; ``incomplete`` when SAFETY
(a), GAIN and the cell losses pass but SAFETY (b) was not (fully) evaluated (no --real, or a
--require-real dataset missing: not a pass, a policy must not be made the default on it);
``FAIL`` otherwise; ``reference`` for D itself (and policies identical to it).
Ranked by verdict (pass, incomplete, reference, FAIL), then by gain.

Without EVID (only --real): the real-library table only (real_safety.tsv / real_safety.md /
real_calls.tsv: every policy's flips against D with posteriors, and every call).

Incidences and the prior fix of 2026-12-15.  A policy's priors are rebuilt from per-karyotype
incidences (config.recompute_priors), and only the marginal likelihoods are taken from the
sidecar, so re-scoring follows the CURRENT prior code: since 2026-12-15 an M/F condition's
prior is incidence x P0(sex) (its incidence is per birth of its sex; before, it was the
incidence itself), whatever the sidecar's age.  The incidences come from ``--incidences``:
``config`` (default) = the karyotype config of the sidecar's run as it is NOW (--config of its
marthe_args, else data/homo_sapiens.cfg of this code; every sidecar karyotype but the arm
events must be in it with the same class and sex), so a changed config incidence (e.g. the
1q21.1 deletion, 4.6e-8 -> 2.9e-4 on 2026-12-15) is picked up; ``sidecar`` = the incidences
stored in the sidecar (cond_incidence: those of the run); or the path of another config.
``--incidence NAME=Q`` (repeatable) overrides one config condition (NAME without _m/_f for an
autosomal one).  Arm events keep the stored --arm-prior.  rescore.md lists the incidences that
differ from the stored ones.  The stored log prior (check_default_sidecar) is checked against
the S1 rebuild from the STORED incidences under either construction (stored_prior_construction:
'corrected', or 'pre-fix' for sidecars made before 2026-12-15); with pre-fix sidecars or changed
incidences the reference D no longer reproduces the inference's own calls (--compare then
reports differences, as expected).
"""
import argparse
import glob
import os
import re
import shlex
import sys

import numpy as np
from scipy.special import logsumexp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import methods as Me  # noqa: E402
import report as Rp  # noqa: E402
import run_bench as RB  # noqa: E402
from marthelib import config  # noqa: E402

# The reference policy D of the pre-registered comparison: the LEGACY default of marthe.py call
# (config incidences, equal epsY weights; 'marthe.py call --x-aneuploidy-scale 1 --epsY-prior-noY
# 1,1,1,1' now).  Sidecars must be made under it (check_default_sidecar).  Kept under its old name.
DEFAULT_NAME = LEGACY_NAME = "S1_weq"
# The current default of marthe.py call (the pre-registered winner, made the default on
# 2026-12-13): marthe.DEFAULT_X_ANEUPLOIDY_SCALE / DEFAULT_EPSY_PRIOR_NOY (a test checks that
# they agree).  Not the reference D.
CLI_DEFAULT_NAME = "SX10_wnoY1,1,0.3,0"
GRID_PRIORS = ["S1", "S3", "S10", "S30", "S100", "equal"]
GRID_WEIGHTS = ["weq", "w1,1,1,0.3", "w1,1,1,0.1", "w1,1,1,0", "w1,1,0.3,0.03"]
# X-aneuploidy family: X-aneuploidy prior scale x epsY weights of the karyotypes without a Y
GRID_X_PRIORS = ["SX1", "SX3", "SX10"]
GRID_X_WEIGHTS = ["wnoY1,1,1,1", "wnoY1,1,1,0.1", "wnoY1,1,1,0", "wnoY1,1,0.3,0"]
SOFT_TRUTH = ("Oase", "prs012WGC")
REQUIRED_REAL = ("real_hs37d5", "real_hg38", "real_t2t", "real_ena_hs37d5")
GAIN_MAX_N = 100000
GAIN_MIN = 0.05


# ---------------------------------------------------------------------------------------------
# policies
# ---------------------------------------------------------------------------------------------

def _parse_weights(text, name):
    w = np.array([float(x) for x in text.split(",")])
    if np.any(~np.isfinite(w)) or np.any(w < 0) or w.sum() <= 0:
        raise ValueError("policy %r: weights must be >= 0, not all 0" % name)
    return w


class Policy(object):
    """A karyotype prior (incidence x scale, incidence with the X aneuploidies x scale, or
    equal) and epsY weights: ``weights`` for every karyotype (None: equal) or ``weights_noY``
    for the karyotypes without a Y only (None: equal)."""

    def __init__(self, name):
        self.name = name
        try:
            pr, w = name.split("_", 1)
        except ValueError:
            raise ValueError("policy %r: expected <prior>_<weights>, e.g. S10_w1,1,1,0.1" % name)
        self.x_scale = 1.0
        if pr == "equal":
            self.prior, self.scale = "equal", 1.0
        elif pr.startswith("SX"):
            self.prior, self.scale, self.x_scale = "incidence", 1.0, float(pr[2:])
        elif pr.startswith("S"):
            self.prior, self.scale = "incidence", float(pr[1:])
        else:
            raise ValueError("policy %r: prior must be S<scale>, SX<scale> or equal" % name)
        config.check_sex_prior(self.prior, self.scale, self.x_scale)
        self.weights = self.weights_noY = None
        if w == "weq":
            pass
        elif w.startswith("wnoY"):
            wn = _parse_weights(w[4:], name)
            # equal weights = the default (the stored marginal is used)
            self.weights_noY = None if np.all(wn == wn[0]) else wn
        elif w.startswith("w"):
            self.weights = _parse_weights(w[1:], name)
        else:
            raise ValueError("policy %r: weights must be weq, w<w1>,<w2>,... or wnoY<w1>,..."
                             % name)

    @property
    def is_reference(self):
        """Identical to the reference D (the legacy CLI default: config incidences, equal epsY
        weights), not to the current CLI default (CLI_DEFAULT_NAME)."""
        return config.is_default_sex_prior(self.prior, self.scale, self.x_scale) and \
            self.weights is None and self.weights_noY is None

    is_default = is_reference          # old name (= the legacy default D)

    def __repr__(self):
        return "Policy(%s)" % self.name


def grid_policies():
    return [Policy("%s_%s" % (p, w)) for p in GRID_PRIORS for w in GRID_WEIGHTS]


def grid_x_policies():
    """The X-aneuploidy family: SX{1,3,10} x wnoY{1,1,1,1; 1,1,1,0.1; 1,1,1,0; 1,1,0.3,0}
    (12 policies, SX1_wnoY1,1,1,1 = D)."""
    return [Policy("%s_%s" % (p, w)) for p in GRID_X_PRIORS for w in GRID_X_WEIGHTS]


def policies_of(names):
    """Policies of --policies words: all (grid + gridX), grid, gridX, default, or names."""
    pols = []
    for p in names:
        if p == "all":
            pols += grid_policies() + grid_x_policies()
        elif p == "grid":
            pols += grid_policies()
        elif p == "gridX":
            pols += grid_x_policies()
        elif p == "default":
            pols.append(Policy(DEFAULT_NAME))
        else:
            pols.append(Policy(p))
    seen = []
    return [q for q in [Policy(DEFAULT_NAME)] + pols
            if not (q.name in seen or seen.append(q.name))]


# ---------------------------------------------------------------------------------------------
# sidecars
# ---------------------------------------------------------------------------------------------

def find_sidecars(paths):
    out = []
    for p in paths:
        if os.path.isdir(p):
            out += sorted(glob.glob(os.path.join(p, "**", "*.evid.npz"), recursive=True))
        else:
            out.append(p)
    return out


def _sidecar_config(ev):
    """The karyotype config of a sidecar's run: --config of its marthe_args, else the
    default data/homo_sapiens.cfg of this code."""
    args = shlex.split(str(ev.get("marthe_args", "")))
    for i, a in enumerate(args):
        if a == "--config" and i + 1 < len(args):
            return args[i + 1]
        if a.startswith("--config="):
            return a.split("=", 1)[1]
    return os.path.join(C.CODE, "data", "homo_sapiens.cfg")


def _copies_from_config(ev):
    """(X lo, X hi, Y lo, Y hi) copy numbers (K,) of a sidecar's karyotypes rebuilt from the
    karyotype config (sidecars without cond_X_lo ...: run_bench.py).  Unaffected karyotypes and
    autosomal / arm conditions: the unaffected copies of their sex; M/F conditions: those plus
    their whole-chromosome X / Y changes (a partial sex-chromosome region is an error: its copy
    range needs the build)."""
    path = _sidecar_config(ev)
    header, raws = config.read_config(path)
    sexes = header.get("sex", list(config.SEX_CHROMS))
    base = {}
    for s, key, dflt in (("F", "unaffectedfemale", ["X", "X"]), ("M", "unaffectedmale", ["X", "Y"])):
        chroms = header.get(key, (dflt, 0.5))[0]
        b = config._base_from_header(chroms, sexes)
        base[s] = {c: b.get(c, 0) for c in ("X", "Y")}
    sexc = {}
    for raw in raws:
        if raw.cls not in ("M", "F"):
            continue
        cop = dict(base[raw.cls])
        for region, delta in raw.regions:
            ch = config._canon_chrom(region)
            if ch not in ("X", "Y"):
                raise ValueError("%s: condition %s: sex-chromosome region %r is not a whole X or "
                                 "Y; re-scoring by Y / X-aneuploidy needs a sidecar with "
                                 "cond_X_lo ... (evid_cli.py)" % (path, raw.name, region))
            cop[ch] += delta
        sexc[raw.name] = (raw.incidence, raw.cls, cop)
    out = np.zeros((4, ev["cond_name"].size), dtype=np.int64)
    for i, name in enumerate(ev["cond_name"]):
        name, sex = str(name), str(ev["cond_sex"][i])
        cop = base[sex]
        if str(ev["cond_role"][i]) == "sexchrom":
            if name not in sexc or sexc[name][1] != sex:
                raise ValueError("sidecar karyotype %s is not the sex-chromosome condition of "
                                 "config %s" % (name, path))
            cop = sexc[name][2]
        out[:, i] = (cop["X"], cop["X"], cop["Y"], cop["Y"])
    return out


_SEX_CACHE = {}


def sex_info(ev):
    """dict(has_y (K,) bool, x_aneu (K,) bool, copies (4, K): X lo, X hi, Y lo, Y hi,
    source 'sidecar' | 'config') of a sidecar's karyotypes.  has_y: at least one Y copy; x_aneu:
    a sex-chromosome condition whose X copies differ from the unaffected karyotype of its sex
    and whose Y copies do not (config.is_x_aneuploidy)."""
    key = (tuple(ev["cond_name"]), str(ev.get("marthe_args", "")),
           tuple(tuple(np.asarray(ev[k]).tolist()) for k in
                 ("cond_X_lo", "cond_X_hi", "cond_Y_lo", "cond_Y_hi") if k in ev))
    if key in _SEX_CACHE:
        return _SEX_CACHE[key]
    if "cond_X_lo" in ev:
        cop = np.array([ev["cond_X_lo"], ev["cond_X_hi"], ev["cond_Y_lo"], ev["cond_Y_hi"]],
                       dtype=np.int64)
        src = "sidecar"
    else:
        cop = _copies_from_config(ev)
        src = "config"
    unaff = np.asarray(ev["cond_unaffected"]).astype(bool)
    sex = np.asarray(ev["cond_sex"]).astype(str)
    ref = {s: cop[:, np.flatnonzero(unaff & (sex == s))[0]] for s in "FM"}
    role = np.asarray(ev["cond_role"]).astype(str)
    x_aneu = np.array([role[k] == "sexchrom" and
                       tuple(cop[:2, k]) != tuple(ref[sex[k]][:2]) and
                       tuple(cop[2:, k]) == tuple(ref[sex[k]][2:]) for k in range(sex.size)])
    out = dict(has_y=cop[3] > 0, x_aneu=x_aneu, copies=cop, source=src)
    _SEX_CACHE[key] = out
    return out


def conditions_of(ev, incidences=None):
    """config.Condition objects of a sidecar's karyotypes, for config.recompute_priors; their
    prior classes are checked against the stored ones.  Sex-chromosome conditions carry
    placeholder whole-chromosome changes of X / Y (from sex_info; the coordinates are not
    used) so that config.is_x_aneuploidy works on them; the others none.  ``incidences`` (K,):
    the incidences to use (default: the stored cond_incidence)."""
    conds = []
    info = None
    inc_all = np.asarray(ev["cond_incidence"] if incidences is None else incidences, dtype=float)
    for i, name in enumerate(ev["cond_name"]):
        cls = str(ev["cond_cls"][i]) or None
        inc = float(inc_all[i])
        changes = []
        if cls in ("M", "F"):
            info = info or sex_info(ev)
            cop = info["copies"][:, i]
            unaff = np.flatnonzero(np.asarray(ev["cond_unaffected"]).astype(bool) &
                                   (np.asarray(ev["cond_sex"]).astype(str) == cls))[0]
            ref = info["copies"][:, unaff]
            for j, ch in ((0, "X"), (2, "Y")):
                if tuple(cop[j:j + 2]) != tuple(ref[j:j + 2]):
                    d = int(cop[j + 1] - ref[j + 1]) or int(cop[j] - ref[j])
                    changes.append((ch, 0, 1, d))
        conds.append(config.Condition(str(name), str(ev["cond_sex"][i]), 0.0, changes,
                                      bool(ev["cond_unaffected"][i]), str(ev["cond_kind"][i]),
                                      cls=cls, incidence=None if np.isnan(inc) else inc))
    roles = [config.condition_role(c) for c in conds]
    if roles != [str(r) for r in ev["cond_role"]]:
        raise ValueError("sidecar karyotype classes do not match their roles")
    return conds


# Incidences of the policy priors (module docstring; main: --incidences / --incidence):
# source 'config' (the karyotype config of the sidecar's run as it is now), 'sidecar' (the
# stored cond_incidence) or a config path; override {config condition name: incidence}.
INCIDENCES = {"source": "config", "override": {}}
_PRIOR_CACHE = {}
_CFG_CACHE = {}


def set_incidences(source="config", override=None):
    """Set the incidence source of the policy priors: 'config' (default), 'sidecar' or a config
    path, and per-condition overrides {name: incidence} (autosomal: name without _m/_f)."""
    if source not in ("config", "sidecar") and not os.path.exists(source):
        raise ValueError("--incidences %r: not 'config', 'sidecar' or an existing config" % source)
    for k, q in dict(override or {}).items():
        if not (np.isfinite(q) and 0.0 <= q <= 1.0):
            raise ValueError("--incidence %s=%r: not a probability" % (k, q))
    INCIDENCES.update(source=source, override=dict(override or {}))
    _PRIOR_CACHE.clear()


def _config_table(path):
    """{karyotype name: (class '' / a / M / F, sex, incidence)} of a karyotype config as
    parse_config names them: unaffectedfemale / unaffectedmale at the header's sex fractions,
    an autosomal condition as <name>_m and <name>_f."""
    key = (path, os.path.getmtime(path))
    if key not in _CFG_CACHE:
        header, raws = config.read_config(path)
        h = dict(header)
        h.setdefault("unaffectedfemale", (["X", "X"], 0.5))
        h.setdefault("unaffectedmale", (["X", "Y"], 0.5))
        frac = config._sex_fractions(h)
        t = {"unaffectedfemale": ("", "F", frac["F"]), "unaffectedmale": ("", "M", frac["M"])}
        for r in raws:
            if r.cls == "a":
                t[r.name + "_m"] = ("a", "M", r.incidence)
                t[r.name + "_f"] = ("a", "F", r.incidence)
            else:
                t[r.name] = (r.cls, r.cls, r.incidence)
        _CFG_CACHE[key] = t
    return _CFG_CACHE[key]


def incidences_of(ev):
    """(K,) incidences of a sidecar's karyotypes for the policy priors (INCIDENCES): the stored
    ones (source 'sidecar'), or those of the config (source 'config': the run's config as it is
    now; or a config path) for every karyotype but the arm events, which keep the stored
    --arm-prior; then the overrides.  ValueError if a karyotype is not in the config with the
    same class and sex, or an override names no karyotype."""
    stored = np.asarray(ev["cond_incidence"], dtype=float)
    src, ov = INCIDENCES["source"], INCIDENCES["override"]
    if src == "sidecar" and not ov:
        return stored
    names = [str(n) for n in ev["cond_name"]]
    kind = np.asarray(ev["cond_kind"]).astype(str)
    cls = np.asarray(ev["cond_cls"]).astype(str)
    sex = np.asarray(ev["cond_sex"]).astype(str)
    out = stored.copy()
    if src != "sidecar":
        path = _sidecar_config(ev) if src == "config" else src
        table = _config_table(path)
        for i, n in enumerate(names):
            if kind[i] == "arm":
                continue
            t = table.get(n)
            if t is None or t[0] != cls[i] or t[1] != sex[i]:
                raise ValueError("sidecar karyotype %s (class %r, sex %s) is not in config %s; "
                                 "re-score with --incidences sidecar or the run's config"
                                 % (n, cls[i], sex[i], path))
            out[i] = t[2]
    for name, q in ov.items():
        idx = [i for i, n in enumerate(names) if kind[i] != "arm" and
               (n == name or (cls[i] == "a" and n in (name + "_m", name + "_f")))]
        if not idx:
            raise ValueError("--incidence %s: no such karyotype in the sidecar" % name)
        out[idx] = q
    return out


def incidence_changes(evs):
    """Sorted (karyotype, stored incidence, incidence used) of every karyotype of the sidecars
    whose incidence for the policy priors differs from the stored one."""
    ch = set()
    for ev in evs:
        new = incidences_of(ev)
        old = np.asarray(ev["cond_incidence"], dtype=float)
        for i in np.flatnonzero(~((new == old) | (np.isnan(new) & np.isnan(old)))):
            ch.add((str(ev["cond_name"][i]), float(old[i]), float(new[i])))
    return sorted(ch)


def _log_prior(ev, prior, scale, x_scale, inc, per_sex=True):
    key = (tuple(ev["cond_name"]), tuple(inc), prior, scale, x_scale, per_sex)
    if key not in _PRIOR_CACHE:
        conds = conditions_of(ev, inc)
        if x_scale == 1.0:
            conds = config.recompute_priors(conds, prior, scale, per_sex=per_sex)
        else:
            conds = config.recompute_priors(conds, prior, scale, x_scale, per_sex=per_sex)
        _PRIOR_CACHE[key] = config.log_priors(conds)
    return _PRIOR_CACHE[key]


def policy_log_prior(ev, pol):
    """Log prior vector (K,) of a policy for a sidecar's karyotypes (as Setup.log_prior of the
    current code), from the incidences of incidences_of (INCIDENCES)."""
    xs = getattr(pol, "x_scale", 1.0)
    if xs != 1.0 and np.all(sex_info(ev)["copies"][1] < 0):
        raise ValueError("policy %s: the sidecar's karyotypes have no chromosome-X bins, so "
                         "the X aneuploidies cannot be found" % pol.name)
    return _log_prior(ev, pol.prior, pol.scale, xs, incidences_of(ev))


def stored_prior_construction(ev):
    """How the stored log prior of a sidecar's draws (inferred under D) was built from its
    stored incidences: 'corrected' (the current code: M/F conditions at incidence x P0(sex)),
    'pre-fix' (before 2026-12-15: M/F conditions at their incidence; config.recompute_priors
    per_sex=False), or None (no draw with evidence).  ValueError if neither reproduces it bit
    for bit."""
    ok = np.flatnonzero(np.asarray(ev["status"]) == "ok")
    if ok.size == 0:
        return None
    inc = np.asarray(ev["cond_incidence"], dtype=float)
    worst = 0.0
    for name, per_sex in (("corrected", True), ("pre-fix", False)):
        lp = _log_prior(ev, "incidence", 1.0, 1.0, inc, per_sex)
        if all(np.array_equal(lp, ev["log_prior"][i]) for i in ok):
            return name
        worst = max(worst, max(float(np.nanmax(np.abs(lp - ev["log_prior"][i]))) for i in ok))
    raise ValueError(
        "sidecar: its log prior is not the default (config) prior of its stored incidences, "
        "corrected or pre-fix (max diff %g); re-scoring needs sidecars made with the legacy "
        "default policy D, %s (marthe args: %r)"
        % (worst, _LEGACY_HINT, str(ev.get("marthe_args", ""))))


def _reweighted(L, weights):
    """logsumexp_y(L[k, y] + log w_y) (w normalised; 0 drops a value) of rows L (n, Y)."""
    w = np.asarray(weights, dtype=float)
    if w.size != L.shape[1]:
        raise ValueError("%d epsY weights for a grid of %d values" % (w.size, L.shape[1]))
    with np.errstate(divide="ignore", invalid="ignore"):
        lw = np.log(w / w.sum())
        terms = np.where(w[None, :] > 0, L + lw[None, :], -np.inf)
    if np.any(np.isnan(terms)):
        raise ValueError("epsY value without evidence (NaN) given a positive weight")
    return logsumexp(terms, axis=1)


def marginal(ev, i, weights):
    """Marginal log likelihood (K,) of draw i under epsY weights (None: the inference's own,
    i.e. the default equal weights)."""
    if weights is None:
        return ev["marginal_loglik"][i]
    return _reweighted(ev["L_epsY"][i], weights)


def policy_marginal(ev, i, pol):
    """Marginal log likelihood (K,) of draw i under a policy's epsY weights: ``weights`` for
    every karyotype (marginal), or ``weights_noY`` for the karyotypes without a Y (sex_info)
    and the inference's own marginal for the others."""
    wn = getattr(pol, "weights_noY", None)
    if wn is None:
        return marginal(ev, i, pol.weights)
    m = np.array(marginal(ev, i, pol.weights), dtype=float, copy=True)
    info = sex_info(ev)
    if np.all(info["copies"][3] < 0):
        raise ValueError("policy %s: the sidecar's karyotypes have no chromosome-Y bins, so "
                         "those without a Y cannot be told apart" % pol.name)
    noY = ~info["has_y"]
    m[noY] = _reweighted(ev["L_epsY"][i][noY], wn)
    return m


def posterior(log_prior, marg):
    """(log_post, post, map index) exactly as model.infer."""
    log_post = log_prior + marg
    log_post = log_post - logsumexp(log_post)
    post = np.exp(log_post)
    return log_post, post, int(np.argmax(log_post))


def check_default_sidecar(ev):
    """ValueError unless the draws of a sidecar were inferred under the reference policy D (the
    legacy CLI default, not the current one; method marthe_evid and evid_cli.py pin it): the
    stored log prior is the config's (the S1 rebuild from the stored incidences, bit for bit,
    under the corrected or the pre-fix construction: stored_prior_construction; the policy
    priors of the re-scoring are always the corrected ones) and the epsY weights are
    equal with evidence at every epsY value.  Re-scoring needs both: ``weq`` uses the stored
    marginal_loglik (which carries the run's own epsY weights) and other weights need L_epsY at
    every grid value (an --epsY-prior run leaves NaN where its weight is 0).  Sidecars made
    with --sex-prior / --sex-aneuploidy-scale / --epsY-prior call options are rejected."""
    ok = np.flatnonzero(np.asarray(ev["status"]) == "ok")
    if ok.size == 0:
        return
    args = str(ev.get("marthe_args", ""))
    stored_prior_construction(ev)
    Y = ev["epsY_lp"].shape[1]
    eq = np.log(np.ones(Y) / Y)
    if not all(np.array_equal(ev["epsY_lp"][i], eq) for i in ok) or \
            np.any(np.isnan(ev["L_epsY"][ok])):
        raise ValueError("sidecar draws were not inferred with equal epsY weights (or lack "
                         "evidence at some epsY value); re-scoring needs sidecars made with the "
                         "legacy default policy D, %s (marthe args: %r)" % (_LEGACY_HINT, args))


_LEGACY_HINT = ("marthe.py call --x-aneuploidy-scale 1 --epsY-prior-noY 1,1,1,1 (method "
                "marthe_evid / evid_cli.py)")


def rescore_sidecar(ev, pol, method=None):
    """Bench-like rows (run_bench.finish_row) of every draw of a sidecar under ``pol``
    (check_default_sidecar first)."""
    check_default_sidecar(ev)
    method = method or "marthe@" + pol.name
    labels = np.asarray(ev["cond_label"]).astype(str)
    lp = None
    rows = []
    for i in range(ev["status"].size):
        base = dict(dataset=str(ev["dataset"][i]), source=str(ev["source"][i]),
                    transform=str(ev["transform"][i]), gc=str(ev["gc"][i]),
                    case=str(ev["case"][i]), truth=str(ev["truth"][i]), N=int(ev["N"][i]),
                    rep=int(ev["rep"][i]), seed=int(ev["seed"][i]),
                    n_pool=None if int(ev["n_pool"][i]) < 0 else int(ev["n_pool"][i]))
        truth = base["truth"] if base["truth"] not in ("", "NA") else None
        st = str(ev["status"][i])
        if st != "ok":
            res = Me._row(method, "NA", st, False, n_used=0, flags=[st])
        else:
            if lp is None:
                lp = policy_log_prior(ev, pol)
            _, post, k = posterior(lp, policy_marginal(ev, i, pol))
            lab, p_lab, p_truth = Me.marthe_label_stats(post, k, labels, truth)
            res = Me._row(method, lab, str(ev["cond_name"][k]), p_lab >= Me.MARTHE_CONF, p_lab,
                          p_truth, int(round(float(ev["N_used"][i]))))
        rows.append(RB.finish_row(base, res, base["truth"]))
    return rows


def rescore(evs, policies):
    """Rows of every draw of every sidecar under every policy."""
    rows = []
    for pol in policies:
        for ev in evs:
            rows += rescore_sidecar(ev, pol)
    return rows


def frame(rows):
    import pandas as pd
    d = pd.DataFrame(rows)
    d["flags"] = d["flags"].astype(str)
    d["call"] = d["call"].astype(str)
    d["n_pool"] = d["n_pool"].astype(float)
    return Rp.derive(d)


# ---------------------------------------------------------------------------------------------
# criterion
# ---------------------------------------------------------------------------------------------

def _counts(d):
    """Per (dataset, N) euploid false positives and per (dataset, truth, N) correct draws and
    accuracy, without insufficient pools."""
    ok = d[~d["insufficient"]]
    fp = ok[ok["euploid_truth"]].groupby(["dataset", "N"])["aneuploid_call"].sum()
    an = ok[~ok["euploid_truth"]]
    corr = an.groupby(["dataset", "truth", "N"])["correct"].agg(["sum", "mean"])
    return fp, corr


def library_id(source):
    """Library name of a real sample (counts file sample names carry suffixes:
    'Oase.hg19.flt...' -> 'Oase', 'cth842_all.merged...' -> 'cth842')."""
    return re.split(r"[._-]", str(source))[0]


_REAL_ROWS = {}


def _real_rows(ev, pol):
    """rescore_sidecar(ev, pol), memoised (the sidecar is kept with the rows, so its id is not
    reused while cached)."""
    key = (id(ev), pol.name)
    hit = _REAL_ROWS.get(key)
    if hit is None or hit[0] is not ev:
        hit = _REAL_ROWS[key] = (ev, rescore_sidecar(ev, pol))
    return hit[1]


def real_flips(real_evs, pol, dpol, soft=SOFT_TRUTH):
    """Real libraries whose call gets worse under ``pol`` than under ``dpol``: with a truth
    label, D correct (MAP harness label == truth) and P not; without one, D euploid and P
    aneuploid.  One dict per flip: dataset, library, source, truth, soft (library in
    ``soft``), the D and P calls (harness label, karyotype, posterior of the label) and P's
    posterior of the truth."""
    out = []
    for ev in real_evs:
        for a, b in zip(_real_rows(ev, dpol), _real_rows(ev, pol)):
            truth = a["truth"] if a["truth"] not in ("", "NA") else None
            if truth is not None:
                bad = bool(a["correct"]) and not bool(b["correct"])
            else:
                bad = C.is_euploid(a["call"]) and b["call"] != "NA" and not C.is_euploid(b["call"])
            if bad:
                lib = library_id(a["source"])
                out.append(dict(policy=pol.name, dataset=a["dataset"], library=lib,
                                source=a["source"], truth=a["truth"], soft=lib in soft,
                                default_call=a["call"], default_karyotype=a["raw_call"],
                                default_posterior=float(a["posterior_of_call"]),
                                call=b["call"], karyotype=b["raw_call"],
                                posterior=float(b["posterior_of_call"]),
                                posterior_truth=float(b["posterior_truth"])))
    return out


def _flip_text(f):
    return "%s@%s:%s->%s(%s %.3g; D %.3g)" % (f["library"], f["dataset"], f["default_call"],
                                             f["call"], f["karyotype"], f["posterior"],
                                             f["default_posterior"])


def real_safety(real_evs, pol, dpol, soft=SOFT_TRUTH):
    """SAFETY (b) hook: real libraries (sidecars of evid_cli.py).  Returns (status, detail):
    'n/a' without real libraries, else 'pass' / 'FAIL' (real_flips: a library D calls
    correctly is called wrongly by ``pol``; soft-truth flips count, listed after 'soft:')."""
    if not real_evs:
        return "n/a", ""
    fl = real_flips(real_evs, pol, dpol, soft)
    hard = [_flip_text(f) for f in fl if not f["soft"]]
    sft = [_flip_text(f) for f in fl if f["soft"]]
    detail = ",".join(hard) + ((" soft:" + ",".join(sft)) if sft else "")
    return ("FAIL" if fl else "pass"), detail.strip()


def real_datasets(real_evs):
    return sorted({str(x) for ev in real_evs for x in np.asarray(ev["dataset"])})


def criterion(d, policies, default=DEFAULT_NAME, real_evs=(), gain_max_n=GAIN_MAX_N,
              gain_min=GAIN_MIN, real_required=()):
    """Rows of the pre-registered criterion of every policy against ``default``, ranked.
    ``real_required``: datasets the real sidecars must cover, else SAFETY (b) is
    'incomplete' (unless it already fails)."""
    m0 = "marthe@" + default
    fp0, c0 = _counts(d[d["method"] == m0])
    dpol = Policy(default)

    def gain_acc(c):
        x = c.reset_index()
        x = x[x["N"] <= gain_max_n]
        return x.groupby("dataset")["mean"].mean().mean()
    acc0 = gain_acc(c0)
    missing = [x for x in real_required if x not in real_datasets(real_evs)] \
        if real_required and real_evs else list(real_required)
    out = []
    for pol in policies:
        m = "marthe@" + pol.name
        fp, c = _counts(d[d["method"] == m])
        dfp = (fp - fp0.reindex(fp.index).fillna(0)).astype(int)
        worst_fp = dfp.idxmax() if len(dfp) else None
        safe_a = bool((dfp <= 1).all())
        acc = gain_acc(c)
        lost = (c0["sum"].reindex(c.index) - c["sum"])
        worst_loss = lost.idxmax() if len(lost) else None
        no_big_loss = bool((lost <= 1).all())
        gain = acc - acc0
        sb, sb_detail = real_safety(real_evs, pol, dpol)
        if sb == "pass" and missing:
            sb, sb_detail = "incomplete", "missing: " + ",".join(missing)
        evaluated_ok = safe_a and gain >= gain_min - 1e-12 and no_big_loss
        # pass only when every clause was evaluated and passed; SAFETY (b) not evaluated
        # (no --real sidecars, or a required build missing) gives 'incomplete', never a pass
        verdict = ("reference" if pol.name == default or pol.is_reference else
                   "FAIL" if not evaluated_ok or sb == "FAIL" else
                   "pass" if sb == "pass" else "incomplete")
        out.append(dict(
            policy=pol.name, default=pol.name == default, verdict=verdict,
            pass_all=verdict == "pass",
            safety_a=safe_a, max_extra_fp=int(dfp.max()) if len(dfp) else 0,
            worst_fp_cell="%s/N=%d" % worst_fp if worst_fp is not None else "",
            safety_b=sb, safety_b_detail=sb_detail,
            gain_pp=100 * gain, acc_aneu_leN=100 * acc, gain_ok=bool(gain >= gain_min - 1e-12),
            cell_loss_ok=no_big_loss, max_cell_loss=int(lost.max()) if len(lost) else 0,
            worst_loss_cell="%s/%s/N=%d" % worst_loss if worst_loss is not None else "",
            fp_total=int(fp.sum()), fp_total_default=int(fp0.sum())))
    order = {"pass": 0, "incomplete": 1, "reference": 2, "FAIL": 3}
    out.sort(key=lambda r: (order[r["verdict"]], -r["gain_pp"], r["fp_total"]))
    for i, r in enumerate(out):
        r["rank"] = i + 1
    return out


CRIT_COLS = ["rank", "policy", "verdict", "pass_all", "safety_a", "max_extra_fp", "worst_fp_cell",
             "safety_b", "gain_ok", "gain_pp", "acc_aneu_leN", "cell_loss_ok", "max_cell_loss",
             "worst_loss_cell", "fp_total", "fp_total_default", "safety_b_detail"]


# ---------------------------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------------------------

def _cell(r):
    if r is None or r["n"] == 0:
        return "n/a"
    return "%s%s (%s/%s)" % ("~" if r["dependent"] else "", Rp._pct(r["acc"]), Rp._pct(r["conf"]),
                             Rp._pct(r["conf_acc"]))


def summary_tables(mt, show):
    """Markdown tables in the layout of report.py's summary.md, one row per truth x policy."""
    out = []
    mt = mt[mt["method"].isin(["marthe@" + s for s in show])]
    order = {"marthe@" + s: i for i, s in enumerate(show)}
    for ds in sorted(mt["dataset"].unique()):
        x = mt[mt["dataset"] == ds]
        Ns = sorted(x["N"].unique())
        out += ["", "## Dataset `%s`" % ds, "",
                "| truth | policy | " + " | ".join("N=%d" % n for n in Ns) + " |",
                "|---|---|" + "---|" * len(Ns)]
        for t in sorted(x["truth"].unique(), key=lambda t: (not C.is_euploid(t), t)):
            for m in sorted(x["method"].unique(), key=lambda m: order.get(m, 99)):
                s = x[(x["truth"] == t) & (x["method"] == m)].set_index("N")
                cells = [_cell(s.loc[n]) if n in s.index else "n/a" for n in Ns]
                out.append("| %s | %s | %s |" % (t, m[len("marthe@"):], " | ".join(cells)))
        eu = x[x["truth"].map(C.is_euploid)]
        if len(eu):
            out += ["", "Euploid false-positive rate (any aneuploid call; confident aneuploid "
                    "call), %:", "", "| truth | policy | " + " | ".join("N=%d" % n for n in Ns)
                    + " |", "|---|---|" + "---|" * len(Ns)]
            for t in sorted(eu["truth"].unique()):
                for m in sorted(eu["method"].unique(), key=lambda m: order.get(m, 99)):
                    s = eu[(eu["truth"] == t) & (eu["method"] == m)].set_index("N")
                    cells = ["%s; %s" % (Rp._pct(s.loc[n, "fpr"]), Rp._pct(s.loc[n, "conf_fpr"]))
                             if n in s.index else "n/a" for n in Ns]
                    out.append("| %s | %s | %s |" % (t, m[len("marthe@"):], " | ".join(cells)))
    return out


def _fmt_crit(r):
    def yn(b):
        return "pass" if b else "FAIL"
    return "| %d | %s%s | %s | %s (+%d at %s) | %s | %s (%+.1f pp; %.1f %%) | %s (max -%d at %s) |" % (
        r["rank"], r["policy"], " (D, legacy default)" if r["default"] else
        (" (current CLI default)" if r["policy"] == CLI_DEFAULT_NAME else ""), r["verdict"],
        yn(r["safety_a"]), r["max_extra_fp"], r["worst_fp_cell"] or "-", r["safety_b"],
        yn(r["gain_ok"]), r["gain_pp"], r["acc_aneu_leN"], yn(r["cell_loss_ok"]),
        max(r["max_cell_loss"], 0), r["worst_loss_cell"] or "-")


def compare_method(bench_tsv):
    """Method of a bench.tsv whose rows were made under D: marthe_evid when present (pinned to
    the legacy prior), else marthe (D only for runs made before the default change)."""
    have = {r["method"] for r in RB.read_rows(bench_tsv)}
    return "marthe_evid" if "marthe_evid" in have else "marthe"


def compare_bench(d_default, bench_tsv, method="marthe"):
    """Compare the reference policy D's rows with the ``method`` rows of a bench.tsv on the same
    draws (dataset, case, N, rep): call, posterior_of_call, posterior_truth as written by
    run_bench.py (%.6g).  Those rows must have been made under D (the legacy default prior):
    marthe_evid rows, or marthe rows of runs made before the default change -- marthe rows of
    a later run use the current CLI default (CLI_DEFAULT_NAME) and differ.  Returns (n
    compared, list of mismatches)."""
    ref = {}
    for r in RB.read_rows(bench_tsv):
        if r["method"] == method:
            ref[(r["dataset"], r["case"], int(r["N"]), int(r["rep"]))] = r
    n, bad = 0, []
    for _, r in d_default.iterrows():
        key = (r["dataset"], r["case"], int(r["N"]), int(r["rep"]))
        b = ref.get(key)
        if b is None:
            continue
        n += 1
        mine = (r["call"], RB._fmt(float(r["posterior_of_call"])),
                RB._fmt(float(r["posterior_truth"])))
        theirs = (b["call"], b["posterior_of_call"], b["posterior_truth"])
        if mine != theirs:
            bad.append((key, mine, theirs))
    return n, bad


REAL_FLIP_COLS = ["policy", "dataset", "library", "source", "truth", "soft", "default_call",
                  "default_karyotype", "default_posterior", "call", "karyotype", "posterior",
                  "posterior_truth"]
REAL_CALL_COLS = ["policy", "dataset", "library", "source", "truth", "soft", "call", "raw_call",
                  "correct", "posterior_of_call", "posterior_truth", "N"]


def write_real_tables(out, real, pols, paths, required=(), prov=()):
    """real_safety.tsv (every flip of every policy against D), real_calls.tsv (every real
    library's call under every policy) and real_safety.md (per policy: number of flips, hard /
    soft, with the libraries, builds and posteriors; D's own wrong calls).  Returns the md
    lines."""
    dpol = Policy(LEGACY_NAME)
    flips, calls = [], []
    for pol in pols:
        flips += real_flips(real, pol, dpol, SOFT_TRUTH)
        for ev in real:
            for r in _real_rows(ev, pol):
                lib = library_id(r["source"])
                calls.append(dict(policy=pol.name, dataset=r["dataset"], library=lib,
                                  source=r["source"], truth=r["truth"], soft=lib in SOFT_TRUTH,
                                  call=r["call"], raw_call=r["raw_call"], correct=r["correct"],
                                  posterior_of_call=r["posterior_of_call"],
                                  posterior_truth=r["posterior_truth"], N=r["N"]))
    RB.write_rows(os.path.join(out, "real_safety.tsv"), flips, REAL_FLIP_COLS)
    RB.write_rows(os.path.join(out, "real_calls.tsv"), calls, REAL_CALL_COLS)
    have = real_datasets(real)
    miss = [x for x in required if x not in have]
    n_lib = sum(int(np.asarray(ev["status"]).size) for ev in real)
    d_wrong = [c for c in calls if c["policy"] == DEFAULT_NAME and c["truth"] not in ("", "NA")
               and not c["correct"]]
    md = ["# Real-library SAFETY (b)", ""] + list(prov) + [
          "%d real sidecars (%s), %d libraries; truth = evid_cli --truth labels; soft truth: %s. "
          "A flip: D calls the library correctly (MAP harness label == truth), P does not "
          "(without truth: D euploid, P aneuploid). Flip format: library@dataset: D call -> P "
          "call (P karyotype, P posterior of its call; D posterior of its call)."
          % (len(real), ", ".join(have), n_lib, ", ".join(SOFT_TRUTH) or "-"), ""]
    if miss:
        md += ["**Required real datasets missing: %s (SAFETY (b) incomplete).**" % ", ".join(miss),
               ""]
    md += ["D's own wrong calls (no constraint on P): %s" % (
        ", ".join("%s@%s: truth %s, D %s (%s %.3g)" % (c["library"], c["dataset"], c["truth"],
                                                      c["call"], c["raw_call"],
                                                      c["posterior_of_call"]) for c in d_wrong)
        or "none"), "",
           "| policy | SAFETY (b) | flips (hard) | flips (soft) | hard flips | soft flips |",
           "|---|---|---|---|---|---|"]
    for pol in pols:
        fl = [f for f in flips if f["policy"] == pol.name]
        hard = [f for f in fl if not f["soft"]]
        sft = [f for f in fl if f["soft"]]
        st = "reference" if pol.is_reference else ("FAIL" if fl else ("incomplete" if miss
                                                                    else "pass"))
        md.append("| %s | %s | %d | %d | %s | %s |" % (
            pol.name, st, len(hard), len(sft), "; ".join(_flip_text(f) for f in hard) or "-",
            "; ".join(_flip_text(f) for f in sft) or "-"))
    md += ["", "Sidecars: " + ", ".join(paths)]
    with open(os.path.join(out, "real_safety.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")
    return md


def _prior_changed(evs):
    """True if the re-scoring's D prior differs from the stored one of some sidecar (pre-fix
    sidecars or changed incidences)."""
    return any(stored_prior_construction(ev) == "pre-fix" for ev in evs) or \
        bool(incidence_changes(evs))


def provenance_lines(evs, source, override):
    """rescore.md lines: incidence source, incidences that differ from the stored ones, and
    the construction of the sidecars' stored priors."""
    ch = incidence_changes(evs)
    cons = {}
    for ev in evs:
        c = stored_prior_construction(ev)
        if c:
            cons[c] = cons.get(c, 0) + 1
    out = ["Priors: current code (M/F conditions at incidence x P0(sex)); incidences from %s%s."
           % ({"config": "the config of each sidecar's run as it is now",
               "sidecar": "the sidecars"}.get(source, "config %s" % source),
              (", overridden: " + ", ".join("%s=%g" % kv for kv in sorted(override.items())))
              if override else ""),
           "Incidences differing from the stored ones: %s." % (
               ", ".join("%s %g -> %g" % c for c in ch) if ch else "none"),
           "Stored (inference) priors of the sidecars: %s." % (
               ", ".join("%d %s" % (n, c) for c, n in sorted(cons.items())) or "-"), ""]
    if cons.get("pre-fix") or ch:
        out[-1:] = ["**The reference D re-scored here is not the prior the draws were inferred "
                    "under (pre-fix sidecars or changed incidences): its calls can differ from "
                    "the stored marthe_evid rows.**", ""]
    return out


def main(argv=None):
    global SOFT_TRUTH
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("evid", nargs="*", help="*.evid.npz sidecars or directories holding them "
                    "(none: only the real-library table of --real)")
    ap.add_argument("-o", "--out", default=None,
                    help="output directory (default: <first EVID dir>/rescore)")
    ap.add_argument("--policies", nargs="+", default=["all"],
                    help="policies: 'all' (default: grid + gridX), 'grid' (S1,S3,S10,S30,S100,"
                    "equal x weq, w1,1,1,0.3, w1,1,1,0.1, w1,1,1,0, w1,1,0.3,0.03), 'gridX' "
                    "(SX1,SX3,SX10 x wnoY1,1,1,1, wnoY1,1,1,0.1, wnoY1,1,1,0, wnoY1,1,0.3,0), "
                    "'default' (= S1_weq, the reference D: the LEGACY CLI default), or names "
                    "like S10_w1,1,1,0.1, SX3_wnoY1,1,1,0 (D = S1_weq is always added; the "
                    "current CLI default is %s)" % CLI_DEFAULT_NAME)
    ap.add_argument("--show", nargs="*", default=None,
                    help="policies shown in the summary tables (default: D and the 5 best ranked)")
    ap.add_argument("--real", nargs="*", default=[],
                    help="sidecars of real libraries (evid_cli.py, e.g. one per build): SAFETY (b)")
    ap.add_argument("--require-real", nargs="*", default=list(REQUIRED_REAL), metavar="DATASET",
                    help="datasets the --real sidecars must cover, else SAFETY (b) is "
                    "'incomplete' (default: %(default)s; give no value to require nothing)")
    ap.add_argument("--soft-truth", nargs="*", default=list(SOFT_TRUTH), metavar="LIB",
                    help="libraries whose truth is soft: their flips count but are listed "
                    "separately (default: %(default)s)")
    ap.add_argument("--compare", default=None, metavar="BENCH_TSV",
                    help="check the reference policy D (legacy default) against rows of this "
                    "bench.tsv made under D: its marthe_evid rows if any, else its marthe rows "
                    "(D only in runs made before the default change; --compare-method)")
    ap.add_argument("--compare-method", default=None, metavar="METHOD",
                    help="method of the --compare rows (default: marthe_evid if present, else "
                    "marthe)")
    ap.add_argument("--rows", action="store_true", help="also write every rescored row")
    ap.add_argument("--incidences", default="config", metavar="config|sidecar|CONFIG",
                    help="incidences of the policy priors: 'config' (default: the karyotype "
                    "config of each sidecar's run as it is now, --config of its marthe_args else "
                    "data/homo_sapiens.cfg), 'sidecar' (those stored in the sidecar, i.e. of the "
                    "run) or the path of a config")
    ap.add_argument("--incidence", action="append", default=[], metavar="NAME=Q",
                    help="override the incidence of config condition NAME (autosomal: without "
                    "_m/_f) with Q; repeatable")
    a = ap.parse_args(argv)
    SOFT_TRUTH = tuple(a.soft_truth)
    over = {}
    for t in a.incidence:
        k, _, v = t.partition("=")
        try:
            over[k] = float(v)
        except ValueError:
            ap.error("--incidence %r: expected NAME=Q" % t)
    try:
        set_incidences(a.incidences, over)
    except ValueError as exc:
        ap.error(str(exc))
    paths = find_sidecars(a.evid)
    if a.evid and not paths:
        ap.error("no *.evid.npz found")
    if not paths and not a.real:
        ap.error("give EVID sidecars and/or --real sidecars")
    pols = policies_of(a.policies)
    if a.out:
        out = a.out
    elif a.evid:
        out = os.path.join(a.evid[0] if os.path.isdir(a.evid[0]) else
                           os.path.dirname(os.path.abspath(a.evid[0])), "rescore")
    else:
        ap.error("-o is needed without EVID")
    os.makedirs(out, exist_ok=True)
    real_paths = find_sidecars(a.real) if a.real else []
    real = [RB.read_evidence(p) for p in real_paths]
    real_md = []
    if real:
        real_md = write_real_tables(out, real, pols, real_paths, a.require_real,
                                    provenance_lines(real, a.incidences, over))
    if not paths:
        print("\n".join(real_md))
        sys.stderr.write("wrote %s/{real_safety.md,real_safety.tsv,real_calls.tsv}\n" % out)
        return 0
    evs = [RB.read_evidence(p) for p in paths]
    d = frame(rescore(evs, pols))
    prov = provenance_lines(evs + real, a.incidences, over)
    mt = Rp.metrics(d)
    mt.to_csv(os.path.join(out, "metrics.tsv"), sep="\t", index=False, float_format="%.4g")
    if a.rows:
        d.to_csv(os.path.join(out, "rows.tsv"), sep="\t", index=False)
    crit = criterion(d, pols, real_evs=real, real_required=a.require_real)
    RB.write_rows(os.path.join(out, "criterion.tsv"), crit, CRIT_COLS)
    show = a.show if a.show else [DEFAULT_NAME] + [r["policy"] for r in crit
                                                   if r["policy"] != DEFAULT_NAME][:5]
    md = ["# marthe prior policies re-scored", "",
          "%d sidecars, %d draws (%d with evidence), %d policies; D = %s (the legacy default of "
          "marthe.py call; the current default is %s)." % (
              len(paths), sum(ev["status"].size for ev in evs),
              sum(int((ev["status"] == "ok").sum()) for ev in evs), len(pols), DEFAULT_NAME,
              CLI_DEFAULT_NAME), ""] + prov + [
          "## Pre-registered criterion (P vs D)", "",
          "SAFETY (a): per dataset x N, euploid-truth draws with an aneuploid MAP call <= D + 1. "
          "SAFETY (b): real libraries (n/a without --real). GAIN: mean accuracy over aneuploid "
          "truths at N <= %d (cells averaged per dataset, then over datasets) >= D + %g pp, and "
          "no (dataset, aneuploid truth, N) cell loses more than one correct draw."
          % (GAIN_MAX_N, 100 * GAIN_MIN), "",
          "| rank | policy | verdict | SAFETY a (max extra FP) | SAFETY b | GAIN (delta; level) | "
          "cell losses |", "|---|---|---|---|---|---|---|"]
    md += [_fmt_crit(r) for r in crit]
    if not real:
        md += ["", "**SAFETY (b) was not evaluated (no --real sidecars): no policy can pass; "
               "'incomplete' = every other clause passes.**"]
    else:
        miss = [x for x in a.require_real if x not in real_datasets(real)]
        if miss:
            md += ["", "**SAFETY (b) incomplete: required real datasets missing: %s.**"
                   % ", ".join(miss)]
        md += ["", "Real-library SAFETY (b) details: real_safety.md / real_safety.tsv."]
    if a.compare:
        cm = a.compare_method or compare_method(a.compare)
        n, bad = compare_bench(d[d["method"] == "marthe@" + DEFAULT_NAME], a.compare, cm)
        md += ["", "Reference policy D (legacy default) vs `%s` %s rows: %d draws compared, "
               "%d differ%s" % (a.compare, cm, n, len(bad),
                                (": " + "; ".join(map(str, bad[:5]))) if bad else ".")]
        if _prior_changed(evs):
            md += ["(Differences are expected: the priors of this re-scoring are not those of "
                   "the inference, see above.)"]
    md += ["", "Cells: `acc% (conf% / conf-acc%)` as in summary.md (marthe rows re-scored)."]
    md += summary_tables(mt, show)
    with open(os.path.join(out, "rescore.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")
    print("\n".join(md[:len(crit) + 14 + len(prov)]))
    sys.stderr.write("wrote %s/{rescore.md,criterion.tsv,metrics.tsv}\n" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

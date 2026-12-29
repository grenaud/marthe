"""End-to-end test of ``marthe.py call --genmap`` on a mini-genome (hs37d5 chromosomes 21, 22, X,
Y) with real GenMap tracks and simulated ancient-DNA-like BAMs (simKaryo, 0.01x, single-end).

The mini-genome is not a complete build, so the hidden ``--allow-partial`` flag restricts the
bundle, the arm scan and the BAM contig mapping to the chromosomes present.  Down syndrome
(male, chr21 x 1.5), an unaffected female and an unaffected male must be told apart with only
these four chromosomes.

Inputs (skipped when missing; see README "End-to-end test"):
  $MARTHE_E2E_DIR/ref/hs37d5_21_22_X_Y.fa(.fai)     samtools faidx hs37d5.fa 21 22 X Y
  $MARTHE_E2E_DIR/genmap/K35_E1, K50_E1             genmap map -K 35/50 -E 1 -r -fs on that FASTA
  $MARTHE_SIM_DIR/{Down,nonAffectedFemale,nonAffectedMale}_0_01.bam
$MARTHE_E2E_DIR defaults to ../work/e2e (next to the code directory; scripts/make_genmap.sh
writes it); $MARTHE_SIM_DIR (the simKaryo simulations) has no default: unset, the test is
skipped.
The bundle is cached next to the GenMap output on the first run (~10 min single-threaded);
later runs take ~1 min.
"""
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import marthe  # noqa: E402

E2E = os.environ.get("MARTHE_E2E_DIR") or os.path.join(os.path.dirname(os.path.dirname(HERE)),
                                                     "work", "e2e")
SIM = os.environ.get("MARTHE_SIM_DIR", "")
REF = os.path.join(E2E, "ref", "hs37d5_21_22_X_Y.fa")
GENMAP = os.path.join(E2E, "genmap")
SAMPLES = {"Down_0_01": ("Down_m", "M"), "nonAffectedFemale_0_01": ("unaffectedfemale", "F"),
           "nonAffectedMale_0_01": ("unaffectedmale", "M")}
BAMS = [os.path.join(SIM, s + ".bam") for s in SAMPLES]
TRACKS = [os.path.join(GENMAP, "K%d_E1" % k, "hs37d5_21_22_X_Y.genmap.freq8") for k in (35, 50)]

pytestmark = pytest.mark.skipif(
    not SIM or not all(os.path.exists(p) for p in [REF, REF + ".fai"] + TRACKS + BAMS),
    reason="e2e inputs missing (mini-genome FASTA, GenMap tracks or simKaryo BAMs; "
           "$MARTHE_E2E_DIR, $MARTHE_SIM_DIR)")


def _read_tsv(path):
    with open(path) as fh:
        head = fh.readline().rstrip("\n").split("\t")
        return [dict(zip(head, line.rstrip("\n").split("\t"))) for line in fh]


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("e2e") / "e2e")
    code = marthe.main(["call", "--ref", REF, "--genmap", GENMAP, "--allow-partial", "-o", out,
                        "--bins", "--plot", "-q"] + BAMS)
    return code, out


def test_calls(run):
    code, out = run
    assert code == 0
    summ = {r["sample"]: r for r in _read_tsv(out + ".summary.tsv")}
    for s, (call, sex) in SAMPLES.items():
        r = summ[s]
        assert r["status"] == "ok" and r["build"] == "GRCh37"
        assert r["call"] == call, (s, r["call"], r["posterior"])
        assert float(r["posterior"]) > 0.9, (s, r["posterior"])
        p_male = float(r["p_male"])
        assert (p_male > 0.99) if sex == "M" else (p_male < 0.01)
        assert int(r["N"]) > 10000
        assert r["truncated_R"] == "75"


def test_outputs(run):
    code, out = run
    rows = _read_tsv(out + ".marthe.tsv")
    down = {r["karyotype"]: r for r in rows if r["sample"] == "Down_0_01"}
    # conditions outside 21/22/X/Y change no bin of the mini-genome bundle
    assert down["Edwards_m"]["testable"] == "no" and down["Down_m"]["testable"] == "yes"
    assert down["Down_m"]["callable"] == "yes" and float(down["Down_m"]["log10_bf_vs_unaffected"]) > 2
    # arm scan only on the chromosomes present; 21q gain is Down syndrome itself
    arms = sorted(k for k in down if k.startswith("arm_"))
    assert arms and all(k.startswith(("arm_21", "arm_22")) for k in arms)
    assert "arm_21q_gain_m" not in down
    bins = [r for r in _read_tsv(out + ".bins.tsv") if r["sample"] == "Down_0_01"]
    assert {r["chrom"] for r in bins} == {"21", "22", "X", "Y"}
    rel21 = [float(r["relative_dosage"]) for r in bins if r["chrom"] == "21"]
    assert 1.3 < sorted(rel21)[len(rel21) // 2] < 1.7
    for s in SAMPLES:
        try:
            import matplotlib  # noqa: F401
            assert os.path.exists("%s.%s.png" % (out, s))
        except ImportError:
            pass

"""pytest configuration of the benchmark tests: temporary files under code/.pytest_tmp (or
$MARTHE_TEST_TMP), never /tmp, as in code/tests/conftest.py; shared fixtures."""
import json
import os
import sys

import numpy as np
import pytest

BENCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE = os.path.dirname(BENCH)
sys.path.insert(0, BENCH)


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config):
    """Default --basetemp inside the code directory."""
    if not config.option.basetemp:
        config.option.basetemp = os.environ.get("MARTHE_TEST_TMP") or os.path.join(CODE, ".pytest_tmp")


GRCH37 = [249250621, 243199373, 198022430, 191154276, 180915260, 171115067, 159138663,
          146364022, 141213431, 135534747, 135006516, 133851895, 115169878, 107349540,
          102531392, 90354753, 81195210, 78077248, 59128983, 63025520, 48129895, 51304566,
          155270560, 59373566]


def fake_source(path, sex="XY", n=40000, seed=0, truth=None, y_mismap=0.0):
    """A synthetic source table (no marthe columns): reads spread over 1..22,X,Y,MT in
    proportion to dosage x length, MAPQ mixture, lengths 30-75, GC ~ N(0.41, 0.05)."""
    import common as C
    rng = np.random.default_rng(seed)
    dose = np.ones(24)
    dose[22] = 1.0 if sex == "XY" else 2.0
    dose[23] = 1.0 if sex == "XY" else 0.0
    dose[:22] = 2.0
    w = np.array(GRCH37, float) * dose
    w = np.r_[w, 1e6]
    w[23] += y_mismap * w.sum()
    canon = rng.choice(25, size=n, p=w / w.sum()).astype(np.int8)
    lens = GRCH37 + [16569]
    pos = (rng.random(n) * np.array(lens)[canon]).astype(np.int64)
    sl = rng.integers(30, 76, n).astype(np.int32)
    cols = dict(canon=canon, contig=canon.astype(np.int32), pos=pos,
                chrom=np.full(n, 255, np.uint8), mapq=rng.choice([0, 20, 25, 30, 37], n,
                                                                  p=[.05, .03, .02, .05, .85]).astype(np.uint8),
                seq_len=sl, length=sl, ref_start=pos, ref_len=sl, minus=rng.random(n) < 0.5,
                dup=rng.random(n) < 0.01, qcfail=np.zeros(n, bool), passes=np.zeros(n, bool),
                read_reason=np.zeros(n, np.uint8), bin=np.full(n, -1, np.int32),
                stratum=np.full(n, -1, np.int32),
                gc=np.clip(rng.normal(0.41, 0.05, n), 0, 1).astype(np.float32),
                gc_ext=np.clip(rng.normal(0.41, 0.03, n), 0, 1).astype(np.float32),
                name_hash=rng.integers(0, 2 ** 32, n, dtype=np.uint64).astype(np.uint32),
                truncated=np.zeros(n, bool))
    np.savez_compressed(path, **cols)
    meta = dict(name=os.path.basename(path)[:-4], truth=truth or sex, build="GRCh37",
                bam_contigs=[[c, l] for c, l in zip(C.CANON + ["MT"], lens)],
                trunc_R=None, marthe_dedup_auto=False, bundle_fingerprint=None)
    with open(C.meta_path(path), "w") as fh:
        json.dump(meta, fh)
    return path


@pytest.fixture(scope="session")
def fake_sources(tmp_path_factory):
    d = tmp_path_factory.mktemp("fake_sources")
    return dict(female=fake_source(str(d / "female.npz"), "XX", seed=1),
                male=fake_source(str(d / "male.npz"), "XY", seed=2),
                female_y=fake_source(str(d / "female_y.npz"), "XX", seed=3, y_mismap=3e-4))

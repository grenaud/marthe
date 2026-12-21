"""Names used for TSV rows, saved counts and plots must stay unique."""
from types import SimpleNamespace

import marthe


def test_repeated_basename_with_existing_numbered_samples():
    paths = ["one/A.bam", "one/A_2.bam", "two/A.bam", "two/A_2_2.bam"]
    expected = ["A", "A_2", "A_3", "A_2_2"]
    assert marthe.input_labels(SimpleNamespace(bams=paths)) == (expected, paths)
    assert marthe.sample_names(paths) == expected
    assert marthe.sample_names(["a/A.bam", "b/A.bam", "A_2.cram"]) == ["A", "A_3", "A_2"]


def test_saved_counts_and_stream_name_override():
    paths = ["A.bam", "old.counts.npz", "-"]
    args = SimpleNamespace(bams=paths, _counts_meta={1: dict(sample="A", bam="old.bam")},
                           _names={2: "A_2"})
    names, shown = marthe.input_labels(args)
    assert names == ["A", "A_3", "A_2"]
    assert shown == ["A.bam", "old.bam", "-"]
    assert paths == ["A.bam", "old.counts.npz", "-"]

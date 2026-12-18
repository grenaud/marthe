#!/usr/bin/env python3
"""Post-process <out>/results_summary.md of the brewery run (written by summary.py, which is not edited here):
1. empty table cells rendered as an em dash become "n/a" (no em dashes in text that may be copied to the manuscript);
2. insert summary_addendum.md (brewery-only sections; next to this script) before "## Figure captions (draft)".
Idempotent.

    postprocess_summary.py --out BREW_OUT [--addendum FILE]
"""
import argparse
import os
import re

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--out", required=True, help="brewery analysis root holding results_summary.md")
ap.add_argument("--addendum", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "summary_addendum.md"),
                help="markdown inserted before the figure captions (default: %(default)s)")
args = ap.parse_args()
O = os.path.abspath(args.out)
p = os.path.join(O, "results_summary.md")
s = open(p).read()
s = "\n".join(re.sub(r"(?<=\| )—(?= \|)", "n/a", l) if l.startswith("|") else l for l in s.split("\n"))
add = open(args.addendum).read()
anchor = "## Figure captions (draft)"
if add.splitlines()[0] not in s:
    assert s.count(anchor) == 1
    s = s.replace(anchor, add + anchor)
open(p, "w").write(s)
n = s.count("—")
print("postprocessed", p, "em dashes left:", n)

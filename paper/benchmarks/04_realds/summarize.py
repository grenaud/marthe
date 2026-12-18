"""summary_by_N.tsv: per policy x source x N: draws, accuracy, confident fraction, mean posterior of
the truth, prior of the truth, mean p_female, mean KL / TV(post, prior); competitors_by_N.tsv:
per method x N: draws with a call, accuracy (label equality), definitive/confident fraction.

    python3 summarize.py [DIR]     (DIR: where make_draws.py wrote its tables; default: .)

Used for the BWA and the brewery realds runs."""
import csv, collections, os, sys, numpy as np
if len(sys.argv) > 1 and sys.argv[1] in ("-h", "--help"):
    print(__doc__); sys.exit(0)
if len(sys.argv) > 1:
    os.chdir(sys.argv[1])
def tsv(p): return list(csv.DictReader(open(p), delimiter="\t"))
out = []
for pol in ("new", "legacy"):
    g = collections.defaultdict(list)
    for r in tsv("draws_%s.tsv" % pol):
        g[(r["source"], r["truth"], int(r["N"]))].append(r)
    for (s, t, n), rs in sorted(g.items(), key=lambda kv: (kv[0][0], kv[0][2])):
        ok = [r for r in rs if r["call"] != "NA"]
        f = lambda c: np.mean([float(r[c]) for r in ok]) if ok else float("nan")
        out.append(dict(policy=pol, source=s, truth=t, N=n, draws=len(rs), no_call=len(rs) - len(ok),
                        accuracy=np.mean([r["call"] == t for r in rs]),
                        confident=np.mean([r["confident"] == "1" for r in rs]),
                        confident_correct=np.mean([r["confident"] == "1" and r["call"] == t for r in rs]),
                        mean_posterior_truth=f("posterior_truth"), prior_truth=float(rs[0]["prior_truth"]),
                        mean_post_euploid_same_sex=f("post_euploid_same_sex"),
                        prior_euploid_same_sex=float(rs[0]["prior_euploid_same_sex"]),
                        mean_p_female=f("p_female"), mean_kl=f("kl_post_prior"), mean_tv=f("tv_post_prior"),
                        mean_log_bf=f("log_bf_truth_vs_euploid")))
def w(p, rows):
    with open(p, "w") as fh:
        d = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        d.writeheader()
        for r in rows:
            d.writerow({k: ("%.4g" % v if isinstance(v, float) else v) for k, v in r.items()})
w("summary_by_N.tsv", out)
g = collections.defaultdict(list)
for r in tsv("competitors.tsv"):
    if r["raw_call"] != "insufficient_pool":
        g[(r["method"], int(r["N"]))].append(r)
comp = []
for (m, n), rs in sorted(g.items()):
    comp.append(dict(method=m, N=n, draws=len(rs), no_result=sum(r["raw_call"] == "error" for r in rs),
                     call_NA=sum(r["call"] == "NA" for r in rs),
                     accuracy=np.mean([r["correct"] == "1" for r in rs]),
                     confident=np.mean([r["confident"] == "1" for r in rs])))
w("competitors_by_N.tsv", comp)

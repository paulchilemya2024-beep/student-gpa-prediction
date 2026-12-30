"""Exploratory statistical analysis using only Python's standard library.

The dataset was previously inspected; all inference is exploratory and assumes
exchangeability or independent sampling where specified, not causal identification.
"""
import argparse
import json
import math
import random
import statistics as st
from collections import defaultdict
from pathlib import Path

from .data import load_dataset

SEED = 42
PERMUTATIONS = 1999
BOOTSTRAPS = 1000

def quantile(values, q):
    ordered = sorted(values)
    if not ordered or not 0 <= q <= 1:
        raise ValueError("Nonempty values and quantile between 0 and 1 required")
    i = (len(ordered) - 1) * q
    lo = int(i)
    return ordered[lo] + (i - lo) * (ordered[min(lo + 1, len(ordered) - 1)] - ordered[lo])

def describe(values):
    return {
        "n": len(values), "mean": st.fmean(values), "sd": st.stdev(values),
        "min": min(values), "q1": quantile(values, .25), "median": quantile(values, .5),
        "q3": quantile(values, .75), "max": max(values),
    }

def pearson(x, y):
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("Paired samples of equal length required")
    mx, my = st.fmean(x), st.fmean(y)
    a, b = [v - mx for v in x], [v - my for v in y]
    denom = math.sqrt(sum(v*v for v in a) * sum(v*v for v in b))
    if denom == 0:
        raise ValueError("Correlation is undefined for constant samples")
    return max(-1., min(1., sum(u*v for u, v in zip(a, b)) / denom))

def group_moments(groups):
    if len(groups) < 2 or any(len(g) < 2 for g in groups):
        raise ValueError("At least two groups with two observations each required")
    stats = []
    for g in groups:
        n, mean = len(g), st.fmean(g)
        ss = sum((v - mean)**2 for v in g)
        stats.append((n, mean, ss))
    return stats

def welch_t(groups):
    if len(groups) != 2:
        raise ValueError("Welch statistic requires two groups")
    (n1, m1, ss1), (n2, m2, ss2) = group_moments(groups)
    se = math.sqrt(ss1/(n1*(n1-1)) + ss2/(n2*(n2-1)))
    if not se:
        raise ValueError("Welch statistic undefined with zero standard error")
    return (m1-m2)/se

def cohen_d(groups):
    (n1, m1, ss1), (n2, m2, ss2) = group_moments(groups)
    pooled = math.sqrt((ss1+ss2)/(n1+n2-2))
    if not pooled:
        raise ValueError("Cohen's d undefined with zero within-group variance")
    return (m1-m2)/pooled

def anova(groups):
    stats = group_moments(groups)
    n = sum(s[0] for s in stats)
    grand = sum(k*m for k,m,_ in stats)/n
    between = sum(k*(m-grand)**2 for k,m,_ in stats)
    within = sum(ss for _,_,ss in stats)
    if not within:
        raise ValueError("F statistic undefined with zero within-group variance")
    f = (between/(len(groups)-1))/(within/(n-len(groups)))
    return f, between/(between+within)

def holm(pvalues):
    """Family-wise p-value adjustment; retain original order."""
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    result, running = [0.] * len(pvalues), 0.
    for rank, i in enumerate(order):
        running = min(1., max(running, (len(order)-rank)*pvalues[i]))
        result[i] = running
    return result

def permutation_groups(groups, statistic, iterations, seed, absolute=False):
    rng = random.Random(seed)
    sizes = [len(g) for g in groups]
    pooled = [v for g in groups for v in g]
    transform = abs if absolute else lambda v:v
    observed = transform(statistic(groups))
    extreme = 0
    for _ in range(iterations):
        rng.shuffle(pooled)
        start, sample = 0, []
        for size in sizes:
            sample.append(pooled[start:start+size])
            start += size
        extreme += transform(statistic(sample)) >= observed - 1e-12
    return (extreme + 1)/(iterations + 1)

def bootstrap_groups(groups, statistic, iterations, seed):
    rng = random.Random(seed)
    values = [statistic([rng.choices(g, k=len(g)) for g in groups])
              for _ in range(iterations)]
    return [quantile(values, .025), quantile(values, .975)]

def correlation_result(x, y, iterations, bootstraps, seed):
    rng = random.Random(seed)
    r = pearson(x, y)
    # Center once; permuting y preserves its variance.
    mx, my = st.fmean(x), st.fmean(y)
    a, b = [v-mx for v in x], [v-my for v in y]
    denom = math.sqrt(sum(v*v for v in a)*sum(v*v for v in b))
    extreme = 0
    for _ in range(iterations):
        rng.shuffle(b)
        extreme += abs(sum(u*v for u,v in zip(a,b))/denom) >= abs(r)-1e-12
    rng = random.Random(seed + 1)
    pairs = list(zip(x,y))
    estimates = []
    for _ in range(bootstraps):
        sample = rng.choices(pairs, k=len(pairs))
        sx, sy = zip(*sample)
        estimates.append(pearson(sx,sy))
    return {"effect": r, "effect_name": "Pearson r",
            "ci95": [quantile(estimates,.025), quantile(estimates,.975)],
            "p_raw": (extreme+1)/(iterations+1), "n":len(x)}

def bins(records, feature, edges):
    values = []
    for i, (lo, hi) in enumerate(zip(edges, edges[1:])):
        group = [r["GPA"] for r in records if lo <= r[feature] < hi or
                 (i == len(edges)-2 and r[feature] == hi)]
        values.append({"label": f"{lo:g}–{hi:g}" + (" inclusive" if i==len(edges)-2 else ""),
                       "n":len(group), "mean_gpa":st.fmean(group) if group else None})
    return values

def analyze(records, quality, iterations=PERMUTATIONS, bootstraps=BOOTSTRAPS, seed=SEED):
    if iterations < 1 or bootstraps < 2:
        raise ValueError("Positive permutations and at least two bootstrap draws required")
    gpa = [r["GPA"] for r in records]
    absenteeism = [r["Absences"] for r in records]
    study = [r["StudyTimeWeekly"] for r in records]
    tutoring = [[r["GPA"] for r in records if r["Tutoring"] == code] for code in (1,0)]
    support_codes = sorted({r["ParentalSupport"] for r in records})
    support = [[r["GPA"] for r in records if r["ParentalSupport"] == code] for code in support_codes]
    difference = lambda g: st.fmean(g[0])-st.fmean(g[1])
    f, eta = anova(support)
    tests = [
        {"question":"Absences and GPA", **correlation_result(absenteeism,gpa,iterations,bootstraps,seed)},
        {"question":"Study hours and GPA", **correlation_result(study,gpa,iterations,bootstraps,seed+10)},
        {"question":"Tutoring: code 1 minus code 0", "effect":difference(tutoring),
         "effect_name":"Mean difference (GPA points)", "welch_t":welch_t(tutoring),
         "cohen_d":cohen_d(tutoring),
         "ci95":bootstrap_groups(tutoring,difference,bootstraps,seed+21),
         "p_raw":permutation_groups(tutoring,welch_t,iterations,seed+20,absolute=True),
         "n":sum(map(len,tutoring))},
        {"question":"GPA across parental support codes", "effect":eta, "effect_name":"Eta squared",
         "anova_f":f, "ci95":bootstrap_groups(support,lambda g:anova(g)[1],bootstraps,seed+31),
         "p_raw":permutation_groups(support,lambda g:anova(g)[0],iterations,seed+30),
         "n":sum(map(len,support))},
    ]
    for test,p in zip(tests,holm([t["p_raw"] for t in tests])):
        test["p_holm"] = p
    # Partial correlation is descriptive, adjusting only for one measured variable.
    r_as = pearson(absenteeism,study)
    ra, rs = tests[0]["effect"],tests[1]["effect"]
    partial = (rs-ra*r_as)/math.sqrt((1-ra*ra)*(1-r_as*r_as))
    category_summaries = {}
    for name in ("Tutoring","ParentalSupport","ParentalEducation","Extracurricular","Sports","Music","Volunteering"):
        groups = defaultdict(list)
        for r in records:
            groups[r[name]].append(r["GPA"])
        category_summaries[name] = {str(code):describe(v) for code,v in sorted(groups.items())}
    return {
        "dataset":quality, "seed":seed, "permutations":iterations, "bootstraps":bootstraps,
        "scope":"Exploratory full-dataset analysis; previously inspected, not confirmatory",
        "gpa":describe(gpa), "gpa_histogram":[
            {"label":f"{i/2:.1f}–{(i+1)/2:.1f}", "n":sum(i/2<=v<(i+1)/2 or (i==7 and v==4) for v in gpa)}
            for i in range(8)],
        "attendance_bins":bins(records,"Absences",[0,5,10,15,20,25,30]),
        "study_bins":bins(records,"StudyTimeWeekly",[0,5,10,15,20]),
        "categories":category_summaries, "tests":tests,
        "partial_r_study_gpa_controlling_absences":partial,
        "methods": {
            "correlation":"Two-sided pairing permutations under exchangeability; paired bootstrap percentile CI",
            "tutoring":"Two-sided permutation of Welch t under group exchangeability; stratified bootstrap CI for raw mean difference",
            "parental_support":"Upper-tail permutation of ANOVA F under group exchangeability; stratified percentile bootstrap CI for eta squared",
            "multiple_testing":"Holm adjustment across four exploratory tests; intervals are individual, not simultaneous",
            "limitations":"Unknown provenance and timing; assumed independent rows and exchangeability under null; no causal inference or external generalization. Classical parametric t/F p-values are not reported."
        }
    }

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="student_performance.csv")
    parser.add_argument("--output", type=Path, default=Path("artifacts/statistics"))
    parser.add_argument("--permutations", type=int, default=PERMUTATIONS)
    parser.add_argument("--bootstraps", type=int, default=BOOTSTRAPS)
    args = parser.parse_args()
    rows, quality = load_dataset(args.data)
    report = analyze(rows, quality, args.permutations, args.bootstraps)
    from .research_report import write_report
    write_report(report,args.output)
    print(json.dumps({"rows":quality["rows"], "tests":report["tests"],
                      "output":str(args.output)},indent=2,allow_nan=False))

if __name__ == "__main__":
    main()

"""Render aggregate Markdown and SVG research evidence without private row data."""
import html
import json
from pathlib import Path

def bars(title, subtitle, labels, values, ymax, unit, counts=None):
    esc = html.escape
    w,h = 900,430
    left,right,top,bottom = 85,25,85,105
    pw,ph = w-left-right,h-top-bottom
    step = pw/len(values)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img">',
           f'<title>{esc(title)}</title><rect width="100%" height="100%" fill="#ffffff"/>',
           f'<text x="30" y="35" font-size="24" font-weight="bold" fill="#152e46">{esc(title)}</text>',
           f'<text x="30" y="60" font-size="15" fill="#53687a">{esc(subtitle)}</text>',
           '<g font-family="Arial,sans-serif">']
    for i in range(5):
        value = ymax*i/4
        y = top+ph*(1-i/4)
        out.extend([f'<line x1="{left}" y1="{y}" x2="{w-right}" y2="{y}" stroke="#dee7ee"/>',
                    f'<text x="{left-12}" y="{y+5}" font-size="13" fill="#53687a" text-anchor="end">{value:.1f}</text>'])
    out.append(f'<text x="22" y="{top+ph/2}" transform="rotate(-90,22,{top+ph/2})" font-size="13" text-anchor="middle" fill="#53687a">{esc(unit)}</text>')
    for i,(label,value) in enumerate(zip(labels,values)):
        x = left+step*(i+.5)
        if value is not None:
            bh = ph*value/ymax
            out.append(f'<rect x="{x-step*.31}" y="{top+ph-bh}" width="{step*.62}" height="{bh}" fill="#157f83" rx="3"/>')
            shown = f"{value:.2f}" if unit=="Mean GPA" else str(value)
            out.append(f'<text x="{x}" y="{top+ph-bh-6}" font-size="14" font-weight="bold" text-anchor="middle" fill="#152e46">{shown}</text>')
        else:
            out.append(f'<text x="{x}" y="{top+ph-6}" font-size="13" text-anchor="middle">No rows</text>')
        out.append(f'<text x="{x}" y="{top+ph+24}" font-size="13" text-anchor="middle" fill="#152e46">{esc(label)}</text>')
        if counts is not None:
            out.append(f'<text x="{x}" y="{top+ph+44}" font-size="12" text-anchor="middle" fill="#53687a">n={counts[i]}</text>')
    out.append('</g><text x="30" y="410" font-size="12" fill="#53687a">Source: student_performance.csv | Descriptive associations; not causal effects</text></svg>')
    return "\n".join(out)+"\n"

def markdown(r):
    q=r["dataset"]
    s=r["gpa"]
    lines=["# V2 statistical research report","",
           f"**Dataset:** {q['rows']:,} records; SHA-256: `{q['sha256']}`.","",
           "This is an exploratory study of an already inspected dataset, not a confirmatory study. Source, representativeness and feature timing are unverified. No outcome is interpreted causally.","",
           "## Exploratory data analysis","",
           f"Mean GPA {s['mean']:.3f}; SD {s['sd']:.3f}; median {s['median']:.3f}; IQR {s['q1']:.3f}–{s['q3']:.3f}.","",
           "![GPA distribution](gpa_distribution.svg)","",
           "![GPA by absence band](attendance.svg)","",
           "![GPA by weekly study time](study_hours.svg)","",
           "![GPA by parental support code](parental_support.svg)","",
           "![GPA by tutoring code](tutoring.svg)","",
           "Absence and study-time bands use left-inclusive, right-exclusive boundaries except the final right endpoint. Parental support and tutoring values are raw codes; meanings must be verified. Charts show aggregates, not individual student rows.","",
           "## Exploratory hypothesis tests","",
           f"Seed: {r['seed']}; {r['permutations']:,} permutations per test; {r['bootstraps']:,} bootstrap draws per interval. Family-wise comparison uses Holm-adjusted p-values for the four tests. Individual percentile intervals are not simultaneous.","",
           "| Research question | Effect | Estimate | 95% bootstrap interval | Raw p | Holm p |",
           "|---|---|---:|---:|---:|---:|"]
    for t in r["tests"]:
        lines.append(f"| {t['question']} | {t['effect_name']} | {t['effect']:.4f} | [{t['ci95'][0]:.4f}, {t['ci95'][1]:.4f}] | {t['p_raw']:.4f} | {t['p_holm']:.4f} |")
    t=r["tests"][2];a=r["tests"][3]
    lines.extend(["",f"Absences have a much larger absolute linear association with GPA ({r['tests'][0]['effect']:.3f}) than weekly study time ({r['tests'][1]['effect']:.3f}). If both raw p-values are at the Monte Carlo floor, this does not establish equal strength or exact population p-values.",
                  f"Mean recorded GPA is {r['categories']['Tutoring']['1']['mean']:.3f} in tutoring code 1 versus {r['categories']['Tutoring']['0']['mean']:.3f} in code 0. The observed gap cannot establish an intervention effect.",
                  f"Tutoring comparison: Welch t statistic **{t['welch_t']:.3f}**; descriptive standardized mean difference (Cohen's d) **{t['cohen_d']:.3f}**.",
                  f"Parental support: ANOVA F statistic **{a['anova_f']:.3f}**; eta squared estimates the fraction of observed GPA variability between code groups.",
                  "",f"Descriptive partial correlation between study hours and GPA controlling for absences only: **{r['partial_r_study_gpa_controlling_absences']:.4f}**. This is not a causal adjustment or a fully specified regression.",
                  "","## Methods and interpretation",""])
    lines.extend(f"- **{k.replace('_',' ').title()}:** {v}" for k,v in r["methods"].items())
    lines.extend(["","The plus-one permutation correction ensures that Monte Carlo p-values are never reported as zero. A small p-value is evidence against the specified permutation null under its assumptions, not the probability that the null is true. Very strong associations warrant provenance and leakage checks, not causal conclusions.",
                  "","## Next steps","",
                  "- Verify the source, license, coding and feature timing.",
                  "- Obtain a new independent dataset before claiming confirmatory inference or external generalization.",
                  "- Carry candidate features into V3 using training-only cross-validation; treat prior full-dataset exploration as development evidence.",
                  "","Reproduce with `python -m gpa_predictor.statistics --output artifacts/statistics`. The original dataset and V1 model pipeline are unchanged.",""])
    return "\n".join(lines)

def write_report(r, output):
    path=Path(output);path.mkdir(parents=True,exist_ok=True)
    (path/"statistics.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    (path/"RESULTS.md").write_text(markdown(r),encoding="utf-8")
    charts={}
    hist=r["gpa_histogram"]
    counts=[v["n"] for v in hist]
    charts["gpa_distribution.svg"]=bars("GPA distribution","0.5-point GPA intervals; final band includes 4.0",[v["label"] for v in hist],counts,max(counts)*1.18,"Student count")
    for key,name,title,subtitle in [
        ("attendance_bins","attendance.svg","GPA by absence band","Mean recorded GPA; bands [0,5), [5,10), and so on"),
        ("study_bins","study_hours.svg","GPA by weekly study hours","Mean recorded GPA by study-time band")]:
        group=r[key]
        charts[name]=bars(title,subtitle,[v["label"].replace(" inclusive","") for v in group],
                          [v["mean_gpa"] for v in group],4,"Mean GPA",[v["n"] for v in group])
    for key,name,title in [("ParentalSupport","parental_support.svg","GPA by parental support code"),
                           ("Tutoring","tutoring.svg","GPA by tutoring code")]:
        group=r["categories"][key]
        charts[name]=bars(title,"Raw category codes; definitions unverified",list(group),
                          [v["mean"] for v in group.values()],4,"Mean GPA",[v["n"] for v in group.values()])
    for name,chart in charts.items():
        (path/name).write_text(chart,encoding="utf-8")

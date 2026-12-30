"""Render privacy-conscious aggregate responsible AI research evidence."""
import html
from pathlib import Path

def horizontal(title,subtitle,labels,values,formatter,maximum=None,reference=None):
    h=115+len(labels)*35
    w=900; left=240; right=105; width=w-left-right
    minimum=min(0.,min(values))
    upper=maximum if maximum is not None else max(0.,max(values))*1.13
    if upper<=minimum: upper=minimum+1
    x=lambda v:left+(v-minimum)/(upper-minimum)*width
    esc=html.escape
    pieces=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img"><title>{esc(title)}</title><rect width="100%" height="100%" fill="white"/><g font-family="Arial,sans-serif"><text x="24" y="31" font-size="22" font-weight="bold" fill="#152e46">{esc(title)}</text><text x="24" y="55" font-size="14" fill="#53687a">{esc(subtitle)}</text>']
    for i,(label,value) in enumerate(zip(labels,values)):
        y=75+i*35
        x1,x2=sorted((x(0),x(value)))
        pieces.append(f'<text x="{left-12}" y="{y+16}" font-size="13" fill="#152e46" text-anchor="end">{esc(label)}</text><rect x="{x1}" y="{y}" width="{max(0.8,x2-x1)}" height="23" rx="3" fill="#157f83"/><text x="{w-right+12}" y="{y+16}" font-size="13" font-weight="bold" fill="#152e46">{esc(formatter(value))}</text>')
    if minimum < 0:
        pieces.append(f'<line x1="{x(0)}" x2="{x(0)}" y1="70" y2="{75+len(labels)*35-10}" stroke="#53687a" stroke-width="1"/>')
    if reference is not None:
        pieces.append(f'<line x1="{x(reference)}" x2="{x(reference)}" y1="70" y2="{75+len(labels)*35-10}" stroke="#c2410c" stroke-width="2" stroke-dasharray="5 4"/>')
    pieces.append(f'<text x="24" y="{h-12}" font-size="12" fill="#53687a">Development validation only | Not a causal or individual reliability claim</text></g></svg>')
    return "\n".join(pieces)+"\n"

def render(report, output):
    p=Path(output);r=report;o=r["overall"]
    lines=["# V4 responsible AI audit","",f"Dataset: {r['data']['rows']:,} rows; {r['outer_folds']} outer validation folds.",
        "",r["scope"],"",
        "## Bounded regression and uncertainty","",
        "| Metric | Raw | Clipped to 0–4 |","|---|---:|---:|",
        f"| MAE | {o['raw']['mae']:.4f} | {o['clipped']['mae']:.4f} |",
        f"| RMSE | {o['raw']['rmse']:.4f} | {o['clipped']['rmse']:.4f} |",
        f"| Out-of-range predictions | {o['raw']['out_of_range']} | {o['clipped']['out_of_range']} |","",
        f"Nominal split-conformal coverage: **{r['nominal_coverage']:.0%}**. Empirical development coverage: **{o['coverage']:.2%}**. Mean interval width: **{o['mean_interval_width']:.3f} GPA points**.",
        "", "For each outer fold, alpha is selected and the model fitted on the proper-training subset. Calibration residuals are then computed separately, using clipped point predictions. The finite-sample order statistic is used to form intervals, intersected with the known GPA range. Neither calibration labels nor outer validation labels are used for fitting.",
        "", "| Fold | Proper training n | Calibration n | Validation n | Radius | Coverage |","|---|---:|---:|---:|---:|---:|"]
    for f in r["folds"]:
        lines.append(f"| {f['fold']+1} | {f['proper_training_n']} | {f['calibration_n']} | {f['validation_n']} | {f['radius']:.4f} | {f['metrics']['coverage']:.2%} |")
    lines += ["","## Model behavior and importance","",
        "![Permutation importance](importance.svg)","",
        "Permutation importance measures the increase in clipped validation MAE when one raw input is shuffled and all derived features are rebuilt. The result is model-specific and can be distorted by dependent features. Five repeats per fold are averaged; positive values indicate predictive reliance.","",
        "| Feature | Mean increase in MAE |","|---|---:|"]
    imp=sorted(r["permutation_importance"].items(),key=lambda t:t[1]["mean_mae_increase"],reverse=True)
    for name,val in imp:lines.append(f"| {name} | {val['mean_mae_increase']:+.4f} |")
    lines += ["","## Subgroup diagnostics","",
        f"Groups with fewer than {r['minimum_group_n']} observations have metrics suppressed. Labels are raw codes, not inferred identities. Signed error is predicted minus actual GPA; positive means overprediction. Coverage is marginal overall, not guaranteed across subgroups.","",
        "![Demographic coverage](coverage.svg)","",
        "| Audit field | Code | n | MAE | Signed error | Coverage | Interval width |","|---|---|---:|---:|---:|---:|---:|"]
    for dim,groups in r["groups"].items():
        for label,v in groups.items():
            if v["suppressed"]:lines.append(f"| {dim} | {label} | {v['n']} | suppressed | — | — | — |")
            else:lines.append(f"| {dim} | {label} | {v['n']} | {v['clipped']['mae']:.4f} | {v['signed_error']:+.4f} | {v['coverage']:.2%} | {v['mean_interval_width']:.3f} |")
    lines += ["","Between-group ranges (reported groups only):","",
              "| Audit field | MAE range | Coverage range |","|---|---:|---:|"]
    for dim,v in r["group_gaps"].items():
        lines.append(f"| {dim} | {v['mae_max_minus_min']:.4f} | {v['coverage_max_minus_min']*100:.2f} percentage points |")
    e=r["synthetic_example"]["explanation"];profile=r["synthetic_example"]["profile"]
    lines += ["","## Synthetic individual explanation","",
              "This example is a manually specified fictitious input, not a row from the dataset. The separate final development fit uses its own calibration split; its performance on a new cohort is unverified.","",
              f"Study hours: {profile['StudyTimeWeekly']}; absences: {profile['Absences']}; tutoring code: {profile['Tutoring']}; all remaining inputs are recorded in audit.json.","",
              f"**Prediction: {e['prediction']:.3f} GPA; nominal 90% interval [{e['interval'][0]:.3f}, {e['interval'][1]:.3f}].**","",
              f"Baseline (proper-training mean): {e['baseline']:.4f}. Contributions are exact linear terms relative to the training feature means. They sum to the raw prediction with the baseline; clipping adjustment is separate.","",
              "![Synthetic contribution explanation](synthetic_contributions.svg)","",
              "| Transformed feature | Additive contribution (GPA points) |","|---|---:|"]
    for name,val in sorted(e["contributions"].items(),key=lambda t:abs(t[1]),reverse=True):
        lines.append(f"| {name} | {val:+.4f} |")
    lines += [f"| Clipping adjustment | {e['clipping_adjustment']:+.4f} |","",
              f"Raw prediction: {e['raw_prediction']:.4f}; displayed prediction: {e['prediction']:.4f}.","",
              "## Limitations and intended use",""]
    lines += ["- "+x for x in r["limitations"]]
    lines += ["","No individual observed records are exported. Reproduce: `python -m gpa_predictor.audit --output artifacts/v4`. The generated calibration bundle remains a local artifact, not an externally validated production model.",""]
    (p/"RESULTS.md").write_text("\n".join(lines),encoding="utf-8")
    (p/"importance.svg").write_text(horizontal("Model reliance: permutation importance","Mean increase in validation MAE (GPA points)",[n for n,_ in imp],[v["mean_mae_increase"] for _,v in imp],lambda v:f"{v:+.4f}"),encoding="utf-8")
    top_terms=sorted(e["contributions"].items(),key=lambda t:abs(t[1]),reverse=True)
    selected=top_terms[:6]+[("All remaining terms",sum(v for _,v in top_terms[6:]))]
    (p/"synthetic_contributions.svg").write_text(horizontal("Synthetic student: additive terms","Relative to the training mean; positive and negative model contributions",[n for n,_ in selected],[v for _,v in selected],lambda v:f"{v:+.4f}"),encoding="utf-8")
    coverage=[(f"{dim} {code} (n={v['n']})",v["coverage"]) for dim,groups in r["groups"].items()
              if dim!="Gender × Ethnicity" for code,v in groups.items() if not v["suppressed"]]
    if coverage:
        (p/"coverage.svg").write_text(horizontal("Prediction interval coverage by audit code","Dashed line: nominal 90% overall target; not a subgroup guarantee",[n for n,_ in coverage],[v for _,v in coverage],lambda v:f"{v:.1%}",maximum=1.,reference=r["nominal_coverage"]),encoding="utf-8")

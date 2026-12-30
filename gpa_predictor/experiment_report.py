"""Aggregate report and SVG charts for V3."""
from pathlib import Path
from .research_report import bars

def learning_chart(points):
    top,left,w,h=80,85,900,400
    pw,ph=745,235
    scale=max(p[k] for p in points for k in ("train_mae","validation_mae"))*1.2 or 1
    x=lambda i:left+pw*(points[i]["fraction"]-points[0]["fraction"])/(points[-1]["fraction"]-points[0]["fraction"])
    y=lambda v:top+ph*(1-v/scale)
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img"><title>Learning curve by training fraction</title><rect width="100%" height="100%" fill="white"/><g font-family="Arial,sans-serif"><text x="30" y="36" font-size="24" font-weight="bold" fill="#152e46">Learning curve: fixed Ridge, engineered features</text><text x="30" y="61" font-size="15" fill="#53687a">Mean training and outer validation MAE (lower is better)</text>']
    for i in range(5):
        v=scale*i/4
        svg.append(f'<line x1="{left}" x2="{left+pw}" y1="{y(v)}" y2="{y(v)}" stroke="#dce7ee"/><text x="{left-8}" y="{y(v)+4}" text-anchor="end" font-size="13" fill="#53687a">{v:.3f}</text>')
    for key,color in (("train_mae","#2563eb"),("validation_mae","#c2410c")):
        svg.append(f'<polyline fill="none" stroke="{color}" stroke-width="3" points="'+" ".join(f"{x(i)},{y(p[key])}" for i,p in enumerate(points))+'"/>')
        for i,p in enumerate(points):
            svg.append(f'<circle cx="{x(i)}" cy="{y(p[key])}" r="5" fill="{color}"/>')
    for i,p in enumerate(points):
        svg.append(f'<text x="{x(i)}" y="{top+ph+24}" text-anchor="middle" font-size="14">{p["fraction"]:.0%} (n≈{p["mean_n_train"]:.0f})</text>')
    svg.append('<text x="145" y="375" font-size="14" fill="#2563eb">Blue: training MAE</text><text x="510" y="375" font-size="14" fill="#c2410c">Orange: validation MAE</text></g></svg>')
    return "\n".join(svg)+"\n"

def render(report, output):
    path=Path(output)
    r=report
    ordered=sorted(r["results"],key=lambda n:r["results"][n]["summary"]["mae"]["mean"])
    lines=["# V3 model experimentation","",
        f"Dataset: {r['data']['rows']:,} observations; seed {r['seed']}; {r['outer_folds']} outer folds / {r['inner_folds']} inner folds.",
        "",r["scope"],"", "## Nested cross-validation results","",
        "The penalty grid is "+", ".join(str(v) for v in r["alpha_grid"])+" in the normalized objective (not sklearn Ridge alpha units). All variants use paired outer folds. Reported dispersion is sample SD across folds, not a confidence interval.",
        "", "| Candidate | Mean MAE | Fold SD (MAE) | Mean RMSE | Mean R² | Outside [0,4] |","|---|---:|---:|---:|---:|---:|"]
    for n in ordered:
        s=r["results"][n]["summary"]
        lines.append(f"| {n} | {s['mae']['mean']:.4f} | {s['mae']['sd']:.4f} | {s['rmse']['mean']:.4f} | {s['r2']['mean']:.4f} | {s['out_of_range_total']} |")
    lines += ["",f"**Selected exploratory development candidate:** {r['selected_development_candidate']}.",
              "Selection across the outer results is not an unbiased final estimate for the selected model. A fresh cohort is needed. Out-of-range predictions are counted, not silently clipped.",
              "", "![Feature ablation](ablation.svg)","",
              "## Ridge feature ablation","",
              "All ablation variants independently tune alpha on the same inner splits. Every derived term involving the removed variable is also removed. The comparison is predictive, not causal.",
              "", "| Removed or changed information | MAE difference vs engineered Ridge |","|---|---:|"]
    for name,delta in r["ridge_ablation_mae_delta"].items():
        lines.append(f"| {name} | {delta:+.4f} |")
    lines += ["","Positive differences mean higher error after removing information. A large absence ablation gap is consistent with strong dataset dependence on attendance, but could reflect dataset construction or leakage.",
              "",f"Engineered Ridge changes mean MAE by {(-r['ridge_ablation_mae_delta']['base']):+.6f} GPA points relative to base Ridge. Compare this difference with the fold dispersion before claiming an improvement. The more complex feature set is not automatically preferable.",
              "","## Learning curve","",
              "![Learning curve](learning_curve.svg)","",
              "| Training fraction | Mean sample size | Training MAE | Outer validation MAE |","|---|---:|---:|---:|"]
    for p in r["learning_curve"]["points"]:
        lines.append(f"| {p['fraction']:.0%} | {p['mean_n_train']:.0f} | {p['train_mae']:.4f} | {p['validation_mae']:.4f} |")
    lines+=["","The learning curve uses a fixed engineered Ridge model (alpha 0.01), not a newly selected model per fraction. V1 and V3 splits and feature sets differ. No external evaluation or causal interpretation is claimed.",
            "", "Run: `python -m gpa_predictor.experiments --output artifacts/v3`. Model JSON is a generated local artifact, not checked into the public repository.",""]
    (path/"RESULTS.md").write_text("\n".join(lines),encoding="utf-8")
    keys=["engineered","base","no_absences","no_study"]
    v=[r["results"][f"ridge/{k}"]["summary"]["mae"]["mean"] for k in keys]
    (path/"ablation.svg").write_text(bars("Ridge feature ablation","Mean outer-fold MAE; lower is better",["Engineered","Base","No absences","No study"],[round(x,4) for x in v],max(v)*1.2,"MAE (GPA points)"),encoding="utf-8")
    (path/"learning_curve.svg").write_text(learning_chart(r["learning_curve"]["points"]),encoding="utf-8")

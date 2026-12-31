"""Generate checked-in aggregate monitoring evidence."""
from pathlib import Path
from .audit_report import horizontal

def render(report,output):
    p=Path(output);ref=report["reference"];scenarios=report["scenarios"]
    lines=["# V7 monitoring and stress tests","",report["notice"],"",
        f"Release: `{ref['release_id']}`; reference rows: {ref['n']:,}.",
        "", "## Results","",
        "| Scenario | Valid rows | Status | Max input PSI | Prediction PSI | MAE | Interval coverage |",
        "|---|---:|---|---:|---:|---:|---:|"]
    for name,r in scenarios.items():
        performance=r["performance"]
        max_input=max((v["psi"] for k,v in r["drift"].items() if k!="predicted_gpa"),default=0.)
        pred=r["drift"].get("predicted_gpa",{}).get("psi",0.)
        mae=f"{performance['mae']:.4f}" if performance else "No labels"
        coverage=f"{performance['coverage']:.2%}" if performance else "—"
        lines.append(f"| {name.replace('_',' ')} | {r['batch_quality']['valid']:,} | {r['status']} | {max_input:.3f} | {pred:.3f} | {mae} | {coverage} |")
    lines+=["","![Feature shift PSI](feature_shift.svg)","","![Outcome stress test](outcome_shift.svg)","",
            "## Alerts and actions",""]
    for name,r in scenarios.items():
        lines += [f"### {name.replace('_',' ').title()}","",r["description"],""]
        lines += [f"- **{a['severity']} — {a['code']}**"+(f" ({a['feature']})" if "feature" in a else "")+f": {a['message']}" for a in r["alerts"]] or ["- No configured alert crossed."]
        lines += ["",f"Action: {r['action']}.",""]
    lines+=["## Interpretation","",
        "- Input or prediction drift can occur without known performance loss. The feature-shift simulation has no labels, so no MAE or coverage is reported.",
        "- Outcome shift can degrade accuracy while predictor and prediction distributions stay unchanged. Outcome labels are needed to observe this.",
        "- PSI uses fixed bins and 0.5-count smoothing. Warning and critical thresholds (0.10 and 0.25) are illustrative operational heuristics, not p-values. Jensen-Shannon divergence is also recorded.",
        "- Labeled metrics compare against V4 cross-fitted development results, not an independent deployment benchmark.",
        "- The replay uses data previously inspected and partly fitted; it is not a generalization test.",
        "- Invalid rows are excluded and reported in aggregate; no raw profiles or student identifiers are exported.",
        "- Never auto-retrain in response to an alert. Investigate, collect independent permitted labels, audit fairness and uncertainty, validate a challenger, approve and retain rollback artifacts.",
        "", "See the [monitoring policy](../MONITORING_POLICY.md). Reproduce with `python -m gpa_predictor.release` then `python -m gpa_predictor.monitor demo`.",""]
    (p/"RESULTS.md").write_text("\n".join(lines),encoding="utf-8")
    shifted=scenarios["synthetic_feature_shift"]["drift"]
    pairs=sorted(shifted.items(),key=lambda item:item[1]["psi"],reverse=True)
    (p/"feature_shift.svg").write_text(horizontal("Synthetic feature-shift stress test","Population stability index by feature; warning 0.10 / critical 0.25",
        [k for k,_ in pairs],[v["psi"] for _,v in pairs],lambda x:f"{x:.3f}"),encoding="utf-8")
    outcomes=[scenarios[k]["performance"] for k in ("historical_replay","synthetic_outcome_shift")]
    (p/"outcome_shift.svg").write_text(horizontal("Synthetic outcome shift: interval coverage","Same predictor values, artificially altered outcomes; dashed line is warning threshold 85%",
        ["Historical replay","Synthetic outcome shift"],[v["coverage"] for v in outcomes],lambda x:f"{x:.1%}",maximum=1.,reference=.85),encoding="utf-8")

# V2 statistical research report

**Dataset:** 2,392 records; SHA-256: `211b5cc8fb656bcaf96f6badefd2bd0f2700f8c329f7666a8c93cacd68ce8ce9`.

This is an exploratory study of an already inspected dataset, not a confirmatory study. Source, representativeness and feature timing are unverified. No outcome is interpreted causally.

## Exploratory data analysis

Mean GPA 1.906; SD 0.915; median 1.893; IQR 1.175–2.622.

![GPA distribution](gpa_distribution.svg)

![GPA by absence band](attendance.svg)

![GPA by weekly study time](study_hours.svg)

![GPA by parental support code](parental_support.svg)

![GPA by tutoring code](tutoring.svg)

Absence and study-time bands use left-inclusive, right-exclusive boundaries except the final right endpoint. Parental support and tutoring values are raw codes; meanings must be verified. Charts show aggregates, not individual student rows.

## Exploratory hypothesis tests

Seed: 42; 1,999 permutations per test; 1,000 bootstrap draws per interval. Family-wise comparison uses Holm-adjusted p-values for the four tests. Individual percentile intervals are not simultaneous.

| Research question | Effect | Estimate | 95% bootstrap interval | Raw p | Holm p |
|---|---|---:|---:|---:|---:|
| Absences and GPA | Pearson r | -0.9193 | [-0.9243, -0.9136] | 0.0005 | 0.0020 |
| Study hours and GPA | Pearson r | 0.1793 | [0.1438, 0.2162] | 0.0005 | 0.0020 |
| Tutoring: code 1 minus code 0 | Mean difference (GPA points) | 0.2894 | [0.2146, 0.3744] | 0.0005 | 0.0020 |
| GPA across parental support codes | Eta squared | 0.0367 | [0.0245, 0.0535] | 0.0005 | 0.0020 |

Absences have a much larger absolute linear association with GPA (-0.919) than weekly study time (0.179). If both raw p-values are at the Monte Carlo floor, this does not establish equal strength or exact population p-values.
Mean recorded GPA is 2.108 in tutoring code 1 versus 1.819 in code 0. The observed gap cannot establish an intervention effect.
Tutoring comparison: Welch t statistic **7.172**; descriptive standardized mean difference (Cohen's d) **0.319**.
Parental support: ANOVA F statistic **22.723**; eta squared estimates the fraction of observed GPA variability between code groups.

Descriptive partial correlation between study hours and GPA controlling for absences only: **0.4774**. This is not a causal adjustment or a fully specified regression.

## Methods and interpretation

- **Correlation:** Two-sided pairing permutations under exchangeability; paired bootstrap percentile CI
- **Tutoring:** Two-sided permutation of Welch t under group exchangeability; stratified bootstrap CI for raw mean difference
- **Parental Support:** Upper-tail permutation of ANOVA F under group exchangeability; stratified percentile bootstrap CI for eta squared
- **Multiple Testing:** Holm adjustment across four exploratory tests; intervals are individual, not simultaneous
- **Limitations:** Unknown provenance and timing; assumed independent rows and exchangeability under null; no causal inference or external generalization. Classical parametric t/F p-values are not reported.

The plus-one permutation correction ensures that Monte Carlo p-values are never reported as zero. A small p-value is evidence against the specified permutation null under its assumptions, not the probability that the null is true. Very strong associations warrant provenance and leakage checks, not causal conclusions.

## Next steps

- Verify the source, license, coding and feature timing.
- Obtain a new independent dataset before claiming confirmatory inference or external generalization.
- Carry candidate features into V3 using training-only cross-validation; treat prior full-dataset exploration as development evidence.

Reproduce with `python -m gpa_predictor.statistics --output artifacts/statistics`. The original dataset and V1 model pipeline are unchanged.

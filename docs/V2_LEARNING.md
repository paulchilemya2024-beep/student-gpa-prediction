# V2 learning guide: exploratory statistical data science

## Research questions and hypothesis tests

The original notebook already explored this dataset; the four V2 tests are exploratory, not independently preregistered. Test whether GPA and absences/study hours have an association under a pairing-exchangeability null, whether tutoring groups differ under a group-label exchangeability null, and whether parental support groups differ under the same label-exchangeability principle.

A p-value evaluates how unusual the observed test statistic is under a specified null and assumptions. It is not the probability the null is true. The permutation test shuffles labels or pairings, recomputes the statistic and compares the observed statistic with this simulated null distribution. We use the plus-one correction to avoid zero p-values with finite permutations.

For tutoring we calculate the Welch t statistic (difference in group means divided by its estimated standard error); for support we calculate ANOVA F (between-group mean square divided by within-group mean square). Instead of using classical parametric t or F distributions, V2 obtains p-values from permutations. Exchangeability is necessary for the permutation null; unequal group distributions, dependence or selection can invalidate a simple interpretation.

## Effect size and uncertainty

Pearson r measures linear association between two variables on a scale from -1 to 1. A raw mean difference measures the size of a tutoring-group difference in GPA points. Cohen's d expresses it in pooled within-group standard deviations. Eta squared describes the share of observed variance attributable to differences between group means. None measures a causal effect.

Bootstrap intervals resample observations with replacement and take the 2.5th and 97.5th percentiles of the resulting estimates. For correlations we resample paired rows; for groups we resample separately within each category. These intervals assume appropriate independent sampling and are individual (not simultaneous). They do not overcome an unrepresentative sample or unknown data provenance.

## Multiple testing

Running more tests creates opportunities for false positives. Holm's correction orders raw p-values and applies sequential multiplicity factors, controlling family-wise error for the four specified tests under valid individual p-values. Exploratory conclusions still need fresh independent confirmation.

## Descriptive multivariate analysis

Partial correlation describes the linear association between study hours and GPA after accounting for the linear association with absences. It does not account for all confounders. V3 will evaluate feature interactions with training-only cross-validation, not use exploratory p-values as automatic feature selection.

## Reproduce

Run `python -m gpa_predictor.statistics --output artifacts/statistics` with Python 3.12 or later. No additional libraries are required. The generated Markdown report, JSON, and SVG charts contain aggregate results. Study the report in [V2 results](V2/RESULTS.md).

Consider whether attendance is observed before GPA, whether GPA might be generated from attendance, and whether coded support variables really represent the labels assumed. Until verified, this remains a retrospective exercise.

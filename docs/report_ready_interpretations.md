# Report-Ready Interpretations

## Purpose

This document preserves report-ready interpretations from the brain spatial
transcriptomics capstone. Numerical statements should be traceable to the
validation reports and result tables produced by the analysis scripts.

The project evaluates developmental transcriptional programs derived from
CELLxGENE data in three spatial contexts:

1. Developing human cortex represented by GSE262082.
2. Human glioma represented by GSE237183.
3. Alzheimer disease middle temporal gyrus represented by GSE220442.

The final comparative analysis focuses on the shared developmental programs in
glioma and Alzheimer tissue. Parkinson disease and other additional disorders
are reserved for future validation rather than added to the present scope.

---

## CELLxGENE developmental-program resource

Thirteen nonredundant developmental transcriptional programs were selected from
the CELLxGENE developmental enrichment analysis. These programs represent
developmental-stage-associated biological processes rather than definitive
cell identities.

The same numbered program gene sets were used in the glioma and Alzheimer
analyses. Direct auditing confirmed that all 13 matched program gene sets were
identical across those studies. Differences in certain displayed query labels
were cosmetic and did not change the genes used for scoring.

The programs include processes related to nervous-system development, spinal
cord development, cytoplasmic translation, sympathetic nervous-system
development, microtubule polymerization or depolymerization, axon development,
neuron migration, telencephalon development, and related developmental
functions.

### Interpretation

These programs provide a common biological coordinate system for comparing
spatial organization across distinct brain conditions. Because programs may
share genes, they should not be interpreted as statistically independent
mechanisms.

---

## Developing cortex: GSE262082

GSE262082 was used as a developmental spatial reference. The workflow included
sample preparation, quality-control assessment, normalization, dimensionality
reduction, developmental-program mapping, spatial characterization, and
prioritization of spatially organized developmental genes.

### Interpretation

The fetal-cortex analysis establishes that the selected developmental programs
and priority genes can be mapped onto organized tissue architecture. It
provides developmental context for evaluating whether related transcriptional
programs remain spatially patterned in adult disease tissue.

The fetal dataset is not treated as a direct disease-control comparison.
Instead, it serves as a biological reference for developmental patterning and
for the selection of report-priority developmental genes.

---

## Glioma: GSE237183

### Study representation

The glioma analysis included:

- 19 spatial tissue sections.
- 11 independent patients.
- 5 patients with IDH-wild-type glioblastoma.
- 6 patients with IDH-mutant glioma.
- 36,808 retained spatial spots.
- 21,942 available genes.
- 13 supplied and successfully scored developmental programs.
- Median program gene coverage of 100%.

Spatial spots were treated as measurement units, while patients were treated as
the biological replicates for disease comparisons.

### Disease-associated program activity

The patient-level comparison contrasted IDH-wild-type with IDH-mutant glioma.
No developmental program reached a false-discovery rate below 0.05.

The smallest disease-comparison FDR was approximately 0.0915 for Taxis. Its
IDH-wild-type-minus-IDH-mutant mean difference was approximately 0.341.

### Report-ready interpretation

The glioma results did not provide multiplicity-adjusted evidence that any one
developmental program differed consistently between the two patient groups.
The Taxis result may be described as a suggestive descriptive pattern, but it
should not be reported as statistically significant.

The limited number of independent patients restricts inferential power.
Patient-level estimates, effect directions, and effect sizes are therefore
more informative than spot-level sample size.

### Spatial organization

All 13 developmental programs retained significant pooled spatial
autocorrelation after adjustment for measured spot-level quality-control
variables.

The strongest adjusted spatial program was P03, Cytoplasmic Translation, with
an adjusted pooled Moran's I of approximately 0.335.

The median ratio of QC-adjusted to unadjusted Moran's I was approximately
0.442. The maximum variance explained by within-section QC was approximately
55.5%, while the maximum residual program-score/QC correlation was
approximately 0.141.

### Report-ready interpretation

Developmental-program activity was spatially organized throughout glioma
tissue, even after measured technical variation was considered. Adjustment
reduced the magnitude of several spatial statistics, showing that raw spatial
autocorrelation partly reflected measured spot-level properties. Nevertheless,
the persistence of positive adjusted autocorrelation supports residual spatial
organization beyond those measured QC variables.

This result does not demonstrate that glioma spots are fetal cells. It shows
that adult tumor tissue contains spatially structured expression patterns
related to developmental gene programs.

---

## Alzheimer disease: GSE220442

### Study representation

The Alzheimer analysis included:

- Six middle temporal gyrus tissue sections.
- Three Alzheimer disease donors.
- Three control donors.
- 25,293 initial spatial spots.
- 23,787 retained spots after final QC.
- 36,601 retained genes.
- 13 supplied and successfully scored developmental programs.
- Median and minimum program gene coverage of 100%.

### Compartment-aware quality control

A sample-wide balanced QC strategy was initially evaluated but rejected because
it retained only 61.2% of white-matter spots and removed all white-matter spots
from donor 18_64.

The final QC strategy used donor-by-compartment thresholds:

- White matter minimum: 300 counts and 200 detected genes.
- Other tissue minimum: 500 counts and 300 detected genes.
- Normalized MAD threshold: 3.5.
- Maximum mitochondrial percentage: 55%.

This retained 94.0% of all spots. Retention was approximately 96.5% for
Alzheimer donors and 91.6% for controls. The minimum donor-level retention was
approximately 86.6%, and white-matter retention was approximately 77.5%.

### Report-ready interpretation

The final QC design preserved tissue-compartment representation while removing
low-quality observations. This was preferable to a single sample-wide rule
that disproportionately removed white matter and would have distorted the
anatomical composition of the study.

### Normalization, PCA, and Harmony

Counts were normalized to 10,000 counts per spot and log transformed.
Raw counts were preserved in a `counts` layer, and 3,000 highly variable genes
were used for PCA.

Harmony used donor identity only and was restricted to visualization and
exploratory neighborhood construction. Harmony coordinates were not used as
expression measurements or for disease inference.

Before Harmony, the mean same-donor neighbor fraction was approximately 0.971.
After Harmony, it was approximately 0.370. Mean normalized donor entropy
increased from approximately 0.034 to 0.613. Mean same-layer neighbor fraction
changed from approximately 0.552 to 0.446.

### Report-ready interpretation

The uncorrected PCA neighborhood structure was dominated by donor identity.
Harmony substantially increased cross-donor mixing while preserving measurable
anatomical organization. These coordinates are appropriate for visualization,
but biological comparisons were conducted with normalized expression-derived
summaries rather than Harmony values.

### Disease-associated program activity

Spot-level program scores were first summarized within donor and cortical
layer. Layer means were then equally averaged within each donor so that large
anatomical regions could not dominate the donor-level value.

All exact three-versus-three donor-label assignments were evaluated. With only
three Alzheimer and three control donors, the smallest attainable two-sided
exact permutation p-value was 0.05.

No overall developmental program reached FDR below 0.05, and none of the 91
layer-specific comparisons reached FDR below 0.05.

The largest absolute donor-level effect was observed for Spinal Cord
Development:

- Alzheimer-minus-control difference: approximately 0.121.
- Hedges' g: approximately 1.348.
- Exact p-value: 0.200.

The smallest exact p-value was approximately 0.100 for CRD-mediated mRNA
stabilization, with FDR approximately 0.975.

### Report-ready interpretation

The Alzheimer comparison identified descriptive donor-level effect patterns but
did not establish statistically significant disease-associated differences
after multiple-testing correction. The small number of independent donors
produced coarse exact p-values and limited statistical power.

Large standardized effect estimates should therefore be interpreted as
hypothesis-generating signals requiring independent donor-level validation,
not as confirmed Alzheimer-associated changes.

### Spatial organization

Before covariate adjustment, all 13 programs had significant pooled spatial
autocorrelation.

After adjustment for author-provided cortical-layer labels and measured
spot-level QC variables:

- 7 of 13 programs retained pooled spatial FDR below 0.05.
- 6 of 13 had positive adjusted Moran's I in every tissue section.
- P03, Cytoplasmic Translation, had the strongest adjusted spatial statistic.
- P03 adjusted pooled Moran's I was approximately 0.222.
- P03 adjusted pooled FDR was approximately 0.0052.

The seven programs retaining adjusted pooled spatial significance were P03,
P05, P06, P09, P10, P12, and P13.

### Report-ready interpretation

A subset of developmental programs retained spatial organization beyond
measured cortical-layer composition and spot-level QC. Cytoplasmic Translation
was the strongest and most consistent adjusted pattern.

The attenuation from 13 raw significant programs to seven adjusted significant
programs demonstrates why anatomical and QC adjustment was necessary. The
remaining spatial signal is consistent with local biological organization but
does not independently establish a specific cell type or causal mechanism.

---

## Cross-dataset glioma–Alzheimer comparison

### Program identity

All 13 numbered program gene sets were identical across the glioma and
Alzheimer analyses. Differences in query or displayed program labels reflected
formatting or annotation detail rather than different scored genes.

### Disease-effect comparison

The studies used distinct clinical contrasts:

- Glioma: IDH-wild-type minus IDH-mutant.
- Alzheimer: Alzheimer disease minus control.

The disease effects were not pooled into a shared disease test.

Results included:

- Same disease-effect direction for 5 of 13 programs.
- Descriptive Spearman correlation approximately -0.505.
- Nominal Spearman p-value approximately 0.078.
- Descriptive Pearson correlation approximately -0.240.
- Nominal Pearson p-value approximately 0.430.
- No program significant at disease-comparison FDR below 0.05 in either study.

### Report-ready interpretation

Developmental-program disease effects were not concordant between glioma and
Alzheimer tissue. The negative descriptive rank correlation suggests that
programs elevated in one clinical contrast were often not elevated in the
other, although the correlation was not statistically significant.

Because the diseases, brain regions, sampling designs, and clinical contrasts
differ, this comparison should be presented as descriptive direction and rank
concordance rather than a pooled test of a universal disease effect.

### Spatial comparison

The adjusted spatial statistics showed:

- Descriptive Spearman correlation approximately 0.764.
- Nominal Spearman p-value approximately 0.0024.
- Descriptive Pearson correlation approximately 0.961.
- Adjusted spatial FDR below 0.05 in both studies for 7 of 13 programs.
- Positive adjusted spatial organization in every evaluated section of both
  studies for 4 of 13 programs.
- P03, Cytoplasmic Translation, was the highest shared spatial program.

### Report-ready interpretation

Spatial organization was substantially more concordant across the two diseases
than disease-associated mean activity. Programs with stronger residual spatial
organization in glioma generally also had stronger residual spatial
organization in Alzheimer tissue.

This supports a shared spatial-patterning interpretation: distinct brain
diseases may reuse or preserve related developmental transcriptional programs
in spatially organized ways without producing the same average disease-group
effect.

The result does not establish a shared causal mechanism. Differences in tissue
type, anatomy, covariate adjustment, and study design mean that absolute
Moran's I values are not directly interchangeable.

---

## Integrated conclusion

The most reproducible cross-dataset finding was spatial organization rather
than disease-associated mean expression.

Across glioma and Alzheimer tissue:

1. Developmental programs were successfully scored with complete or near-
   complete gene coverage.
2. Disease-group comparisons were limited by small numbers of independent
   patients or donors and produced no FDR-significant programs.
3. Multiple developmental programs showed residual spatial autocorrelation
   after measured anatomical and QC covariates were considered.
4. Adjusted spatial program rankings were concordant across the two disease
   studies.
5. Cytoplasmic Translation was the leading shared spatial program.

A suitable overall conclusion is:

> Development-related transcriptional programs remain spatially organized in
> adult glioma and Alzheimer tissue, but their spatial organization is more
> reproducible across studies than their average disease-associated activity.

---

## Limitations

The final report should explicitly acknowledge:

- Small numbers of independent patients or donors.
- Coarse exact permutation resolution in the three-versus-three Alzheimer
  comparison.
- Different brain regions and disease contrasts across studies.
- Dependence among partially overlapping gene programs.
- Residual confounding by unmeasured cell composition or tissue properties.
- Use of author-provided anatomical labels rather than re-inferred anatomy.
- Associations that do not establish causality or fetal cell identity.
- Harmony coordinates restricted to visualization.
- Lack of independent external validation.
- Parkinson disease and other disorders deferred to future work.

---

## Reporting guardrails

Use the following language consistently:

- Say “spatially organized developmental-program activity,” not “fetal cells.”
- Say “descriptive disease effect” when FDR is not significant.
- State that patients or donors, not spots, were the biological replicates.
- Distinguish raw spatial statistics from covariate-adjusted statistics.
- State that Harmony was not used for expression scoring or disease testing.
- Do not describe nominal cross-dataset correlations as confirmatory.
- Do not pool the glioma and Alzheimer clinical contrasts into one disease
  effect.
- Emphasize effect sizes, uncertainty, and independent validation.

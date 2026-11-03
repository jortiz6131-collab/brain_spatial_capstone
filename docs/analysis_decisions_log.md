# Analysis Decisions Log

## Purpose

This log records major analytical decisions made during the capstone so that
the final report, presentation, and repository use consistent explanations.

---

## Project scope

### Decision

The final disease scope includes glioma GSE237183 and Alzheimer disease
GSE220442, with developing cortex GSE262082 as a developmental spatial
reference.

### Rationale

This scope is already substantial and supports a focused comparison of
developmental-program activity and spatial organization. Parkinson disease and
other disorders were deferred to future validation to avoid unnecessary scope
expansion.

---

## Developmental-program definition

### Decision

Use the 13 nonredundant developmental programs selected from the CELLxGENE
developmental enrichment resource.

### Rationale

A fixed program set provides a reproducible biological framework for all
spatial datasets. Numbered program identifiers are used as the primary
cross-dataset keys.

### Validation

All 13 glioma and Alzheimer matched gene sets were audited and found to be
identical. Minor query-label and display-label differences were cosmetic.

---

## Gene matching and program scoring

### Decision

Match genes case-insensitively to each normalized dataset and calculate each
program score as the equal-weight mean of standardized expression values for
the available variable genes.

### Rationale

Equal weighting avoids allowing a single highly expressed gene to dominate a
program. Coverage tables document requested, matched, variable, missing, and
excluded constant-expression genes.

### Interpretation restriction

Scores measure relative program activity within a dataset. They are not
absolute expression units and do not establish fetal cell identity.

---

## Biological replication

### Decision

Use patients or donors as the independent biological replicates for disease
testing. Do not treat spatial spots as independent disease replicates.

### Rationale

Thousands of spots from the same tissue section are spatially and biologically
dependent. Treating them as independent replicates would create
pseudoreplication and artificially small p-values.

---

## Glioma disease comparison

### Decision

Compare patient-level IDH-wild-type and IDH-mutant program summaries.

### Rationale

The study contains multiple spatial sections but only 11 independent patients.
Patient-level inference preserves the proper biological unit.

---

## Alzheimer compartment-aware QC

### Decision

Reject the initial sample-wide balanced QC rule and use donor-by-compartment
thresholds.

Final fixed minimums:

- White matter: 300 counts and 200 detected genes.
- Other tissue: 500 counts and 300 detected genes.
- Normalized MAD cutoff: 3.5.
- Maximum mitochondrial fraction: 55%.

### Rationale

The initial strategy retained only 61.2% of white-matter spots and eliminated
white matter from donor 18_64. The final strategy retained anatomical
representation while removing low-quality observations.

---

## Alzheimer normalization

### Decision

Normalize each spot to 10,000 counts, apply log1p transformation, preserve raw
counts in a `counts` layer, and mark 3,000 highly variable genes for PCA.

### Rationale

This separates expression preprocessing from dimensionality reduction while
preserving the original count information needed for auditability.

---

## Harmony use

### Decision

Run Harmony using donor identity only. Restrict Harmony coordinates to
visualization and exploratory neighborhood analysis.

### Rationale

Donor identity dominated the uncorrected PCA neighborhood structure. Harmony
improved cross-donor mixing, but corrected coordinates are not expression
values.

### Prohibition

Harmony coordinates are not used for program scoring, donor disease testing,
or biological effect estimation.

---

## Alzheimer donor summaries

### Decision

Average spot scores within donor and cortical layer, then equally average the
available layer means within each donor.

### Rationale

Equal layer weighting prevents large anatomical compartments from dominating a
donor's program value.

---

## Exact permutation testing

### Decision

Use all exact patient-label assignments that preserve the observed group sizes.

### Rationale

The small numbers of independent patients or donors make asymptotic spot-level
tests inappropriate. Exact permutations preserve the biological replicate and
group-size structure.

### Limitation

For three Alzheimer and three control donors, only 20 label assignments are
possible, so the smallest attainable two-sided exact p-value is 0.05.

---

## Multiple-testing correction

### Decision

Apply Benjamini-Hochberg correction separately to the relevant overall,
layer-specific, disease, raw spatial, and adjusted spatial test families.

### Rationale

Separate correction reflects the distinct inferential questions and avoids
mixing unrelated hypotheses into one correction family.

---

## Spatial-neighbor graphs

### Decision

Construct spatial-neighbor graphs independently within each tissue section.

### Rationale

Spots from different physical tissue sections cannot be spatial neighbors.
Connecting sections would create artificial spatial structure.

---

## Spatial permutation testing

### Decision

Shuffle program scores only within their corresponding tissue sections.

### Rationale

Within-section permutations preserve section membership and prevent invalid
cross-section exchangeability assumptions.

---

## QC-adjusted spatial analysis

### Decision

Residualize program scores separately within each tissue section before
calculating adjusted Moran's I.

Glioma adjustment includes measured spot-level QC variables.

Alzheimer adjustment includes author-provided cortical-layer indicators and
measured spot-level QC variables.

### Rationale

The adjusted statistic tests residual spatial organization beyond measured
anatomy and technical covariates.

### Interpretation restriction

Residual spatial organization remains associative and can reflect unmeasured
biology or cell composition. It does not prove mechanism or cell identity.

---

## Cross-dataset disease comparison

### Decision

Compare glioma and Alzheimer disease effects descriptively using direction,
rank correlation, and effect estimates. Do not pool them into one disease test.

### Rationale

The clinical contrasts differ:

- Glioma: IDH-wild-type minus IDH-mutant.
- Alzheimer: Alzheimer disease minus control.

The diseases, anatomy, and designs are not exchangeable.

---

## Cross-dataset spatial comparison

### Decision

Compare the ranks and directions of QC-adjusted spatial statistics while
retaining each study's own covariate-adjustment design.

### Rationale

This evaluates whether developmental programs show similar relative spatial
organization without assuming that absolute Moran's I values are directly
exchangeable.

---

## Primary integrated finding

### Decision

Emphasize shared spatial organization rather than shared disease-associated
mean activity.

### Rationale

No program passed disease-comparison FDR in either study, whereas seven
programs passed adjusted spatial FDR in both studies and adjusted spatial ranks
were strongly concordant.

---

## Reproducibility audit

### Decision

Audit script syntax, required deliverables, table and figure readability,
AnnData HDF5 structure, environment versions, checksums, and Git status without
rerunning biological analyses.

### Rationale

This verifies structural completeness while avoiding unnecessary alteration of
validated outputs.

### Limitation

A structural audit does not replace clean-room reproduction from raw public
data.

---

## Git and data-storage policy

### Decision

Do not use `git add .` until `.gitignore` has been reviewed.

Do not commit by default:

- Raw downloaded data.
- Processed `.h5ad` objects.
- Extracted archives.
- Temporary files.
- Python caches.
- Large intermediate outputs.

Prefer tracking:

- Analysis scripts.
- Environment specifications.
- Documentation.
- Validation reports.
- Selected final tables.
- Selected final figures.
- Download manifests or source-access instructions.

### Rationale

The repository should contain enough information to reproduce the analysis
without attempting to store approximately 11.5 GiB of raw and processed data
directly in ordinary Git history.

---

## Final reporting principle

Every reported numerical result should be traceable to a saved table or
validation report. Interpretations should distinguish clearly among:

1. Confirmatory adjusted results.
2. Nominal or descriptive patterns.
3. Methodological diagnostics.
4. Hypotheses requiring independent validation.

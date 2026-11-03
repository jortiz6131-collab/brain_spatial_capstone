# Brain Development Spatial Transcriptomics Capstone

## Project Analysis Log

This document records the major computational steps, scientific decisions,
outputs, findings, and limitations of the capstone project.

---

## Major Step 1: Reproducible Environment and CELLxGENE Dataset Inventory

**Date:** October 9, 2026

### Objective

Establish a reproducible bioinformatics environment and verify access to the
selected CELLxGENE human cortical-development dataset.

### What Was Done

- Configured Visual Studio Code to operate through Ubuntu using WSL 2.
- Created and activated the Conda environment `brain_spatial_core`.
- Verified Python, Git, and the required single-cell and spatial-analysis packages.
- Queried the CELLxGENE Census dataset catalog.
- Identified the selected prenatal and postnatal human cortical-development dataset.
- Saved the dataset inventory and exact CELLxGENE Census release.

### Software and Versions

- Python: 3.11.17
- CELLxGENE Census package: 1.18.0
- CELLxGENE Census release: 2025-11-08
- Operating environment: Ubuntu through WSL 2
- Development environment: Visual Studio Code

### Dataset Identified

- Dataset title: Single-cell analysis of prenatal and postnatal human cortical development
- Dataset ID: `1a38e762-2465-418f-b81c-6a4bce261c34`
- Collection ID: `bacccb91-066d-4453-b70e-59de0b4598cd`
- Total cells or nuclei: 709,372

### Files Produced

- `scripts/01_cellxgene_inventory.py`
- `data/metadata/cellxgene_developmental_datasets.csv`
- `data/metadata/cellxgene_census_version.txt`
- `environment.yml`
- `requirements-lock.txt`

### Rationale

Dataset metadata was examined before downloading the expression matrix to
confirm dataset identity, accessibility, size, and suitability. Recording the
Census release and software versions supports computational reproducibility.

### Limitations and Notes

The expression matrix has not yet been downloaded or analyzed. The reported
cell count describes the complete dataset and may decrease after quality
control, eligibility filtering, and removal of duplicated or unsuitable
observations.

### Report Placement

This information will support the Methods sections describing computational
environment, data sources, software reproducibility, and initial dataset
selection.


---

## Major Step 2: CELLxGENE Metadata Characterization

**Date:** October 13, 2026

### Objective

Characterize the developmental-stage, donor, cell-type, anatomical, sex, and
assay composition of the CELLxGENE cortical-development reference dataset
before downloading or analyzing its expression matrix.

### Methods

Observation metadata for CELLxGENE dataset
`1a38e762-2465-418f-b81c-6a4bce261c34` were retrieved from Census release
`2025-11-08` using cellxgene-census version 1.18.0. Metadata included donor,
developmental stage, cell type, tissue, sex, assay, disease, suspension type,
and primary-data status. Counts were summarized at both the observation and
donor levels. No gene-expression matrix was downloaded during this step.

### Results

The dataset contained 709,372 primary single-nucleus observations from 106
donors. These observations represented 40 developmental-stage labels, six
standardized cell types, ten anatomical tissue labels, and three assay types.
All observations were derived from normal tissue and were marked as primary
data.

Developmental representation was uneven. Seventeen exact stages were
represented by only one donor, and 28 stages had no more than two donors.
The fifth LMP month contributed 265,118 observations from 24 donors, or
37.37% of the dataset. Consequently, exact-age differential analysis would
not be adequately replicated for many stages.

The standardized cell-type labels were broad. Neural cells represented
75.76% of observations, followed by astrocytes at 9.57%, oligodendrocytes at
5.76%, oligodendrocyte precursor cells at 4.43%, microglial cells at 2.25%,
and unknown cell type at 2.23%. Finer author-provided annotations will be
needed for neuronal-subtype analysis.

### Provisional Developmental Groups

- Prenatal: fourth through ninth LMP month
- Neonatal and infancy: newborn, general infant stage, and one through five months
- Early childhood: one through five years
- Middle childhood: six through twelve years
- Adolescence: thirteen through nineteen years
- Young adulthood: twenty through twenty-nine years
- Adult: thirty through fifty-four years

These groups remain provisional until tissue and assay representation is
evaluated within each group.

### Statistical Design Implications

The donor, rather than the individual cell, will be treated as the biological
unit of replication. Expression analyses should use donor-level pseudobulk
profiles or models that account for repeated observations within donors.
Assay version, sex, developmental period, anatomical region, and cell type
will be evaluated as potential covariates.

The single 10x Multiome donor should be excluded from the primary analysis
and assessed separately. Ganglionic-eminence samples should also be analyzed
separately because they are anatomically distinct and occur only during the
prenatal period.

### Limitations

The CELLxGENE standardized metadata contain only six broad cell-type labels,
with most observations classified as neural cells. Self-reported ethnicity
is unavailable. Several exact developmental stages have only one or two
donors, and cell counts vary substantially among donors. Raw cell counts
therefore cannot be treated as independent biological replicates.

### Files Produced

- `scripts/02_cellxgene_metadata_summary.py`
- `results/tables/cellxgene_dataset_overview.csv`
- `results/tables/cellxgene_metadata_category_counts.csv`
- `results/tables/cellxgene_donor_overview.csv`
- `results/tables/cellxgene_developmental_stage_by_cell_type.csv`
- `data/interim/cellxgene_developmental_obs.parquet`

### Report Placement

These findings support the Methods sections covering dataset characterization,
eligibility criteria, developmental grouping, covariate selection, and
statistical unit of replication. They also provide preliminary descriptive
results and limitations for the final report.


## Major Step 3: CELLxGENE Statistical-Design Assessment

### Objective
Evaluate whether the selected CELLxGENE developmental brain dataset contains
sufficient independent donors and cells for donor-level, cell-type-stratified
differential-expression analysis.

### Methods
The metadata were restricted to frontal cortex, known broad cell types, and
10x Genomics 3' v2 or v3 assays. Potential pseudobulk samples were defined by
donor, developmental group, tissue, and cell type. Eligibility was assessed at
minimum thresholds of 20, 50, and 100 cells per pseudobulk sample. The donor,
rather than the individual cell, was treated as the independent statistical unit.

Seven developmental groups were retained for descriptive summaries. For
inferential analyses, early and middle childhood were combined into Childhood,
and young adulthood and adulthood were combined into Adulthood.

### Results
The frontal-cortex primary-analysis subset contained 76 unique donors. At the
primary threshold of at least 50 cells, the eligible donor counts across
Prenatal, Neonatal/infancy, Childhood, Adolescence, and Adulthood were:

- Neural cells: 31, 9, 18, 8, and 10 donors
- Astrocytes: 26, 9, 16, 8, and 10 donors
- Oligodendrocyte precursor cells: 23, 9, 17, 8, and 10 donors
- Microglia: 12, 7, 12, 8, and 5 donors
- Oligodendrocytes: 0, 2, 12, 8, and 10 donors

There were no duplicate donor-developmental-group-cell-type records in the
frontal-cortex analysis subset.

### Analysis Decisions
1. Use five developmental groups for primary inferential analysis:
   Prenatal, Neonatal/infancy, Childhood, Adolescence, and Adulthood.
2. Use neural cells, astrocytes, and OPCs for full developmental-trajectory
   analyses.
3. Restrict primary microglial analysis to prenatal through adolescence;
   treat adulthood as exploratory.
4. Restrict oligodendrocyte analysis to childhood through adulthood.
5. Use a 50-cell eligibility threshold for primary analysis and 20- and
   100-cell thresholds for sensitivity analyses.
6. Use donor-level pseudobulk expression as the independent statistical unit.
7. Restrict the primary analysis to frontal cortex and 10x 3' v2/v3 data.
8. Include sequencing assay and sex as covariates when estimable.
9. Analyze all cortical regions only as a secondary analysis with region
   adjustment. Analyze ganglionic eminence separately.
10. Exclude unknown cell types and the single multiome donor from primary
    analyses.

### Interpretation
The five-group design provides adequate donor representation for examining
developmental expression programs in neural cells, astrocytes, and OPCs.
Microglial and oligodendrocyte analyses require restricted developmental
windows because some age groups lack sufficient eligible donors. These
restrictions prevent individual cells from being treated as independent
replicates and reduce the risk of pseudoreplication.

### Limitations
Developmental group, assay, tissue region, sex, and donor representation are
not perfectly balanced. Broad CELLxGENE ontology labels may also obscure
biologically important neuronal and glial subtypes. Author-provided fine-grained
annotations should therefore be inspected before expression testing.

### Report Placement
These findings will support the Methods sections describing cohort selection,
sample eligibility, developmental-group construction, statistical units,
covariates, sensitivity analyses, and study limitations.


## October 22, 2026 — Major Step 4 completed: CELLxGENE annotation harmonization and pseudobulk analysis design

### Work completed

- Audited and integrated the original author-provided cell annotations with the standardized CELLxGENE metadata.
- Verified that all 709,372 CELLxGENE cells matched the annotation map.
- Obtained detailed author annotations for 701,256 cells.
- Defined 704,080 cells as eligible before assay and cortical-region filtering.
- Excluded 5,292 cells labeled as outliers or outside the primary analysis scope.
- Preserved raw author labels and annotation-review flags for reproducibility.
- Restricted the primary analysis to cortical samples generated with 10x 3' v2 or 10x 3' v3 assays.
- Retained 676,416 cells from 102 independent donors.
- Organized the retained cells into 5 major lineages and 29 analysis cell types across 7 developmental groups.
- Aggregated cell counts at the donor level to prevent multiple cells from the same donor from being treated as independent biological replicates.
- Evaluated donor eligibility using thresholds of 20, 50, and 100 cells per donor and cell type.
- Finalized the cell-type analysis scope before expression modeling.
- Created a report-ready heatmap showing donor coverage by cell type and developmental group.

### Developmental groups

The final design included the following donor distribution:

- Prenatal: 39 donors
- Neonatal and infancy: 11 donors
- Early childhood: 18 donors
- Middle childhood: 8 donors
- Adolescence: 13 donors
- Young adulthood: 6 donors
- Adult: 7 donors

### Final analysis tiers

- Tier 1 — Primary cell-type analysis: 21 specifically annotated cell types with preferred donor replication.
- Tier 2 — Broad-label sensitivity analysis: 3 well-replicated but nonspecific cell categories.
- Tier 3 — Exploratory temporal analysis: 2 cell types that met the minimum temporal-comparison threshold but had weaker preferred-level replication.
- Tier 4 — Descriptive developmental populations: 3 populations that lacked sufficient donor replication across multiple developmental groups.

Twenty-six cell types qualified for at least one exploratory pairwise developmental comparison, and 25 qualified for multistage analysis. Twenty-four cell types met the preferred pairwise replication requirement.

### Analysis decisions

Tier 1 cell types will be used for the primary temporal marker and transcriptional-program analyses. Tier 2 populations will be retained for lineage-level sensitivity analyses but will not be interpreted as precise cellular subtypes. Tier 3 populations will be analyzed separately and clearly labeled exploratory. Tier 4 populations will be used only for descriptive or stage-restriction analyses and will not undergo formal temporal differential-expression testing.

### Statistical rationale

The donor, rather than the individual cell, was defined as the independent biological replicate. This prevents pseudoreplication, in which thousands of cells from a small number of donors could incorrectly appear to provide a large statistical sample size. Eligibility rules were fixed before marker discovery to reduce selective reporting and improve reproducibility.

### Important limitations

- Donor representation is uneven across developmental groups, with substantially more prenatal samples than young-adult or adult samples.
- Several author annotations remained broad or ambiguous and were therefore assigned to sensitivity analyses.
- Some developmentally restricted progenitor populations contained many cells but were observed in too few adequately replicated stages for formal temporal testing.
- Sensitivity analyses using higher minimum-cell thresholds will be needed to assess whether results depend on low-count donor pseudobulks.

### Reproducible outputs

Scripts completed:

- `scripts/04_assess_author_annotations.py`
- `scripts/05_audit_author_annotation_membership.py`
- `scripts/06_build_author_annotation_map.py`
- `scripts/07_assess_fine_pseudobulk_eligibility.py`
- `scripts/08_finalize_celltype_analysis_scope.py`

Key outputs:

- `data/processed/cellxgene_author_annotation_map.csv.gz`
- `results/tables/cellxgene_fine_pseudobulk_sample_design.csv`
- `results/tables/cellxgene_fine_pseudobulk_donor_design.csv`
- `results/tables/cellxgene_final_analysis_scope.csv`
- `results/tables/cellxgene_final_stage_summary.csv`
- `results/tables/cellxgene_final_donor_coverage_matrix.csv`
- `results/figures/cellxgene_fine_celltype_donor_coverage_heatmap.png`
- `results/figures/cellxgene_fine_celltype_donor_coverage_heatmap.pdf`
- `data/metadata/cellxgene_final_analysis_scope_validation.txt`

### Plain-language explanation

This step determined which brain cell types have enough independent human donors to support reliable comparisons across development. Although the dataset contains hundreds of thousands of cells, cells from the same person are not independent samples. The analysis therefore counted donors within each cell type and developmental stage and separated the cell types into primary, sensitivity, exploratory, and descriptive groups. This creates a defensible statistical plan before testing genes or pathways.

### Report-ready methods summary

Author-provided cellular annotations were reconciled with standardized CELLxGENE metadata and evaluated for completeness, uniqueness, and biological consistency. Primary analyses were restricted to cortical samples generated using 10x Genomics 3′ v2 or v3 assays. Cell counts were aggregated by donor, developmental group, and cell type to define donor-level pseudobulk eligibility. An exploratory cell-type–stage combination required at least three donors with at least 20 cells each, whereas preferred eligibility required at least five qualifying donors. Cell types were assigned prospectively to primary, sensitivity, exploratory, or descriptive analysis tiers according to their donor coverage across developmental groups.

### Figure caption draft

**Figure X. Donor coverage across fine cell types and developmental groups.** Each value represents the number of independent donors contributing at least 20 cells to the corresponding cell-type and developmental-group combination. Green indicates preferred coverage of at least five donors, orange indicates exploratory coverage of three to four donors, red indicates insufficient coverage of one to two donors, and gray indicates that no donors met the cell-count threshold. Horizontal lines separate major cellular lineages.

### Next major step

Construct donor-level pseudobulk gene-expression matrices for the finalized cell-type tiers, perform expression-level quality control and normalization, and prepare the statistical models for identifying temporally regulated genes and transcriptional programs.



## October 23, 2026 — Major Step 5: Pseudobulk Construction and Quality Control

**Time spent:** Approximately 2.5 hours

### Work completed

- Confirmed that `adata.raw.X` contained the integer raw counts required for pseudobulk analysis.
- Aggregated 676,416 eligible CELLxGENE cells into 2,220 donor-by-cell-type pseudobulk profiles across 17,631 genes.
- Verified exact count conservation between the single-cell input and pseudobulk output.
- Applied the locked minimum requirement of 20 cells per donor and cell type.
- Retained 1,440 profiles for QC and 1,398 Tier 1–3 profiles for formal analysis.
- Normalized expression using log2 counts per million and performed global PCA using 2,000 variable genes.
- Found that global PCA primarily represented cell-lineage differences rather than developmental-stage differences.
- Performed separate PCA and technical diagnostics for 26 cell types.
- Flagged 37 profiles for review without automatically removing them.
- Identified donor 1547 as a systematic low-complexity donor across multiple cell types.
- Created three final analysis cohorts:
  - Core analysis: 1,388 profiles
  - Full-retention sensitivity analysis: 1,398 profiles
  - Strict-QC sensitivity analysis: 1,357 profiles
- Finalized a reproducible sample manifest containing all inclusion, exclusion, tier, and sensitivity-analysis flags.
- Preserved the original raw-count H5AD without deleting or overwriting data.

### Key decision

Donor 1547 was excluded from the core analysis because its expression profiles consistently ranked near the bottom of the within-cell-type distributions for sequencing depth and gene detection. The donor remains available in the full-retention sensitivity cohort so that later results can be tested for robustness.

### Scripts completed

- `09_inspect_expression_storage.py`
- `10_build_cellxgene_pseudobulk_counts.py`
- `11_qc_cellxgene_pseudobulk.py`
- `12_run_cellxgene_global_pca.py`
- `13_run_within_celltype_pca.py`
- `14_finalize_cellxgene_analysis_manifest.py`

### Next step

Begin developmental-stage differential-expression and transcriptional-program analysis using the finalized core cohort, followed by comparison with the GEO glioma and neurodegenerative datasets.


## October 28, 2026 — Major Step 6: Developmental marker prioritization

- Installed the R.utils dependency required to read compressed edgeR result files.
- Created and ran Script 19, `19_prioritize_developmental_markers.R`.
- Validated 25,211 developmental marker associations from Script 18.
- Applied high-confidence criteria: global BH FDR < 0.05, |log2FC| >= 1, and logCPM >= 3.
- Retained 18,437 high-confidence associations representing 5,414 genes.
- Identified 447 direction-consistent gene–contrast program candidates representing 323 genes.
- Identified 640 conservative cell-type-specific candidates.
- Generated a 525-row top-marker panel containing 25 markers for each of 21 cell types.
- Produced recurrent-gene, developmental-direction, and cell-type-specific candidate figures.
- Defined a 23-gene recurrent shared panel and a 17-gene primary cell-type-specific panel for downstream validation.
- Confirmed that candidates remain statistical priorities and will require literature, spatial, and external-dataset validation.

Time spent: [enter actual session time]
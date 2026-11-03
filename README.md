# Developmental Transcriptional Programs in Human Brain Spatial Transcriptomics

A reproducible spatial transcriptomics analysis of developmental gene-expression programs across human brain development, glioma, and Alzheimer disease.

**Author:** Josue Ortiz
**Repository status:** Capstone analysis completed and structurally audited

## Project overview

Human brain development involves coordinated transcriptional programs that may be reactivated or disrupted in neurological disease. This project derived nonredundant developmental programs from public CELLxGENE data and evaluated their expression and spatial organization in publicly available spatial transcriptomics datasets.

The analysis addresses three main questions:

1. Which transcriptional programs characterize developmental stages and cell types in the human brain?
2. Are these developmental programs associated with glioma subtype or Alzheimer disease?
3. Are their spatial organization patterns conserved across glioma and Alzheimer tissue?

## Datasets

| Resource | Role in the project |
|---|---|
| CELLxGENE Census | Developmental-stage and cell-type transcriptional program derivation |
| GSE262082 | Fetal cortex spatial characterization and developmental-gene prioritization |
| GSE237183 | Glioma spatial transcriptomics and IDH-status analysis |
| GSE220442 | Alzheimer disease and control spatial transcriptomics |
| MSigDB | Functional enrichment and biological interpretation |

Only public, de-identified data were used.

## Analytical design

The workflow includes:

- CELLxGENE dataset and metadata inventory
- Developmental-stage and cell-type eligibility assessment
- Developmental marker prioritization
- Gene-set redundancy reduction
- Visium quality control and normalization
- Dimensionality reduction and embedding evaluation
- Developmental-program scoring
- Patient- or donor-level disease association testing
- Within-section spatial autocorrelation testing
- QC-adjusted spatial sensitivity analyses
- Published glioma metaprogram comparison
- Cross-dataset biological comparison
- Reproducibility and deliverables auditing

The patient or donor—not the individual spatial spot—was treated as the biological replicate for disease comparisons. Spatial spots were treated as repeated measurements within tissue sections.

## Principal results

Thirteen nonredundant developmental transcriptional programs were evaluated consistently across the glioma and Alzheimer analyses.

### Glioma: GSE237183

- 19 tissue sections from 11 patients
- 5 IDH-wild-type and 6 IDH-mutant patients
- 36,808 spatial spots and 21,942 genes analyzed
- All 13 developmental programs were successfully scored
- No program showed a significant IDH-status association after false-discovery-rate correction
- All 13 programs demonstrated significant spatial organization after QC adjustment
- The Cytoplasmic Translation program had the strongest adjusted spatial autocorrelation

### Alzheimer disease: GSE220442

- 6 donors: 3 Alzheimer disease and 3 controls
- 23,787 of 25,293 spots retained after compartment-aware QC
- All 13 developmental programs were successfully scored
- No program showed a significant Alzheimer-versus-control association after false-discovery-rate correction
- Seven programs retained significant spatial organization after QC adjustment
- Cytoplasmic Translation was again the most spatially organized program

### Cross-dataset comparison

- Disease-effect directions were not significantly concordant between glioma and Alzheimer disease
- Spatial organization was strongly concordant across the two disease datasets
- Spearman spatial correlation: **ρ = 0.764, p = 0.0024**
- Pearson spatial correlation: **r = 0.961**
- Seven of 13 programs were spatially significant in both datasets
- Cytoplasmic Translation was the strongest shared spatial program

These results support conserved spatial deployment of developmental programs across distinct brain diseases while providing limited evidence for shared disease-associated directional changes.

## Repository structure

```text
brain_spatial_capstone/
├── data/
│   └── metadata/       Validation reports, manifests, and metadata
├── docs/               Interpretations and analysis-decision records
├── documentation/      Project development log
├── environments/       Reproducible software-environment specifications
├── results/
│   ├── figures/        Final report-ready figures
│   └── tables/         Statistical results and audit tables
├── scripts/            Numbered Python and R analysis scripts
├── environment.yml
├── requirements-lock.txt
└── README.md
```

Large raw data, processed AnnData objects, model files, and intermediate results are excluded from Git because they can be regenerated or reacquired from their public sources.

## Reproducibility

Create the primary environment with:

```bash
conda env create -f environment.yml
conda activate brain_spatial_core
```

The numbered scripts in `scripts/` document the analysis sequence. Source datasets must be downloaded from their respective public repositories before performing a complete clean-room rerun.

Run the structural reproducibility audit with:

```bash
python scripts/48_audit_capstone_reproducibility.py
```

The final audit reported:

- Python syntax: 39/39 scripts passed
- R syntax: 9/9 scripts passed
- Required deliverables: 41/41 passed
- Manifest artifacts: 357/357 readable
- Processed AnnData structure: 56/56 passed
- Audit failures: none

The audit establishes the presence and structural readability of the saved analysis artifacts. It does not independently rerun every biological analysis.

## Important documentation

- [`docs/report_ready_interpretations.md`](docs/report_ready_interpretations.md) — report-ready interpretations of the primary results
- [`docs/analysis_decisions_log.md`](docs/analysis_decisions_log.md) — analytical decisions and rationale
- [`documentation/PROJECT_LOG.md`](documentation/PROJECT_LOG.md) — chronological project record
- [`data/metadata/capstone_reproducibility_audit.txt`](data/metadata/capstone_reproducibility_audit.txt) — final structural audit
- [`results/tables/capstone_reproducibility_manifest.csv`](results/tables/capstone_reproducibility_manifest.csv) — audited artifact manifest

## Interpretation boundaries

- Disease-association results are exploratory because the numbers of independent patients and donors are limited.
- Spatial spots are not independent biological replicates.
- Significant spatial autocorrelation indicates organized tissue localization, not disease causation.
- Harmony-integrated embeddings were used for visualization and organization assessment, not as the basis for patient-level disease inference.
- Published glioma metaprograms provide biological context rather than an independent validation dataset because they were derived from GSE237183.
- Clean-room reproduction requires downloading the public source data and rerunning the numbered workflow.

## Citation and reuse

This repository accompanies a graduate biomedical informatics capstone. Dataset-specific publications and data-accession records should be cited when reusing the workflow, figures, or results.
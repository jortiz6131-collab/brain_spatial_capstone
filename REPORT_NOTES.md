Brain Spatial Omics Capstone — Report Notes

Student: Josue Ortiz
Last updated: October 30, 2026
Current checkpoint: Major Step 6 completed; GEO spatial dataset phase is next.

Purpose of this file

This file preserves verified analysis statistics, draft report language, figure captions, interpretation cautions, and links to reproducible outputs. Update it after every major project step. Text here is working material for the final capstone report and should be revised after the GEO spatial, glioma, and neurodegenerative analyses are complete.

Project overview

This project integrates a human brain developmental single-cell reference from CELLxGENE with publicly accessible spatial transcriptomics datasets from GEO. The goals are to identify genes and transcriptional programs that vary across developmental stages, determine how these programs are spatially organized in brain tissue, evaluate their cell-type-specific expression, and assess whether early developmental programs are reactivated or disrupted in glioma and neurodegenerative disease. The final deliverables will include a reproducible analysis workflow, a curated marker and gene-program resource, statistical summaries, spatial visualizations, and a capstone report.

Current analysis status

CELLxGENE developmental reference processing and quality-control workflow completed.

Donor-level pseudobulk design and eligibility auditing completed.

Cell-type-stratified omnibus and pairwise developmental differential-expression analyses completed.

Developmental marker prioritization and shared-program construction completed.

Functional enrichment, redundancy reduction, annotation auditing, and the final developmental enrichment figure completed.

GEO developmental, glioma, and neurodegenerative spatial analyses have not yet been completed.

Spatial localization and spatial-correlation results must not be claimed until the GEO analyses are performed.

Verified quantitative results

Omnibus developmental analysis

Cell-type models: 21

Statistical tests: 192,753

Significant results using within-cell-type FDR: 39,414

Significant results using global correction: 39,646

Pairwise developmental analysis

Planned contrasts: 168

Eligible contrasts: 135

Statistical tests: 1,232,586

Candidate developmental associations: 25,211

Marker prioritization

High-confidence gene–cell-type–contrast associations: 18,437

Genes represented among high-confidence associations: 5,414

Direction-consistent shared gene–contrast program candidates: 447

Genes represented among shared program candidates: 323

Cell-type-specific candidates: 640

Top-marker panel rows: 525 (25 per each of 21 cell types)

Shared developmental core: 23 genes

Primary cell-type marker panel: 17 genes

Functional enrichment

Directional queries defined: 9

Directional queries analyzed: 8

Query skipped for fewer than five genes: 1

Enrichment tests: 35,984

Significant query–pathway associations under the primary criteria: 43

Unique significant GO pathways before cross-query redundancy interpretation: 30

Significant Hallmark pathways: 0

Significant GO Biological Process associations by direction:

Prenatal-enriched relative to neonatal/infancy: 2

Neonatal/infancy-enriched relative to early childhood: 18

Prenatal-enriched relative to adult: 23

Redundancy reduction and annotation audit

Significant GO associations reviewed: 43

Gene-overlap coefficient used to define redundancy: 0.80

Pathway associations collapsed as redundant: 30

Nonredundant representative programs retained: 13

Programs flagged for cautious interpretation: 1

Flagged term: GOBP_MUSCLE_SYSTEM_PROCESS

Reason for caution: 66.7% of its overlap genes were ribosomal genes, despite the non-translation GO label.

Draft Methods text

CELLxGENE developmental differential-expression analysis

Human brain single-cell expression data and associated developmental metadata were obtained through the CELLxGENE ecosystem. Counts were aggregated into donor-level pseudobulk profiles within developmental-stage and cell-type strata to reduce cell-level pseudoreplication. Model eligibility was audited before testing so that only contrasts with adequate donor support were analyzed. Developmental differences were evaluated with edgeR using cell-type-stratified omnibus and pairwise models. Multiple-testing correction was performed using the Benjamini–Hochberg false-discovery rate procedure. Complete results were retained separately from prioritized marker resources to preserve reproducibility and permit later sensitivity analyses.

Marker and developmental-program prioritization

Pairwise developmental results were filtered and summarized to identify high-confidence marker associations, recurrent genes, direction-consistent programs shared across cell types, and candidates with more cell-type-specific evidence. Separate tables were retained for the full marker resource, shared developmental programs, cell-type-specific candidates, and top markers within each cell type. This tiered approach created both broad transcriptional-program candidates and focused panels suitable for subsequent spatial mapping.

Functional enrichment

Direction-consistent shared developmental programs were evaluated using hypergeometric over-representation analysis against MSigDB 2026.1.Hs Hallmark and GO Biological Process collections. Each directional query used the complete set of genes tested in its corresponding developmental contrast as the statistical universe. Gene sets were limited to 10–500 genes after intersection with the tested universe. Queries required at least five genes, and significant associations required Benjamini–Hochberg FDR below 0.05 and at least three overlapping genes. Exact MSigDB memberships, database version information, query definitions, and session information were saved to support reproducibility.

Pathway-redundancy reduction

Because GO terms frequently share genes and represent nested annotations, significant GO results were grouped independently within each developmental direction using the Szymkiewicz–Simpson overlap coefficient. Pathways were processed from lowest to highest FDR, and a pathway was assigned to an existing cluster when at least 80% of the genes in the smaller overlap set were shared with the cluster representative. The lowest-FDR term was retained as the representative pathway. The complete pathway-to-cluster mapping was preserved as an audit table, while nonredundant representatives were used for the main report figure.

Annotation-caution rule

To prevent misleading interpretation of non-neural pathway labels driven mainly by ribosomal genes, representative pathways were screened using a documented gene-based rule. A non-translation pathway was marked for cautious interpretation when at least 50% of its overlapping genes began with the RPL or RPS ribosomal-gene prefixes. This rule flagged the muscle-system process term without removing it from the complete result resource.

Draft Results text

Developmental differential expression and marker prioritization

Cell-type-stratified developmental modeling produced 192,753 omnibus tests across 21 eligible models and 1,232,586 pairwise tests across 135 eligible contrasts. Pairwise analysis identified 25,211 candidate developmental associations. Subsequent prioritization retained 18,437 high-confidence gene–cell-type–contrast associations representing 5,414 genes. Direction-consistency analysis identified 447 shared gene–contrast program candidates representing 323 genes, while 640 candidates showed more cell-type-specific evidence. These results were organized into full, shared, cell-type-specific, and top-marker resources for downstream spatial evaluation.

Developmental functional enrichment

Functional enrichment of direction-consistent developmental programs performed 35,984 tests and identified 43 significant GO Biological Process associations. No Hallmark gene set met the complete FDR and overlap criteria. Significant GO associations were concentrated in three directional comparisons: two prenatal-enriched associations relative to neonatal/infancy, 18 neonatal/infancy-enriched associations relative to early childhood, and 23 prenatal-enriched associations relative to adulthood.

Nonredundant developmental programs

Gene-overlap reduction consolidated the 43 significant GO associations into 13 nonredundant representative programs. Prenatal-enriched findings included nervous-system development, spinal-cord development, axon development, regulation of neuron-projection development, neuronal migration, taxis, telencephalon development, cytoplasmic translation, and CRD-mediated mRNA stabilization. Neonatal/infancy-enriched findings included cytoplasmic translation, sympathetic nervous-system development, and microtubule polymerization or depolymerization. Cytoplasmic translation was strongly enriched in both prenatal-versus-adult and neonatal/infancy-versus-early-childhood comparisons, supporting a prominent early developmental protein-synthesis program.

Annotation audit

Several initially significant fusion- and muscle-related GO terms were driven by overlapping ribosomal genes rather than clearly distinct tissue-specific programs. Redundancy reduction removed most of these repeated annotations. One remaining muscle-system process term was marked for cautious interpretation because 66.7% of its overlap genes were ribosomal. The term was retained for transparency but should not be interpreted as evidence of muscle differentiation in developing brain tissue.

Plain-language explanation

The analysis first identified genes that change with brain developmental stage within specific cell types. It then asked whether groups of those genes participate in recognizable biological processes. Many pathway names were different labels for nearly the same genes, so they were consolidated using a reproducible overlap rule. The resulting programs indicate that prenatal and neonatal brain stages show strong protein-production, neuronal-growth, migration, guidance, cytoskeletal, and regional brain-development activity. These programs will next be tested for spatial organization and for similarities or differences in glioma and neurodegenerative tissue.

Working interpretation

Early developmental stages show strong cytoplasmic-translation and ribosomal programs.

Prenatal programs include nervous-system, spinal-cord, axon, neuronal-projection, migration, and telencephalon-development signals.

Neonatal/infancy programs include translation, microtubule dynamics, and sympathetic nervous-system development.

Shared developmental programs are candidates for spatial scoring in GEO tissue sections.

Developmental enrichment does not yet demonstrate spatial localization.

Expression associations do not prove causal activation or repression.

Repeated or unexpected GO labels must be interpreted using their contributing genes rather than their names alone.

Working figure captions

Final developmental enrichment figure

Developmental programs enriched during early human brain stages. Dot plot of 13 nonredundant GO Biological Process representatives derived from direction-consistent CELLxGENE developmental programs. The horizontal axis shows log2 fold enrichment, point size indicates the number of overlapping query genes, and color represents −log10 of the within-query Benjamini–Hochberg FDR. Pathways were consolidated using a gene-overlap coefficient threshold of 0.80. The dagger marks a non-translation GO term for which at least 50% of the overlap genes were ribosomal and that should therefore be interpreted cautiously.

Developmental program-direction heatmap

Direction and recurrence of prioritized developmental gene programs. Heatmap summarizing the direction of prioritized gene-expression changes across eligible developmental-stage contrasts. Rows represent recurrent program genes and columns represent stage comparisons. Direction-consistent patterns were used to define shared developmental programs for functional enrichment and later spatial scoring.

Recurrent developmental genes

Genes recurrently associated with developmental-stage differences. Ranked visualization of genes supported across multiple eligible cell types and developmental contrasts. Recurrence was used as one component of developmental-marker prioritization; recurrence alone was not treated as evidence of spatial localization.

Cell-type-specific candidate counts

Distribution of cell-type-specific developmental marker candidates. Counts of prioritized developmental associations with evidence concentrated within individual cell types. These candidates complement the shared-program resource and will support cell-type-stratified spatial analyses.

Limitations to preserve for the report

Donor availability and developmental-stage coverage differ across cell types, limiting eligibility for some contrasts.

Pseudobulk analysis improves donor-level inference but cannot remove every source of study or metadata heterogeneity.

Changes in cell abundance and cell-intrinsic expression may both contribute to developmental patterns.

GO collections are hierarchical and redundant; pathway names can be misleading without inspecting contributing genes.

Absence of significant Hallmark results does not establish absence of broader biological activity, particularly for small directional queries.

The current findings come from the CELLxGENE developmental reference and require spatial validation in independent GEO datasets.

Spatial transcriptomics technologies differ in resolution, capture chemistry, preprocessing, and cell-type deconvolution performance.

Cross-dataset comparisons among development, glioma, and neurodegeneration must account for platform and tissue differences.

Current results are associative and do not demonstrate causal activation, disease mechanisms, or clinical utility.

Reproducible artifact map

Core scripts for the completed developmental statistical phase

scripts/15_...R — developmental design audit

scripts/16_...R — edgeR-ready pseudobulk export

scripts/17_...R — omnibus edgeR analysis

scripts/18_...R — pairwise edgeR contrasts

scripts/19_prioritize_developmental_markers.R — marker and program prioritization

scripts/20_run_developmental_program_enrichment.R — Hallmark and GO enrichment

scripts/21_reduce_developmental_enrichment_redundancy.R — GO redundancy reduction

scripts/22_build_final_developmental_enrichment_figure.R — annotation audit and final figure

The exact filenames for Scripts 15–18 should be copied from the local scripts/ directory before final submission.

Primary current outputs

results/tables/cellxgene_developmental_shared_program_candidates.csv

results/tables/cellxgene_developmental_celltype_specific_candidates.csv

results/tables/cellxgene_developmental_top_markers_by_celltype.csv

results/tables/cellxgene_developmental_marker_gene_resource.csv

results/tables/cellxgene_developmental_enrichment_significant.csv

results/tables/cellxgene_developmental_enrichment_redundancy_map.csv

results/tables/cellxgene_developmental_nonredundant_gene_programs.csv

results/tables/cellxgene_developmental_report_pathways.csv

results/tables/cellxgene_developmental_report_pathways_annotated.csv

results/figures/cellxgene_developmental_final_gobp_dotplot.png

Validation and reproducibility records

data/metadata/cellxgene_developmental_marker_prioritization_validation.txt

data/metadata/cellxgene_developmental_enrichment_validation.txt

data/metadata/cellxgene_developmental_enrichment_redundancy_validation.txt

data/metadata/cellxgene_developmental_final_figure_validation.txt

Corresponding session-information files in data/metadata/

Literature support still needed

The final narrative should be supported with literature published from 2021 onward wherever possible. The literature review should cover:

Human brain developmental single-cell atlases

CELLxGENE Census and reproducible atlas-scale analysis

Pseudobulk differential-expression methodology

Spatial transcriptomics in developing human brain

Spatial glioma ecosystems and developmental-program reactivation

Spatial neurodegeneration studies

Axon guidance, neuronal migration, microtubule dynamics, and translational control during brain development

Cross-platform spatial transcriptomics integration and cell-type deconvolution

Foundational software citations may require older original publications; verify how these should be handled separately from the 2021-and-later narrative literature requirement.

Next analytical phase: Major Step 7

Conduct a semi-systematic GEO and literature search for eligible spatial transcriptomics datasets.

Create explicit inclusion and exclusion criteria.

Build a dataset-screening table and public-accession manifest.

Select at least one suitable dataset for each required arm:

Developmental or non-diseased brain spatial reference

Glioma spatial dataset

Neurodegenerative spatial dataset

Verify availability of expression matrices, spatial coordinates, tissue images, sample metadata, and donor/condition information.

Record platform, genome build, tissue region, sample size, spatial resolution, and preprocessing state.

Download data reproducibly and validate checksums before beginning spatial analysis.

Project-log checkpoint

October 30, 2026 — Developmental functional enrichment and reporting checkpoint: Completed functional enrichment of direction-consistent CELLxGENE developmental gene programs using MSigDB Hallmark and GO Biological Process collections. The workflow performed 35,984 tests and identified 43 significant GO associations. A reproducible gene-overlap procedure consolidated these into 13 nonredundant programs, and an automated annotation audit flagged one ribosomal-driven term for cautious interpretation. Created validated enrichment tables, reusable gene-program resources, session records, and a final report-ready visualization. Major Step 6 is complete; GEO spatial dataset screening and acquisition will begin in Major Step 7.
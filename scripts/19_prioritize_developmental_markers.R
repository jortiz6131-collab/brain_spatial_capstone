#!/usr/bin/env Rscript

# Prioritize developmental marker candidates from Script 18 for downstream
# pathway analysis, spatial mapping, and comparison with disease datasets.

suppressPackageStartupMessages({
  library(data.table)
  library(ggplot2)
})

options(stringsAsFactors = FALSE)


# -----------------------------------------------------------------------------
# Locate the project and define inputs/outputs.
# -----------------------------------------------------------------------------

command_args <- commandArgs(trailingOnly = FALSE)
file_arg <- grep("^--file=", command_args, value = TRUE)

if (length(file_arg) != 1L) {
  stop("Could not determine the script path from Rscript arguments.")
}

script_path <- normalizePath(
  sub("^--file=", "", file_arg),
  mustWork = TRUE
)

project_root <- dirname(dirname(script_path))

table_dir <- file.path(project_root, "results", "tables")
figure_dir <- file.path(project_root, "results", "figures")
metadata_dir <- file.path(project_root, "data", "metadata")

dir.create(table_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(figure_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(metadata_dir, recursive = TRUE, showWarnings = FALSE)

candidate_input_path <- file.path(
  table_dir,
  "cellxgene_edger_pairwise_candidate_markers.csv.gz"
)

gene_resource_path <- file.path(
  table_dir,
  "cellxgene_developmental_marker_gene_resource.csv"
)

gene_contrast_path <- file.path(
  table_dir,
  "cellxgene_developmental_marker_gene_contrast_summary.csv"
)

shared_program_path <- file.path(
  table_dir,
  "cellxgene_developmental_shared_program_candidates.csv"
)

celltype_specific_path <- file.path(
  table_dir,
  "cellxgene_developmental_celltype_specific_candidates.csv"
)

top_by_celltype_path <- file.path(
  table_dir,
  "cellxgene_developmental_top_markers_by_celltype.csv"
)

recurrent_png_path <- file.path(
  figure_dir,
  "cellxgene_developmental_top_recurrent_genes.png"
)

recurrent_pdf_path <- file.path(
  figure_dir,
  "cellxgene_developmental_top_recurrent_genes.pdf"
)

direction_heatmap_png_path <- file.path(
  figure_dir,
  "cellxgene_developmental_program_direction_heatmap.png"
)

direction_heatmap_pdf_path <- file.path(
  figure_dir,
  "cellxgene_developmental_program_direction_heatmap.pdf"
)

specific_count_png_path <- file.path(
  figure_dir,
  "cellxgene_developmental_celltype_specific_candidate_counts.png"
)

specific_count_pdf_path <- file.path(
  figure_dir,
  "cellxgene_developmental_celltype_specific_candidate_counts.pdf"
)

validation_path <- file.path(
  metadata_dir,
  "cellxgene_developmental_marker_prioritization_validation.txt"
)

session_path <- file.path(
  metadata_dir,
  "R_sessionInfo_step6_marker_prioritization.txt"
)


# -----------------------------------------------------------------------------
# Analysis constants.
# -----------------------------------------------------------------------------

global_fdr_threshold <- 0.05
absolute_log2_fold_change_threshold <- 1
minimum_log_cpm <- 3

minimum_shared_cell_types <- 5L
minimum_broad_cell_types <- 10L
minimum_direction_consistency <- 0.80

celltype_specific_absolute_log2_fold_change <- 2

top_recurrent_genes_to_plot <- 25L
top_program_genes_to_plot <- 30L
top_markers_per_cell_type <- 25L

evidence_order <- c(
  "primary",
  "secondary",
  "exploratory"
)


# -----------------------------------------------------------------------------
# Helper functions.
# -----------------------------------------------------------------------------

collapse_unique_values <- function(values) {
  values <- as.character(values)
  values <- values[!is.na(values) & nzchar(values)]

  if (length(values) == 0L) {
    return("")
  }

  paste(sort(unique(values)), collapse = "; ")
}


best_evidence_scope <- function(values) {
  values <- unique(as.character(values))
  matched_positions <- match(values, evidence_order)
  matched_positions <- matched_positions[!is.na(matched_positions)]

  if (length(matched_positions) == 0L) {
    return("unclassified")
  }

  evidence_order[min(matched_positions)]
}


replace_numeric_na_with_zero <- function(table, columns) {
  existing_columns <- intersect(columns, names(table))

  for (column_name in existing_columns) {
    replacement_value <- if (is.integer(table[[column_name]])) 0L else 0

    set(
      table,
      i = which(is.na(table[[column_name]])),
      j = column_name,
      value = replacement_value
    )
  }

  invisible(table)
}


# -----------------------------------------------------------------------------
# Read and validate the Script 18 candidate-marker table.
# -----------------------------------------------------------------------------

if (!file.exists(candidate_input_path)) {
  stop(
    "Script 18 candidate-marker table was not found: ",
    candidate_input_path
  )
}

candidate_table <- fread(candidate_input_path)

required_columns <- c(
  "analysis_cell_type",
  "analysis_lineage",
  "de_analysis_scope",
  "contrast_evidence_scope",
  "contrast_order",
  "contrast_id",
  "contrast_type",
  "contrast_label",
  "reference_stage",
  "comparison_stage",
  "gene_id",
  "feature_name",
  "feature_biotype",
  "logFC",
  "abs_logFC",
  "logCPM",
  "PValue",
  "FDR_within_contrast",
  "FDR_within_celltype_pairwise",
  "FDR_global_pairwise",
  "candidate_marker_within_contrast",
  "candidate_marker_celltype_adjusted",
  "candidate_marker_global_adjusted"
)

missing_columns <- setdiff(required_columns, names(candidate_table))

if (length(missing_columns) > 0L) {
  stop(
    "Candidate-marker table is missing required columns: ",
    paste(missing_columns, collapse = ", ")
  )
}

if (nrow(candidate_table) == 0L) {
  stop("Candidate-marker table contains no rows.")
}

critical_columns <- c(
  "analysis_cell_type",
  "contrast_id",
  "gene_id",
  "feature_name",
  "logFC",
  "abs_logFC",
  "logCPM",
  "FDR_within_contrast",
  "FDR_global_pairwise"
)

if (anyNA(candidate_table[, ..critical_columns])) {
  stop("Candidate-marker table contains missing values in critical columns.")
}

if (anyDuplicated(
  candidate_table[, .(analysis_cell_type, contrast_id, gene_id)]
)) {
  stop(
    "Candidate-marker table contains duplicated ",
    "cell-type/contrast/gene keys."
  )
}

if (!all(candidate_table$candidate_marker_within_contrast)) {
  stop(
    "The Script 18 candidate table includes rows that do not satisfy ",
    "the within-contrast candidate definition."
  )
}

if (any(
  candidate_table$FDR_within_contrast < 0 |
    candidate_table$FDR_within_contrast > 1 |
    candidate_table$FDR_global_pairwise < 0 |
    candidate_table$FDR_global_pairwise > 1
)) {
  stop("At least one FDR value is outside the interval from 0 to 1.")
}

absolute_logfc_difference <- abs(
  candidate_table$abs_logFC - abs(candidate_table$logFC)
)

if (any(absolute_logfc_difference > 1e-8)) {
  stop("The abs_logFC column is inconsistent with the logFC column.")
}

candidate_table[, contrast_evidence_scope := factor(
  contrast_evidence_scope,
  levels = evidence_order,
  ordered = TRUE
)]

if (anyNA(candidate_table$contrast_evidence_scope)) {
  stop("At least one contrast evidence scope is unrecognized.")
}

candidate_table[, contrast_evidence_scope := as.character(
  contrast_evidence_scope
)]

setorder(
  candidate_table,
  analysis_cell_type,
  contrast_order,
  FDR_within_contrast,
  -abs_logFC
)

message(
  "Validated ",
  format(nrow(candidate_table), big.mark = ","),
  " Script 18 candidate-marker associations."
)


# -----------------------------------------------------------------------------
# Apply transparent prioritization flags without changing Script 18 results.
# -----------------------------------------------------------------------------

candidate_table[, passes_global_fdr := (
  FDR_global_pairwise < global_fdr_threshold
)]

candidate_table[, passes_expression_floor := (
  logCPM >= minimum_log_cpm
)]

candidate_table[, passes_effect_size_floor := (
  abs_logFC >= absolute_log2_fold_change_threshold
)]

candidate_table[, passes_high_confidence_filters := (
  candidate_marker_within_contrast &
    passes_global_fdr &
    passes_expression_floor &
    passes_effect_size_floor
)]

candidate_table[, passes_primary_high_confidence_filters := (
  passes_high_confidence_filters &
    contrast_evidence_scope == "primary"
)]

candidate_table[, direction_sign := fifelse(
  logFC > 0,
  1L,
  fifelse(logFC < 0, -1L, 0L)
)]

high_confidence_table <- candidate_table[
  passes_high_confidence_filters == TRUE
]

if (nrow(high_confidence_table) == 0L) {
  stop("No rows passed the high-confidence prioritization filters.")
}


# -----------------------------------------------------------------------------
# Build a gene-level resource table for downstream dataset integration.
# -----------------------------------------------------------------------------

all_gene_summary <- candidate_table[
  ,
  .(
    all_candidate_associations = .N,
    all_candidate_cell_types = uniqueN(analysis_cell_type),
    all_candidate_lineages = uniqueN(analysis_lineage),
    all_candidate_contrasts = uniqueN(contrast_id),
    all_candidate_primary_associations = sum(
      contrast_evidence_scope == "primary"
    ),
    all_candidate_secondary_associations = sum(
      contrast_evidence_scope == "secondary"
    ),
    all_candidate_exploratory_associations = sum(
      contrast_evidence_scope == "exploratory"
    ),
    all_candidate_median_abs_log2fc = median(abs_logFC),
    all_candidate_max_abs_log2fc = max(abs_logFC),
    all_candidate_median_logcpm = median(logCPM),
    all_candidate_min_within_contrast_fdr = min(FDR_within_contrast),
    represented_cell_types = collapse_unique_values(analysis_cell_type),
    represented_lineages = collapse_unique_values(analysis_lineage),
    represented_contrasts = collapse_unique_values(contrast_id)
  ),
  by = .(
    gene_id,
    feature_name,
    feature_biotype
  )
]

global_gene_summary <- candidate_table[
  passes_global_fdr == TRUE,
  .(
    global_fdr_associations = .N,
    global_fdr_cell_types = uniqueN(analysis_cell_type),
    global_fdr_lineages = uniqueN(analysis_lineage),
    global_fdr_contrasts = uniqueN(contrast_id),
    global_fdr_median_abs_log2fc = median(abs_logFC),
    global_fdr_max_abs_log2fc = max(abs_logFC),
    global_fdr_median_logcpm = median(logCPM),
    minimum_global_pairwise_fdr = min(FDR_global_pairwise)
  ),
  by = .(
    gene_id,
    feature_name,
    feature_biotype
  )
]

high_confidence_gene_summary <- high_confidence_table[
  ,
  .(
    high_confidence_associations = .N,
    high_confidence_cell_types = uniqueN(analysis_cell_type),
    high_confidence_lineages = uniqueN(analysis_lineage),
    high_confidence_contrasts = uniqueN(contrast_id),
    high_confidence_primary_associations = sum(
      contrast_evidence_scope == "primary"
    ),
    high_confidence_secondary_associations = sum(
      contrast_evidence_scope == "secondary"
    ),
    high_confidence_exploratory_associations = sum(
      contrast_evidence_scope == "exploratory"
    ),
    high_confidence_median_abs_log2fc = median(abs_logFC),
    high_confidence_max_abs_log2fc = max(abs_logFC),
    high_confidence_median_logcpm = median(logCPM),
    high_confidence_min_global_fdr = min(FDR_global_pairwise),
    high_confidence_represented_cell_types = collapse_unique_values(
      analysis_cell_type
    ),
    high_confidence_represented_contrasts = collapse_unique_values(
      contrast_id
    )
  ),
  by = .(
    gene_id,
    feature_name,
    feature_biotype
  )
]

gene_resource <- merge(
  all_gene_summary,
  global_gene_summary,
  by = c("gene_id", "feature_name", "feature_biotype"),
  all.x = TRUE,
  sort = FALSE
)

gene_resource <- merge(
  gene_resource,
  high_confidence_gene_summary,
  by = c("gene_id", "feature_name", "feature_biotype"),
  all.x = TRUE,
  sort = FALSE
)

count_columns <- c(
  "global_fdr_associations",
  "global_fdr_cell_types",
  "global_fdr_lineages",
  "global_fdr_contrasts",
  "high_confidence_associations",
  "high_confidence_cell_types",
  "high_confidence_lineages",
  "high_confidence_contrasts",
  "high_confidence_primary_associations",
  "high_confidence_secondary_associations",
  "high_confidence_exploratory_associations"
)

replace_numeric_na_with_zero(gene_resource, count_columns)

gene_resource[, high_confidence_represented_cell_types := fifelse(
  is.na(high_confidence_represented_cell_types),
  "",
  high_confidence_represented_cell_types
)]

gene_resource[, high_confidence_represented_contrasts := fifelse(
  is.na(high_confidence_represented_contrasts),
  "",
  high_confidence_represented_contrasts
)]

gene_resource[, shared_program_recurrence_candidate := (
  high_confidence_cell_types >= minimum_shared_cell_types
)]

gene_resource[, broadly_recurrent_candidate := (
  high_confidence_cell_types >= minimum_broad_cell_types
)]

gene_resource[, celltype_restricted_global_candidate := (
  global_fdr_cell_types == 1L
)]

gene_resource[, prioritization_tier := fcase(
  high_confidence_cell_types >= minimum_broad_cell_types,
  "Tier A: broadly recurrent (10+ cell types)",
  high_confidence_cell_types >= minimum_shared_cell_types,
  "Tier B: recurrent (5-9 cell types)",
  high_confidence_cell_types >= 2L,
  "Tier C: multi-cell-type (2-4 cell types)",
  high_confidence_cell_types == 1L,
  "Tier D: high-confidence cell-type-restricted",
  default = "Not retained by high-confidence filters"
)]

setorder(
  gene_resource,
  -high_confidence_cell_types,
  -high_confidence_primary_associations,
  -high_confidence_contrasts,
  -high_confidence_median_abs_log2fc,
  high_confidence_min_global_fdr,
  feature_name
)

gene_resource[, overall_priority_rank := seq_len(.N)]

setcolorder(
  gene_resource,
  c(
    "overall_priority_rank",
    "gene_id",
    "feature_name",
    "feature_biotype",
    "prioritization_tier",
    "shared_program_recurrence_candidate",
    "broadly_recurrent_candidate",
    "celltype_restricted_global_candidate",
    setdiff(
      names(gene_resource),
      c(
        "overall_priority_rank",
        "gene_id",
        "feature_name",
        "feature_biotype",
        "prioritization_tier",
        "shared_program_recurrence_candidate",
        "broadly_recurrent_candidate",
        "celltype_restricted_global_candidate"
      )
    )
  )
)


# -----------------------------------------------------------------------------
# Summarize direction consistency for every gene and developmental contrast.
# -----------------------------------------------------------------------------

gene_contrast_summary <- high_confidence_table[
  ,
  .(
    high_confidence_associations = .N,
    high_confidence_cell_types = uniqueN(analysis_cell_type),
    high_confidence_lineages = uniqueN(analysis_lineage),
    positive_celltype_associations = sum(logFC > 0),
    negative_celltype_associations = sum(logFC < 0),
    median_log2fc = median(logFC),
    median_abs_log2fc = median(abs_logFC),
    maximum_abs_log2fc = max(abs_logFC),
    median_logcpm = median(logCPM),
    minimum_global_pairwise_fdr = min(FDR_global_pairwise),
    best_evidence_scope = best_evidence_scope(
      contrast_evidence_scope
    ),
    represented_cell_types = collapse_unique_values(analysis_cell_type),
    represented_lineages = collapse_unique_values(analysis_lineage)
  ),
  by = .(
    gene_id,
    feature_name,
    feature_biotype,
    contrast_order,
    contrast_id,
    contrast_type,
    contrast_label,
    reference_stage,
    comparison_stage
  )
]

gene_contrast_summary[, dominant_direction := fcase(
  positive_celltype_associations > negative_celltype_associations,
  paste0("Higher in ", comparison_stage),
  negative_celltype_associations > positive_celltype_associations,
  paste0("Lower in ", comparison_stage),
  default = "Tied across cell types"
)]

gene_contrast_summary[, direction_consistency := (
  pmax(
    positive_celltype_associations,
    negative_celltype_associations
  ) / high_confidence_associations
)]

gene_contrast_summary[, direction_consistent_shared_program := (
  high_confidence_cell_types >= minimum_shared_cell_types &
    direction_consistency >= minimum_direction_consistency
)]

setorder(
  gene_contrast_summary,
  contrast_order,
  -direction_consistent_shared_program,
  -high_confidence_cell_types,
  -direction_consistency,
  -median_abs_log2fc,
  feature_name
)

gene_contrast_summary[
  ,
  contrast_priority_rank := seq_len(.N),
  by = contrast_id
]

shared_program_candidates <- gene_contrast_summary[
  direction_consistent_shared_program == TRUE
]

setorder(
  shared_program_candidates,
  contrast_order,
  -high_confidence_cell_types,
  -direction_consistency,
  -median_abs_log2fc,
  minimum_global_pairwise_fdr,
  feature_name
)


# -----------------------------------------------------------------------------
# Identify conservative cell-type-specific candidates requiring validation.
# -----------------------------------------------------------------------------

specific_row_table <- merge(
  high_confidence_table,
  gene_resource[
    ,
    .(
      gene_id,
      feature_name,
      global_fdr_cell_types,
      high_confidence_cell_types
    )
  ],
  by = c("gene_id", "feature_name"),
  all.x = TRUE,
  sort = FALSE
)

specific_row_table <- specific_row_table[
  global_fdr_cell_types == 1L &
    high_confidence_cell_types == 1L &
    abs_logFC >= celltype_specific_absolute_log2_fold_change
]

celltype_specific_candidates <- specific_row_table[
  ,
  .(
    high_confidence_associations = .N,
    represented_contrasts = uniqueN(contrast_id),
    primary_associations = sum(contrast_evidence_scope == "primary"),
    secondary_associations = sum(contrast_evidence_scope == "secondary"),
    exploratory_associations = sum(
      contrast_evidence_scope == "exploratory"
    ),
    median_log2fc = median(logFC),
    median_abs_log2fc = median(abs_logFC),
    maximum_abs_log2fc = max(abs_logFC),
    median_logcpm = median(logCPM),
    minimum_global_pairwise_fdr = min(FDR_global_pairwise),
    best_evidence_scope = best_evidence_scope(
      contrast_evidence_scope
    ),
    contrast_ids = collapse_unique_values(contrast_id),
    contrast_labels = collapse_unique_values(contrast_label)
  ),
  by = .(
    gene_id,
    feature_name,
    feature_biotype,
    analysis_cell_type,
    analysis_lineage
  )
]

celltype_specific_candidates[, interpretation_flag := paste(
  "Candidate cell-type specificity; requires spatial, literature,",
  "and external-dataset validation"
)]

celltype_specific_candidates[, best_evidence_scope := factor(
  best_evidence_scope,
  levels = evidence_order,
  ordered = TRUE
)]

setorder(
  celltype_specific_candidates,
  best_evidence_scope,
  -represented_contrasts,
  -maximum_abs_log2fc,
  -median_logcpm,
  minimum_global_pairwise_fdr,
  feature_name
)

celltype_specific_candidates[
  ,
  celltype_specific_priority_rank := seq_len(.N)
]

celltype_specific_candidates[, best_evidence_scope := as.character(
  best_evidence_scope
)]


# -----------------------------------------------------------------------------
# Select reproducible top-marker panels within each cell type.
# -----------------------------------------------------------------------------

top_by_celltype <- high_confidence_table[
  ,
  .(
    high_confidence_associations = .N,
    represented_contrasts = uniqueN(contrast_id),
    primary_associations = sum(contrast_evidence_scope == "primary"),
    secondary_associations = sum(contrast_evidence_scope == "secondary"),
    exploratory_associations = sum(
      contrast_evidence_scope == "exploratory"
    ),
    median_log2fc = median(logFC),
    median_abs_log2fc = median(abs_logFC),
    maximum_abs_log2fc = max(abs_logFC),
    median_logcpm = median(logCPM),
    minimum_global_pairwise_fdr = min(FDR_global_pairwise),
    best_evidence_scope = best_evidence_scope(
      contrast_evidence_scope
    ),
    contrast_ids = collapse_unique_values(contrast_id),
    contrast_labels = collapse_unique_values(contrast_label)
  ),
  by = .(
    analysis_cell_type,
    analysis_lineage,
    gene_id,
    feature_name,
    feature_biotype
  )
]

setorder(
  top_by_celltype,
  analysis_cell_type,
  -represented_contrasts,
  -primary_associations,
  -median_abs_log2fc,
  -median_logcpm,
  minimum_global_pairwise_fdr,
  feature_name
)

top_by_celltype[, within_celltype_priority_rank := seq_len(.N), by = .(
  analysis_cell_type
)]

top_by_celltype <- top_by_celltype[
  within_celltype_priority_rank <= top_markers_per_cell_type
]


# -----------------------------------------------------------------------------
# Save all prioritization tables.
# -----------------------------------------------------------------------------

fwrite(gene_resource, gene_resource_path)
fwrite(gene_contrast_summary, gene_contrast_path)
fwrite(shared_program_candidates, shared_program_path)
fwrite(celltype_specific_candidates, celltype_specific_path)
fwrite(top_by_celltype, top_by_celltype_path)


# -----------------------------------------------------------------------------
# Figure 1: most recurrent high-confidence developmental genes.
# -----------------------------------------------------------------------------

recurrent_plot_table <- gene_resource[
  high_confidence_associations > 0
][
  order(
    -high_confidence_cell_types,
    -high_confidence_contrasts,
    -high_confidence_median_abs_log2fc,
    feature_name
  )
]

recurrent_plot_table <- head(
  recurrent_plot_table,
  top_recurrent_genes_to_plot
)

recurrent_plot_table[, feature_name := factor(
  feature_name,
  levels = rev(feature_name)
)]

recurrent_plot <- ggplot(
  recurrent_plot_table,
  aes(
    x = high_confidence_cell_types,
    y = feature_name,
    fill = high_confidence_median_abs_log2fc
  )
) +
  geom_col(width = 0.78) +
  geom_text(
    aes(
      label = paste0(
        high_confidence_contrasts,
        " contrast",
        fifelse(high_confidence_contrasts == 1L, "", "s")
      )
    ),
    hjust = -0.08,
    size = 3.1
  ) +
  scale_fill_viridis_c(option = "C") +
  scale_x_continuous(
    breaks = seq(0, max(recurrent_plot_table$high_confidence_cell_types), 2),
    expand = expansion(mult = c(0, 0.25))
  ) +
  coord_cartesian(clip = "off") +
  labs(
    title = "Most recurrent high-confidence developmental marker genes",
    subtitle = paste0(
      "Global BH FDR < ",
      global_fdr_threshold,
      ", |log2FC| >= ",
      absolute_log2_fold_change_threshold,
      ", and logCPM >= ",
      minimum_log_cpm
    ),
    x = "Number of cell types with a high-confidence association",
    y = "Gene",
    fill = "Median\n|log2FC|"
  ) +
  theme_minimal(base_size = 11) +
  theme(
    panel.grid.major.y = element_blank(),
    panel.grid.minor = element_blank(),
    plot.margin = margin(5.5, 65, 5.5, 5.5)
  )

ggsave(
  recurrent_png_path,
  plot = recurrent_plot,
  width = 11,
  height = 9,
  dpi = 300
)

ggsave(
  recurrent_pdf_path,
  plot = recurrent_plot,
  width = 11,
  height = 9
)


# -----------------------------------------------------------------------------
# Figure 2: direction-consistent developmental programs across contrasts.
# -----------------------------------------------------------------------------

selected_shared_program_gene_ids <- unique(
  shared_program_candidates$gene_id
)

program_gene_ranking <- gene_resource[
  gene_id %in% selected_shared_program_gene_ids
][
  order(
    -high_confidence_cell_types,
    -high_confidence_contrasts,
    -high_confidence_median_abs_log2fc,
    feature_name
  )
]

program_gene_ranking <- head(
  program_gene_ranking,
  top_program_genes_to_plot
)

selected_program_gene_ids <- program_gene_ranking$gene_id

if (length(selected_program_gene_ids) == 0L) {
  stop("No recurrent genes were available for the program heatmap.")
}

heatmap_table <- gene_contrast_summary[
  gene_id %in% selected_program_gene_ids
]

contrast_metadata <- unique(
  candidate_table[
    ,
    .(
      contrast_order,
      contrast_id,
      contrast_label
    )
  ]
)

setorder(contrast_metadata, contrast_order)

heatmap_grid <- CJ(
  gene_id = selected_program_gene_ids,
  contrast_id = contrast_metadata$contrast_id,
  unique = TRUE
)

heatmap_table <- merge(
  heatmap_grid,
  heatmap_table,
  by = c("gene_id", "contrast_id"),
  all.x = TRUE,
  sort = FALSE
)

heatmap_table <- merge(
  heatmap_table,
  program_gene_ranking[
    ,
    .(
      gene_id,
      plotted_feature_name = as.character(feature_name),
      overall_program_cell_types = high_confidence_cell_types
    )
  ],
  by = "gene_id",
  all.x = TRUE,
  sort = FALSE
)

heatmap_table <- merge(
  heatmap_table,
  contrast_metadata,
  by = "contrast_id",
  all.x = TRUE,
  suffixes = c("", "_metadata"),
  sort = FALSE
)

heatmap_table[, contrast_order := fifelse(
  is.na(contrast_order),
  contrast_order_metadata,
  contrast_order
)]

heatmap_table[, contrast_label := fifelse(
  is.na(contrast_label),
  contrast_label_metadata,
  contrast_label
)]

heatmap_table[, plot_log2fc := pmax(
  pmin(median_log2fc, 4),
  -4
)]

heatmap_table[, celltype_count_label := fifelse(
  is.na(high_confidence_cell_types),
  "",
  as.character(high_confidence_cell_types)
)]

gene_plot_order <- rev(program_gene_ranking$feature_name)

heatmap_table[, plotted_feature_name := factor(
  plotted_feature_name,
  levels = gene_plot_order
)]

heatmap_table[, contrast_label := factor(
  contrast_label,
  levels = contrast_metadata$contrast_label
)]

program_heatmap <- ggplot(
  heatmap_table,
  aes(
    x = contrast_label,
    y = plotted_feature_name,
    fill = plot_log2fc
  )
) +
  geom_tile(color = "white", linewidth = 0.35) +
  geom_text(
    aes(label = celltype_count_label),
    size = 2.7
  ) +
  scale_fill_gradient2(
    low = "#2166AC",
    mid = "white",
    high = "#B2182B",
    midpoint = 0,
    limits = c(-4, 4),
    na.value = "#E0E0E0"
  ) +
  labs(
    title = "Direction of recurrent developmental marker programs",
    subtitle = paste(
      "Fill shows median log2FC across cell types (clipped at +/-4);",
      "numbers show contributing cell types; gray indicates no retained signal"
    ),
    x = "Developmental-stage contrast",
    y = "Gene",
    fill = "Median\nlog2FC"
  ) +
  theme_minimal(base_size = 10.5) +
  theme(
    panel.grid = element_blank(),
    axis.text.x = element_text(
      angle = 38,
      hjust = 1,
      vjust = 1
    )
  )

ggsave(
  direction_heatmap_png_path,
  plot = program_heatmap,
  width = 14,
  height = 10,
  dpi = 300
)

ggsave(
  direction_heatmap_pdf_path,
  plot = program_heatmap,
  width = 14,
  height = 10
)


# -----------------------------------------------------------------------------
# Figure 3: conservative cell-type-specific candidate counts.
# -----------------------------------------------------------------------------

specific_count_table <- celltype_specific_candidates[
  ,
  .(candidate_genes = uniqueN(gene_id)),
  by = analysis_cell_type
]

all_cell_types <- sort(unique(candidate_table$analysis_cell_type))

specific_count_table <- merge(
  data.table(analysis_cell_type = all_cell_types),
  specific_count_table,
  by = "analysis_cell_type",
  all.x = TRUE,
  sort = FALSE
)

specific_count_table[is.na(candidate_genes), candidate_genes := 0L]

setorder(
  specific_count_table,
  candidate_genes,
  analysis_cell_type
)

specific_count_table[, analysis_cell_type := factor(
  analysis_cell_type,
  levels = analysis_cell_type
)]

specific_count_plot <- ggplot(
  specific_count_table,
  aes(
    x = candidate_genes,
    y = analysis_cell_type
  )
) +
  geom_col(fill = "#3B7EA1", width = 0.78) +
  geom_text(
    aes(label = candidate_genes),
    hjust = -0.15,
    size = 3.1
  ) +
  scale_x_continuous(expand = expansion(mult = c(0, 0.15))) +
  scale_y_discrete(labels = function(value) gsub("_", " ", value)) +
  coord_cartesian(clip = "off") +
  labs(
    title = "Conservative cell-type-specific developmental candidates",
    subtitle = paste0(
      "One globally supported cell type, |log2FC| >= ",
      celltype_specific_absolute_log2_fold_change,
      ", and logCPM >= ",
      minimum_log_cpm,
      "; candidates require external validation"
    ),
    x = "Candidate genes",
    y = "Cell type"
  ) +
  theme_minimal(base_size = 11) +
  theme(
    panel.grid.major.y = element_blank(),
    panel.grid.minor = element_blank(),
    plot.margin = margin(5.5, 40, 5.5, 5.5)
  )

ggsave(
  specific_count_png_path,
  plot = specific_count_plot,
  width = 11,
  height = 8.5,
  dpi = 300
)

ggsave(
  specific_count_pdf_path,
  plot = specific_count_plot,
  width = 11,
  height = 8.5
)


# -----------------------------------------------------------------------------
# Write validation and software-session records.
# -----------------------------------------------------------------------------

validation_lines <- c(
  "CELLXGENE DEVELOPMENTAL MARKER PRIORITIZATION",
  "================================================",
  paste0(
    "Input candidate associations: ",
    format(nrow(candidate_table), big.mark = ",")
  ),
  paste0(
    "Input unique genes: ",
    format(uniqueN(candidate_table$gene_id), big.mark = ",")
  ),
  paste0(
    "Input cell types: ",
    uniqueN(candidate_table$analysis_cell_type)
  ),
  paste0(
    "Input developmental contrasts: ",
    uniqueN(candidate_table$contrast_id)
  ),
  "",
  "High-confidence prioritization definition:",
  paste0("- Global pairwise BH FDR < ", global_fdr_threshold),
  paste0(
    "- Absolute log2 fold change >= ",
    absolute_log2_fold_change_threshold
  ),
  paste0("- logCPM >= ", minimum_log_cpm),
  paste0(
    "High-confidence associations retained: ",
    format(nrow(high_confidence_table), big.mark = ",")
  ),
  paste0(
    "High-confidence unique genes retained: ",
    format(uniqueN(high_confidence_table$gene_id), big.mark = ",")
  ),
  "",
  "Shared-program definition:",
  paste0(
    "- At least ",
    minimum_shared_cell_types,
    " cell types in the same contrast"
  ),
  paste0(
    "- Dominant direction consistency >= ",
    minimum_direction_consistency
  ),
  paste0(
    "Shared gene-contrast program candidates: ",
    format(nrow(shared_program_candidates), big.mark = ",")
  ),
  paste0(
    "Unique genes in shared programs: ",
    format(uniqueN(shared_program_candidates$gene_id), big.mark = ",")
  ),
  "",
  "Cell-type-specific candidate definition:",
  "- High-confidence filters passed",
  "- Supported in exactly one cell type after global FDR filtering",
  paste0(
    "- Absolute log2 fold change >= ",
    celltype_specific_absolute_log2_fold_change
  ),
  paste0(
    "Cell-type-specific candidate genes: ",
    format(nrow(celltype_specific_candidates), big.mark = ",")
  ),
  "- These are prioritization candidates, not claims of biological novelty",
  "",
  paste0(
    "Top-marker panel rows: ",
    format(nrow(top_by_celltype), big.mark = ",")
  ),
  paste0(
    "Maximum top-marker panel size per cell type: ",
    top_markers_per_cell_type
  ),
  "",
  "Validation checks passed:",
  "- Required columns present",
  "- No missing values in critical columns",
  "- No duplicated cell-type/contrast/gene keys",
  "- All input rows satisfied the Script 18 candidate definition",
  "- FDR values were within 0 to 1",
  "- abs_logFC agreed with abs(logFC)"
)

writeLines(validation_lines, con = validation_path)

writeLines(
  capture.output(sessionInfo()),
  con = session_path
)


# -----------------------------------------------------------------------------
# Terminal summary.
# -----------------------------------------------------------------------------

message("Developmental marker prioritization completed successfully.")
message(
  "Input candidate associations: ",
  format(nrow(candidate_table), big.mark = ",")
)
message(
  "High-confidence associations: ",
  format(nrow(high_confidence_table), big.mark = ",")
)
message(
  "High-confidence unique genes: ",
  format(uniqueN(high_confidence_table$gene_id), big.mark = ",")
)
message(
  "Shared gene-contrast program candidates: ",
  format(nrow(shared_program_candidates), big.mark = ",")
)
message(
  "Cell-type-specific candidate genes: ",
  format(nrow(celltype_specific_candidates), big.mark = ",")
)
message("Gene resource: ", gene_resource_path)
message("Shared-program table: ", shared_program_path)
message("Cell-type-specific table: ", celltype_specific_path)
message("Top-by-cell-type panel: ", top_by_celltype_path)
message("Recurrent-gene figure: ", recurrent_png_path)
message("Program-direction heatmap: ", direction_heatmap_png_path)
message("Cell-type-specific count figure: ", specific_count_png_path)
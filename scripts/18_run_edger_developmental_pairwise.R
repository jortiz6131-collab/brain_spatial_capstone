#!/usr/bin/env Rscript

# Run donor-eligible pairwise developmental-stage contrasts from the
# cell-type-specific edgeR quasi-likelihood models created by Script 17.

suppressPackageStartupMessages({
  library(edgeR)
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

model_dir <- file.path(
  project_root,
  "results",
  "models",
  "cellxgene_edger_omnibus"
)

omnibus_summary_path <- file.path(
  project_root,
  "results",
  "tables",
  "cellxgene_edger_omnibus_summary.csv"
)

table_dir <- file.path(project_root, "results", "tables")
figure_dir <- file.path(project_root, "results", "figures")
metadata_dir <- file.path(project_root, "data", "metadata")

dir.create(table_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(figure_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(metadata_dir, recursive = TRUE, showWarnings = FALSE)

eligibility_path <- file.path(
  table_dir,
  "cellxgene_edger_pairwise_contrast_eligibility.csv"
)

full_result_path <- file.path(
  table_dir,
  "cellxgene_edger_pairwise_all_results.csv.gz"
)

summary_path <- file.path(
  table_dir,
  "cellxgene_edger_pairwise_summary.csv"
)

top_gene_path <- file.path(
  table_dir,
  "cellxgene_edger_pairwise_top_genes.csv"
)

candidate_path <- file.path(
  table_dir,
  "cellxgene_edger_pairwise_candidate_markers.csv.gz"
)

heatmap_png_path <- file.path(
  figure_dir,
  "cellxgene_edger_pairwise_candidate_heatmap.png"
)

heatmap_pdf_path <- file.path(
  figure_dir,
  "cellxgene_edger_pairwise_candidate_heatmap.pdf"
)

validation_path <- file.path(
  metadata_dir,
  "cellxgene_edger_pairwise_validation.txt"
)

session_path <- file.path(
  metadata_dir,
  "R_sessionInfo_step6_edger_pairwise.txt"
)


# -----------------------------------------------------------------------------
# Analysis constants and planned contrasts.
# -----------------------------------------------------------------------------

stage_order <- c(
  "Prenatal",
  "Neonatal and infancy",
  "Early childhood",
  "Middle childhood",
  "Adolescence",
  "Young adulthood",
  "Adult"
)

minimum_donors_per_stage <- 3L
fdr_threshold <- 0.05
absolute_log2_fold_change_threshold <- 1
top_genes_per_contrast <- 20L

contrast_definitions <- data.table(
  contrast_order = seq_len(8L),
  contrast_id = c(
    "neonatal_vs_prenatal",
    "early_childhood_vs_neonatal",
    "middle_childhood_vs_early_childhood",
    "adolescence_vs_middle_childhood",
    "young_adulthood_vs_adolescence",
    "adult_vs_young_adulthood",
    "adult_vs_prenatal",
    "adult_vs_neonatal"
  ),
  contrast_type = c(
    rep("adjacent", 6L),
    rep("endpoint", 2L)
  ),
  reference_stage = c(
    "Prenatal",
    "Neonatal and infancy",
    "Early childhood",
    "Middle childhood",
    "Adolescence",
    "Young adulthood",
    "Prenatal",
    "Neonatal and infancy"
  ),
  comparison_stage = c(
    "Neonatal and infancy",
    "Early childhood",
    "Middle childhood",
    "Adolescence",
    "Young adulthood",
    "Adult",
    "Adult",
    "Adult"
  ),
  contrast_label = c(
    "Neonatal vs Prenatal",
    "Early childhood vs Neonatal",
    "Middle childhood vs Early childhood",
    "Adolescence vs Middle childhood",
    "Young adult vs Adolescence",
    "Adult vs Young adult",
    "Adult vs Prenatal",
    "Adult vs Neonatal"
  )
)


# -----------------------------------------------------------------------------
# Helper functions.
# -----------------------------------------------------------------------------

required_object_fields <- c(
  "analysis_cell_type",
  "analysis_lineage",
  "de_analysis_scope",
  "design",
  "stage_columns",
  "stage_levels",
  "sample_metadata",
  "fit"
)


classify_contrast_evidence <- function(analysis_scope) {
  if (analysis_scope == "primary_full_lifespan") {
    return("primary")
  }

  if (analysis_scope == "secondary_postnatal") {
    return("secondary")
  }

  "exploratory"
}


build_contrast_vector <- function(
  design,
  stage_columns,
  stage_levels,
  reference_stage,
  comparison_stage
) {
  reference_index <- match(reference_stage, stage_levels)
  comparison_index <- match(comparison_stage, stage_levels)

  if (is.na(reference_index) || is.na(comparison_index)) {
    stop("Cannot build a contrast for an unobserved developmental stage.")
  }

  reference_column <- stage_columns[reference_index]
  comparison_column <- stage_columns[comparison_index]

  if (!reference_column %in% colnames(design)) {
    stop("Reference-stage design column was not found: ", reference_column)
  }

  if (!comparison_column %in% colnames(design)) {
    stop("Comparison-stage design column was not found: ", comparison_column)
  }

  contrast_vector <- rep(0, ncol(design))
  names(contrast_vector) <- colnames(design)

  contrast_vector[comparison_column] <- 1
  contrast_vector[reference_column] <- -1

  contrast_vector
}


get_stage_donor_count <- function(stage_count_table, stage_name) {
  matched_count <- stage_count_table[
    developmental_group == stage_name,
    n_donors
  ]

  if (length(matched_count) == 0L) {
    return(0L)
  }

  as.integer(matched_count[1L])
}


# -----------------------------------------------------------------------------
# Validate the saved model collection.
# -----------------------------------------------------------------------------

if (!dir.exists(model_dir)) {
  stop("Saved edgeR model directory was not found: ", model_dir)
}

if (!file.exists(omnibus_summary_path)) {
  stop("Omnibus summary table was not found: ", omnibus_summary_path)
}

omnibus_summary <- fread(omnibus_summary_path)

if (anyDuplicated(omnibus_summary$analysis_cell_type)) {
  stop("Omnibus summary contains duplicated cell types.")
}

model_paths <- sort(list.files(
  model_dir,
  pattern = "_edger_omnibus_model[.]rds$",
  full.names = TRUE
))

if (length(model_paths) == 0L) {
  stop("No saved edgeR omnibus models were found.")
}

if (length(model_paths) != nrow(omnibus_summary)) {
  stop(
    "Saved model count does not match the omnibus summary: ",
    length(model_paths),
    " models versus ",
    nrow(omnibus_summary),
    " summary rows."
  )
}

message(
  "Validated ",
  length(model_paths),
  " saved cell-type-specific edgeR models."
)


# -----------------------------------------------------------------------------
# Audit contrast eligibility and run eligible pairwise tests.
# -----------------------------------------------------------------------------

eligibility_list <- list()
result_list <- list()
eligibility_index <- 0L
result_index <- 0L

for (model_index in seq_along(model_paths)) {
  model_path <- model_paths[model_index]
  model_object <- readRDS(model_path)

  missing_fields <- setdiff(
    required_object_fields,
    names(model_object)
  )

  if (length(missing_fields) > 0L) {
    stop(
      "Saved model is missing required fields: ",
      basename(model_path),
      " -> ",
      paste(missing_fields, collapse = ", ")
    )
  }

  cell_type <- model_object$analysis_cell_type
  analysis_lineage <- model_object$analysis_lineage
  analysis_scope <- model_object$de_analysis_scope
  contrast_evidence_scope <- classify_contrast_evidence(analysis_scope)

  message(
    "[",
    model_index,
    "/",
    length(model_paths),
    "] Testing ",
    cell_type
  )

  design <- model_object$design
  stage_columns <- model_object$stage_columns
  observed_stages <- as.character(model_object$stage_levels)
  metadata <- as.data.table(model_object$sample_metadata)

  required_metadata_fields <- c(
    "pseudobulk_id",
    "donor_id",
    "developmental_group"
  )

  missing_metadata_fields <- setdiff(
    required_metadata_fields,
    names(metadata)
  )

  if (length(missing_metadata_fields) > 0L) {
    stop(
      "Sample metadata is missing required fields for ",
      cell_type,
      ": ",
      paste(missing_metadata_fields, collapse = ", ")
    )
  }

  if (anyDuplicated(metadata$pseudobulk_id)) {
    stop("Duplicated pseudobulk IDs found within ", cell_type)
  }

  if (anyDuplicated(metadata$donor_id)) {
    stop(
      "A donor occurs more than once within ",
      cell_type,
      ". Review pseudobulk independence before pairwise testing."
    )
  }

  if (nrow(design) != nrow(metadata)) {
    stop("Design rows do not match metadata rows for ", cell_type)
  }

  if (!identical(colnames(design), colnames(model_object$fit$design))) {
    stop("Saved design does not match the fitted model for ", cell_type)
  }

  if (length(stage_columns) != length(observed_stages)) {
    stop("Stage-column metadata is inconsistent for ", cell_type)
  }

  expected_observed_stage_order <- stage_order[
    stage_order %in% observed_stages
  ]

  if (!identical(observed_stages, expected_observed_stage_order)) {
    stop(
      "Observed developmental stages are missing or out of order for ",
      cell_type
    )
  }

  stage_donor_counts <- metadata[
    ,
    .(n_donors = uniqueN(donor_id)),
    by = developmental_group
  ]

  stage_donor_counts[, developmental_group := as.character(
    developmental_group
  )]

  for (contrast_index in seq_len(nrow(contrast_definitions))) {
    contrast_row <- contrast_definitions[contrast_index]

    reference_stage <- contrast_row$reference_stage
    comparison_stage <- contrast_row$comparison_stage

    reference_stage_present <- reference_stage %in% observed_stages
    comparison_stage_present <- comparison_stage %in% observed_stages

    reference_donors <- get_stage_donor_count(
      stage_donor_counts,
      reference_stage
    )

    comparison_donors <- get_stage_donor_count(
      stage_donor_counts,
      comparison_stage
    )

    donor_requirement_met <- (
      reference_donors >= minimum_donors_per_stage &&
        comparison_donors >= minimum_donors_per_stage
    )

    eligible <- (
      reference_stage_present &&
        comparison_stage_present &&
        donor_requirement_met
    )

    skip_reason <- ""

    if (!reference_stage_present && !comparison_stage_present) {
      skip_reason <- "both stages absent"
    } else if (!reference_stage_present) {
      skip_reason <- "reference stage absent"
    } else if (!comparison_stage_present) {
      skip_reason <- "comparison stage absent"
    } else if (reference_donors < minimum_donors_per_stage &&
               comparison_donors < minimum_donors_per_stage) {
      skip_reason <- "both stages have fewer than 3 donors"
    } else if (reference_donors < minimum_donors_per_stage) {
      skip_reason <- "reference stage has fewer than 3 donors"
    } else if (comparison_donors < minimum_donors_per_stage) {
      skip_reason <- "comparison stage has fewer than 3 donors"
    }

    eligibility_index <- eligibility_index + 1L

    eligibility_list[[eligibility_index]] <- data.table(
      analysis_cell_type = cell_type,
      analysis_lineage = analysis_lineage,
      de_analysis_scope = analysis_scope,
      contrast_evidence_scope = contrast_evidence_scope,
      contrast_order = contrast_row$contrast_order,
      contrast_id = contrast_row$contrast_id,
      contrast_type = contrast_row$contrast_type,
      contrast_label = contrast_row$contrast_label,
      reference_stage = reference_stage,
      comparison_stage = comparison_stage,
      reference_stage_present = reference_stage_present,
      comparison_stage_present = comparison_stage_present,
      reference_n_donors = reference_donors,
      comparison_n_donors = comparison_donors,
      minimum_donors_required_per_stage = minimum_donors_per_stage,
      eligible = eligible,
      skip_reason = skip_reason
    )

    if (!eligible) {
      next
    }

    contrast_vector <- build_contrast_vector(
      design = design,
      stage_columns = stage_columns,
      stage_levels = observed_stages,
      reference_stage = reference_stage,
      comparison_stage = comparison_stage
    )

    pairwise_test <- glmQLFTest(
      model_object$fit,
      contrast = contrast_vector
    )

    result_table <- topTags(
      pairwise_test,
      n = Inf,
      sort.by = "PValue"
    )$table

    if (!"gene_id" %in% colnames(result_table)) {
      result_table$gene_id <- rownames(result_table)
    }

    result_table <- as.data.table(result_table)

    if (!all(c("logFC", "PValue", "FDR") %in% names(result_table))) {
      stop(
        "Pairwise edgeR result table is incomplete for ",
        cell_type,
        " / ",
        contrast_row$contrast_id
      )
    }

    setnames(
      result_table,
      old = "FDR",
      new = "FDR_within_contrast"
    )

    result_table[, `:=`(
      analysis_cell_type = cell_type,
      analysis_lineage = analysis_lineage,
      de_analysis_scope = analysis_scope,
      contrast_evidence_scope = contrast_evidence_scope,
      contrast_order = contrast_row$contrast_order,
      contrast_id = contrast_row$contrast_id,
      contrast_type = contrast_row$contrast_type,
      contrast_label = contrast_row$contrast_label,
      reference_stage = reference_stage,
      comparison_stage = comparison_stage,
      reference_n_donors = reference_donors,
      comparison_n_donors = comparison_donors,
      logFC_definition = paste0(
        comparison_stage,
        " minus ",
        reference_stage
      ),
      abs_logFC = abs(logFC),
      direction = fifelse(
        logFC > 0,
        paste0("Higher in ", comparison_stage),
        fifelse(
          logFC < 0,
          paste0("Lower in ", comparison_stage),
          "No change"
        )
      ),
      significant_within_contrast_fdr = (
        FDR_within_contrast < fdr_threshold
      ),
      candidate_marker_within_contrast = (
        FDR_within_contrast < fdr_threshold &
          abs(logFC) >= absolute_log2_fold_change_threshold
      )
    )]

    preferred_columns <- c(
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
      "reference_n_donors",
      "comparison_n_donors",
      "logFC_definition",
      "gene_id",
      "feature_name",
      "feature_biotype",
      "logFC",
      "abs_logFC",
      "direction",
      "logCPM",
      "F",
      "PValue",
      "FDR_within_contrast",
      "significant_within_contrast_fdr",
      "candidate_marker_within_contrast"
    )

    setcolorder(
      result_table,
      c(
        intersect(preferred_columns, names(result_table)),
        setdiff(names(result_table), preferred_columns)
      )
    )

    result_index <- result_index + 1L
    result_list[[result_index]] <- result_table

    rm(pairwise_test, result_table)
  }

  rm(model_object)
  invisible(gc())
}


# -----------------------------------------------------------------------------
# Combine results and apply broader multiple-testing corrections.
# -----------------------------------------------------------------------------

eligibility_table <- rbindlist(
  eligibility_list,
  use.names = TRUE,
  fill = TRUE
)

modeled_cell_types <- sort(unique(
  eligibility_table$analysis_cell_type
))

expected_cell_types <- sort(unique(
  omnibus_summary$analysis_cell_type
))

if (!identical(modeled_cell_types, expected_cell_types)) {
  stop("Saved model cell types do not match the omnibus summary.")
}

if (anyDuplicated(
  eligibility_table[, .(analysis_cell_type, contrast_id)]
)) {
  stop("Contrast eligibility table contains duplicated keys.")
}

eligibility_rows_per_cell_type <- eligibility_table[
  ,
  .N,
  by = analysis_cell_type
]

if (any(
  eligibility_rows_per_cell_type$N != nrow(contrast_definitions)
)) {
  stop("At least one cell type is missing a planned contrast audit row.")
}

if (length(result_list) == 0L) {
  stop("No pairwise contrasts met the donor-eligibility requirement.")
}

all_results <- rbindlist(
  result_list,
  use.names = TRUE,
  fill = TRUE
)

all_results[
  ,
  FDR_within_celltype_pairwise := p.adjust(PValue, method = "BH"),
  by = analysis_cell_type
]

all_results[, FDR_global_pairwise := p.adjust(PValue, method = "BH")]

all_results[, candidate_marker_celltype_adjusted := (
  FDR_within_celltype_pairwise < fdr_threshold &
    abs_logFC >= absolute_log2_fold_change_threshold
)]

all_results[, candidate_marker_global_adjusted := (
  FDR_global_pairwise < fdr_threshold &
    abs_logFC >= absolute_log2_fold_change_threshold
)]

setorder(
  all_results,
  analysis_cell_type,
  contrast_order,
  PValue,
  -abs_logFC
)


# -----------------------------------------------------------------------------
# Create contrast summaries and focused candidate tables.
# -----------------------------------------------------------------------------

summary_table <- all_results[
  ,
  .(
    genes_tested = .N,
    significant_genes_within_contrast_fdr_0_05 = sum(
      significant_within_contrast_fdr,
      na.rm = TRUE
    ),
    candidate_markers_within_contrast = sum(
      candidate_marker_within_contrast,
      na.rm = TRUE
    ),
    candidate_markers_higher_in_comparison = sum(
      candidate_marker_within_contrast & logFC > 0,
      na.rm = TRUE
    ),
    candidate_markers_lower_in_comparison = sum(
      candidate_marker_within_contrast & logFC < 0,
      na.rm = TRUE
    ),
    candidate_markers_celltype_adjusted = sum(
      candidate_marker_celltype_adjusted,
      na.rm = TRUE
    ),
    candidate_markers_global_adjusted = sum(
      candidate_marker_global_adjusted,
      na.rm = TRUE
    ),
    maximum_absolute_log2_fold_change = max(abs_logFC, na.rm = TRUE)
  ),
  by = .(
    analysis_cell_type,
    analysis_lineage,
    de_analysis_scope,
    contrast_evidence_scope,
    contrast_order,
    contrast_id,
    contrast_type,
    contrast_label,
    reference_stage,
    comparison_stage,
    reference_n_donors,
    comparison_n_donors
  )
]

setorder(
  summary_table,
  analysis_cell_type,
  contrast_order
)

top_results <- all_results[
  ,
  head(.SD, top_genes_per_contrast),
  by = .(
    analysis_cell_type,
    contrast_order,
    contrast_id
  )
]

candidate_results <- all_results[
  candidate_marker_within_contrast == TRUE
]

setorder(
  candidate_results,
  analysis_cell_type,
  contrast_order,
  FDR_within_contrast,
  -abs_logFC
)

fwrite(eligibility_table, eligibility_path)

fwrite(
  all_results,
  full_result_path,
  compress = "gzip"
)

fwrite(summary_table, summary_path)
fwrite(top_results, top_gene_path)

fwrite(
  candidate_results,
  candidate_path,
  compress = "gzip"
)


# -----------------------------------------------------------------------------
# Create a report-ready contrast-by-cell-type candidate-marker heatmap.
# -----------------------------------------------------------------------------

plot_table <- merge(
  eligibility_table,
  summary_table[
    ,
    .(
      analysis_cell_type,
      contrast_id,
      candidate_markers_within_contrast
    )
  ],
  by = c("analysis_cell_type", "contrast_id"),
  all.x = TRUE,
  sort = FALSE
)

plot_table[
  eligible == TRUE & is.na(candidate_markers_within_contrast),
  candidate_markers_within_contrast := 0L
]

plot_table[
  eligible == FALSE,
  candidate_markers_within_contrast := NA_integer_
]

cell_type_order <- summary_table[
  ,
  .(
    total_candidate_markers = sum(
      candidate_markers_within_contrast,
      na.rm = TRUE
    )
  ),
  by = analysis_cell_type
][
  order(total_candidate_markers),
  analysis_cell_type
]

plot_table[, analysis_cell_type := factor(
  analysis_cell_type,
  levels = cell_type_order
)]

plot_table[, contrast_label := factor(
  contrast_label,
  levels = contrast_definitions$contrast_label
)]

plot_table[, count_label := fifelse(
  eligible,
  format(
    candidate_markers_within_contrast,
    big.mark = ",",
    trim = TRUE
  ),
  ""
)]

maximum_plot_count <- max(
  plot_table$candidate_markers_within_contrast,
  na.rm = TRUE
)

plot_text_threshold <- if (
  is.finite(maximum_plot_count) && maximum_plot_count > 0
) {
  0.45 * maximum_plot_count
} else {
  Inf
}

plot_table[, count_text_color := fifelse(
  !is.na(candidate_markers_within_contrast) &
    candidate_markers_within_contrast >= plot_text_threshold,
  "white",
  "black"
)]

pairwise_heatmap <- ggplot(
  plot_table,
  aes(
    x = contrast_label,
    y = analysis_cell_type,
    fill = candidate_markers_within_contrast
  )
) +
  geom_tile(
    color = "white",
    linewidth = 0.35
  ) +
  geom_text(
    aes(
      label = count_label,
      color = count_text_color
    ),
    size = 2.7
  ) +
  scale_fill_viridis_c(
    option = "C",
    trans = "sqrt",
    na.value = "#D9D9D9"
  ) +
  scale_color_identity() +
  scale_y_discrete(
    labels = function(value) gsub("_", " ", value)
  ) +
  labs(
    title = "Developmental marker candidates by cell type and contrast",
    subtitle = paste0(
      "Within-contrast BH FDR < 0.05 and |log2 fold change| >= ",
      absolute_log2_fold_change_threshold,
      "; gray cells were not donor-eligible"
    ),
    x = "Developmental-stage contrast",
    y = "Cell type",
    fill = "Candidate\nmarkers"
  ) +
  theme_minimal(base_size = 11) +
  theme(
    panel.grid = element_blank(),
    axis.text.x = element_text(
      angle = 38,
      hjust = 1,
      vjust = 1
    ),
    legend.position = "right"
  )

ggsave(
  heatmap_png_path,
  plot = pairwise_heatmap,
  width = 14,
  height = 9,
  dpi = 300
)

ggsave(
  heatmap_pdf_path,
  plot = pairwise_heatmap,
  width = 14,
  height = 9
)


# -----------------------------------------------------------------------------
# Write validation and software-session records.
# -----------------------------------------------------------------------------

eligible_contrast_count <- sum(eligibility_table$eligible)
ineligible_contrast_count <- sum(!eligibility_table$eligible)

eligible_by_evidence <- eligibility_table[
  eligible == TRUE,
  .N,
  by = contrast_evidence_scope
][
  order(contrast_evidence_scope)
]

skip_reason_counts <- eligibility_table[
  eligible == FALSE,
  .N,
  by = skip_reason
][
  order(skip_reason)
]

validation_lines <- c(
  "CELLXGENE EDGER DEVELOPMENTAL PAIRWISE ANALYSIS",
  "================================================",
  paste0("Saved cell-type models reviewed: ", length(model_paths)),
  paste0("Planned contrasts per cell type: ", nrow(contrast_definitions)),
  paste0(
    "Minimum unique donors required in each compared stage: ",
    minimum_donors_per_stage
  ),
  paste0("Eligible cell-type contrasts: ", eligible_contrast_count),
  paste0("Ineligible cell-type contrasts: ", ineligible_contrast_count),
  paste0(
    "Gene-cell-type-contrast tests: ",
    format(nrow(all_results), big.mark = ",")
  ),
  paste0(
    "Within-contrast FDR-significant tests: ",
    format(
      sum(all_results$significant_within_contrast_fdr, na.rm = TRUE),
      big.mark = ","
    )
  ),
  paste0(
    "Candidate markers at within-contrast FDR < 0.05 and |log2FC| >= 1: ",
    format(nrow(candidate_results), big.mark = ",")
  ),
  paste0(
    "Candidate markers after cell-type-wide pairwise correction: ",
    format(
      sum(all_results$candidate_marker_celltype_adjusted, na.rm = TRUE),
      big.mark = ","
    )
  ),
  paste0(
    "Candidate markers after global pairwise correction: ",
    format(
      sum(all_results$candidate_marker_global_adjusted, na.rm = TRUE),
      big.mark = ","
    )
  ),
  "",
  "Eligible contrasts by evidence scope:"
)

validation_lines <- c(
  validation_lines,
  paste0(
    "- ",
    eligible_by_evidence$contrast_evidence_scope,
    ": ",
    eligible_by_evidence$N
  ),
  "",
  "Ineligible contrast reasons:"
)

if (nrow(skip_reason_counts) == 0L) {
  validation_lines <- c(validation_lines, "- none")
} else {
  validation_lines <- c(
    validation_lines,
    paste0(
      "- ",
      skip_reason_counts$skip_reason,
      ": ",
      skip_reason_counts$N
    )
  )
}

writeLines(
  validation_lines,
  con = validation_path
)

writeLines(
  capture.output(sessionInfo()),
  con = session_path
)


# -----------------------------------------------------------------------------
# Terminal summary.
# -----------------------------------------------------------------------------

message("edgeR developmental pairwise analysis completed successfully.")
message("Cell-type models reviewed: ", length(model_paths))
message("Eligible cell-type contrasts: ", eligible_contrast_count)
message("Ineligible cell-type contrasts: ", ineligible_contrast_count)
message(
  "Gene-cell-type-contrast tests: ",
  format(nrow(all_results), big.mark = ",")
)
message(
  "Candidate markers at within-contrast FDR < 0.05 and |log2FC| >= 1: ",
  format(nrow(candidate_results), big.mark = ",")
)
message("Eligibility table: ", eligibility_path)
message("Pairwise summary: ", summary_path)
message("Candidate-marker table: ", candidate_path)
message("Candidate heatmap: ", heatmap_png_path)
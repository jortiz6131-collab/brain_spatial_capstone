#!/usr/bin/env Rscript

# Run cell-type-specific edgeR quasi-likelihood omnibus tests for
# developmental-stage effects in the finalized CELLxGENE Tier 1 cohort.

suppressPackageStartupMessages({
  library(edgeR)
  library(Matrix)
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

input_dir <- file.path(
  project_root,
  "data",
  "processed",
  "edger_input"
)

matrix_path <- file.path(
  input_dir,
  "cellxgene_tier1_core_counts_genes_by_samples.mtx.gz"
)

sample_path <- file.path(
  input_dir,
  "cellxgene_tier1_core_samples.csv"
)

gene_path <- file.path(
  input_dir,
  "cellxgene_tier1_core_genes.csv"
)

table_dir <- file.path(project_root, "results", "tables")
figure_dir <- file.path(project_root, "results", "figures")
model_dir <- file.path(
  project_root,
  "results",
  "models",
  "cellxgene_edger_omnibus"
)
metadata_dir <- file.path(project_root, "data", "metadata")

dir.create(table_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(figure_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(model_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(metadata_dir, recursive = TRUE, showWarnings = FALSE)

full_result_path <- file.path(
  table_dir,
  "cellxgene_edger_omnibus_all_results.csv.gz"
)

summary_path <- file.path(
  table_dir,
  "cellxgene_edger_omnibus_summary.csv"
)

top_gene_path <- file.path(
  table_dir,
  "cellxgene_edger_omnibus_top_genes.csv"
)

diagnostic_pdf_path <- file.path(
  figure_dir,
  "cellxgene_edger_omnibus_diagnostics.pdf"
)

bar_png_path <- file.path(
  figure_dir,
  "cellxgene_edger_omnibus_significant_gene_counts.png"
)

bar_pdf_path <- file.path(
  figure_dir,
  "cellxgene_edger_omnibus_significant_gene_counts.pdf"
)

validation_path <- file.path(
  metadata_dir,
  "cellxgene_edger_omnibus_validation.txt"
)

session_path <- file.path(
  metadata_dir,
  "R_sessionInfo_step6_edger_omnibus.txt"
)


# -----------------------------------------------------------------------------
# Analysis constants.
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

fdr_threshold <- 0.05
top_genes_per_cell_type <- 25L


# -----------------------------------------------------------------------------
# Helper functions.
# -----------------------------------------------------------------------------

slugify <- function(value) {
  value <- tolower(value)
  value <- gsub("[^a-z0-9]+", "_", value)
  value <- gsub("^_+|_+$", "", value)
  value
}


make_stage_contrast_matrix <- function(
  design,
  stage_columns,
  stage_levels
) {
  if (length(stage_columns) < 2L) {
    stop("At least two developmental groups are required.")
  }

  contrast_matrix <- matrix(
    0,
    nrow = ncol(design),
    ncol = length(stage_columns) - 1L,
    dimnames = list(
      colnames(design),
      paste0(
        make.names(stage_levels[-1L]),
        "_vs_",
        make.names(stage_levels[1L])
      )
    )
  )

  for (contrast_index in seq_len(ncol(contrast_matrix))) {
    comparison_column <- stage_columns[contrast_index + 1L]
    reference_column <- stage_columns[1L]

    contrast_matrix[comparison_column, contrast_index] <- 1
    contrast_matrix[reference_column, contrast_index] <- -1
  }

  contrast_matrix
}


# -----------------------------------------------------------------------------
# Read and validate the exported edgeR inputs.
# -----------------------------------------------------------------------------

required_paths <- c(matrix_path, sample_path, gene_path)

missing_paths <- required_paths[!file.exists(required_paths)]

if (length(missing_paths) > 0L) {
  stop(
    "Missing required edgeR input files: ",
    paste(missing_paths, collapse = ", ")
  )
}

message("Reading compressed Matrix Market counts...")

matrix_connection <- gzfile(matrix_path, open = "rt")
counts <- readMM(matrix_connection)
close(matrix_connection)

samples <- fread(sample_path)
genes <- fread(gene_path)

if (nrow(counts) != nrow(genes)) {
  stop("Count-matrix rows do not match the gene table.")
}

if (ncol(counts) != nrow(samples)) {
  stop("Count-matrix columns do not match the sample table.")
}

if (!all(genes$matrix_row == seq_len(nrow(genes)))) {
  stop("Gene table order does not match matrix rows.")
}

if (!all(samples$matrix_column == seq_len(nrow(samples)))) {
  stop("Sample table order does not match matrix columns.")
}

if (anyDuplicated(genes$gene_id)) {
  stop("Gene identifiers are not unique.")
}

if (anyDuplicated(samples$pseudobulk_id)) {
  stop("Pseudobulk sample identifiers are not unique.")
}

samples[, developmental_group := factor(
  developmental_group,
  levels = stage_order,
  ordered = FALSE
)]

if (anyNA(samples$developmental_group)) {
  stop("Sample table contains an unexpected developmental group.")
}

cell_types <- sort(unique(samples$analysis_cell_type))

message(
  "Validated ",
  format(nrow(counts), big.mark = ","),
  " genes x ",
  format(ncol(counts), big.mark = ","),
  " samples across ",
  length(cell_types),
  " cell types."
)


# -----------------------------------------------------------------------------
# Fit one edgeR quasi-likelihood model per cell type.
# -----------------------------------------------------------------------------

all_result_list <- vector("list", length(cell_types))
summary_list <- vector("list", length(cell_types))
names(all_result_list) <- cell_types
names(summary_list) <- cell_types

pdf(
  diagnostic_pdf_path,
  width = 12,
  height = 6,
  onefile = TRUE
)

diagnostic_device_open <- TRUE

tryCatch(
  {
    for (cell_type_index in seq_along(cell_types)) {
      cell_type <- cell_types[cell_type_index]

      message(
        "[",
        cell_type_index,
        "/",
        length(cell_types),
        "] Fitting ",
        cell_type
      )

      sample_indices <- which(
        samples$analysis_cell_type == cell_type
      )

      metadata <- as.data.frame(samples[sample_indices])

      metadata$developmental_group <- droplevels(
        factor(
          metadata$developmental_group,
          levels = stage_order,
          ordered = FALSE
        )
      )

      metadata$sex <- droplevels(factor(metadata$sex))
      metadata$assays <- droplevels(factor(metadata$assays))

      formula_terms <- "0 + developmental_group"
      covariates_used <- character(0)

      if (nlevels(metadata$sex) > 1L) {
        formula_terms <- paste(formula_terms, "+ sex")
        covariates_used <- c(covariates_used, "sex")
      }

      if (nlevels(metadata$assays) > 1L) {
        formula_terms <- paste(formula_terms, "+ assays")
        covariates_used <- c(covariates_used, "assay")
      }

      design_formula <- as.formula(
        paste("~", formula_terms)
      )

      design <- model.matrix(
        design_formula,
        data = metadata
      )

      original_design_names <- colnames(design)
      stage_column_indices <- grep(
        "^developmental_group",
        original_design_names
      )

      colnames(design) <- make.names(
        original_design_names,
        unique = TRUE
      )

      stage_columns <- colnames(design)[stage_column_indices]
      observed_stages <- levels(metadata$developmental_group)

      if (length(stage_columns) != length(observed_stages)) {
        stop(
          "Stage-column mismatch for cell type ",
          cell_type
        )
      }

      design_rank <- qr(design)$rank

      if (design_rank != ncol(design)) {
        stop(
          "Rank-deficient design for cell type ",
          cell_type,
          ": rank ",
          design_rank,
          " of ",
          ncol(design)
        )
      }

      cell_counts <- as.matrix(
        counts[, sample_indices, drop = FALSE]
      )

      storage.mode(cell_counts) <- "double"
      rownames(cell_counts) <- genes$gene_id
      colnames(cell_counts) <- metadata$pseudobulk_id

      gene_metadata <- as.data.frame(genes)
      rownames(gene_metadata) <- gene_metadata$gene_id

      y <- DGEList(
        counts = cell_counts,
        genes = gene_metadata
      )

      keep_gene <- filterByExpr(
        y,
        design = design
      )

      if (sum(keep_gene) < 100L) {
        stop(
          "Fewer than 100 genes passed expression filtering for ",
          cell_type
        )
      }

      y <- y[
        keep_gene,
        ,
        keep.lib.sizes = FALSE
      ]

      y <- calcNormFactors(
        y,
        method = "TMM"
      )

      y <- estimateDisp(
        y,
        design,
        robust = TRUE
      )

      fit <- glmQLFit(
        y,
        design,
        robust = TRUE
      )

      omnibus_contrast <- make_stage_contrast_matrix(
        design = design,
        stage_columns = stage_columns,
        stage_levels = observed_stages
      )

      omnibus_test <- glmQLFTest(
        fit,
        contrast = omnibus_contrast
      )

      result_table <- topTags(
        omnibus_test,
        n = Inf,
        sort.by = "PValue"
      )$table

      if (!"gene_id" %in% colnames(result_table)) {
        result_table$gene_id <- rownames(result_table)
      }

      result_table <- as.data.table(result_table)

      if (!"FDR" %in% colnames(result_table)) {
        stop("edgeR result table is missing the FDR column.")
      }

      setnames(
        result_table,
        old = "FDR",
        new = "FDR_within_celltype"
      )

      analysis_scope <- unique(metadata$de_analysis_scope)

      if (length(analysis_scope) != 1L) {
        stop(
          "Multiple analysis scopes found for ",
          cell_type
        )
      }

      analysis_lineage <- paste(
        sort(unique(metadata$analysis_lineage)),
        collapse = "; "
      )

      stage_counts <- table(metadata$developmental_group)

      result_table[, `:=`(
        analysis_cell_type = cell_type,
        analysis_lineage = analysis_lineage,
        de_analysis_scope = analysis_scope,
        n_samples = nrow(metadata),
        n_developmental_groups = length(observed_stages),
        omnibus_stage_df = ncol(omnibus_contrast)
      )]

      preferred_columns <- c(
        "analysis_cell_type",
        "analysis_lineage",
        "de_analysis_scope",
        "n_samples",
        "n_developmental_groups",
        "omnibus_stage_df",
        "gene_id",
        "feature_name",
        "feature_biotype",
        "logCPM",
        "F",
        "PValue",
        "FDR_within_celltype"
      )

      setcolorder(
        result_table,
        c(
          intersect(preferred_columns, names(result_table)),
          setdiff(names(result_table), preferred_columns)
        )
      )

      all_result_list[[cell_type_index]] <- result_table

      summary_list[[cell_type_index]] <- data.table(
        analysis_cell_type = cell_type,
        analysis_lineage = analysis_lineage,
        de_analysis_scope = analysis_scope,
        n_samples = nrow(metadata),
        n_developmental_groups = length(observed_stages),
        observed_developmental_groups = paste(
          observed_stages,
          collapse = "; "
        ),
        minimum_stage_n = min(stage_counts),
        maximum_stage_n = max(stage_counts),
        covariates_used = ifelse(
          length(covariates_used) == 0L,
          "none",
          paste(covariates_used, collapse = "; ")
        ),
        design_formula = paste(deparse(design_formula), collapse = ""),
        design_rank = design_rank,
        design_columns = ncol(design),
        omnibus_stage_df = ncol(omnibus_contrast),
        genes_before_filtering = nrow(cell_counts),
        genes_after_filtering = nrow(y),
        common_bcv = sqrt(y$common.dispersion),
        significant_genes_within_celltype_fdr_0_05 = sum(
          result_table$FDR_within_celltype < fdr_threshold,
          na.rm = TRUE
        )
      )

      par(mfrow = c(1, 2))
      plotBCV(y)
      title(main = paste(cell_type, "BCV"))
      plotQLDisp(fit)
      title(main = paste(cell_type, "QL dispersion"))

      model_object <- list(
        analysis_cell_type = cell_type,
        analysis_lineage = analysis_lineage,
        de_analysis_scope = analysis_scope,
        design_formula = design_formula,
        design = design,
        stage_columns = stage_columns,
        stage_levels = observed_stages,
        omnibus_contrast = omnibus_contrast,
        sample_metadata = metadata,
        fit = fit,
        filtered_gene_metadata = y$genes,
        normalization_samples = y$samples
      )

      saveRDS(
        model_object,
        file = file.path(
          model_dir,
          paste0(slugify(cell_type), "_edger_omnibus_model.rds")
        ),
        compress = TRUE
      )

      rm(
        cell_counts,
        y,
        fit,
        omnibus_test,
        result_table,
        model_object
      )

      invisible(gc())
    }
  },
  finally = {
    if (diagnostic_device_open) {
      dev.off()
      diagnostic_device_open <- FALSE
    }
  }
)


# -----------------------------------------------------------------------------
# Combine results and apply both local and global multiple-testing correction.
# -----------------------------------------------------------------------------

all_results <- rbindlist(
  all_result_list,
  use.names = TRUE,
  fill = TRUE
)

summary_table <- rbindlist(
  summary_list,
  use.names = TRUE,
  fill = TRUE
)

all_results[, FDR_global := p.adjust(PValue, method = "BH")]

global_counts <- all_results[
  ,
  .(
    significant_genes_global_fdr_0_05 = sum(
      FDR_global < fdr_threshold,
      na.rm = TRUE
    )
  ),
  by = analysis_cell_type
]

summary_table <- merge(
  summary_table,
  global_counts,
  by = "analysis_cell_type",
  all.x = TRUE,
  sort = FALSE
)

summary_table[is.na(significant_genes_global_fdr_0_05),
  significant_genes_global_fdr_0_05 := 0L
]

summary_table <- summary_table[
  order(
    -significant_genes_within_celltype_fdr_0_05,
    analysis_cell_type
  )
]

setorder(
  all_results,
  analysis_cell_type,
  PValue
)

top_results <- all_results[
  ,
  head(.SD, top_genes_per_cell_type),
  by = analysis_cell_type
]

fwrite(
  all_results,
  full_result_path,
  compress = "gzip"
)

fwrite(
  summary_table,
  summary_path
)

fwrite(
  top_results,
  top_gene_path
)


# -----------------------------------------------------------------------------
# Create a report-ready significant-gene count figure.
# -----------------------------------------------------------------------------

plot_table <- melt(
  summary_table,
  id.vars = c(
    "analysis_cell_type",
    "de_analysis_scope"
  ),
  measure.vars = c(
    "significant_genes_within_celltype_fdr_0_05",
    "significant_genes_global_fdr_0_05"
  ),
  variable.name = "fdr_scope",
  value.name = "significant_genes"
)

plot_table[, fdr_scope := factor(
  fdr_scope,
  levels = c(
    "significant_genes_within_celltype_fdr_0_05",
    "significant_genes_global_fdr_0_05"
  ),
  labels = c(
    "Within-cell-type BH FDR",
    "Global BH FDR"
  )
)]

cell_type_order <- summary_table[
  order(significant_genes_within_celltype_fdr_0_05),
  analysis_cell_type
]

plot_table[, analysis_cell_type := factor(
  analysis_cell_type,
  levels = cell_type_order
)]

significant_plot <- ggplot(
  plot_table,
  aes(
    x = analysis_cell_type,
    y = significant_genes,
    fill = fdr_scope
  )
) +
  geom_col(
    position = position_dodge(width = 0.8),
    width = 0.72
  ) +
  coord_flip() +
  scale_fill_manual(
    values = c(
      "Within-cell-type BH FDR" = "#4C78A8",
      "Global BH FDR" = "#F58518"
    )
  ) +
  labs(
    title = "Developmentally variable genes by cell type",
    subtitle = "edgeR quasi-likelihood omnibus test; FDR < 0.05",
    x = "Cell type",
    y = "Significant genes",
    fill = "Correction scope"
  ) +
  theme_minimal(base_size = 12) +
  theme(
    panel.grid.major.y = element_blank(),
    legend.position = "top"
  )

ggsave(
  bar_png_path,
  plot = significant_plot,
  width = 10,
  height = 9,
  dpi = 300
)

ggsave(
  bar_pdf_path,
  plot = significant_plot,
  width = 10,
  height = 9
)


# -----------------------------------------------------------------------------
# Write validation and software-session records.
# -----------------------------------------------------------------------------

scope_cell_type_counts <- unique(
  summary_table[
    ,
    .(analysis_cell_type, de_analysis_scope)
  ]
)[
  ,
  .N,
  by = de_analysis_scope
][
  order(de_analysis_scope)
]

validation_lines <- c(
  "CELLxGENE EDGER DEVELOPMENTAL OMNIBUS ANALYSIS",
  "================================================",
  paste0("Input genes: ", format(nrow(counts), big.mark = ",")),
  paste0("Input samples: ", format(ncol(counts), big.mark = ",")),
  paste0("Cell types modeled: ", nrow(summary_table)),
  "Model: developmental group + sex + assay where estimable",
  "Normalization: TMM",
  "Gene filtering: edgeR filterByExpr using the fitted design",
  "Inference: edgeR robust quasi-likelihood F test",
  paste0("Within-cell-type BH FDR threshold: ", fdr_threshold),
  paste0("Global BH FDR threshold: ", fdr_threshold),
  paste0(
    "Total gene-cell-type tests: ",
    format(nrow(all_results), big.mark = ",")
  ),
  paste0(
    "Significant gene-cell-type tests at within-cell-type FDR < 0.05: ",
    format(
      sum(all_results$FDR_within_celltype < fdr_threshold, na.rm = TRUE),
      big.mark = ","
    )
  ),
  paste0(
    "Significant gene-cell-type tests at global FDR < 0.05: ",
    format(
      sum(all_results$FDR_global < fdr_threshold, na.rm = TRUE),
      big.mark = ","
    )
  ),
  "",
  "Cell types by analysis scope:"
)

validation_lines <- c(
  validation_lines,
  paste0(
    "- ",
    scope_cell_type_counts$de_analysis_scope,
    ": ",
    scope_cell_type_counts$N
  )
)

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

message("edgeR developmental omnibus analysis completed successfully.")
message(
  "Cell types modeled: ",
  nrow(summary_table)
)
message(
  "Gene-cell-type tests: ",
  format(nrow(all_results), big.mark = ",")
)
message(
  "Significant tests at within-cell-type FDR < 0.05: ",
  format(
    sum(all_results$FDR_within_celltype < fdr_threshold, na.rm = TRUE),
    big.mark = ","
  )
)
message(
  "Significant tests at global FDR < 0.05: ",
  format(
    sum(all_results$FDR_global < fdr_threshold, na.rm = TRUE),
    big.mark = ","
  )
)
message("Summary table: ", summary_path)
message("Top-gene table: ", top_gene_path)
message("Diagnostic PDF: ", diagnostic_pdf_path)
#!/usr/bin/env Rscript

# =============================================================================
# Script 21: Reduce redundancy among significant developmental GO pathways
# =============================================================================
# Groups pathways driven by highly overlapping genes, retains the lowest-FDR
# representative, saves a complete audit table, and creates a cleaner figure.
# =============================================================================

suppressPackageStartupMessages({
  library(data.table)
  library(ggplot2)
})


# -----------------------------------------------------------------------------
# Project paths and settings
# -----------------------------------------------------------------------------

project_root <- normalizePath(".", winslash = "/", mustWork = TRUE)

input_path <- file.path(
  project_root,
  "results/tables/cellxgene_developmental_enrichment_significant.csv"
)

table_directory <- file.path(project_root, "results/tables")
figure_directory <- file.path(project_root, "results/figures")
metadata_directory <- file.path(project_root, "data/metadata")

dir.create(table_directory, recursive = TRUE, showWarnings = FALSE)
dir.create(figure_directory, recursive = TRUE, showWarnings = FALSE)
dir.create(metadata_directory, recursive = TRUE, showWarnings = FALSE)

redundancy_map_path <- file.path(
  table_directory,
  "cellxgene_developmental_enrichment_redundancy_map.csv"
)

program_table_path <- file.path(
  table_directory,
  "cellxgene_developmental_nonredundant_gene_programs.csv"
)

report_pathway_path <- file.path(
  table_directory,
  "cellxgene_developmental_report_pathways.csv"
)

figure_path <- file.path(
  figure_directory,
  "cellxgene_developmental_nonredundant_gobp_dotplot.png"
)

validation_path <- file.path(
  metadata_directory,
  "cellxgene_developmental_enrichment_redundancy_validation.txt"
)

session_info_path <- file.path(
  metadata_directory,
  "cellxgene_developmental_enrichment_redundancy_session_info.txt"
)

overlap_coefficient_threshold <- 0.80
maximum_report_pathways_per_query <- 8L


# -----------------------------------------------------------------------------
# Helper functions
# -----------------------------------------------------------------------------

parse_gene_string <- function(gene_string) {
  if (
    length(gene_string) != 1L ||
      is.na(gene_string) ||
      !nzchar(trimws(gene_string))
  ) {
    return(character())
  }

  genes <- trimws(strsplit(
    gene_string,
    split = ";",
    fixed = TRUE
  )[[1L]])

  sort(unique(genes[nzchar(genes)]))
}


overlap_coefficient <- function(first_gene_set, second_gene_set) {
  smaller_size <- min(length(first_gene_set), length(second_gene_set))

  if (smaller_size == 0L) {
    return(0)
  }

  length(intersect(first_gene_set, second_gene_set)) / smaller_size
}


format_pathway_name <- function(pathway_name) {
  pathway_name <- sub("^GOBP_", "", pathway_name)
  pathway_name <- gsub("_", " ", pathway_name, fixed = TRUE)
  tools::toTitleCase(tolower(pathway_name))
}


make_direction_label <- function(
  reference_stage,
  comparison_stage,
  direction_class
) {
  if (direction_class == "lower") {
    paste0(reference_stage, "-enriched (vs ", comparison_stage, ")")
  } else if (direction_class == "higher") {
    paste0(comparison_stage, "-enriched (vs ", reference_stage, ")")
  } else {
    paste0(reference_stage, " vs ", comparison_stage)
  }
}


cluster_one_query <- function(query_table, threshold) {
  query_table <- copy(query_table)

  setorder(
    query_table,
    FDR_within_query_collection,
    PValue,
    -fold_enrichment,
    -overlap_size,
    gs_name
  )

  gene_lists <- lapply(query_table$overlap_genes, parse_gene_string)

  representative_rows <- integer()
  cluster_numbers <- integer(nrow(query_table))
  overlap_with_representative <- numeric(nrow(query_table))
  representative_names <- character(nrow(query_table))

  for (row_index in seq_len(nrow(query_table))) {
    if (length(representative_rows) == 0L) {
      representative_rows <- row_index
      cluster_numbers[row_index] <- 1L
      overlap_with_representative[row_index] <- 1
      representative_names[row_index] <- query_table$gs_name[row_index]
      next
    }

    coefficients <- vapply(
      representative_rows,
      function(representative_row) {
        overlap_coefficient(
          gene_lists[[row_index]],
          gene_lists[[representative_row]]
        )
      },
      numeric(1L)
    )

    best_match_position <- which.max(coefficients)
    best_coefficient <- coefficients[best_match_position]
    best_representative_row <- representative_rows[best_match_position]

    if (best_coefficient >= threshold) {
      cluster_numbers[row_index] <- cluster_numbers[best_representative_row]
      overlap_with_representative[row_index] <- best_coefficient
      representative_names[row_index] <-
        query_table$gs_name[best_representative_row]
    } else {
      representative_rows <- c(representative_rows, row_index)
      cluster_numbers[row_index] <- length(representative_rows)
      overlap_with_representative[row_index] <- 1
      representative_names[row_index] <- query_table$gs_name[row_index]
    }
  }

  representative_flags <- seq_len(nrow(query_table)) %in% representative_rows

  query_table[, redundancy_cluster := paste0(
    query_id,
    "__cluster_",
    sprintf("%02d", cluster_numbers)
  )]

  query_table[, representative_gs_name := representative_names]

  query_table[
    ,
    overlap_coefficient_with_representative :=
      overlap_with_representative
  ]

  query_table[, is_representative_pathway := representative_flags]
  query_table[, overlap_gene_vector := gene_lists]

  query_table
}


# -----------------------------------------------------------------------------
# Read and validate the significant enrichment results
# -----------------------------------------------------------------------------

if (!file.exists(input_path)) {
  stop("Required input file was not found: ", input_path)
}

significant_enrichment <- fread(input_path)

required_columns <- c(
  "query_id",
  "query_order",
  "contrast_order",
  "contrast_label",
  "reference_stage",
  "comparison_stage",
  "direction_class",
  "direction_display",
  "collection_label",
  "gs_id",
  "gs_name",
  "gs_description",
  "overlap_size",
  "overlap_genes",
  "fold_enrichment",
  "PValue",
  "FDR_within_query_collection",
  "significant_within_query_collection"
)

missing_columns <- setdiff(required_columns, names(significant_enrichment))

if (length(missing_columns) > 0L) {
  stop(
    "The significant enrichment table is missing required columns: ",
    paste(missing_columns, collapse = ", ")
  )
}

if (nrow(significant_enrichment) == 0L) {
  stop("The significant enrichment table contains no rows.")
}

go_enrichment <- significant_enrichment[
  collection_label == "GO Biological Process"
]

if (nrow(go_enrichment) == 0L) {
  stop("No significant GO Biological Process pathways were available.")
}

if (!all(go_enrichment$significant_within_query_collection)) {
  stop("The input contains GO rows that were not marked significant.")
}

if (anyNA(go_enrichment[, ..required_columns])) {
  stop("Required GO enrichment fields contain missing values.")
}

parsed_gene_counts <- vapply(
  go_enrichment$overlap_genes,
  function(gene_string) length(parse_gene_string(gene_string)),
  integer(1L)
)

if (!all(parsed_gene_counts == go_enrichment$overlap_size)) {
  stop("At least one parsed overlap-gene count differs from overlap_size.")
}

duplicate_pathway_keys <- go_enrichment[
  duplicated(go_enrichment[, .(query_id, gs_id)]) |
    duplicated(
      go_enrichment[, .(query_id, gs_id)],
      fromLast = TRUE
    )
]

if (nrow(duplicate_pathway_keys) > 0L) {
  stop("Duplicate query/pathway keys were detected in the input.")
}


# -----------------------------------------------------------------------------
# Cluster redundant pathways within each directional comparison
# -----------------------------------------------------------------------------

query_tables <- split(
  go_enrichment,
  by = "query_id",
  keep.by = TRUE
)

reduction_map <- rbindlist(
  lapply(
    query_tables,
    cluster_one_query,
    threshold = overlap_coefficient_threshold
  ),
  use.names = TRUE,
  fill = TRUE
)

setorder(
  reduction_map,
  query_order,
  redundancy_cluster,
  -is_representative_pathway,
  FDR_within_query_collection,
  gs_name
)


# -----------------------------------------------------------------------------
# Summarize each redundancy cluster as a developmental gene program
# -----------------------------------------------------------------------------

cluster_keys <- unique(reduction_map[, .(
  query_id,
  redundancy_cluster
)])

program_list <- vector("list", nrow(cluster_keys))

for (cluster_index in seq_len(nrow(cluster_keys))) {
  current_query_id <- cluster_keys$query_id[cluster_index]
  current_cluster_id <- cluster_keys$redundancy_cluster[cluster_index]

  cluster_rows <- reduction_map[
    query_id == current_query_id &
      redundancy_cluster == current_cluster_id
  ]

  representative_row <- cluster_rows[
    is_representative_pathway == TRUE
  ]

  if (nrow(representative_row) != 1L) {
    stop(
      "Cluster does not contain exactly one representative: ",
      current_cluster_id
    )
  }

  cluster_gene_lists <- cluster_rows$overlap_gene_vector
  union_genes <- sort(unique(unlist(
    cluster_gene_lists,
    use.names = FALSE
  )))
  core_genes <- sort(Reduce(intersect, cluster_gene_lists))

  program_list[[cluster_index]] <- data.table(
    query_id = representative_row$query_id,
    query_order = representative_row$query_order,
    contrast_order = representative_row$contrast_order,
    contrast_label = representative_row$contrast_label,
    reference_stage = representative_row$reference_stage,
    comparison_stage = representative_row$comparison_stage,
    direction_class = representative_row$direction_class,
    direction_display = representative_row$direction_display,
    redundancy_cluster = representative_row$redundancy_cluster,
    representative_gs_id = representative_row$gs_id,
    representative_gs_name = representative_row$gs_name,
    representative_gs_description =
      representative_row$gs_description,
    representative_overlap_size =
      representative_row$overlap_size,
    representative_overlap_genes =
      representative_row$overlap_genes,
    representative_fold_enrichment =
      representative_row$fold_enrichment,
    representative_p_value = representative_row$PValue,
    representative_fdr =
      representative_row$FDR_within_query_collection,
    member_pathway_count = nrow(cluster_rows),
    member_pathways = paste(
      cluster_rows$gs_name,
      collapse = "; "
    ),
    cluster_union_gene_count = length(union_genes),
    cluster_union_genes = paste(union_genes, collapse = "; "),
    cluster_core_gene_count = length(core_genes),
    cluster_core_genes = paste(core_genes, collapse = "; ")
  )
}

program_table <- rbindlist(
  program_list,
  use.names = TRUE,
  fill = TRUE
)

setorder(
  program_table,
  query_order,
  representative_fdr,
  -representative_fold_enrichment,
  -representative_overlap_size,
  representative_gs_name
)

program_table[
  ,
  representative_rank := seq_len(.N),
  by = query_id
]

program_table[, query_display := mapply(
  make_direction_label,
  reference_stage,
  comparison_stage,
  direction_class,
  USE.NAMES = FALSE
)]

program_table[
  ,
  representative_pathway_display := vapply(
    representative_gs_name,
    format_pathway_name,
    character(1L)
  )
]

report_pathways <- program_table[
  representative_rank <= maximum_report_pathways_per_query
]


# -----------------------------------------------------------------------------
# Validate the reduction
# -----------------------------------------------------------------------------

if (nrow(reduction_map) != nrow(go_enrichment)) {
  stop("Not all original GO pathways were retained in the audit map.")
}

cluster_representative_counts <- reduction_map[, .(
  representative_count = sum(is_representative_pathway)
), by = .(query_id, redundancy_cluster)]

if (!all(cluster_representative_counts$representative_count == 1L)) {
  stop("At least one redundancy cluster lacks exactly one representative.")
}

nonrepresentative_rows <- reduction_map[
  is_representative_pathway == FALSE
]

if (
  nrow(nonrepresentative_rows) > 0L &&
    any(
      nonrepresentative_rows$
        overlap_coefficient_with_representative <
        overlap_coefficient_threshold
    )
) {
  stop("A nonrepresentative pathway failed the overlap threshold.")
}

representative_fdr_check <- reduction_map[, .(
  representative_fdr = FDR_within_query_collection[
    is_representative_pathway
  ],
  minimum_cluster_fdr = min(FDR_within_query_collection)
), by = .(query_id, redundancy_cluster)]

if (!all(
  abs(
    representative_fdr_check$representative_fdr -
      representative_fdr_check$minimum_cluster_fdr
  ) < .Machine$double.eps^0.5
)) {
  stop("A cluster representative does not have the minimum cluster FDR.")
}

if (anyDuplicated(
  program_table[, .(query_id, redundancy_cluster)]
)) {
  stop("Duplicate nonredundant program keys were generated.")
}

if (nrow(report_pathways) == 0L) {
  stop("No pathways were selected for the report figure.")
}


# -----------------------------------------------------------------------------
# Save complete and reduced tables
# -----------------------------------------------------------------------------

reduction_map_output <- copy(reduction_map)
reduction_map_output[, overlap_gene_vector := NULL]

fwrite(reduction_map_output, redundancy_map_path)
fwrite(program_table, program_table_path)
fwrite(report_pathways, report_pathway_path)


# -----------------------------------------------------------------------------
# Create a compact, nonredundant report figure
# -----------------------------------------------------------------------------

plot_table <- copy(report_pathways)

setorder(
  plot_table,
  query_order,
  representative_rank
)

plot_table[, plot_key := paste(
  query_id,
  representative_gs_name,
  sep = "___"
)]

plot_table[, plot_key := factor(
  plot_key,
  levels = rev(plot_key)
)]

query_display_levels <- unique(plot_table$query_display)

plot_table[, query_display := factor(
  query_display,
  levels = query_display_levels
)]

pathway_label_map <- setNames(
  plot_table$representative_pathway_display,
  as.character(plot_table$plot_key)
)

plot_table[
  ,
  log2_fold_enrichment :=
    log2(representative_fold_enrichment)
]

plot_table[
  ,
  negative_log10_fdr :=
    -log10(pmax(representative_fdr, .Machine$double.xmin))
]

report_plot <- ggplot(
  plot_table,
  aes(
    x = log2_fold_enrichment,
    y = plot_key,
    size = representative_overlap_size,
    color = negative_log10_fdr
  )
) +
  geom_point(alpha = 0.90) +
  facet_grid(
    rows = vars(query_display),
    scales = "free_y",
    space = "free_y",
    switch = "y"
  ) +
  scale_y_discrete(labels = pathway_label_map) +
  scale_color_viridis_c(
    option = "C",
    end = 0.95,
    name = expression(-log[10](FDR))
  ) +
  scale_size_continuous(
    range = c(3, 9),
    name = "Overlapping\ngenes"
  ) +
  labs(
    title = "Nonredundant developmental GO programs",
    subtitle = paste0(
      "Representative pathways after gene-overlap reduction ",
      "(coefficient >= ",
      format(overlap_coefficient_threshold, nsmall = 2),
      ")"
    ),
    x = expression(log[2](fold~enrichment)),
    y = NULL,
    caption = paste0(
      "Representative = lowest-FDR pathway per overlap cluster; ",
      "up to ",
      maximum_report_pathways_per_query,
      " pathways shown per directional comparison."
    )
  ) +
  theme_minimal(base_size = 11) +
  theme(
    panel.grid.major.y = element_blank(),
    panel.grid.minor = element_blank(),
    strip.placement = "outside",
    strip.background = element_rect(
      fill = "grey95",
      color = "grey80"
    ),
    strip.text.y.left = element_text(
      angle = 0,
      face = "bold",
      hjust = 1
    ),
    axis.text.y = element_text(size = 9),
    plot.title = element_text(face = "bold"),
    plot.subtitle = element_text(color = "grey30"),
    plot.caption = element_text(
      color = "grey35",
      hjust = 0
    ),
    legend.position = "right",
    plot.margin = margin(10, 15, 10, 10)
  )

figure_height <- max(
  7,
  3.0 + 0.42 * nrow(plot_table) +
    0.45 * uniqueN(plot_table$query_id)
)

ggsave(
  filename = figure_path,
  plot = report_plot,
  width = 12,
  height = figure_height,
  units = "in",
  dpi = 300,
  bg = "white"
)


# -----------------------------------------------------------------------------
# Save validation and reproducibility metadata
# -----------------------------------------------------------------------------

query_original_counts <- reduction_map[, .(
  original_significant_pathways = .N
), by = query_id]

query_validation_summary <- program_table[, .(
  nonredundant_programs = .N,
  pathways_in_report_figure = sum(
    representative_rank <= maximum_report_pathways_per_query
  )
), by = query_id]

query_validation_summary <- merge(
  query_original_counts,
  query_validation_summary,
  by = "query_id",
  all = TRUE,
  sort = FALSE
)

query_validation_summary[
  ,
  pathways_collapsed :=
    original_significant_pathways - nonredundant_programs
]

setcolorder(
  query_validation_summary,
  c(
    "query_id",
    "original_significant_pathways",
    "nonredundant_programs",
    "pathways_collapsed",
    "pathways_in_report_figure"
  )
)

validation_lines <- c(
  "CELLXGENE DEVELOPMENTAL ENRICHMENT REDUNDANCY REDUCTION",
  "======================================================",
  "",
  paste0("Input file: ", input_path),
  paste0("Input MD5: ", unname(tools::md5sum(input_path))),
  paste0(
    "Gene-overlap coefficient threshold: ",
    format(overlap_coefficient_threshold, nsmall = 2)
  ),
  paste0(
    "Maximum report pathways per query: ",
    maximum_report_pathways_per_query
  ),
  paste0(
    "Significant GO pathways reviewed: ",
    nrow(go_enrichment)
  ),
  paste0(
    "Directional queries represented: ",
    uniqueN(go_enrichment$query_id)
  ),
  paste0(
    "Nonredundant gene programs retained: ",
    nrow(program_table)
  ),
  paste0(
    "Pathways collapsed as redundant: ",
    nrow(go_enrichment) - nrow(program_table)
  ),
  paste0(
    "Pathways displayed in report figure: ",
    nrow(report_pathways)
  ),
  "",
  "Per-query summary:",
  apply(
    query_validation_summary,
    1,
    function(summary_row) {
      paste0(
        "- ",
        summary_row[["query_id"]],
        ": original=",
        summary_row[["original_significant_pathways"]],
        ", nonredundant=",
        summary_row[["nonredundant_programs"]],
        ", collapsed=",
        summary_row[["pathways_collapsed"]],
        ", plotted=",
        summary_row[["pathways_in_report_figure"]]
      )
    }
  ),
  "",
  "Validation checks passed:",
  "- Required input fields were present and complete",
  "- Parsed overlap-gene counts matched overlap_size",
  "- Query/pathway keys were unique",
  "- Every original GO pathway was retained in the audit map",
  "- Every redundancy cluster contained exactly one representative",
  "- Every nonrepresentative met the overlap-coefficient threshold",
  "- Every representative had the minimum FDR in its cluster",
  "- Nonredundant gene-program keys were unique",
  "- Complete results remain separate from the reduced figure",
  "",
  paste0("Redundancy map: ", redundancy_map_path),
  paste0("Nonredundant gene programs: ", program_table_path),
  paste0("Report pathway table: ", report_pathway_path),
  paste0("Report figure: ", figure_path)
)

writeLines(validation_lines, validation_path)

writeLines(
  capture.output(sessionInfo()),
  session_info_path
)


# -----------------------------------------------------------------------------
# Console summary
# -----------------------------------------------------------------------------

cat(
  "Developmental pathway redundancy reduction completed successfully.\n"
)
cat(
  "Significant GO pathways reviewed:",
  nrow(go_enrichment),
  "\n"
)
cat(
  "Nonredundant gene programs retained:",
  nrow(program_table),
  "\n"
)
cat(
  "Pathways collapsed as redundant:",
  nrow(go_enrichment) - nrow(program_table),
  "\n"
)
cat(
  "Pathways displayed in report figure:",
  nrow(report_pathways),
  "\n"
)
cat("Redundancy map:", redundancy_map_path, "\n")
cat("Gene-program table:", program_table_path, "\n")
cat("Report pathway table:", report_pathway_path, "\n")
cat("Report figure:", figure_path, "\n")
cat("Validation report:", validation_path, "\n")
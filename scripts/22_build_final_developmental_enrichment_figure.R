#!/usr/bin/env Rscript

# =============================================================================
# Script 22: Build the final developmental-enrichment report figure
# =============================================================================
# This script:
#   1. Reads the 13 nonredundant pathways from Script 21.
#   2. Flags non-translation terms dominated by ribosomal genes.
#   3. Saves an annotated report-pathway table.
#   4. Creates a compact, publication-ready figure.
# =============================================================================

suppressPackageStartupMessages({
  library(data.table)
  library(ggplot2)
})


# -----------------------------------------------------------------------------
# Paths and settings
# -----------------------------------------------------------------------------

project_root <- normalizePath(".", winslash = "/", mustWork = TRUE)

input_path <- file.path(
  project_root,
  "results/tables/cellxgene_developmental_report_pathways.csv"
)

annotated_table_path <- file.path(
  project_root,
  "results/tables/cellxgene_developmental_report_pathways_annotated.csv"
)

figure_path <- file.path(
  project_root,
  "results/figures/cellxgene_developmental_final_gobp_dotplot.png"
)

validation_path <- file.path(
  project_root,
  "data/metadata/cellxgene_developmental_final_figure_validation.txt"
)

session_info_path <- file.path(
  project_root,
  "data/metadata/cellxgene_developmental_final_figure_session_info.txt"
)

dir.create(
  dirname(annotated_table_path),
  recursive = TRUE,
  showWarnings = FALSE
)

dir.create(
  dirname(figure_path),
  recursive = TRUE,
  showWarnings = FALSE
)

dir.create(
  dirname(validation_path),
  recursive = TRUE,
  showWarnings = FALSE
)

ribosomal_fraction_threshold <- 0.50
pathway_wrap_width <- 42L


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


wrap_label <- function(label, width = pathway_wrap_width) {
  paste(strwrap(label, width = width), collapse = "\n")
}


shorten_stage_name <- function(stage_name) {
  stage_name <- gsub(
    "Neonatal and infancy",
    "Neonatal/infancy",
    stage_name,
    fixed = TRUE
  )

  stage_name
}


make_compact_query_label <- function(
  reference_stage,
  comparison_stage,
  direction_class
) {
  reference_stage <- shorten_stage_name(reference_stage)
  comparison_stage <- shorten_stage_name(comparison_stage)

  if (direction_class == "lower") {
    paste0(reference_stage, "-enriched\nvs ", comparison_stage)
  } else if (direction_class == "higher") {
    paste0(comparison_stage, "-enriched\nvs ", reference_stage)
  } else {
    paste0(reference_stage, "\nvs ", comparison_stage)
  }
}


# -----------------------------------------------------------------------------
# Read and validate the Script 21 report-pathway table
# -----------------------------------------------------------------------------

if (!file.exists(input_path)) {
  stop("Required input file was not found: ", input_path)
}

report_pathways <- fread(input_path)

required_columns <- c(
  "query_id",
  "query_order",
  "contrast_label",
  "reference_stage",
  "comparison_stage",
  "direction_class",
  "redundancy_cluster",
  "representative_gs_name",
  "representative_pathway_display",
  "representative_overlap_size",
  "representative_overlap_genes",
  "representative_fold_enrichment",
  "representative_fdr",
  "representative_rank"
)

missing_columns <- setdiff(
  required_columns,
  names(report_pathways)
)

if (length(missing_columns) > 0L) {
  stop(
    "The report-pathway table is missing required columns: ",
    paste(missing_columns, collapse = ", ")
  )
}

if (nrow(report_pathways) == 0L) {
  stop("The report-pathway table contains no rows.")
}

if (anyNA(report_pathways[, ..required_columns])) {
  stop("Required report-pathway fields contain missing values.")
}

if (anyDuplicated(
  report_pathways[, .(query_id, redundancy_cluster)]
)) {
  stop("Duplicate query/cluster keys were detected.")
}

if (any(
  report_pathways$representative_fold_enrichment <= 0
)) {
  stop("Fold-enrichment values must be greater than zero.")
}

if (any(
  report_pathways$representative_fdr <= 0 |
    report_pathways$representative_fdr >= 1
)) {
  stop("FDR values must be between zero and one.")
}


# -----------------------------------------------------------------------------
# Calculate a reproducible annotation-caution flag
# -----------------------------------------------------------------------------

gene_lists <- lapply(
  report_pathways$representative_overlap_genes,
  parse_gene_string
)

parsed_gene_counts <- lengths(gene_lists)

if (!all(
  parsed_gene_counts ==
    report_pathways$representative_overlap_size
)) {
  stop(
    "Parsed gene counts do not match representative_overlap_size."
  )
}

ribosomal_gene_counts <- vapply(
  gene_lists,
  function(genes) {
    sum(grepl("^(RPL|RPS)", genes))
  },
  integer(1L)
)

report_pathways[
  ,
  ribosomal_gene_count := ribosomal_gene_counts
]

report_pathways[
  ,
  ribosomal_gene_fraction :=
    ribosomal_gene_count / representative_overlap_size
]

report_pathways[
  ,
  explicitly_translation_related := grepl(
    "TRANSLATION|RIBOSOM",
    representative_gs_name,
    ignore.case = TRUE
  )
]

report_pathways[
  ,
  annotation_caution :=
    ribosomal_gene_fraction >= ribosomal_fraction_threshold &
    !explicitly_translation_related
]

report_pathways[
  ,
  annotation_caution_reason := fifelse(
    annotation_caution,
    paste0(
      "Non-translation GO label with ",
      round(100 * ribosomal_gene_fraction, 1),
      "% ribosomal overlap genes"
    ),
    ""
  )
]

report_pathways[
  ,
  compact_query_label := mapply(
    make_compact_query_label,
    reference_stage,
    comparison_stage,
    direction_class,
    USE.NAMES = FALSE
  )
]

report_pathways[
  ,
  final_pathway_label := vapply(
    representative_pathway_display,
    wrap_label,
    character(1L)
  )
]

report_pathways[
  annotation_caution == TRUE,
  final_pathway_label := paste0(
    final_pathway_label,
    " †"
  )
]

fwrite(
  report_pathways,
  annotated_table_path
)


# -----------------------------------------------------------------------------
# Prepare plotting fields
# -----------------------------------------------------------------------------

plot_table <- copy(report_pathways)

setorder(
  plot_table,
  query_order,
  representative_rank
)

plot_table[
  ,
  plot_key := paste(
    query_id,
    representative_gs_name,
    sep = "___"
  )
]

if (anyDuplicated(plot_table$plot_key)) {
  stop("Plot keys are not unique.")
}

plot_table[
  ,
  plot_key := factor(
    plot_key,
    levels = rev(plot_key)
  )
]

query_label_levels <- unique(
  plot_table$compact_query_label
)

plot_table[
  ,
  compact_query_label := factor(
    compact_query_label,
    levels = query_label_levels
  )
]

pathway_label_map <- setNames(
  plot_table$final_pathway_label,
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
    -log10(
      pmax(
        representative_fdr,
        .Machine$double.xmin
      )
    )
]


# -----------------------------------------------------------------------------
# Create the final compact report figure
# -----------------------------------------------------------------------------

final_plot <- ggplot(
  plot_table,
  aes(
    x = log2_fold_enrichment,
    y = plot_key,
    size = representative_overlap_size,
    color = negative_log10_fdr
  )
) +
  geom_point(alpha = 0.92) +
  facet_grid(
    rows = vars(compact_query_label),
    scales = "free_y",
    space = "free_y"
  ) +
  scale_y_discrete(
    labels = pathway_label_map
  ) +
  scale_x_continuous(
    expand = expansion(
      mult = c(0.05, 0.12)
    )
  ) +
  scale_color_viridis_c(
    option = "C",
    end = 0.95,
    name = expression(-log[10](FDR))
  ) +
  scale_size_continuous(
    range = c(3.2, 9.0),
    name = "Overlapping genes"
  ) +
  guides(
    color = guide_colorbar(
      title.position = "top",
      barwidth = grid::unit(6.5, "cm"),
      barheight = grid::unit(0.35, "cm")
    ),
    size = guide_legend(
      title.position = "top",
      nrow = 1
    )
  ) +
  labs(
    title = paste0(
      "Developmental programs enriched ",
      "in early brain stages"
    ),
    subtitle = paste0(
      "Nonredundant GO Biological Process representatives ",
      "(gene-overlap coefficient >= 0.80)"
    ),
    x = expression(log[2](fold~enrichment)),
    y = NULL,
    caption = paste0(
      "Point size indicates overlapping genes; ",
      "color indicates adjusted significance. ",
      "† Non-translation GO term with >=50% ribosomal genes; ",
      "interpret cautiously."
    )
  ) +
  theme_minimal(base_size = 11) +
  theme(
    panel.grid.major.y = element_blank(),
    panel.grid.minor = element_blank(),
    strip.background = element_rect(
      fill = "grey95",
      color = "grey80"
    ),
    strip.text.y.right = element_text(
      angle = 0,
      face = "bold",
      size = 9,
      hjust = 0.5
    ),
    axis.text.y = element_text(size = 9),
    plot.title = element_text(
      face = "bold",
      size = 15
    ),
    plot.subtitle = element_text(
      color = "grey30",
      size = 10.5
    ),
    plot.caption = element_text(
      color = "grey35",
      hjust = 0,
      size = 8.5,
      margin = margin(t = 8)
    ),
    plot.title.position = "plot",
    plot.caption.position = "plot",
    legend.position = "bottom",
    legend.box = "horizontal",
    legend.margin = margin(t = 4),
    plot.margin = margin(
      12,
      15,
      12,
      12
    )
  )

figure_height <- max(
  8.5,
  3.3 +
    0.43 * nrow(plot_table) +
    0.35 * uniqueN(plot_table$query_id)
)

ggsave(
  filename = figure_path,
  plot = final_plot,
  width = 12.5,
  height = figure_height,
  units = "in",
  dpi = 300,
  bg = "white",
  limitsize = FALSE
)


# -----------------------------------------------------------------------------
# Validation and reproducibility metadata
# -----------------------------------------------------------------------------

caution_table <- report_pathways[
  annotation_caution == TRUE,
  .(
    query_id,
    representative_gs_name,
    ribosomal_gene_count,
    representative_overlap_size,
    ribosomal_gene_fraction,
    annotation_caution_reason
  )
]

validation_lines <- c(
  "CELLXGENE FINAL DEVELOPMENTAL ENRICHMENT FIGURE",
  "================================================",
  "",
  paste0("Input file: ", input_path),
  paste0(
    "Input MD5: ",
    unname(tools::md5sum(input_path))
  ),
  paste0(
    "Representative programs reviewed: ",
    nrow(report_pathways)
  ),
  paste0(
    "Directional queries represented: ",
    uniqueN(report_pathways$query_id)
  ),
  paste0(
    "Ribosomal annotation-caution threshold: ",
    format(
      ribosomal_fraction_threshold,
      nsmall = 2
    )
  ),
  paste0(
    "Programs flagged for cautious interpretation: ",
    nrow(caution_table)
  ),
  "",
  "Flagged programs:",
  if (nrow(caution_table) == 0L) {
    "- None"
  } else {
    apply(
      caution_table,
      1,
      function(flagged_row) {
        paste0(
          "- ",
          flagged_row[["query_id"]],
          " / ",
          flagged_row[["representative_gs_name"]],
          ": ",
          flagged_row[["annotation_caution_reason"]]
        )
      }
    )
  },
  "",
  "Validation checks passed:",
  "- Required Script 21 columns were present and complete",
  "- Query/cluster keys were unique",
  paste0(
    "- Parsed overlap-gene counts matched ",
    "representative_overlap_size"
  ),
  "- Fold enrichment and FDR values were in valid ranges",
  paste0(
    "- All representative programs were retained ",
    "in the annotated table"
  ),
  paste0(
    "- Annotation cautions were assigned by ",
    "a documented gene-based rule"
  ),
  "- Plot keys and facet labels were unique and ordered",
  "",
  paste0(
    "Annotated pathway table: ",
    annotated_table_path
  ),
  paste0(
    "Final report figure: ",
    figure_path
  )
)

writeLines(
  validation_lines,
  validation_path
)

writeLines(
  capture.output(sessionInfo()),
  session_info_path
)


# -----------------------------------------------------------------------------
# Console summary
# -----------------------------------------------------------------------------

cat(
  "Final developmental enrichment figure ",
  "completed successfully.\n",
  sep = ""
)

cat(
  "Representative programs retained:",
  nrow(report_pathways),
  "\n"
)

cat(
  "Directional queries represented:",
  uniqueN(report_pathways$query_id),
  "\n"
)

cat(
  "Programs flagged for cautious interpretation:",
  nrow(caution_table),
  "\n"
)

cat(
  "Annotated pathway table:",
  annotated_table_path,
  "\n"
)

cat(
  "Final report figure:",
  figure_path,
  "\n"
)

cat(
  "Validation report:",
  validation_path,
  "\n"
)
#!/usr/bin/env Rscript

# Perform directional over-representation analysis for the shared
# developmental programs prioritized in Script 19. Hallmark and Gene Ontology
# Biological Process gene sets are obtained through msigdbr, and the complete
# Script 18 tested-gene set is used as the statistical background.

suppressPackageStartupMessages({
  library(data.table)
  library(ggplot2)
  library(msigdbr)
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

shared_program_input_path <- file.path(
  table_dir,
  "cellxgene_developmental_shared_program_candidates.csv"
)

all_pairwise_input_path <- file.path(
  table_dir,
  "cellxgene_edger_pairwise_all_results.csv.gz"
)

query_definition_path <- file.path(
  table_dir,
  "cellxgene_developmental_enrichment_query_definitions.csv"
)

query_gene_path <- file.path(
  table_dir,
  "cellxgene_developmental_enrichment_query_genes.csv"
)

all_enrichment_path <- file.path(
  table_dir,
  "cellxgene_developmental_enrichment_all_results.csv.gz"
)

significant_enrichment_path <- file.path(
  table_dir,
  "cellxgene_developmental_enrichment_significant.csv"
)

top_pathway_path <- file.path(
  table_dir,
  "cellxgene_developmental_enrichment_top_pathways.csv"
)

enrichment_summary_path <- file.path(
  table_dir,
  "cellxgene_developmental_enrichment_summary.csv"
)

msigdb_membership_path <- file.path(
  metadata_dir,
  "msigdb_developmental_enrichment_gene_set_membership.csv.gz"
)

msigdb_collection_path <- file.path(
  metadata_dir,
  "msigdb_collection_inventory.csv"
)

validation_path <- file.path(
  metadata_dir,
  "cellxgene_developmental_enrichment_validation.txt"
)

session_path <- file.path(
  metadata_dir,
  "R_sessionInfo_step6_developmental_enrichment.txt"
)

hallmark_png_path <- file.path(
  figure_dir,
  "cellxgene_developmental_hallmark_enrichment_dotplot.png"
)

hallmark_pdf_path <- file.path(
  figure_dir,
  "cellxgene_developmental_hallmark_enrichment_dotplot.pdf"
)

gobp_png_path <- file.path(
  figure_dir,
  "cellxgene_developmental_gobp_enrichment_dotplot.png"
)

gobp_pdf_path <- file.path(
  figure_dir,
  "cellxgene_developmental_gobp_enrichment_dotplot.pdf"
)

count_png_path <- file.path(
  figure_dir,
  "cellxgene_developmental_significant_enrichment_counts.png"
)

count_pdf_path <- file.path(
  figure_dir,
  "cellxgene_developmental_significant_enrichment_counts.pdf"
)


# -----------------------------------------------------------------------------
# Analysis constants.
# -----------------------------------------------------------------------------

minimum_query_genes <- 5L
minimum_gene_set_size <- 10L
maximum_gene_set_size <- 500L
minimum_overlap_genes <- 3L
fdr_threshold <- 0.05

top_pathways_per_query_table <- 10L
top_pathways_per_query_plot <- 8L

collection_order <- c(
  "Hallmark",
  "GO Biological Process"
)


# -----------------------------------------------------------------------------
# Helper functions.
# -----------------------------------------------------------------------------

best_evidence_scope <- function(values) {
  values <- unique(as.character(values))

  if ("primary" %in% values) {
    return("primary")
  }

  if ("secondary" %in% values) {
    return("secondary")
  }

  if ("exploratory" %in% values) {
    return("exploratory")
  }

  "unclassified"
}


clean_pathway_name <- function(values) {
  values <- sub("^HALLMARK_", "", values)
  values <- sub("^GOBP_", "", values)
  values <- gsub("_", " ", values, fixed = TRUE)
  tools::toTitleCase(tolower(values))
}


wrap_text <- function(values, width = 42L) {
  vapply(
    values,
    function(value) {
      paste(strwrap(value, width = width), collapse = "\n")
    },
    character(1L),
    USE.NAMES = FALSE
  )
}


run_over_representation <- function(
  query_genes,
  universe_genes,
  gene_set_index,
  query_metadata
) {
  query_genes <- sort(unique(as.character(query_genes)))
  universe_genes <- sort(unique(as.character(universe_genes)))

  missing_query_genes <- setdiff(query_genes, universe_genes)

  if (length(missing_query_genes) > 0L) {
    stop(
      "Query genes were absent from the tested-gene universe for ",
      query_metadata$query_id,
      ": ",
      paste(missing_query_genes, collapse = ", ")
    )
  }

  query_size <- length(query_genes)
  universe_size <- length(universe_genes)

  result_list <- vector("list", nrow(gene_set_index))
  result_index <- 0L

  for (gene_set_row in seq_len(nrow(gene_set_index))) {
    gene_set_genes <- intersect(
      gene_set_index$gene_symbols[[gene_set_row]],
      universe_genes
    )

    gene_set_size <- length(gene_set_genes)

    if (
      gene_set_size < minimum_gene_set_size ||
        gene_set_size > maximum_gene_set_size
    ) {
      next
    }

    overlap_genes <- sort(intersect(query_genes, gene_set_genes))
    overlap_size <- length(overlap_genes)

    non_query_in_gene_set <- gene_set_size - overlap_size
    query_not_in_gene_set <- query_size - overlap_size
    neither_query_nor_gene_set <- (
      universe_size - gene_set_size - query_size + overlap_size
    )

    if (any(c(
      non_query_in_gene_set,
      query_not_in_gene_set,
      neither_query_nor_gene_set
    ) < 0)) {
      stop(
        "Invalid enrichment contingency table for ",
        query_metadata$query_id,
        " / ",
        gene_set_index$gs_name[gene_set_row]
      )
    }

    p_value <- phyper(
      q = overlap_size - 1L,
      m = gene_set_size,
      n = universe_size - gene_set_size,
      k = query_size,
      lower.tail = FALSE
    )

    gene_ratio <- overlap_size / query_size
    background_ratio <- gene_set_size / universe_size

    fold_enrichment <- if (background_ratio > 0) {
      gene_ratio / background_ratio
    } else {
      NA_real_
    }

    odds_ratio_haldane <- (
      (overlap_size + 0.5) * (neither_query_nor_gene_set + 0.5)
    ) / (
      (query_not_in_gene_set + 0.5) *
        (non_query_in_gene_set + 0.5)
    )

    result_index <- result_index + 1L

    result_list[[result_index]] <- data.table(
      query_id = query_metadata$query_id,
      query_order = query_metadata$query_order,
      contrast_order = query_metadata$contrast_order,
      contrast_id = query_metadata$contrast_id,
      contrast_type = query_metadata$contrast_type,
      contrast_label = query_metadata$contrast_label,
      reference_stage = query_metadata$reference_stage,
      comparison_stage = query_metadata$comparison_stage,
      direction_class = query_metadata$direction_class,
      direction_display = query_metadata$direction_display,
      best_evidence_scope = query_metadata$best_evidence_scope,
      collection_label = gene_set_index$collection_label[gene_set_row],
      db_version = gene_set_index$db_version[gene_set_row],
      gs_id = gene_set_index$gs_id[gene_set_row],
      gs_name = gene_set_index$gs_name[gene_set_row],
      gs_description = gene_set_index$gs_description[gene_set_row],
      query_size = query_size,
      universe_size = universe_size,
      gene_set_size_in_universe = gene_set_size,
      overlap_size = overlap_size,
      gene_ratio = gene_ratio,
      background_ratio = background_ratio,
      fold_enrichment = fold_enrichment,
      odds_ratio_haldane = odds_ratio_haldane,
      PValue = p_value,
      overlap_genes = paste(overlap_genes, collapse = "; ")
    )
  }

  if (result_index == 0L) {
    stop(
      "No gene sets passed the size filters for ",
      query_metadata$query_id,
      " / ",
      unique(gene_set_index$collection_label)
    )
  }

  result_table <- rbindlist(
    result_list[seq_len(result_index)],
    use.names = TRUE,
    fill = TRUE
  )

  result_table[, FDR_within_query_collection := p.adjust(
    PValue,
    method = "BH"
  )]

  result_table[, significant_within_query_collection := (
    FDR_within_query_collection < fdr_threshold &
      overlap_size >= minimum_overlap_genes
  )]

  setorder(
    result_table,
    FDR_within_query_collection,
    PValue,
    -fold_enrichment,
    -overlap_size,
    gs_name
  )

  result_table[, pathway_rank_within_query_collection := seq_len(.N)]

  result_table
}


make_enrichment_dotplot <- function(
  enrichment_table,
  query_table,
  collection_name,
  plot_title,
  output_png,
  output_pdf,
  plot_height
) {
  plot_table <- enrichment_table[
    collection_label == collection_name &
      significant_within_query_collection == TRUE
  ]

  if (nrow(plot_table) > 0L) {
    setorder(
      plot_table,
      query_order,
      FDR_within_query_collection,
      -fold_enrichment,
      -overlap_size
    )

    plot_table <- plot_table[
      ,
      head(.SD, top_pathways_per_query_plot),
      by = query_id
    ]

    plot_table[, pathway_display := clean_pathway_name(gs_name)]
    plot_table[, pathway_key := paste(
      query_id,
      pathway_display,
      sep = "|||"
    )]

    plot_table[, facet_label := paste0(
      contrast_label,
      "\n",
      direction_display
    )]

    facet_levels <- query_table[
      eligible_for_enrichment == TRUE
    ][
      order(query_order),
      unique(paste0(contrast_label, "\n", direction_display))
    ]

    plot_table[, facet_label := factor(
      facet_label,
      levels = facet_levels
    )]

    pathway_levels <- rev(unique(
      plot_table[
        order(query_order, FDR_within_query_collection),
        pathway_key
      ]
    ))

    plot_table[, pathway_key := factor(
      pathway_key,
      levels = pathway_levels
    )]

    plot_table[, negative_log10_fdr := -log10(pmax(
      FDR_within_query_collection,
      .Machine$double.xmin
    ))]

    plot_table[, log2_fold_enrichment := log2(fold_enrichment)]

    enrichment_plot <- ggplot(
      plot_table,
      aes(
        x = log2_fold_enrichment,
        y = pathway_key,
        size = overlap_size,
        color = negative_log10_fdr
      )
    ) +
      geom_point(alpha = 0.88) +
      facet_wrap(
        ~facet_label,
        scales = "free_y",
        ncol = 2,
        drop = TRUE
      ) +
      scale_y_discrete(
        labels = function(values) {
          pathway_names <- sub(
            "^.*[|][|][|]",
            "",
            values
          )

          wrap_text(pathway_names, width = 40L)
        }
      ) +
      scale_color_viridis_c(option = "C") +
      scale_size_continuous(range = c(2.5, 8)) +
      labs(
        title = plot_title,
        subtitle = paste0(
          "Directional shared programs; BH FDR < ",
          fdr_threshold,
          " and at least ",
          minimum_overlap_genes,
          " overlapping genes"
        ),
        x = "log2 fold enrichment",
        y = NULL,
        size = "Overlapping\ngenes",
        color = "-log10\nFDR"
      ) +
      theme_minimal(base_size = 10.5) +
      theme(
        panel.grid.major.y = element_blank(),
        panel.grid.minor = element_blank(),
        strip.text = element_text(face = "bold"),
        axis.text.y = element_text(size = 8.5)
      )
  } else {
    enrichment_plot <- ggplot() +
      annotate(
        "text",
        x = 0,
        y = 0,
        label = paste0(
          "No ",
          collection_name,
          " pathways met the enrichment criteria."
        ),
        size = 5
      ) +
      xlim(-1, 1) +
      ylim(-1, 1) +
      labs(title = plot_title) +
      theme_void()
  }

  ggsave(
    output_png,
    plot = enrichment_plot,
    width = 15,
    height = plot_height,
    dpi = 300
  )

  ggsave(
    output_pdf,
    plot = enrichment_plot,
    width = 15,
    height = plot_height
  )
}


# -----------------------------------------------------------------------------
# Validate and read the two analysis inputs.
# -----------------------------------------------------------------------------

if (!file.exists(shared_program_input_path)) {
  stop(
    "Script 19 shared-program table was not found: ",
    shared_program_input_path
  )
}

if (!file.exists(all_pairwise_input_path)) {
  stop(
    "Script 18 full pairwise result table was not found: ",
    all_pairwise_input_path
  )
}

shared_programs <- fread(shared_program_input_path)

required_shared_columns <- c(
  "gene_id",
  "feature_name",
  "contrast_order",
  "contrast_id",
  "contrast_type",
  "contrast_label",
  "reference_stage",
  "comparison_stage",
  "best_evidence_scope",
  "dominant_direction",
  "direction_consistency",
  "direction_consistent_shared_program"
)

missing_shared_columns <- setdiff(
  required_shared_columns,
  names(shared_programs)
)

if (length(missing_shared_columns) > 0L) {
  stop(
    "Shared-program table is missing required columns: ",
    paste(missing_shared_columns, collapse = ", ")
  )
}

if (nrow(shared_programs) == 0L) {
  stop("Shared-program table contains no rows.")
}

if (anyNA(shared_programs[, ..required_shared_columns])) {
  stop("Shared-program table has missing values in required columns.")
}

if (anyDuplicated(shared_programs[, .(gene_id, contrast_id)])) {
  stop("Shared-program table contains duplicated gene/contrast keys.")
}

if (!all(shared_programs$direction_consistent_shared_program)) {
  stop("A shared-program input row was not direction-consistent.")
}

pairwise_header <- names(fread(
  all_pairwise_input_path,
  nrows = 0L
))

required_pairwise_columns <- c(
  "contrast_id",
  "feature_name"
)

missing_pairwise_columns <- setdiff(
  required_pairwise_columns,
  pairwise_header
)

if (length(missing_pairwise_columns) > 0L) {
  stop(
    "Full pairwise result table is missing required columns: ",
    paste(missing_pairwise_columns, collapse = ", ")
  )
}

message("Reading the tested-gene universe from the full pairwise table.")

pairwise_gene_universe <- fread(
  all_pairwise_input_path,
  select = required_pairwise_columns
)

if (anyNA(pairwise_gene_universe)) {
  stop("Full pairwise table has missing contrast IDs or gene symbols.")
}

pairwise_gene_universe <- unique(pairwise_gene_universe)

universe_by_contrast <- pairwise_gene_universe[
  ,
  .(
    universe_size = uniqueN(feature_name),
    universe_genes = list(sort(unique(feature_name)))
  ),
  by = contrast_id
]

message(
  "Validated ",
  format(nrow(shared_programs), big.mark = ","),
  " direction-consistent shared gene/contrast programs."
)


# -----------------------------------------------------------------------------
# Build directional enrichment queries from the shared programs.
# -----------------------------------------------------------------------------

shared_programs[, direction_class := fcase(
  startsWith(dominant_direction, "Higher in "),
  "higher",
  startsWith(dominant_direction, "Lower in "),
  "lower",
  default = NA_character_
)]

if (anyNA(shared_programs$direction_class)) {
  stop("At least one shared program has an unrecognized direction label.")
}

shared_programs[, direction_display := fifelse(
  direction_class == "higher",
  paste0("Higher in ", comparison_stage),
  paste0("Lower in ", comparison_stage)
)]

shared_programs[, query_id := paste(
  contrast_id,
  direction_class,
  sep = "__"
)]

shared_programs[, query_order := (
  contrast_order * 10L + fifelse(direction_class == "higher", 1L, 2L)
)]

query_gene_table <- unique(shared_programs[
  ,
  .(
    query_id,
    query_order,
    contrast_order,
    contrast_id,
    contrast_type,
    contrast_label,
    reference_stage,
    comparison_stage,
    direction_class,
    direction_display,
    gene_id,
    feature_name
  )
])

if (anyDuplicated(query_gene_table[, .(query_id, gene_id)])) {
  stop("Directional enrichment query contains duplicated gene IDs.")
}

query_table <- shared_programs[
  ,
  .(
    query_size = uniqueN(feature_name),
    best_evidence_scope = best_evidence_scope(best_evidence_scope),
    minimum_direction_consistency = min(direction_consistency),
    median_direction_consistency = median(direction_consistency)
  ),
  by = .(
    query_id,
    query_order,
    contrast_order,
    contrast_id,
    contrast_type,
    contrast_label,
    reference_stage,
    comparison_stage,
    direction_class,
    direction_display
  )
]

query_table <- merge(
  query_table,
  universe_by_contrast[, .(contrast_id, universe_size)],
  by = "contrast_id",
  all.x = TRUE,
  sort = FALSE
)

if (anyNA(query_table$universe_size)) {
  stop("At least one enrichment query lacks a tested-gene universe.")
}

query_table[, eligible_for_enrichment := (
  query_size >= minimum_query_genes
)]

query_table[, skip_reason := fifelse(
  eligible_for_enrichment,
  "",
  paste0("fewer than ", minimum_query_genes, " query genes")
)]

setorder(query_table, query_order)
setorder(query_gene_table, query_order, feature_name)

for (query_index in seq_len(nrow(query_table))) {
  query_id_value <- query_table$query_id[query_index]
  contrast_id_value <- query_table$contrast_id[query_index]

  query_genes <- query_gene_table[
    query_id == query_id_value,
    feature_name
  ]

  universe_genes <- universe_by_contrast[
    contrast_id == contrast_id_value,
    universe_genes[[1L]]
  ]

  missing_genes <- setdiff(query_genes, universe_genes)

  if (length(missing_genes) > 0L) {
    stop(
      "Query genes were absent from the full tested universe for ",
      query_id_value,
      ": ",
      paste(missing_genes, collapse = ", ")
    )
  }
}

fwrite(query_table, query_definition_path)
fwrite(query_gene_table, query_gene_path)


# -----------------------------------------------------------------------------
# Retrieve and save exact MSigDB Hallmark and GO BP gene-set definitions.
# -----------------------------------------------------------------------------

message(
  "Retrieving MSigDB gene sets. The first msigdbr use may download and ",
  "cache the database."
)

available_collections <- as.data.table(msigdbr_collections(
  db_species = "HS"
))

required_collection_keys <- data.table(
  gs_collection = c("H", "C5"),
  gs_subcollection = c("", "GO:BP")
)

collection_check <- merge(
  required_collection_keys,
  available_collections,
  by = c("gs_collection", "gs_subcollection"),
  all.x = TRUE,
  sort = FALSE
)

if (anyNA(collection_check$num_genesets)) {
  stop(
    "The installed msigdbr database does not contain the required ",
    "Hallmark and GO:BP collections."
  )
}

fwrite(available_collections, msigdb_collection_path)

hallmark_membership <- as.data.table(msigdbr(
  db_species = "HS",
  species = "Homo sapiens",
  collection = "H"
))

gobp_membership <- as.data.table(msigdbr(
  db_species = "HS",
  species = "Homo sapiens",
  collection = "C5",
  subcollection = "GO:BP"
))

required_msigdb_columns <- c(
  "gene_symbol",
  "gs_id",
  "gs_name",
  "gs_description",
  "db_version"
)

if (length(setdiff(required_msigdb_columns, names(hallmark_membership))) > 0L) {
  stop("Hallmark msigdbr table is missing required columns.")
}

if (length(setdiff(required_msigdb_columns, names(gobp_membership))) > 0L) {
  stop("GO:BP msigdbr table is missing required columns.")
}

hallmark_membership[, collection_label := "Hallmark"]
gobp_membership[, collection_label := "GO Biological Process"]

gene_set_membership <- rbindlist(
  list(
    hallmark_membership[
      ,
      .(
        collection_label,
        db_version,
        gs_id,
        gs_name,
        gs_description,
        gene_symbol
      )
    ],
    gobp_membership[
      ,
      .(
        collection_label,
        db_version,
        gs_id,
        gs_name,
        gs_description,
        gene_symbol
      )
    ]
  ),
  use.names = TRUE,
  fill = TRUE
)

gene_set_membership <- unique(gene_set_membership)

if (anyNA(gene_set_membership)) {
  stop("MSigDB membership table contains missing required values.")
}

msigdb_versions <- sort(unique(gene_set_membership$db_version))

if (length(msigdb_versions) != 1L) {
  stop(
    "Expected one MSigDB database version but found: ",
    paste(msigdb_versions, collapse = ", ")
  )
}

setorder(
  gene_set_membership,
  collection_label,
  gs_name,
  gene_symbol
)

fwrite(
  gene_set_membership,
  msigdb_membership_path,
  compress = "gzip"
)

gene_set_index <- gene_set_membership[
  ,
  .(
    gs_name = first(gs_name),
    gs_description = first(gs_description),
    raw_gene_set_size = uniqueN(gene_symbol),
    gene_symbols = list(sort(unique(gene_symbol)))
  ),
  by = .(
    collection_label,
    db_version,
    gs_id
  )
]

if (anyDuplicated(gene_set_index[, .(collection_label, gs_id)])) {
  stop("MSigDB gene-set index contains duplicated collection/set IDs.")
}

message(
  "Using MSigDB ",
  msigdb_versions,
  " through msigdbr ",
  as.character(packageVersion("msigdbr")),
  "."
)


# -----------------------------------------------------------------------------
# Run directional over-representation analysis.
# -----------------------------------------------------------------------------

eligible_queries <- query_table[eligible_for_enrichment == TRUE]

if (nrow(eligible_queries) == 0L) {
  stop("No directional shared-program query contains enough genes.")
}

enrichment_result_list <- list()
enrichment_result_index <- 0L

for (query_index in seq_len(nrow(eligible_queries))) {
  query_metadata <- eligible_queries[query_index]

  query_genes <- query_gene_table[
    query_id == query_metadata$query_id,
    feature_name
  ]

  universe_genes <- universe_by_contrast[
    contrast_id == query_metadata$contrast_id,
    universe_genes[[1L]]
  ]

  message(
    "[",
    query_index,
    "/",
    nrow(eligible_queries),
    "] Enrichment for ",
    query_metadata$contrast_label,
    " / ",
    query_metadata$direction_display,
    " (",
    length(query_genes),
    " genes)"
  )

  for (collection_name in collection_order) {
    collection_index <- gene_set_index[
      collection_label == collection_name
    ]

    enrichment_result_index <- enrichment_result_index + 1L

    enrichment_result_list[[enrichment_result_index]] <- (
      run_over_representation(
        query_genes = query_genes,
        universe_genes = universe_genes,
        gene_set_index = collection_index,
        query_metadata = query_metadata
      )
    )
  }
}

all_enrichment_results <- rbindlist(
  enrichment_result_list,
  use.names = TRUE,
  fill = TRUE
)

all_enrichment_results[, FDR_global_all_enrichment_tests := p.adjust(
  PValue,
  method = "BH"
)]

all_enrichment_results[, significant_global_all_tests := (
  FDR_global_all_enrichment_tests < fdr_threshold &
    overlap_size >= minimum_overlap_genes
)]

setorder(
  all_enrichment_results,
  query_order,
  collection_label,
  FDR_within_query_collection,
  PValue,
  -fold_enrichment,
  -overlap_size,
  gs_name
)

significant_enrichment <- all_enrichment_results[
  significant_within_query_collection == TRUE
]

top_pathways <- all_enrichment_results[
  ,
  head(.SD, top_pathways_per_query_table),
  by = .(
    query_id,
    collection_label
  )
]


# -----------------------------------------------------------------------------
# Create a complete query-by-collection summary, including skipped queries.
# -----------------------------------------------------------------------------

summary_grid <- CJ(
  query_id = query_table$query_id,
  collection_label = collection_order,
  unique = TRUE
)

summary_grid <- merge(
  summary_grid,
  query_table,
  by = "query_id",
  all.x = TRUE,
  sort = FALSE
)

observed_summary <- all_enrichment_results[
  ,
  .(
    gene_sets_tested = .N,
    significant_pathways_within_query_collection = sum(
      significant_within_query_collection
    ),
    significant_pathways_global_all_tests = sum(
      significant_global_all_tests
    ),
    top_pathway = gs_name[which.min(FDR_within_query_collection)],
    top_pathway_overlap_genes = overlap_size[
      which.min(FDR_within_query_collection)
    ],
    top_pathway_fold_enrichment = fold_enrichment[
      which.min(FDR_within_query_collection)
    ],
    top_pathway_fdr = min(FDR_within_query_collection)
  ),
  by = .(
    query_id,
    collection_label
  )
]

enrichment_summary <- merge(
  summary_grid,
  observed_summary,
  by = c("query_id", "collection_label"),
  all.x = TRUE,
  sort = FALSE
)

count_summary_columns <- c(
  "gene_sets_tested",
  "significant_pathways_within_query_collection",
  "significant_pathways_global_all_tests"
)

for (column_name in count_summary_columns) {
  set(
    enrichment_summary,
    i = which(is.na(enrichment_summary[[column_name]])),
    j = column_name,
    value = 0L
  )
}

enrichment_summary[, analysis_status := fcase(
  eligible_for_enrichment == FALSE,
  "Skipped: insufficient query genes",
  significant_pathways_within_query_collection > 0L,
  "Completed: significant pathways detected",
  default = "Completed: no pathways passed FDR and overlap criteria"
)]

enrichment_summary[, collection_order_index := match(
  collection_label,
  collection_order
)]

setorder(
  enrichment_summary,
  query_order,
  collection_order_index
)

enrichment_summary[, collection_order_index := NULL]


# -----------------------------------------------------------------------------
# Save enrichment tables.
# -----------------------------------------------------------------------------

fwrite(
  all_enrichment_results,
  all_enrichment_path,
  compress = "gzip"
)

fwrite(significant_enrichment, significant_enrichment_path)
fwrite(top_pathways, top_pathway_path)
fwrite(enrichment_summary, enrichment_summary_path)


# -----------------------------------------------------------------------------
# Create report-ready enrichment figures.
# -----------------------------------------------------------------------------

make_enrichment_dotplot(
  enrichment_table = all_enrichment_results,
  query_table = query_table,
  collection_name = "Hallmark",
  plot_title = "Hallmark enrichment of shared developmental programs",
  output_png = hallmark_png_path,
  output_pdf = hallmark_pdf_path,
  plot_height = 15
)

make_enrichment_dotplot(
  enrichment_table = all_enrichment_results,
  query_table = query_table,
  collection_name = "GO Biological Process",
  plot_title = "GO Biological Process enrichment of shared developmental programs",
  output_png = gobp_png_path,
  output_pdf = gobp_pdf_path,
  plot_height = 18
)

count_plot_table <- enrichment_summary[
  eligible_for_enrichment == TRUE
]

contrast_levels <- query_table[
  order(contrast_order),
  unique(contrast_label)
]

count_plot_table[, contrast_label := factor(
  contrast_label,
  levels = contrast_levels
)]

count_plot_table[, direction_class := factor(
  direction_class,
  levels = c("higher", "lower"),
  labels = c("Higher in comparison stage", "Lower in comparison stage")
)]

count_plot_table[, collection_label := factor(
  collection_label,
  levels = collection_order
)]

enrichment_count_plot <- ggplot(
  count_plot_table,
  aes(
    x = contrast_label,
    y = significant_pathways_within_query_collection,
    fill = direction_class
  )
) +
  geom_col(
    position = position_dodge(width = 0.82),
    width = 0.74
  ) +
  geom_text(
    aes(label = significant_pathways_within_query_collection),
    position = position_dodge(width = 0.82),
    vjust = -0.25,
    size = 3.1
  ) +
  facet_wrap(
    ~collection_label,
    scales = "free_y",
    ncol = 1
  ) +
  scale_fill_manual(
    values = c(
      "Higher in comparison stage" = "#B2182B",
      "Lower in comparison stage" = "#2166AC"
    )
  ) +
  scale_y_continuous(
    expand = expansion(mult = c(0, 0.12))
  ) +
  labs(
    title = "Significant pathways in directional developmental programs",
    subtitle = paste0(
      "BH FDR < ",
      fdr_threshold,
      " within each query and collection; overlap >= ",
      minimum_overlap_genes,
      " genes"
    ),
    x = "Developmental-stage contrast",
    y = "Significant pathways",
    fill = "Program direction"
  ) +
  theme_minimal(base_size = 11) +
  theme(
    panel.grid.major.x = element_blank(),
    panel.grid.minor = element_blank(),
    axis.text.x = element_text(
      angle = 32,
      hjust = 1,
      vjust = 1
    ),
    strip.text = element_text(face = "bold"),
    legend.position = "bottom"
  )

ggsave(
  count_png_path,
  plot = enrichment_count_plot,
  width = 13,
  height = 9,
  dpi = 300
)

ggsave(
  count_pdf_path,
  plot = enrichment_count_plot,
  width = 13,
  height = 9
)


# -----------------------------------------------------------------------------
# Write validation and software-session records.
# -----------------------------------------------------------------------------

collection_gene_set_counts <- gene_set_index[
  ,
  .(gene_sets_retrieved = .N),
  by = collection_label
]

collection_gene_set_counts[, collection_order_index := match(
  collection_label,
  collection_order
)]

setorder(collection_gene_set_counts, collection_order_index)
collection_gene_set_counts[, collection_order_index := NULL]

significant_counts <- significant_enrichment[
  ,
  .(
    significant_pathways = .N,
    unique_pathways = uniqueN(gs_id)
  ),
  by = collection_label
]

significant_counts[, collection_order_index := match(
  collection_label,
  collection_order
)]

setorder(significant_counts, collection_order_index)
significant_counts[, collection_order_index := NULL]

validation_lines <- c(
  "CELLXGENE DEVELOPMENTAL PROGRAM ENRICHMENT",
  "================================================",
  paste0(
    "msigdbr package version: ",
    as.character(packageVersion("msigdbr"))
  ),
  paste0("MSigDB database version: ", msigdb_versions),
  paste0(
    "Shared gene/contrast program rows reviewed: ",
    format(nrow(shared_programs), big.mark = ",")
  ),
  paste0("Directional queries defined: ", nrow(query_table)),
  paste0(
    "Directional queries analyzed: ",
    sum(query_table$eligible_for_enrichment)
  ),
  paste0(
    "Directional queries skipped for fewer than ",
    minimum_query_genes,
    " genes: ",
    sum(!query_table$eligible_for_enrichment)
  ),
  paste0(
    "Gene-set size range after tested-universe intersection: ",
    minimum_gene_set_size,
    " to ",
    maximum_gene_set_size
  ),
  paste0(
    "Significance definition: BH FDR < ",
    fdr_threshold,
    " within query/collection and overlap >= ",
    minimum_overlap_genes,
    " genes"
  ),
  paste0(
    "Enrichment tests performed: ",
    format(nrow(all_enrichment_results), big.mark = ",")
  ),
  paste0(
    "Significant query/pathway associations: ",
    format(nrow(significant_enrichment), big.mark = ",")
  ),
  paste0(
    "Significant associations after global enrichment-test correction: ",
    format(
      sum(all_enrichment_results$significant_global_all_tests),
      big.mark = ","
    )
  ),
  "",
  "MSigDB gene sets retrieved:"
)

validation_lines <- c(
  validation_lines,
  paste0(
    "- ",
    collection_gene_set_counts$collection_label,
    ": ",
    format(
      collection_gene_set_counts$gene_sets_retrieved,
      big.mark = ","
    )
  ),
  "",
  "Significant associations by collection:"
)

if (nrow(significant_counts) == 0L) {
  validation_lines <- c(validation_lines, "- none")
} else {
  validation_lines <- c(
    validation_lines,
    paste0(
      "- ",
      significant_counts$collection_label,
      ": ",
      format(significant_counts$significant_pathways, big.mark = ","),
      " query/pathway associations across ",
      format(significant_counts$unique_pathways, big.mark = ","),
      " unique pathways"
    )
  )
}

validation_lines <- c(
  validation_lines,
  "",
  "Validation checks passed:",
  "- Required input files and columns were present",
  "- Shared-program gene/contrast keys were unique",
  "- All shared-program rows were direction-consistent",
  "- Every query gene occurred in its contrast-specific tested universe",
  "- Required Hallmark and GO:BP collections were available",
  "- One MSigDB database version was used",
  "- Exact gene-set membership was saved",
  "- Hypergeometric backgrounds used all genes tested in each contrast"
)

writeLines(validation_lines, con = validation_path)

writeLines(
  capture.output(sessionInfo()),
  con = session_path
)


# -----------------------------------------------------------------------------
# Terminal summary.
# -----------------------------------------------------------------------------

message("Developmental program enrichment completed successfully.")
message("MSigDB database version: ", msigdb_versions)
message("Directional queries defined: ", nrow(query_table))
message(
  "Directional queries analyzed: ",
  sum(query_table$eligible_for_enrichment)
)
message(
  "Enrichment tests performed: ",
  format(nrow(all_enrichment_results), big.mark = ",")
)
message(
  "Significant query/pathway associations: ",
  format(nrow(significant_enrichment), big.mark = ",")
)
message("Enrichment summary: ", enrichment_summary_path)
message("Significant enrichment table: ", significant_enrichment_path)
message("Hallmark figure: ", hallmark_png_path)
message("GO BP figure: ", gobp_png_path)
message("Significant-pathway count figure: ", count_png_path)
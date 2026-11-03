# ============================================================
# Script 23: Create GEO dataset screening and selection manifest
#
# Purpose:
#   Document the semi-systematic selection of public spatial
#   transcriptomics datasets for the developmental, glioma,
#   and neurodegenerative arms of the project.
#
# Inputs:
#   None. Dataset details were manually verified using GEO
#   series records and associated publications/resources.
#
# Outputs:
#   data/metadata/geo_dataset_screening.csv
#   data/metadata/geo_selected_dataset_manifest.csv
#   data/metadata/geo_search_log.csv
#   data/metadata/geo_search_strategy.md
#   data/metadata/geo_dataset_screening_validation.txt
# ============================================================

options(stringsAsFactors = FALSE)

# ------------------------------------------------------------
# 1. Project directories
# ------------------------------------------------------------

metadata_dir <- file.path("data", "metadata")

if (!dir.exists(metadata_dir)) {
  dir.create(metadata_dir, recursive = TRUE)
}

screening_file <- file.path(
  metadata_dir,
  "geo_dataset_screening.csv"
)

selected_file <- file.path(
  metadata_dir,
  "geo_selected_dataset_manifest.csv"
)

search_log_file <- file.path(
  metadata_dir,
  "geo_search_log.csv"
)

search_strategy_file <- file.path(
  metadata_dir,
  "geo_search_strategy.md"
)

validation_file <- file.path(
  metadata_dir,
  "geo_dataset_screening_validation.txt"
)

# ------------------------------------------------------------
# 2. Define GEO screening table
# ------------------------------------------------------------

geo_screening <- data.frame(
  accession = c(
    "GSE262082",
    "GSE280570",
    "GSE213306",
    "GSE237183",
    "GSE270355",
    "GSE174554",
    "GSE174647",
    "GSE208747",
    "GSE221365",
    "GSE304497"
  ),

  analysis_domain = c(
    "Development",
    "Development",
    "Development",
    "Glioma",
    "Glioma",
    "Glioma",
    "Neurodegeneration",
    "Neurodegeneration",
    "Neurodegeneration",
    "Neurodegeneration"
  ),

  condition_or_stage = c(
    "Fetal cerebral cortex, gestational weeks 12-13",
    "Postnatal human brain, ages 15 and 31 years",
    "Fetal brain, gestational weeks 10-24",
    "IDH-wild-type glioblastoma and IDH-mutant glioma",
    "Glioma spatial transcriptomics candidate",
    "Matched primary and recurrent glioblastoma",
    "Progressive multiple sclerosis and control cortex",
    "Multiple sclerosis using Visium and GeoMx",
    "PSEN1-E280A autosomal-dominant Alzheimer disease",
    "Alzheimer disease brain-region spatial dataset"
  ),

  tissue = c(
    "Human fetal cerebral cortex",
    "Human brain",
    "Human fetal brain",
    "Human glioma",
    "Human glioma",
    "Human glioblastoma",
    "Human cerebral cortex",
    "Human brain",
    "Human hippocampus and frontal pole",
    "Human brain, multiple regions"
  ),

  spatial_platform = c(
    "10x Genomics Visium",
    "10x Genomics Visium",
    "10x Genomics Visium",
    "10x Genomics Visium",
    "Spatial transcriptomics",
    "Spatial transcriptomics",
    "Spatial transcriptomics",
    "10x Genomics Visium and GeoMx",
    "10x Genomics Visium",
    "Spatial transcriptomics"
  ),

  cohort_summary = c(
    "Four sections from gestational-week 12-13 fetal cortex",
    "Four sections from two donors: ages 15 and 31",
    "Eight gestational samples spanning weeks 10-24",
    "Nineteen samples: 13 IDH-WT GBM and 6 IDH-mutant glioma",
    "Alternative glioma spatial dataset",
    "Matched primary and recurrent GBM samples",
    "Thirty-two MS sections and five control sections",
    "Expanded mixed-platform MS study",
    "Two PSEN1 carriers and one healthy control; five unique sections",
    "Two Alzheimer disease donors and eight brain-region sections"
  ),

  public_processed_data = c(
    TRUE,
    TRUE,
    TRUE,
    TRUE,
    TRUE,
    FALSE,
    TRUE,
    TRUE,
    TRUE,
    TRUE
  ),

  analysis_ready_format = c(
    TRUE,
    TRUE,
    FALSE,
    TRUE,
    NA,
    FALSE,
    TRUE,
    TRUE,
    TRUE,
    TRUE
  ),

  principal_processed_format = c(
    "HDF5 matrix, MTX, barcodes, features, coordinates and images",
    "H5AD object and tissue images",
    "CLOUPE file; raw sequencing data available separately",
    "HDF5/MTX matrices, barcodes, features, coordinates and images",
    "Requires additional format verification",
    "Raw data restricted or unavailable because of privacy",
    "Counts, spatial coordinates, annotations, images and code",
    "Visium HDF5 files, spatial folders, images and GeoMx data",
    "HDF5 matrices, low-resolution images and spatial metadata",
    "Processed spatial data from multiple brain regions"
  ),

  approximate_download = c(
    "Small to moderate; principal matrices and images under 50 MB",
    "Approximately 861 MB H5AD; optional TIFF archive about 365 MB",
    "Approximately 2.8 GB raw archive plus SRA files",
    "Approximately 501 MB GEO archive",
    "Not prioritized for initial download",
    "Not applicable for current reproducible workflow",
    "Moderate; processed matrices, coordinates and images",
    "Large and complex mixed-platform study",
    "Moderate without optional high-resolution TIFF files",
    "Moderate, but limited cohort design"
  ),

  selection_status = c(
    "Selected primary",
    "Selected primary",
    "Reserve",
    "Selected primary",
    "Reserve",
    "Excluded",
    "Selected primary",
    "Reserve",
    "Selected exploratory",
    "Reserve"
  ),

  priority_order = c(
    1,
    2,
    6,
    3,
    8,
    10,
    4,
    7,
    5,
    9
  ),

  initial_download = c(
    TRUE,
    TRUE,
    FALSE,
    TRUE,
    FALSE,
    FALSE,
    TRUE,
    FALSE,
    FALSE,
    FALSE
  ),

  selection_rationale = c(
    paste(
      "Provides an early fetal spatial reference with standard",
      "Visium matrices, coordinates and tissue images."
    ),
    paste(
      "Adds postnatal developmental coverage using two donors",
      "at distinct ages in an analysis-ready H5AD object."
    ),
    paste(
      "Biologically valuable fetal series, but processed output",
      "is primarily a proprietary CLOUPE file and raw processing",
      "would substantially increase the initial workload."
    ),
    paste(
      "Strong glioma cohort with 19 samples, molecular subtype",
      "information and standard spatial analysis files."
    ),
    paste(
      "Retained as an alternative glioma dataset but not needed",
      "while GSE237183 provides a stronger documented primary cohort."
    ),
    paste(
      "Excluded because raw data are unavailable or restricted,",
      "limiting independent reproducibility."
    ),
    paste(
      "Strong neurodegenerative primary dataset with MS and",
      "control tissue, processed data, spatial annotations and code."
    ),
    paste(
      "Valuable expanded MS dataset, but mixed technologies and",
      "larger scope would increase harmonization complexity."
    ),
    paste(
      "Adds an Alzheimer disease comparison, but only three donors",
      "are represented; therefore results will be exploratory."
    ),
    paste(
      "Contains multiple brain regions but lacks a suitable control",
      "group and includes only two Alzheimer disease donors."
    )
  ),

  planned_project_role = c(
    "Fetal developmental spatial reference",
    "Postnatal developmental spatial reference",
    "Developmental sensitivity analysis if resources permit",
    "Primary glioma spatial comparison",
    "Glioma sensitivity analysis if needed",
    "No further analysis",
    "Primary neurodegenerative spatial comparison",
    "Expanded MS validation if resources permit",
    "Exploratory Alzheimer disease comparison",
    "No initial analysis"
  ),

  geo_url = paste0(
    "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=",
    c(
      "GSE262082",
      "GSE280570",
      "GSE213306",
      "GSE237183",
      "GSE270355",
      "GSE174554",
      "GSE174647",
      "GSE208747",
      "GSE221365",
      "GSE304497"
    )
  ),

  stringsAsFactors = FALSE
)

# Sort by project priority.

geo_screening <- geo_screening[
  order(geo_screening$priority_order),
]

rownames(geo_screening) <- NULL

# ------------------------------------------------------------
# 3. Define the selected analysis manifest
# ------------------------------------------------------------

selected_statuses <- c(
  "Selected primary",
  "Selected exploratory"
)

selected_manifest <- geo_screening[
  geo_screening$selection_status %in% selected_statuses,
]

selected_manifest$analysis_tier <- ifelse(
  selected_manifest$selection_status == "Selected primary",
  "Primary",
  "Exploratory"
)

selected_manifest$download_phase <- ifelse(
  selected_manifest$initial_download,
  "Initial acquisition",
  "Later exploratory acquisition"
)

selected_manifest <- selected_manifest[
  order(
    selected_manifest$analysis_tier,
    selected_manifest$priority_order
  ),
]

rownames(selected_manifest) <- NULL

# ------------------------------------------------------------
# 4. Record the semi-systematic search strategy
# ------------------------------------------------------------

search_date <- as.character(Sys.Date())

geo_search_log <- data.frame(
  search_date = rep(search_date, 5),

  database = rep(
    "NCBI Gene Expression Omnibus",
    5
  ),

  analysis_domain = c(
    "Development",
    "Development",
    "Glioma",
    "Neurodegeneration",
    "Neurodegeneration"
  ),

  search_structure = c(
    paste(
      "(human OR Homo sapiens) AND brain AND",
      "(development OR developmental) AND",
      "(spatial transcriptomics OR Visium)"
    ),
    paste(
      "(human OR Homo sapiens) AND",
      "(fetal cortex OR fetal brain) AND",
      "(spatial transcriptomics OR Visium)"
    ),
    paste(
      "(glioma OR glioblastoma OR GBM) AND human AND",
      "(spatial transcriptomics OR Visium)"
    ),
    paste(
      "(multiple sclerosis OR neurodegeneration) AND",
      "human brain AND",
      "(spatial transcriptomics OR Visium)"
    ),
    paste(
      "(Alzheimer disease OR Alzheimer's disease) AND",
      "human brain AND",
      "(spatial transcriptomics OR Visium)"
    )
  ),

  screening_purpose = c(
    "Identify spatial references covering human brain development",
    "Identify fetal human brain spatial datasets",
    "Identify reproducible human glioma spatial datasets",
    "Identify neurodegenerative datasets with disease and control tissue",
    "Identify an exploratory Alzheimer disease spatial dataset"
  ),

  stringsAsFactors = FALSE
)

# ------------------------------------------------------------
# 5. Write tabular outputs
# ------------------------------------------------------------

write.csv(
  geo_screening,
  screening_file,
  row.names = FALSE,
  na = ""
)

write.csv(
  selected_manifest,
  selected_file,
  row.names = FALSE,
  na = ""
)

write.csv(
  geo_search_log,
  search_log_file,
  row.names = FALSE,
  na = ""
)

# ------------------------------------------------------------
# 6. Write a readable search-strategy document
# ------------------------------------------------------------

search_strategy_lines <- c(
  "# GEO Spatial Transcriptomics Search Strategy",
  "",
  paste("Search recorded:", search_date),
  "",
  "## Objective",
  "",
  paste(
    "To identify publicly accessible human brain spatial",
    "transcriptomics datasets that can be integrated with",
    "CELLxGENE-derived developmental gene programs."
  ),
  "",
  "## Inclusion criteria",
  "",
  paste(
    "- Human brain, fetal brain, glioma, or",
    "neurodegenerative brain tissue."
  ),
  "- Spatially resolved transcriptomic measurements.",
  "- Public GEO series record.",
  paste(
    "- Processed expression matrices or other files that permit",
    "independent computational analysis."
  ),
  "- Sufficient spatial coordinates or tissue annotations.",
  paste(
    "- Developmental-stage, disease-status, molecular-subtype,",
    "or control metadata relevant to the project."
  ),
  "",
  "## Exclusion or reserve criteria",
  "",
  "- Data unavailable because of privacy or access restrictions.",
  "- Processed data supplied only in a proprietary format.",
  "- Insufficient disease/control or developmental-stage comparison.",
  "- Very small cohorts unsuitable for primary population inference.",
  paste(
    "- Mixed or unusually complex platforms that would substantially",
    "expand the initial harmonization workload."
  ),
  "",
  "## Selected primary datasets",
  "",
  paste(
    "- GSE262082: fetal cerebral cortex developmental",
    "spatial reference."
  ),
  paste(
    "- GSE280570: postnatal brain developmental",
    "spatial reference."
  ),
  paste(
    "- GSE237183: primary glioma spatial",
    "transcriptomics cohort."
  ),
  paste(
    "- GSE174647: primary multiple-sclerosis and",
    "control spatial cohort."
  ),
  "",
  "## Exploratory dataset",
  "",
  paste(
    "- GSE221365: exploratory autosomal-dominant",
    "Alzheimer disease comparison."
  ),
  "",
  "## Staged acquisition rule",
  "",
  paste(
    "Only the four primary datasets will be downloaded during",
    "the initial acquisition phase. The Alzheimer disease dataset",
    "will be acquired after the primary workflow has been validated."
  ),
  "",
  "## Interpretation rule",
  "",
  paste(
    "Dataset selection reflects reproducibility, public accessibility,",
    "cohort design, computational feasibility, and relevance to the",
    "developmental programs discovered in the CELLxGENE analysis."
  )
)

writeLines(
  search_strategy_lines,
  search_strategy_file
)

# ------------------------------------------------------------
# 7. Validation checks
# ------------------------------------------------------------

expected_accessions <- c(
  "GSE262082",
  "GSE280570",
  "GSE213306",
  "GSE237183",
  "GSE270355",
  "GSE174554",
  "GSE174647",
  "GSE208747",
  "GSE221365",
  "GSE304497"
)

expected_primary <- c(
  "GSE262082",
  "GSE280570",
  "GSE237183",
  "GSE174647"
)

expected_exploratory <- "GSE221365"

stopifnot(
  nrow(geo_screening) == length(expected_accessions),
  length(unique(geo_screening$accession)) == nrow(geo_screening),
  all(expected_accessions %in% geo_screening$accession),
  all(grepl("^GSE[0-9]+$", geo_screening$accession)),
  all(!is.na(geo_screening$selection_status)),
  all(!is.na(geo_screening$selection_rationale)),
  all(!is.na(geo_screening$planned_project_role))
)

primary_rows <- selected_manifest[
  selected_manifest$selection_status == "Selected primary",
]

exploratory_rows <- selected_manifest[
  selected_manifest$selection_status == "Selected exploratory",
]

stopifnot(
  setequal(primary_rows$accession, expected_primary),
  setequal(exploratory_rows$accession, expected_exploratory),
  all(primary_rows$public_processed_data),
  all(primary_rows$analysis_ready_format),
  all(primary_rows$initial_download),
  !any(exploratory_rows$initial_download)
)

required_primary_domains <- c(
  "Development",
  "Glioma",
  "Neurodegeneration"
)

stopifnot(
  all(
    required_primary_domains %in%
      unique(primary_rows$analysis_domain)
  )
)

decision_counts <- table(geo_screening$selection_status)

decision_lines <- paste0(
  "- ",
  names(decision_counts),
  ": ",
  as.integer(decision_counts)
)

validation_lines <- c(
  "GEO DATASET SCREENING AND SELECTION VALIDATION",
  "================================================",
  "",
  paste("Screening date:", search_date),
  paste("Candidate GEO series reviewed:", nrow(geo_screening)),
  paste("Selected primary datasets:", nrow(primary_rows)),
  paste(
    "Selected exploratory datasets:",
    nrow(exploratory_rows)
  ),
  paste(
    "Datasets scheduled for initial download:",
    sum(geo_screening$initial_download)
  ),
  "",
  "Screening decisions:",
  decision_lines,
  "",
  "Primary datasets:",
  paste0(
    "- ",
    primary_rows$accession,
    ": ",
    primary_rows$planned_project_role
  ),
  "",
  "Exploratory datasets:",
  paste0(
    "- ",
    exploratory_rows$accession,
    ": ",
    exploratory_rows$planned_project_role
  ),
  "",
  "Validation checks passed:",
  "- GEO accession identifiers were unique and correctly formatted.",
  "- All expected candidate datasets were represented.",
  "- All primary datasets had public processed data.",
  "- All primary datasets had an analysis-ready data format.",
  "- Development, glioma and neurodegeneration were represented.",
  "- Only primary datasets were assigned to the initial download.",
  "- Alzheimer disease was retained as an exploratory analysis.",
  "- Inclusion, reserve and exclusion decisions were documented.",
  "",
  paste("Complete screening table:", normalizePath(screening_file)),
  paste("Selected manifest:", normalizePath(selected_file)),
  paste("Search log:", normalizePath(search_log_file)),
  paste("Search strategy:", normalizePath(search_strategy_file))
)

writeLines(
  validation_lines,
  validation_file
)

# ------------------------------------------------------------
# 8. Console summary
# ------------------------------------------------------------

cat("GEO dataset screening completed successfully.\n")
cat("Candidate datasets reviewed:", nrow(geo_screening), "\n")
cat("Primary datasets selected:", nrow(primary_rows), "\n")
cat(
  "Exploratory datasets selected:",
  nrow(exploratory_rows),
  "\n"
)
cat(
  "Initial downloads planned:",
  sum(geo_screening$initial_download),
  "\n"
)
cat("Screening table:", normalizePath(screening_file), "\n")
cat("Selected manifest:", normalizePath(selected_file), "\n")
cat("Search log:", normalizePath(search_log_file), "\n")
cat("Search strategy:", normalizePath(search_strategy_file), "\n")
cat("Validation report:", normalizePath(validation_file), "\n")
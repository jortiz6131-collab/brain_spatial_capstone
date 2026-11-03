# ============================================================
# Script 24: Download GSE262082 processed spatial data
#
# Purpose:
#   Reproducibly download the analysis-ready processed files
#   required for the fetal developmental spatial reference.
#
# Dataset:
#   GSE262082 / GSM8157269
#   Human fetal cerebral cortex, gestational weeks 12-13
#
# Important:
#   Raw FASTQ/SRA data are intentionally not downloaded.
#   The HDF5 matrix already contains counts, barcodes and
#   gene features needed for downstream analysis.
#
# Outputs:
#   data/raw/GSE262082/
#   data/metadata/gse262082_download_manifest.csv
#   data/metadata/gse262082_download_validation.txt
# ============================================================

options(stringsAsFactors = FALSE)
options(timeout = max(600, getOption("timeout")))

# ------------------------------------------------------------
# 1. Define project paths
# ------------------------------------------------------------

accession <- "GSE262082"
sample_accession <- "GSM8157269"

raw_dir <- file.path(
  "data",
  "raw",
  accession
)

metadata_dir <- file.path(
  "data",
  "metadata"
)

if (!dir.exists(raw_dir)) {
  dir.create(raw_dir, recursive = TRUE)
}

if (!dir.exists(metadata_dir)) {
  dir.create(metadata_dir, recursive = TRUE)
}

manifest_file <- file.path(
  metadata_dir,
  "gse262082_download_manifest.csv"
)

validation_file <- file.path(
  metadata_dir,
  "gse262082_download_validation.txt"
)

readme_file <- file.path(
  raw_dir,
  "README.txt"
)

# ------------------------------------------------------------
# 2. Define the official GEO supplementary-file location
# ------------------------------------------------------------

geo_base_url <- paste0(
  "https://ftp.ncbi.nlm.nih.gov/geo/samples/",
  "GSM8157nnn/GSM8157269/suppl/"
)

# Only analysis-required processed files are downloaded.
#
# The filtered HDF5 matrix contains:
#   - gene identifiers
#   - spatial barcodes
#   - expression counts
#
# Therefore, the separate MTX, barcodes and feature files are
# redundant and are not downloaded during this initial phase.

required_files <- data.frame(
  file_name = c(
    "GSM8157269_filtered_feature_bc_matrix.h5.gz",
    "GSM8157269_tissue_positions_list.csv.gz",
    "GSM8157269_scalefactors_json.json.gz",
    "GSM8157269_tissue_hires_image.png.gz",
    "GSM8157269_tissue_lowres_image.png.gz"
  ),

  file_role = c(
    "Filtered gene-by-spot expression matrix",
    "Spatial barcode and spot coordinates",
    "Visium image scale factors",
    "High-resolution tissue image",
    "Low-resolution tissue image"
  ),

  minimum_expected_bytes = c(
    1000000,
    5000,
    50,
    100000,
    50000
  ),

  stringsAsFactors = FALSE
)

required_files$url <- paste0(
  geo_base_url,
  required_files$file_name
)

required_files$local_path <- file.path(
  raw_dir,
  required_files$file_name
)

# ------------------------------------------------------------
# 3. Download function with retry protection
# ------------------------------------------------------------

download_with_retry <- function(
  url,
  destination,
  minimum_bytes,
  maximum_attempts = 3
) {

  # Skip an existing file only when it is sufficiently large.

  if (file.exists(destination)) {
    existing_size <- file.info(destination)$size

    if (
      !is.na(existing_size) &&
      existing_size >= minimum_bytes
    ) {
      message(
        "Existing valid file retained: ",
        basename(destination)
      )

      return("Existing file retained")
    }

    message(
      "Existing file is incomplete and will be replaced: ",
      basename(destination)
    )

    unlink(destination)
  }

  temporary_file <- paste0(
    destination,
    ".part"
  )

  if (file.exists(temporary_file)) {
    unlink(temporary_file)
  }

  for (attempt in seq_len(maximum_attempts)) {

    message(
      "Downloading ",
      basename(destination),
      " (attempt ",
      attempt,
      " of ",
      maximum_attempts,
      ")"
    )

    download_result <- try(
      download.file(
        url = url,
        destfile = temporary_file,
        mode = "wb",
        method = "libcurl",
        quiet = FALSE
      ),
      silent = TRUE
    )

    valid_download <- FALSE

    if (
      !inherits(download_result, "try-error") &&
      file.exists(temporary_file)
    ) {
      downloaded_size <- file.info(temporary_file)$size

      valid_download <- (
        !is.na(downloaded_size) &&
        downloaded_size >= minimum_bytes
      )
    }

    if (valid_download) {

      rename_success <- file.rename(
        temporary_file,
        destination
      )

      if (!rename_success) {
        stop(
          "Could not move completed download into place: ",
          destination
        )
      }

      return("Downloaded")
    }

    if (file.exists(temporary_file)) {
      unlink(temporary_file)
    }

    if (attempt < maximum_attempts) {
      message("Download attempt failed. Retrying...")
    }
  }

  stop(
    "Download failed after ",
    maximum_attempts,
    " attempts: ",
    url
  )
}

# ------------------------------------------------------------
# 4. Download the required processed files
# ------------------------------------------------------------

download_status <- character(
  nrow(required_files)
)

for (i in seq_len(nrow(required_files))) {

  download_status[i] <- download_with_retry(
    url = required_files$url[i],
    destination = required_files$local_path[i],
    minimum_bytes = required_files$minimum_expected_bytes[i]
  )
}

required_files$download_status <- download_status

# ------------------------------------------------------------
# 5. Validate downloaded files
# ------------------------------------------------------------

required_files$file_exists <- file.exists(
  required_files$local_path
)

required_files$file_size_bytes <- as.numeric(
  file.info(required_files$local_path)$size
)

required_files$minimum_size_passed <- (
  required_files$file_exists &
  required_files$file_size_bytes >=
    required_files$minimum_expected_bytes
)

if (!all(required_files$file_exists)) {
  stop("One or more required files were not downloaded.")
}

if (!all(required_files$minimum_size_passed)) {
  stop("One or more downloaded files failed size validation.")
}

# Create local MD5 hashes so that future reruns can confirm
# that exactly the same downloaded files are being used.

required_files$md5 <- unname(
  tools::md5sum(required_files$local_path)
)

required_files$download_date <- as.character(
  Sys.Date()
)

required_files$geo_series <- accession
required_files$geo_sample <- sample_accession

# Reorder manifest columns.

required_files <- required_files[
  ,
  c(
    "geo_series",
    "geo_sample",
    "file_name",
    "file_role",
    "url",
    "local_path",
    "download_status",
    "file_exists",
    "file_size_bytes",
    "minimum_expected_bytes",
    "minimum_size_passed",
    "md5",
    "download_date"
  )
]

# ------------------------------------------------------------
# 6. Save the acquisition manifest
# ------------------------------------------------------------

write.csv(
  required_files,
  manifest_file,
  row.names = FALSE,
  na = ""
)

# ------------------------------------------------------------
# 7. Create dataset README
# ------------------------------------------------------------

readme_lines <- c(
  "GSE262082 FETAL CEREBRAL CORTEX SPATIAL DATA",
  "================================================",
  "",
  "GEO series: GSE262082",
  "GEO sample: GSM8157269",
  "Organism: Homo sapiens",
  "Tissue: fetal cerebral cortex",
  "Developmental stage: gestational weeks 12-13",
  "Technology: 10x Genomics Visium",
  "",
  "Four tissue sections were processed on the same Visium slide.",
  "",
  "Downloaded processed files:",
  paste0(
    "- ",
    required_files$file_name,
    ": ",
    required_files$file_role
  ),
  "",
  "Files intentionally not downloaded:",
  paste(
    "- Raw FASTQ/SRA files were excluded because processed",
    "gene-expression counts are publicly available."
  ),
  paste(
    "- The separate MTX, barcode and feature files were excluded",
    "because the filtered HDF5 matrix contains the same information."
  ),
  "",
  paste(
    "Official GEO record:",
    "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE262082"
  ),
  "",
  paste(
    "Acquisition manifest:",
    normalizePath(manifest_file)
  ),
  "",
  paste("Download date:", as.character(Sys.Date()))
)

writeLines(
  readme_lines,
  readme_file
)

# ------------------------------------------------------------
# 8. Write validation report
# ------------------------------------------------------------

total_download_size <- sum(
  required_files$file_size_bytes
)

total_download_mb <- total_download_size / (
  1024^2
)

validation_lines <- c(
  "GSE262082 DOWNLOAD VALIDATION",
  "========================================",
  "",
  paste("GEO series:", accession),
  paste("GEO sample:", sample_accession),
  paste(
    "Required processed files:",
    nrow(required_files)
  ),
  paste(
    "Files present:",
    sum(required_files$file_exists)
  ),
  paste(
    "Files passing minimum-size validation:",
    sum(required_files$minimum_size_passed)
  ),
  paste(
    "Total downloaded size:",
    sprintf("%.2f MB", total_download_mb)
  ),
  "",
  "Downloaded files:",
  paste0(
    "- ",
    required_files$file_name,
    " | ",
    sprintf(
      "%.2f MB",
      required_files$file_size_bytes / 1024^2
    ),
    " | MD5: ",
    required_files$md5
  ),
  "",
  "Validation checks passed:",
  "- All required processed files were present.",
  "- All files exceeded their minimum expected size.",
  "- Every downloaded file received an MD5 checksum.",
  "- Raw sequencing files were not downloaded.",
  "- Redundant MTX, barcode and feature files were not downloaded.",
  "- Original compressed GEO files were retained unchanged.",
  "",
  paste(
    "Download manifest:",
    normalizePath(manifest_file)
  ),
  paste(
    "Dataset README:",
    normalizePath(readme_file)
  )
)

writeLines(
  validation_lines,
  validation_file
)

# ------------------------------------------------------------
# 9. Console summary
# ------------------------------------------------------------

cat("GSE262082 acquisition completed successfully.\n")
cat(
  "Processed files obtained:",
  nrow(required_files),
  "\n"
)
cat(
  "Total downloaded size:",
  sprintf("%.2f MB", total_download_mb),
  "\n"
)
cat(
  "Raw data directory:",
  normalizePath(raw_dir),
  "\n"
)
cat(
  "Download manifest:",
  normalizePath(manifest_file),
  "\n"
)
cat(
  "Validation report:",
  normalizePath(validation_file),
  "\n"
)
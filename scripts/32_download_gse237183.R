#!/usr/bin/env Rscript

options(stringsAsFactors = FALSE)
options(timeout = max(7200, getOption("timeout")))

geo_series <- "GSE237183"
archive_url <- paste0(
  "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE237nnn/",
  geo_series,
  "/suppl/",
  geo_series,
  "_RAW.tar"
)

raw_dir <- file.path("data", "raw", geo_series)
archive_dir <- file.path(raw_dir, "archive")
extract_dir <- file.path(raw_dir, "files")
metadata_dir <- file.path("data", "metadata")

archive_path <- file.path(archive_dir, paste0(geo_series, "_RAW.tar"))
sample_design_path <- file.path(metadata_dir, "gse237183_sample_design.csv")
manifest_path <- file.path(metadata_dir, "gse237183_download_manifest.csv")
validation_path <- file.path(
  metadata_dir,
  "gse237183_download_validation.txt"
)
readme_path <- file.path(raw_dir, "README.txt")

dir.create(archive_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(extract_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(metadata_dir, recursive = TRUE, showWarnings = FALSE)

sample_design <- data.frame(
  geo_series = geo_series,
  gsm = sprintf("GSM%d", 7596587:7596605),
  sample_title = c(
    "GBM MGH258",
    "GBM ZH881 infiltrating",
    "GBM ZH881 T1 contrast-enhancing",
    "GBM ZH916 bulk",
    "GBM ZH916 infiltrating",
    "GBM ZH916 T1 contrast-enhancing",
    "GBM ZH1007 infiltrating",
    "GBM ZH1007 necrotic",
    "GBM ZH1019 infiltrating",
    "GBM ZH1019 T1 contrast-enhancing",
    "GBM ZH881_1A bulk",
    "GBM ZH881_1B bulk",
    "GBM ZH881_2 bulk",
    "IDHm BWH23 oligodendroglioma",
    "IDHm BWH24 astrocytoma",
    "IDHm BWH25 astrocytoma",
    "IDHm BWH28 astrocytoma",
    "IDHm BWH35 oligodendroglioma",
    "IDHm MGH259 oligodendroglioma"
  ),
  disease_group = c(
    rep("IDH-WT glioblastoma", 13),
    rep("IDH-mutant glioma", 6)
  ),
  histology = c(
    rep("glioblastoma", 13),
    "oligodendroglioma",
    "astrocytoma",
    "astrocytoma",
    "astrocytoma",
    "oligodendroglioma",
    "oligodendroglioma"
  ),
  patient_id = c(
    "MGH258",
    "ZH881",
    "ZH881",
    "ZH916",
    "ZH916",
    "ZH916",
    "ZH1007",
    "ZH1007",
    "ZH1019",
    "ZH1019",
    "ZH881",
    "ZH881",
    "ZH881",
    "BWH23",
    "BWH24",
    "BWH25",
    "BWH28",
    "BWH35",
    "MGH259"
  ),
  surgical_region = c(
    "not specified",
    "infiltrating",
    "T1 contrast-enhancing",
    "bulk",
    "infiltrating",
    "T1 contrast-enhancing",
    "infiltrating",
    "necrotic",
    "infiltrating",
    "T1 contrast-enhancing",
    "bulk",
    "bulk",
    "bulk",
    rep("not specified", 6)
  ),
  stringsAsFactors = FALSE
)

if (anyDuplicated(sample_design$gsm)) {
  stop("The curated sample design contains duplicated GEO sample accessions.")
}

if (nrow(sample_design) != 19L) {
  stop("The curated sample design must contain exactly 19 samples.")
}

download_with_retries <- function(url, destination, attempts = 3L) {
  partial <- paste0(destination, ".part")

  if (file.exists(partial)) {
    unlink(partial)
  }

  for (attempt in seq_len(attempts)) {
    message(
      "Downloading ",
      basename(destination),
      " (attempt ",
      attempt,
      " of ",
      attempts,
      ")"
    )

    status <- tryCatch(
      download.file(
        url = url,
        destfile = partial,
        mode = "wb",
        method = "libcurl",
        quiet = FALSE
      ),
      error = function(e) {
        message("Download error: ", conditionMessage(e))
        1L
      }
    )

    if (identical(status, 0L) && file.exists(partial)) {
      downloaded_size <- file.info(partial)$size

      if (!is.na(downloaded_size) && downloaded_size >= 400e6) {
        if (!file.rename(partial, destination)) {
          stop("The completed download could not be moved into place.")
        }

        return(invisible(destination))
      }

      message(
        "The downloaded file was smaller than the expected GEO archive."
      )
    }

    if (file.exists(partial)) {
      unlink(partial)
    }
  }

  stop("The GEO archive could not be downloaded after three attempts.")
}

minimum_archive_size <- 400e6
reuse_archive <- FALSE

if (file.exists(archive_path)) {
  existing_size <- file.info(archive_path)$size

  reuse_archive <- (
    !is.na(existing_size) &&
      existing_size >= minimum_archive_size
  )

  if (!reuse_archive) {
    backup_path <- paste0(
      archive_path,
      ".incomplete_",
      format(Sys.time(), "%Y%m%d_%H%M%S")
    )

    if (!file.rename(archive_path, backup_path)) {
      stop(
        "An incomplete archive exists and could not be moved aside safely."
      )
    }

    message("Moved an incomplete prior archive to: ", backup_path)
  }
}

if (reuse_archive) {
  message("Using the existing GEO archive: ", archive_path)
} else {
  download_with_retries(archive_url, archive_path)
}

archive_size <- file.info(archive_path)$size

if (is.na(archive_size) || archive_size < minimum_archive_size) {
  stop("The GEO archive failed the minimum-size validation.")
}

archive_md5 <- unname(tools::md5sum(archive_path))
archive_members <- utils::untar(archive_path, list = TRUE)

if (length(archive_members) == 0L) {
  stop("The GEO archive contains no files.")
}

unsafe_member <- (
  grepl("^/", archive_members) |
    grepl("(^|/)\\.\\.(/|$)", archive_members)
)

if (any(unsafe_member)) {
  stop("The GEO archive contains an unsafe extraction path.")
}

expected_paths <- file.path(extract_dir, archive_members)
complete_extraction <- all(file.exists(expected_paths))

if (complete_extraction) {
  message("Using the existing extracted GEO files.")
} else {
  message(
    "Extracting the GEO archive without modifying the archived copy."
  )
  utils::untar(archive_path, exdir = extract_dir)
}

extracted_files <- list.files(
  extract_dir,
  recursive = TRUE,
  full.names = TRUE,
  include.dirs = FALSE,
  all.files = FALSE
)

if (length(extracted_files) == 0L) {
  stop("No files were recovered from the GEO archive.")
}

file_sizes <- file.info(extracted_files)$size

if (any(is.na(file_sizes)) || any(file_sizes <= 0)) {
  stop("At least one extracted GEO file is empty or unreadable.")
}

normalized_extract_dir <- normalizePath(
  extract_dir,
  winslash = "/"
)

normalized_extracted_files <- normalizePath(
  extracted_files,
  winslash = "/"
)

relative_files <- substring(
  normalized_extracted_files,
  nchar(normalized_extract_dir) + 2L
)

extract_gsm <- function(x) {
  result <- rep(NA_character_, length(x))
  matched <- grepl("GSM[0-9]+", x)

  result[matched] <- sub(
    ".*?(GSM[0-9]+).*",
    "\\1",
    x[matched],
    perl = TRUE
  )

  result
}

file_extension <- function(x) {
  lower <- tolower(x)

  known <- c(
    ".tar.gz",
    ".csv.gz",
    ".tsv.gz",
    ".mtx.gz",
    ".json.gz",
    ".jpg.gz",
    ".jpeg.gz",
    ".png.gz",
    ".h5.gz",
    ".gz",
    ".csv",
    ".tsv",
    ".mtx",
    ".json",
    ".jpeg",
    ".jpg",
    ".png",
    ".h5"
  )

  vapply(
    lower,
    function(value) {
      hit <- known[endsWith(value, known)]

      if (length(hit) == 0L) {
        "other"
      } else {
        sub("^\\.", "", hit[[1L]])
      }
    },
    character(1)
  )
}

manifest <- data.frame(
  geo_series = geo_series,
  gsm = extract_gsm(relative_files),
  source_file = relative_files,
  file_type = file_extension(relative_files),
  size_bytes = as.numeric(file_sizes),
  md5 = unname(tools::md5sum(extracted_files)),
  stringsAsFactors = FALSE
)

manifest <- merge(
  manifest,
  sample_design[, c(
    "gsm",
    "sample_title",
    "disease_group",
    "histology",
    "patient_id",
    "surgical_region"
  )],
  by = "gsm",
  all.x = TRUE,
  sort = FALSE
)

manifest <- manifest[, c(
  "geo_series",
  "gsm",
  "sample_title",
  "disease_group",
  "histology",
  "patient_id",
  "surgical_region",
  "source_file",
  "file_type",
  "size_bytes",
  "md5"
)]

manifest <- manifest[
  order(
    manifest$gsm,
    manifest$source_file,
    na.last = TRUE
  ),
]

row.names(manifest) <- NULL

represented_gsms <- sort(
  unique(stats::na.omit(manifest$gsm))
)

missing_gsms <- setdiff(
  sample_design$gsm,
  represented_gsms
)

unexpected_gsms <- setdiff(
  represented_gsms,
  sample_design$gsm
)

unassigned_file_count <- sum(is.na(manifest$gsm))

if (length(missing_gsms) > 0L) {
  stop(
    paste0(
      "The extracted archive did not represent all expected samples. ",
      "Missing: ",
      paste(missing_gsms, collapse = ", ")
    )
  )
}

if (length(unexpected_gsms) > 0L) {
  stop(
    paste0(
      "Unexpected GEO sample accessions were found: ",
      paste(unexpected_gsms, collapse = ", ")
    )
  )
}

file_counts <- table(
  factor(
    manifest$gsm,
    levels = sample_design$gsm
  )
)

if (any(file_counts == 0L)) {
  stop("At least one expected GEO sample has no extracted files.")
}

write.csv(
  sample_design,
  sample_design_path,
  row.names = FALSE,
  quote = TRUE
)

write.csv(
  manifest,
  manifest_path,
  row.names = FALSE,
  quote = TRUE
)

type_counts <- sort(
  table(manifest$file_type),
  decreasing = TRUE
)

type_summary <- paste0(
  names(type_counts),
  ": ",
  as.integer(type_counts)
)

group_counts <- table(sample_design$disease_group)

group_summary <- paste0(
  names(group_counts),
  ": ",
  as.integer(group_counts)
)

total_extracted_size <- sum(manifest$size_bytes)

validation_lines <- c(
  "GSE237183 DOWNLOAD AND INVENTORY VALIDATION",
  "===========================================",
  "",
  paste0("GEO series: ", geo_series),
  paste0("Source URL: ", archive_url),
  paste0("GEO samples expected: ", nrow(sample_design)),
  paste0(
    "GEO samples represented: ",
    length(represented_gsms)
  ),
  paste0(
    "Extracted files inventoried: ",
    nrow(manifest)
  ),
  paste0(
    "Files without a GSM accession in the filename: ",
    unassigned_file_count
  ),
  paste0(
    "Archive size: ",
    round(archive_size / 1024^2, 2),
    " MiB"
  ),
  paste0(
    "Total extracted size: ",
    round(total_extracted_size / 1024^2, 2),
    " MiB"
  ),
  paste0("Archive MD5: ", archive_md5),
  "",
  "Study groups:",
  paste0("- ", group_summary),
  "",
  "Extracted file types:",
  paste0("- ", type_summary),
  "",
  "Files per GEO sample:",
  paste0(
    "- ",
    names(file_counts),
    ": ",
    as.integer(file_counts)
  ),
  "",
  "Validation checks passed:",
  paste0(
    "- The downloaded GEO archive exceeded the ",
    "minimum expected size."
  ),
  paste0(
    "- The archive received an MD5 checksum and ",
    "was retained unchanged."
  ),
  "- Archive member paths were screened before extraction.",
  paste0(
    "- All extracted files were nonempty and received ",
    "MD5 checksums."
  ),
  "- All 19 expected GEO sample accessions were represented.",
  paste0(
    "- The sample design contained 13 IDH-WT glioblastoma ",
    "and 6 IDH-mutant glioma samples."
  ),
  paste0(
    "- Patient and surgical-region metadata were recorded ",
    "separately from sample accessions."
  ),
  paste0(
    "- No biological filtering, normalization, or sample ",
    "exclusion was performed."
  ),
  "",
  paste0(
    "Unchanged GEO archive: ",
    normalizePath(archive_path, winslash = "/")
  ),
  paste0(
    "Extracted GEO files: ",
    normalizePath(extract_dir, winslash = "/")
  ),
  paste0(
    "Sample design: ",
    normalizePath(sample_design_path, winslash = "/")
  ),
  paste0(
    "Download manifest: ",
    normalizePath(manifest_path, winslash = "/")
  )
)

writeLines(validation_lines, validation_path)

readme_lines <- c(
  paste0(geo_series, " spatial glioma dataset"),
  "",
  paste0("Source: ", archive_url),
  paste0(
    "Download date: ",
    format(Sys.Date(), "%Y-%m-%d")
  ),
  paste0("Archive MD5: ", archive_md5),
  "",
  "The original GEO TAR archive is retained in archive/.",
  paste0(
    "Its contents are extracted without modification ",
    "into files/."
  ),
  paste0(
    "Analysis-ready copies will be created later under ",
    "data/processed/."
  ),
  paste0(
    "See data/metadata/gse237183_download_manifest.csv ",
    "for per-file checksums."
  )
)

writeLines(readme_lines, readme_path)

cat(
  "GSE237183 acquisition and inventory completed successfully.\n"
)

cat(
  "Samples represented:",
  length(represented_gsms),
  "of",
  nrow(sample_design),
  "\n"
)

cat(
  "IDH-WT glioblastoma samples:",
  unname(group_counts["IDH-WT glioblastoma"]),
  "\n"
)

cat(
  "IDH-mutant glioma samples:",
  unname(group_counts["IDH-mutant glioma"]),
  "\n"
)

cat(
  "Extracted files inventoried:",
  nrow(manifest),
  "\n"
)

cat(
  "Archive size:",
  round(archive_size / 1024^2, 2),
  "MiB\n"
)

cat(
  "Total extracted size:",
  round(total_extracted_size / 1024^2, 2),
  "MiB\n"
)

cat(
  "Raw data directory:",
  normalizePath(raw_dir, winslash = "/"),
  "\n"
)

cat(
  "Sample design:",
  normalizePath(sample_design_path, winslash = "/"),
  "\n"
)

cat(
  "Download manifest:",
  normalizePath(manifest_path, winslash = "/"),
  "\n"
)

cat(
  "Validation report:",
  normalizePath(validation_path, winslash = "/"),
  "\n"
)
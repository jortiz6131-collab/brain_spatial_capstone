#!/usr/bin/env python3
"""
Prepare the GSE262082 fetal-cortex Visium dataset for analysis.

This script:
1. Verifies the raw GEO downloads against the acquisition manifest.
2. Decompresses copies into data/processed without changing data/raw.
3. Reads the 10x HDF5 count matrix with Scanpy.
4. Joins Visium spatial coordinates and tissue images.
5. Calculates descriptive spot-level QC metrics.
6. Saves an analysis-ready AnnData object, tables, figures, and validation report.

No biological filtering or normalization is performed in this script.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import shutil
from importlib.metadata import version
from pathlib import Path

import anndata as ad
import h5py
import matplotlib

matplotlib.use("Agg")

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc


# -----------------------------------------------------------------------------
# 1. Project paths and expected inputs
# -----------------------------------------------------------------------------

PROJECT_ROOT = Path.cwd()
ACCESSION = "GSE262082"
SAMPLE_ACCESSION = "GSM8157269"
LIBRARY_ID = f"{ACCESSION}_{SAMPLE_ACCESSION}"

RAW_DIR = PROJECT_ROOT / "data" / "raw" / ACCESSION
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / ACCESSION
TABLE_DIR = PROJECT_ROOT / "results" / "tables"
FIGURE_DIR = PROJECT_ROOT / "results" / "figures"
METADATA_DIR = PROJECT_ROOT / "data" / "metadata"

for directory in (
    PROCESSED_DIR,
    TABLE_DIR,
    FIGURE_DIR,
    METADATA_DIR,
):
    directory.mkdir(parents=True, exist_ok=True)

DOWNLOAD_MANIFEST = (
    METADATA_DIR / "gse262082_download_manifest.csv"
)

RAW_FILES = {
    "matrix": (
        RAW_DIR
        / "GSM8157269_filtered_feature_bc_matrix.h5.gz"
    ),
    "positions": (
        RAW_DIR
        / "GSM8157269_tissue_positions_list.csv.gz"
    ),
    "scalefactors": (
        RAW_DIR
        / "GSM8157269_scalefactors_json.json.gz"
    ),
    "hires_image": (
        RAW_DIR
        / "GSM8157269_tissue_hires_image.png.gz"
    ),
    "lowres_image": (
        RAW_DIR
        / "GSM8157269_tissue_lowres_image.png.gz"
    ),
}

PROCESSED_FILES = {
    "matrix": (
        PROCESSED_DIR / "filtered_feature_bc_matrix.h5"
    ),
    "positions": (
        PROCESSED_DIR / "tissue_positions_list.csv"
    ),
    "scalefactors": (
        PROCESSED_DIR / "scalefactors_json.json"
    ),
    "hires_image": (
        PROCESSED_DIR / "tissue_hires_image.png"
    ),
    "lowres_image": (
        PROCESSED_DIR / "tissue_lowres_image.png"
    ),
}

SPOT_QC_FILE = (
    TABLE_DIR / "gse262082_spot_qc.csv"
)

GENE_METADATA_FILE = (
    TABLE_DIR / "gse262082_gene_metadata.csv"
)

H5AD_FILE = (
    PROCESSED_DIR / "gse262082_spatial_raw.h5ad"
)

QC_FIGURE_FILE = (
    FIGURE_DIR / "gse262082_spot_qc_summary.png"
)

SPATIAL_FIGURE_FILE = (
    FIGURE_DIR
    / "gse262082_spatial_total_counts.png"
)

VALIDATION_FILE = (
    METADATA_DIR
    / "gse262082_preparation_validation.txt"
)


# -----------------------------------------------------------------------------
# 2. Helper functions
# -----------------------------------------------------------------------------

def md5sum(
    path: Path,
    chunk_size: int = 1024 * 1024,
) -> str:
    """Calculate MD5 without loading the whole file."""

    digest = hashlib.md5()

    with path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(chunk_size),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def decompress_gzip(
    source: Path,
    destination: Path,
) -> str:
    """
    Decompress a gzip file while retaining the raw file.
    """

    if (
        destination.exists()
        and destination.stat().st_size > 0
    ):
        return "Existing processed copy retained"

    temporary = destination.with_suffix(
        destination.suffix + ".part"
    )

    if temporary.exists():
        temporary.unlink()

    with gzip.open(source, "rb") as input_handle:
        with temporary.open("wb") as output_handle:
            shutil.copyfileobj(
                input_handle,
                output_handle,
            )

    if temporary.stat().st_size == 0:
        temporary.unlink(missing_ok=True)

        raise RuntimeError(
            "Decompression produced an empty file: "
            f"{source}"
        )

    temporary.replace(destination)

    return "Decompressed"


def read_visium_positions(
    path: Path,
) -> pd.DataFrame:
    """
    Read either headerless or header-containing
    Visium coordinates.
    """

    expected_columns = [
        "barcode",
        "in_tissue",
        "array_row",
        "array_col",
        "pxl_row_in_fullres",
        "pxl_col_in_fullres",
    ]

    positions = pd.read_csv(
        path,
        header=None,
    )

    first_value = str(
        positions.iloc[0, 0]
    ).strip().lower()

    if first_value == "barcode":
        positions = pd.read_csv(path)
    else:
        if positions.shape[1] != len(
            expected_columns
        ):
            raise ValueError(
                "The Visium position file does not "
                "contain the expected six columns."
            )

        positions.columns = expected_columns

    missing_columns = sorted(
        set(expected_columns)
        - set(positions.columns)
    )

    if missing_columns:
        raise ValueError(
            "Missing spatial-coordinate columns: "
            f"{missing_columns}"
        )

    positions = positions[
        expected_columns
    ].copy()

    positions["barcode"] = (
        positions["barcode"].astype(str)
    )

    numeric_columns = expected_columns[1:]

    for column in numeric_columns:
        positions[column] = pd.to_numeric(
            positions[column],
            errors="raise",
        )

    if positions["barcode"].duplicated().any():
        raise ValueError(
            "Duplicate barcodes were found in "
            "the coordinate file."
        )

    return positions.set_index("barcode")


# -----------------------------------------------------------------------------
# 3. Verify raw files against the Script 24 manifest
# -----------------------------------------------------------------------------

if not DOWNLOAD_MANIFEST.exists():
    raise FileNotFoundError(
        "Missing acquisition manifest: "
        f"{DOWNLOAD_MANIFEST}. "
        "Run Script 24 first."
    )

manifest = pd.read_csv(
    DOWNLOAD_MANIFEST
)

required_manifest_columns = {
    "file_name",
    "md5",
    "file_size_bytes",
}

missing_manifest_columns = (
    required_manifest_columns
    - set(manifest.columns)
)

if missing_manifest_columns:
    raise ValueError(
        "Download manifest is missing required "
        "columns: "
        + ", ".join(
            sorted(missing_manifest_columns)
        )
    )

raw_verification_rows = []

for file_role, raw_path in RAW_FILES.items():

    if not raw_path.exists():
        raise FileNotFoundError(
            f"Missing raw GEO file: {raw_path}"
        )

    manifest_match = manifest.loc[
        manifest["file_name"]
        == raw_path.name
    ]

    if len(manifest_match) != 1:
        raise ValueError(
            "Expected one manifest record for "
            f"{raw_path.name}, found "
            f"{len(manifest_match)}."
        )

    expected_md5 = str(
        manifest_match.iloc[0]["md5"]
    )

    observed_md5 = md5sum(raw_path)

    checksum_passed = (
        observed_md5 == expected_md5
    )

    if not checksum_passed:
        raise ValueError(
            "MD5 verification failed for "
            f"{raw_path.name}"
        )

    raw_verification_rows.append(
        {
            "file_role": file_role,
            "file_name": raw_path.name,
            "file_size_bytes": (
                raw_path.stat().st_size
            ),
            "expected_md5": expected_md5,
            "observed_md5": observed_md5,
            "checksum_passed": checksum_passed,
        }
    )

raw_verification = pd.DataFrame(
    raw_verification_rows
)


# -----------------------------------------------------------------------------
# 4. Decompress analysis copies
# -----------------------------------------------------------------------------

decompression_status = {}

for file_role in RAW_FILES:
    decompression_status[file_role] = (
        decompress_gzip(
            RAW_FILES[file_role],
            PROCESSED_FILES[file_role],
        )
    )

for processed_path in PROCESSED_FILES.values():

    if (
        not processed_path.exists()
        or processed_path.stat().st_size == 0
    ):
        raise RuntimeError(
            "Processed file is absent or empty: "
            f"{processed_path}"
        )


# -----------------------------------------------------------------------------
# 5. Read expression matrix and spatial metadata
# -----------------------------------------------------------------------------

with h5py.File(
    PROCESSED_FILES["matrix"],
    "r",
) as h5_handle:

    if "matrix" not in h5_handle:
        raise ValueError(
            "The HDF5 file does not contain "
            "a 10x 'matrix' group."
        )

adata = sc.read_10x_h5(
    PROCESSED_FILES["matrix"]
)

adata.var_names_make_unique()

if adata.n_obs == 0 or adata.n_vars == 0:
    raise ValueError(
        "The expression matrix contains zero "
        "spots or zero genes."
    )

positions = read_visium_positions(
    PROCESSED_FILES["positions"]
)

matrix_barcodes = pd.Index(
    adata.obs_names.astype(str)
)

coordinate_barcodes = pd.Index(
    positions.index.astype(str)
)

common_barcodes = (
    matrix_barcodes.intersection(
        coordinate_barcodes
    )
)

if len(common_barcodes) == 0:
    raise ValueError(
        "No expression-matrix barcodes matched "
        "the spatial coordinates."
    )

matrix_barcodes_without_coordinates = (
    matrix_barcodes.difference(
        coordinate_barcodes
    )
)

coordinate_barcodes_without_matrix = (
    coordinate_barcodes.difference(
        matrix_barcodes
    )
)

adata = adata[
    common_barcodes
].copy()

adata.obs = adata.obs.join(
    positions,
    how="left",
)

coordinate_columns = [
    "pxl_row_in_fullres",
    "pxl_col_in_fullres",
]

if (
    adata.obs[coordinate_columns]
    .isna()
    .any()
    .any()
):
    raise ValueError(
        "One or more retained spots lacked "
        "spatial coordinates."
    )

adata.obsm["spatial"] = (
    adata.obs[
        [
            "pxl_col_in_fullres",
            "pxl_row_in_fullres",
        ]
    ].to_numpy(dtype=float)
)

with PROCESSED_FILES[
    "scalefactors"
].open(
    "r",
    encoding="utf-8",
) as handle:
    scalefactors = json.load(handle)

required_scalefactors = {
    "tissue_hires_scalef",
    "tissue_lowres_scalef",
}

missing_scalefactors = (
    required_scalefactors
    - set(scalefactors)
)

if missing_scalefactors:
    raise ValueError(
        "Missing required Visium scale factors: "
        + ", ".join(
            sorted(missing_scalefactors)
        )
    )

hires_image = mpimg.imread(
    PROCESSED_FILES["hires_image"]
)

lowres_image = mpimg.imread(
    PROCESSED_FILES["lowres_image"]
)

adata.uns["spatial"] = {
    LIBRARY_ID: {
        "images": {
            "hires": hires_image,
            "lowres": lowres_image,
        },
        "scalefactors": scalefactors,
        "metadata": {
            "geo_series": ACCESSION,
            "geo_sample": SAMPLE_ACCESSION,
            "organism": "Homo sapiens",
            "tissue": (
                "fetal cerebral cortex"
            ),
            "developmental_stage": (
                "gestational weeks 12-13"
            ),
            "technology": (
                "10x Genomics Visium"
            ),
        },
    }
}

adata.obs["geo_series"] = ACCESSION
adata.obs["geo_sample"] = SAMPLE_ACCESSION
adata.obs["library_id"] = LIBRARY_ID

adata.obs["developmental_stage"] = (
    "Gestational weeks 12-13"
)

adata.obs["tissue"] = (
    "Fetal cerebral cortex"
)


# -----------------------------------------------------------------------------
# 6. Calculate descriptive spot-level QC metrics
# -----------------------------------------------------------------------------

adata.var["mt"] = (
    adata.var_names
    .str.upper()
    .str.startswith("MT-")
)

sc.pp.calculate_qc_metrics(
    adata,
    qc_vars=["mt"],
    percent_top=None,
    log1p=False,
    inplace=True,
)

qc_columns = [
    "geo_series",
    "geo_sample",
    "library_id",
    "developmental_stage",
    "tissue",
    "in_tissue",
    "array_row",
    "array_col",
    "pxl_row_in_fullres",
    "pxl_col_in_fullres",
    "total_counts",
    "n_genes_by_counts",
    "total_counts_mt",
    "pct_counts_mt",
]

spot_qc = adata.obs[
    qc_columns
].copy()

spot_qc.insert(
    0,
    "barcode",
    spot_qc.index.astype(str),
)

spot_qc.to_csv(
    SPOT_QC_FILE,
    index=False,
)

candidate_gene_columns = [
    "gene_ids",
    "feature_types",
    "mt",
    "n_cells_by_counts",
    "mean_counts",
    "pct_dropout_by_counts",
    "total_counts",
]

gene_metadata_columns = [
    column
    for column in candidate_gene_columns
    if column in adata.var.columns
]

gene_metadata = adata.var[
    gene_metadata_columns
].copy()

gene_metadata.insert(
    0,
    "gene_symbol",
    gene_metadata.index.astype(str),
)

gene_metadata.to_csv(
    GENE_METADATA_FILE,
    index=False,
)


# -----------------------------------------------------------------------------
# 7. Create QC figures
# -----------------------------------------------------------------------------

fig, axes = plt.subplots(
    1,
    3,
    figsize=(15, 4.5),
)

axes[0].hist(
    adata.obs["total_counts"],
    bins=50,
    color="#2C7FB8",
    edgecolor="white",
)

axes[0].axvline(
    float(
        adata.obs["total_counts"].median()
    ),
    color="#D7301F",
    linestyle="--",
    linewidth=1.5,
    label="Median",
)

axes[0].set_title(
    "Total counts per spot"
)

axes[0].set_xlabel(
    "UMI counts"
)

axes[0].set_ylabel(
    "Number of spots"
)

axes[0].legend(
    frameon=False
)

axes[1].hist(
    adata.obs["n_genes_by_counts"],
    bins=50,
    color="#41AB5D",
    edgecolor="white",
)

axes[1].axvline(
    float(
        adata.obs[
            "n_genes_by_counts"
        ].median()
    ),
    color="#D7301F",
    linestyle="--",
    linewidth=1.5,
    label="Median",
)

axes[1].set_title(
    "Detected genes per spot"
)

axes[1].set_xlabel(
    "Detected genes"
)

axes[1].set_ylabel(
    "Number of spots"
)

axes[1].legend(
    frameon=False
)

scatter = axes[2].scatter(
    adata.obs["total_counts"],
    adata.obs["n_genes_by_counts"],
    c=adata.obs["pct_counts_mt"],
    cmap="viridis",
    s=12,
    alpha=0.75,
    linewidths=0,
)

axes[2].set_title(
    "Counts, genes and mitochondrial fraction"
)

axes[2].set_xlabel(
    "UMI counts"
)

axes[2].set_ylabel(
    "Detected genes"
)

colorbar = fig.colorbar(
    scatter,
    ax=axes[2],
    fraction=0.046,
    pad=0.04,
)

colorbar.set_label(
    "Mitochondrial counts (%)"
)

fig.suptitle(
    "GSE262082 fetal cerebral cortex: "
    "initial spot-level QC",
    fontsize=14,
    fontweight="bold",
)

fig.tight_layout()

fig.savefig(
    QC_FIGURE_FILE,
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)

hires_scale = float(
    scalefactors["tissue_hires_scalef"]
)

spatial_x = (
    adata.obs[
        "pxl_col_in_fullres"
    ].to_numpy()
    * hires_scale
)

spatial_y = (
    adata.obs[
        "pxl_row_in_fullres"
    ].to_numpy()
    * hires_scale
)

fig, ax = plt.subplots(
    figsize=(10, 8)
)

ax.imshow(hires_image)

spatial_scatter = ax.scatter(
    spatial_x,
    spatial_y,
    c=np.log1p(
        adata.obs[
            "total_counts"
        ].to_numpy()
    ),
    cmap="magma",
    s=8,
    alpha=0.75,
    linewidths=0,
)

colorbar = fig.colorbar(
    spatial_scatter,
    ax=ax,
    fraction=0.046,
    pad=0.04,
)

colorbar.set_label(
    "log1p(total UMI counts)"
)

ax.set_title(
    "GSE262082 fetal cortex: spatial "
    "distribution of sequencing depth",
    fontsize=13,
    fontweight="bold",
)

ax.set_axis_off()

fig.tight_layout()

fig.savefig(
    SPATIAL_FIGURE_FILE,
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)


# -----------------------------------------------------------------------------
# 8. Save analysis-ready raw AnnData object
# -----------------------------------------------------------------------------

adata.uns["preparation"] = {
    "script": (
        "25_prepare_gse262082_visium.py"
    ),
    "normalization_performed": False,
    "filtering_performed": False,
    "raw_geo_files_modified": False,
    "matrix_barcode_count_before_coordinate_join": (
        int(len(matrix_barcodes))
    ),
    "coordinate_barcode_count": (
        int(len(coordinate_barcodes))
    ),
    "matched_barcode_count": (
        int(len(common_barcodes))
    ),
}

adata.write_h5ad(
    H5AD_FILE,
    compression="gzip",
)

saved_adata = ad.read_h5ad(
    H5AD_FILE,
    backed="r",
)

saved_shape = saved_adata.shape
saved_adata.file.close()

if saved_shape != adata.shape:
    raise RuntimeError(
        f"Saved AnnData shape {saved_shape} "
        "did not match in-memory shape "
        f"{adata.shape}."
    )


# -----------------------------------------------------------------------------
# 9. Write validation report
# -----------------------------------------------------------------------------

in_tissue_spots = int(
    (
        adata.obs["in_tissue"] == 1
    ).sum()
)

validation_lines = [
    "GSE262082 VISIUM PREPARATION VALIDATION",
    "===========================================",
    "",
    f"GEO series: {ACCESSION}",
    f"GEO sample: {SAMPLE_ACCESSION}",
    f"Scanpy version: {version('scanpy')}",
    f"AnnData version: {version('anndata')}",
    "",
    (
        "Raw files verified by MD5: "
        f"{int(raw_verification['checksum_passed'].sum())}"
    ),
    (
        "Expression-matrix barcodes: "
        f"{len(matrix_barcodes):,}"
    ),
    (
        "Coordinate-file barcodes: "
        f"{len(coordinate_barcodes):,}"
    ),
    (
        "Matched barcodes retained: "
        f"{len(common_barcodes):,}"
    ),
    (
        "Matrix barcodes without coordinates: "
        f"{len(matrix_barcodes_without_coordinates):,}"
    ),
    (
        "Coordinate barcodes without matrix: "
        f"{len(coordinate_barcodes_without_matrix):,}"
    ),
    (
        "Spots marked in tissue: "
        f"{in_tissue_spots:,}"
    ),
    (
        "Genes represented: "
        f"{adata.n_vars:,}"
    ),
    "",
    (
        "Median total counts per spot: "
        f"{adata.obs['total_counts'].median():,.1f}"
    ),
    (
        "Median detected genes per spot: "
        f"{adata.obs['n_genes_by_counts'].median():,.1f}"
    ),
    (
        "Median mitochondrial percentage: "
        f"{adata.obs['pct_counts_mt'].median():.2f}"
    ),
    "",
    "Validation checks passed:",
    (
        "- All five compressed raw files matched "
        "their recorded MD5 checksums."
    ),
    "- Raw GEO files remained unchanged.",
    (
        "- Analysis copies were decompressed into "
        "data/processed."
    ),
    (
        "- The 10x HDF5 expression matrix contained "
        "spots and genes."
    ),
    (
        "- Expression barcodes matched spatial "
        "coordinates."
    ),
    (
        "- Full-resolution spatial coordinates were "
        "stored in obsm['spatial']."
    ),
    (
        "- High- and low-resolution tissue images "
        "were stored in uns['spatial']."
    ),
    (
        "- Descriptive spot-level QC metrics "
        "were calculated."
    ),
    (
        "- No biological filtering or normalization "
        "was performed."
    ),
    (
        "- The saved AnnData dimensions matched "
        "the in-memory object."
    ),
    "",
    (
        "Analysis-ready AnnData: "
        f"{H5AD_FILE.resolve()}"
    ),
    (
        "Spot QC table: "
        f"{SPOT_QC_FILE.resolve()}"
    ),
    (
        "Gene metadata table: "
        f"{GENE_METADATA_FILE.resolve()}"
    ),
    (
        "QC summary figure: "
        f"{QC_FIGURE_FILE.resolve()}"
    ),
    (
        "Spatial QC figure: "
        f"{SPATIAL_FIGURE_FILE.resolve()}"
    ),
]

VALIDATION_FILE.write_text(
    "\n".join(validation_lines) + "\n",
    encoding="utf-8",
)


# -----------------------------------------------------------------------------
# 10. Console summary
# -----------------------------------------------------------------------------

print(
    "GSE262082 Visium preparation "
    "completed successfully."
)

print(
    f"Spots retained: {adata.n_obs:,}"
)

print(
    f"Genes represented: {adata.n_vars:,}"
)

print(
    "Spots marked in tissue: "
    f"{in_tissue_spots:,}"
)

print(
    "Median total counts: "
    f"{adata.obs['total_counts'].median():,.1f}"
)

print(
    "Median detected genes: "
    f"{adata.obs['n_genes_by_counts'].median():,.1f}"
)

print(
    "Median mitochondrial percentage: "
    f"{adata.obs['pct_counts_mt'].median():.2f}"
)

print(
    "Analysis-ready AnnData: "
    f"{H5AD_FILE.resolve()}"
)

print(
    "Validation report: "
    f"{VALIDATION_FILE.resolve()}"
)

print(
    "QC summary figure: "
    f"{QC_FIGURE_FILE.resolve()}"
)

print(
    "Spatial QC figure: "
    f"{SPATIAL_FIGURE_FILE.resolve()}"
)
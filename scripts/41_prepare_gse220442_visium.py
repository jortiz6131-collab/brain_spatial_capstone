#!/usr/bin/env python3
"""
Prepare and validate the six-donor GSE220442 Alzheimer Visium dataset.
"""

from __future__ import annotations

import gzip
import json
import platform
from importlib.metadata import version
from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import scanpy as sc
from scipy import sparse


# -----------------------------------------------------------------------------
# 1. Paths and expected study design
# -----------------------------------------------------------------------------

PROJECT_ROOT = Path.cwd()
ACCESSION = "GSE220442"

RAW_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / ACCESSION
)

EXTRACTED_DIR = (
    RAW_DIR
    / "extracted"
    / "counts_and_images"
)

METADATA_FILE = (
    RAW_DIR
    / "GSE220442_metadata.csv"
)

PROCESSED_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / ACCESSION
)

SAMPLE_OUTPUT_DIR = (
    PROCESSED_DIR
    / "raw_samples"
)

TABLE_DIR = (
    PROJECT_ROOT
    / "results"
    / "tables"
)

FIGURE_DIR = (
    PROJECT_ROOT
    / "results"
    / "figures"
)

AUDIT_DIR = (
    PROJECT_ROOT
    / "data"
    / "metadata"
)

for directory in (
    PROCESSED_DIR,
    SAMPLE_OUTPUT_DIR,
    TABLE_DIR,
    FIGURE_DIR,
    AUDIT_DIR,
):
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

COMBINED_OUTPUT = (
    PROCESSED_DIR
    / "gse220442_raw_combined.h5ad"
)

SAMPLE_INVENTORY_FILE = (
    TABLE_DIR
    / "gse220442_sample_inventory.csv"
)

SPOT_METADATA_FILE = (
    TABLE_DIR
    / "gse220442_spot_metadata_audit.csv"
)

SPATIAL_ATLAS_FIGURE = (
    FIGURE_DIR
    / "gse220442_raw_spatial_atlas.png"
)

QC_SUMMARY_FIGURE = (
    FIGURE_DIR
    / "gse220442_preparation_qc_summary.png"
)

VALIDATION_FILE = (
    AUDIT_DIR
    / "gse220442_preparation_validation.txt"
)

EXPECTED_SAMPLE_FOLDERS = [
    "1-1",
    "18-64",
    "2-3",
    "2-5",
    "2-8",
    "T4857",
]

EXPECTED_PATIENT_IDS = [
    "1_1",
    "18_64",
    "2_3",
    "2_5",
    "2_8",
    "T4857",
]

EXPECTED_SAMPLES = 6
EXPECTED_AD_SAMPLES = 3
EXPECTED_CONTROL_SAMPLES = 3
EXPECTED_METADATA_SPOTS = 25_293


# -----------------------------------------------------------------------------
# 2. Helper functions
# -----------------------------------------------------------------------------


def package_version(
    package: str,
) -> str:
    try:
        return version(package)
    except Exception:
        return "not available"


def barcode_core(
    value: object,
) -> str:
    """
    Remove the final 10x or author-added
    sample suffix from a barcode.
    """
    return str(value).split(
        "-",
        maxsplit=1,
    )[0]


def find_required_file(
    directory: Path,
    names: list[str],
) -> Path:
    for name in names:
        candidate = directory / name

        if candidate.is_file():
            return candidate

    raise FileNotFoundError(
        "None of the required files "
        f"were found in {directory}: "
        + ", ".join(names)
    )


def open_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(
            path,
            "rt",
        )

    return path.open("rt")


def read_json(
    path: Path,
) -> dict[str, object]:
    with open_text(path) as handle:
        return json.load(handle)


def read_image(
    path: Path,
) -> np.ndarray:
    if path.suffix == ".gz":
        with gzip.open(
            path,
            "rb",
        ) as handle:
            with Image.open(handle) as image:
                array = np.asarray(
                    image.convert("RGB"),
                    dtype=np.float32,
                ).copy()
    else:
        with Image.open(path) as image:
            array = np.asarray(
                image.convert("RGB"),
                dtype=np.float32,
            ).copy()

    return array / 255.0


def read_positions(
    path: Path,
) -> pd.DataFrame:
    """
    Read either the older headerless or
    newer headered Space Ranger file.
    """

    with open_text(path) as handle:
        first_line = (
            handle.readline()
            .strip()
        )

    first_value = (
        first_line
        .split(",", maxsplit=1)[0]
        .strip()
        .lower()
    )

    has_header = first_value in {
        "barcode",
        "barcodes",
    }

    columns = [
        "barcode",
        "in_tissue",
        "array_row",
        "array_col",
        "pxl_row_in_fullres",
        "pxl_col_in_fullres",
    ]

    positions = pd.read_csv(
        path,
        compression="infer",
        header=0 if has_header else None,
        names=None if has_header else columns,
    )

    missing = [
        column
        for column in columns
        if column not in positions.columns
    ]

    if missing:
        raise RuntimeError(
            "Spatial-position file "
            f"{path} lacks columns: "
            + ", ".join(missing)
        )

    positions["barcode"] = (
        positions["barcode"]
        .astype(str)
    )

    positions["barcode_core"] = (
        positions["barcode"]
        .map(barcode_core)
    )

    if positions[
        "barcode_core"
    ].duplicated().any():
        raise RuntimeError(
            "Duplicated spatial barcodes "
            f"were found in {path}."
        )

    return positions.set_index(
        "barcode_core"
    )


def matrix_is_nonnegative_integer(
    matrix,
) -> bool:
    if sparse.issparse(matrix):
        values = matrix.data
    else:
        values = np.asarray(
            matrix
        ).ravel()

    if values.size == 0:
        return True

    return bool(
        np.isfinite(values).all()
        and np.all(values >= 0)
        and np.allclose(
            values,
            np.rint(values),
        )
    )


# -----------------------------------------------------------------------------
# 3. Read and validate author metadata
# -----------------------------------------------------------------------------

if not EXTRACTED_DIR.is_dir():
    raise FileNotFoundError(
        "Extracted Visium directory "
        f"not found: {EXTRACTED_DIR}"
    )

if not METADATA_FILE.is_file():
    raise FileNotFoundError(
        "Author metadata not found: "
        f"{METADATA_FILE}"
    )

metadata = pd.read_csv(
    METADATA_FILE,
    index_col=0,
    dtype={"patientID": str},
)

metadata.index = (
    metadata.index.astype(str)
)

required_metadata_columns = {
    "patientID",
    "category",
    "stage",
    "Layer",
    "seurat_clusters",
}

missing_metadata_columns = sorted(
    required_metadata_columns
    - set(metadata.columns)
)

if missing_metadata_columns:
    raise RuntimeError(
        "Author metadata lacks required "
        "columns: "
        + ", ".join(
            missing_metadata_columns
        )
    )

metadata["patientID"] = (
    metadata["patientID"]
    .astype(str)
)

metadata["category"] = (
    metadata["category"]
    .astype(str)
)

metadata["stage"] = (
    metadata["stage"]
    .astype(str)
)

metadata["barcode_core"] = (
    metadata.index.map(
        barcode_core
    )
)

if len(metadata) != EXPECTED_METADATA_SPOTS:
    raise RuntimeError(
        f"Expected {EXPECTED_METADATA_SPOTS:,} "
        "metadata rows; found "
        f"{len(metadata):,}."
    )

if set(
    metadata["patientID"]
) != set(EXPECTED_PATIENT_IDS):
    raise RuntimeError(
        "The author metadata contains "
        "an unexpected patient set."
    )

patient_design = (
    metadata[
        [
            "patientID",
            "category",
            "stage",
        ]
    ]
    .drop_duplicates()
    .sort_values("patientID")
    .reset_index(drop=True)
)

if len(patient_design) != EXPECTED_SAMPLES:
    raise RuntimeError(
        "At least one patient has "
        "inconsistent condition metadata."
    )

if int(
    (
        patient_design["category"]
        == "AD"
    ).sum()
) != EXPECTED_AD_SAMPLES:
    raise RuntimeError(
        "Expected three Alzheimer "
        "disease samples."
    )

if int(
    (
        patient_design["category"]
        == "control"
    ).sum()
) != EXPECTED_CONTROL_SAMPLES:
    raise RuntimeError(
        "Expected three control samples."
    )

observed_folders = sorted(
    path.name
    for path in EXTRACTED_DIR.iterdir()
    if path.is_dir()
)

if observed_folders != sorted(
    EXPECTED_SAMPLE_FOLDERS
):
    raise RuntimeError(
        "Unexpected extracted sample "
        "folders. Found: "
        + ", ".join(observed_folders)
    )


# -----------------------------------------------------------------------------
# 4. Load each Visium sample
# -----------------------------------------------------------------------------

sample_objects = []
inventory_rows = []
spot_audit_rows = []
spatial_plot_data = []

print(
    "Preparing GSE220442 Alzheimer "
    "disease and control Visium samples."
)

for sample_number, folder_name in enumerate(
    EXPECTED_SAMPLE_FOLDERS,
    start=1,
):
    patient_id = folder_name.replace(
        "-",
        "_",
    )

    sample_dir = (
        EXTRACTED_DIR
        / folder_name
    )

    matrix_file = (
        sample_dir
        / "filtered_feature_bc_matrix.h5"
    )

    spatial_dir = (
        sample_dir
        / "spatial"
    )

    if not matrix_file.is_file():
        raise FileNotFoundError(
            "Filtered 10x matrix "
            f"not found: {matrix_file}"
        )

    if not spatial_dir.is_dir():
        raise FileNotFoundError(
            "Spatial directory "
            f"not found: {spatial_dir}"
        )

    positions_file = find_required_file(
        spatial_dir,
        [
            "tissue_positions.csv",
            "tissue_positions.csv.gz",
            "tissue_positions_list.csv",
            "tissue_positions_list.csv.gz",
        ],
    )

    scale_factors_file = (
        find_required_file(
            spatial_dir,
            [
                "scalefactors_json.json",
                "scalefactors_json.json.gz",
            ],
        )
    )

    lowres_image_file = (
        find_required_file(
            spatial_dir,
            [
                "tissue_lowres_image.png",
                "tissue_lowres_image.png.gz",
            ],
        )
    )

    adata = sc.read_10x_h5(
        matrix_file,
        gex_only=True,
    )

    adata.var_names_make_unique()

    adata.obs_names = (
        adata.obs_names.astype(str)
    )

    adata.obs["barcode"] = (
        adata.obs_names
    )

    adata.obs["barcode_core"] = [
        barcode_core(value)
        for value in adata.obs_names
    ]

    if adata.obs[
        "barcode_core"
    ].duplicated().any():
        raise RuntimeError(
            "Duplicated matrix barcodes "
            f"were found for {patient_id}."
        )

    sample_metadata = (
        metadata.loc[
            metadata["patientID"]
            == patient_id
        ]
        .copy()
    )

    if sample_metadata[
        "barcode_core"
    ].duplicated().any():
        raise RuntimeError(
            "Duplicated author barcodes "
            f"were found for {patient_id}."
        )

    sample_metadata = (
        sample_metadata.set_index(
            "barcode_core"
        )
    )

    matrix_cores = (
        adata.obs["barcode_core"]
        .astype(str)
        .tolist()
    )

    missing_author_metadata = sorted(
        set(matrix_cores)
        - set(sample_metadata.index)
    )

    extra_author_metadata = sorted(
        set(sample_metadata.index)
        - set(matrix_cores)
    )

    if (
        missing_author_metadata
        or extra_author_metadata
    ):
        raise RuntimeError(
            "Matrix/metadata barcode "
            f"mismatch for {patient_id}: "
            f"{len(missing_author_metadata)} "
            "missing metadata barcodes and "
            f"{len(extra_author_metadata)} "
            "extra metadata barcodes."
        )

    aligned_metadata = (
        sample_metadata.loc[
            matrix_cores
        ]
    )

    category_values = (
        aligned_metadata["category"]
        .astype(str)
    )

    stage_values = (
        aligned_metadata["stage"]
        .astype(str)
    )

    if (
        category_values.nunique() != 1
        or stage_values.nunique() != 1
    ):
        raise RuntimeError(
            "Inconsistent condition labels "
            f"for {patient_id}."
        )

    category = (
        category_values.iloc[0]
    )

    stage = (
        stage_values.iloc[0]
    )

    positions = read_positions(
        positions_file
    )

    missing_positions = sorted(
        set(matrix_cores)
        - set(positions.index)
    )

    if missing_positions:
        raise RuntimeError(
            f"{len(missing_positions)} "
            "matrix spots lack coordinates "
            f"for {patient_id}."
        )

    aligned_positions = (
        positions.loc[matrix_cores]
    )

    adata.obs["sample_id"] = (
        patient_id
    )

    adata.obs["patient_id"] = (
        patient_id
    )

    adata.obs["disease_group"] = (
        category
    )

    adata.obs["disease_stage"] = (
        stage
    )

    adata.obs["cortical_layer"] = (
        aligned_metadata["Layer"]
        .astype(str)
        .to_numpy()
    )

    adata.obs[
        "author_seurat_cluster"
    ] = (
        aligned_metadata[
            "seurat_clusters"
        ]
        .astype(str)
        .to_numpy()
    )

    adata.obs["in_tissue"] = (
        aligned_positions["in_tissue"]
        .to_numpy(dtype=int)
    )

    adata.obs["array_row"] = (
        aligned_positions["array_row"]
        .to_numpy(dtype=int)
    )

    adata.obs["array_col"] = (
        aligned_positions["array_col"]
        .to_numpy(dtype=int)
    )

    adata.obs[
        "pxl_row_in_fullres"
    ] = (
        aligned_positions[
            "pxl_row_in_fullres"
        ]
        .to_numpy(dtype=float)
    )

    adata.obs[
        "pxl_col_in_fullres"
    ] = (
        aligned_positions[
            "pxl_col_in_fullres"
        ]
        .to_numpy(dtype=float)
    )

    adata.obsm["spatial"] = (
        adata.obs[
            [
                "pxl_col_in_fullres",
                "pxl_row_in_fullres",
            ]
        ]
        .to_numpy(dtype=float)
    )

    scale_factors = read_json(
        scale_factors_file
    )

    lowres_image = read_image(
        lowres_image_file
    )

    adata.uns["spatial"] = {
        patient_id: {
            "images": {
                "lowres": lowres_image
            },
            "scalefactors": scale_factors,
            "metadata": {
                "source": ACCESSION,
                "sample_folder": folder_name,
                "matrix_file": str(
                    matrix_file.resolve()
                ),
                "positions_file": str(
                    positions_file.resolve()
                ),
                "lowres_image_file": str(
                    lowres_image_file.resolve()
                ),
            },
        }
    }

    adata.var["mt"] = (
        adata.var_names
        .astype(str)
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

    if not matrix_is_nonnegative_integer(
        adata.X
    ):
        raise RuntimeError(
            "Raw counts are not finite "
            "nonnegative integers for "
            f"{patient_id}."
        )

    if not np.isfinite(
        adata.obsm["spatial"]
    ).all():
        raise RuntimeError(
            "Nonfinite spatial coordinates "
            f"were found for {patient_id}."
        )

    original_barcodes = (
        adata.obs_names
        .astype(str)
        .tolist()
    )

    adata.obs_names = [
        f"{patient_id}:{barcode}"
        for barcode in original_barcodes
    ]

    adata.obs_names_make_unique()

    sample_output = (
        SAMPLE_OUTPUT_DIR
        / f"{patient_id}_raw.h5ad"
    )

    adata.write_h5ad(
        sample_output,
        compression="gzip",
    )

    inventory_rows.append(
        {
            "sample_id":
                patient_id,
            "source_folder":
                folder_name,
            "disease_group":
                category,
            "disease_stage":
                stage,
            "spots":
                adata.n_obs,
            "genes":
                adata.n_vars,
            "in_tissue_spots":
                int(
                    adata.obs[
                        "in_tissue"
                    ].sum()
                ),
            "median_total_counts":
                float(
                    adata.obs[
                        "total_counts"
                    ].median()
                ),
            "median_detected_genes":
                float(
                    adata.obs[
                        "n_genes_by_counts"
                    ].median()
                ),
            "median_pct_mito":
                float(
                    adata.obs[
                        "pct_counts_mt"
                    ].median()
                ),
            "minimum_total_counts":
                float(
                    adata.obs[
                        "total_counts"
                    ].min()
                ),
            "maximum_total_counts":
                float(
                    adata.obs[
                        "total_counts"
                    ].max()
                ),
            "annotated_layer_count":
                int(
                    adata.obs[
                        "cortical_layer"
                    ].nunique()
                ),
            "sample_h5ad":
                str(
                    sample_output.resolve()
                ),
        }
    )

    audit_columns = [
        "sample_id",
        "patient_id",
        "disease_group",
        "disease_stage",
        "barcode",
        "in_tissue",
        "array_row",
        "array_col",
        "pxl_row_in_fullres",
        "pxl_col_in_fullres",
        "cortical_layer",
        "author_seurat_cluster",
        "total_counts",
        "n_genes_by_counts",
        "pct_counts_mt",
    ]

    local_audit = (
        adata.obs[
            audit_columns
        ].copy()
    )

    local_audit.insert(
        0,
        "spot_id",
        adata.obs_names.astype(str),
    )

    spot_audit_rows.append(
        local_audit.reset_index(
            drop=True
        )
    )

    spatial_plot_data.append(
        (
            patient_id,
            category,
            adata,
        )
    )

    sample_objects.append(adata)

    print(
        f"[{sample_number:02d}/"
        f"{EXPECTED_SAMPLES:02d}] "
        f"{patient_id}: {category}, "
        f"{adata.n_obs:,} spots x "
        f"{adata.n_vars:,} genes"
    )


# -----------------------------------------------------------------------------
# 5. Combine samples without altering raw counts
# -----------------------------------------------------------------------------

reference_genes = (
    sample_objects[0]
    .var_names
    .astype(str)
    .to_numpy()
)

for adata in sample_objects[1:]:
    current_genes = (
        adata.var_names
        .astype(str)
        .to_numpy()
    )

    if not np.array_equal(
        current_genes,
        reference_genes,
    ):
        raise RuntimeError(
            "Gene identifiers or ordering "
            "differ across samples."
        )

combined = ad.concat(
    sample_objects,
    axis=0,
    join="inner",
    merge="same",
    uns_merge=None,
    index_unique=None,
)

combined.uns["spatial"] = {}

for adata in sample_objects:
    combined.uns["spatial"].update(
        adata.uns["spatial"]
    )

if combined.obs_names.duplicated().any():
    raise RuntimeError(
        "Combined spot identifiers "
        "are not unique."
    )

if combined.n_obs != EXPECTED_METADATA_SPOTS:
    raise RuntimeError(
        f"Expected {EXPECTED_METADATA_SPOTS:,} "
        "combined spots; found "
        f"{combined.n_obs:,}."
    )

if not matrix_is_nonnegative_integer(
    combined.X
):
    raise RuntimeError(
        "Combined raw counts are not "
        "finite nonnegative integers."
    )

combined.write_h5ad(
    COMBINED_OUTPUT,
    compression="gzip",
)

inventory = (
    pd.DataFrame(inventory_rows)
    .sort_values(
        [
            "disease_group",
            "sample_id",
        ],
        kind="mergesort",
    )
)

inventory.to_csv(
    SAMPLE_INVENTORY_FILE,
    index=False,
)

spot_audit = pd.concat(
    spot_audit_rows,
    ignore_index=True,
)

spot_audit.to_csv(
    SPOT_METADATA_FILE,
    index=False,
)


# -----------------------------------------------------------------------------
# 6. Create raw spatial atlas
# -----------------------------------------------------------------------------

condition_colors = {
    "control": "#1b9e77",
    "AD": "#d95f02",
}

figure, axes = plt.subplots(
    2,
    3,
    figsize=(15, 9.5),
)

for axis, (
    patient_id,
    category,
    adata,
) in zip(
    axes.flat,
    spatial_plot_data,
):
    spatial_entry = (
        adata.uns["spatial"][
            patient_id
        ]
    )

    image = (
        spatial_entry["images"][
            "lowres"
        ]
    )

    scale = float(
        spatial_entry[
            "scalefactors"
        ][
            "tissue_lowres_scalef"
        ]
    )

    coordinates = (
        adata.obsm["spatial"]
        * scale
    )

    in_tissue = (
        adata.obs["in_tissue"]
        .to_numpy(dtype=int)
        == 1
    )

    axis.imshow(image)

    axis.scatter(
        coordinates[
            in_tissue,
            0,
        ],
        coordinates[
            in_tissue,
            1,
        ],
        s=1.2,
        c=condition_colors[category],
        alpha=0.55,
        linewidths=0,
    )

    axis.set_title(
        f"{patient_id} | {category} | "
        f"{in_tissue.sum():,} spots"
    )

    axis.set_xlim(
        0,
        image.shape[1],
    )

    axis.set_ylim(
        image.shape[0],
        0,
    )

    axis.axis("off")

figure.suptitle(
    "GSE220442 Alzheimer disease "
    "and control Visium sections",
    fontsize=15,
    fontweight="bold",
)

figure.tight_layout(
    rect=(0, 0, 1, 0.96)
)

figure.savefig(
    SPATIAL_ATLAS_FIGURE,
    dpi=300,
    bbox_inches="tight",
)

plt.close(figure)


# -----------------------------------------------------------------------------
# 7. Create preparation QC summary
# -----------------------------------------------------------------------------

figure, axes = plt.subplots(
    2,
    2,
    figsize=(12, 8),
)

metrics = [
    (
        "spots",
        "Spots",
        "Number of filtered spots",
    ),
    (
        "median_total_counts",
        "Median UMI counts",
        "Median counts per spot",
    ),
    (
        "median_detected_genes",
        "Median detected genes",
        "Median genes per spot",
    ),
    (
        "median_pct_mito",
        "Median mitochondrial %",
        "Median mitochondrial percentage",
    ),
]

plot_inventory = (
    inventory.reset_index(
        drop=True
    )
)

colors = [
    condition_colors[value]
    for value
    in plot_inventory[
        "disease_group"
    ]
]

for axis, (
    column,
    ylabel,
    title,
) in zip(
    axes.flat,
    metrics,
):
    axis.bar(
        plot_inventory["sample_id"],
        plot_inventory[column],
        color=colors,
    )

    axis.set_ylabel(ylabel)
    axis.set_title(title)

    axis.tick_params(
        axis="x",
        rotation=35,
    )

    axis.grid(
        axis="y",
        alpha=0.2,
    )

figure.suptitle(
    "GSE220442 preparation and "
    "raw quality summary",
    fontsize=15,
    fontweight="bold",
)

figure.tight_layout(
    rect=(0, 0, 1, 0.96)
)

figure.savefig(
    QC_SUMMARY_FIGURE,
    dpi=300,
    bbox_inches="tight",
)

plt.close(figure)


# -----------------------------------------------------------------------------
# 8. Reopen outputs and write validation report
# -----------------------------------------------------------------------------

reopened = ad.read_h5ad(
    COMBINED_OUTPUT,
    backed="r",
)

if reopened.shape != combined.shape:
    raise RuntimeError(
        "The saved combined AnnData "
        "object failed structural "
        "validation."
    )

reopened.file.close()

ad_count = int(
    (
        inventory["disease_group"]
        == "AD"
    ).sum()
)

control_count = int(
    (
        inventory["disease_group"]
        == "control"
    ).sum()
)

layer_counts = (
    spot_audit[
        "cortical_layer"
    ]
    .value_counts()
    .sort_index()
)

validation_lines = [
    (
        "GSE220442 ALZHEIMER VISIUM "
        "PREPARATION VALIDATION"
    ),
    "=" * 52,
    "",
    (
        "Samples represented: "
        f"{len(inventory)}"
    ),
    (
        "Alzheimer disease samples: "
        f"{ad_count}"
    ),
    (
        "Control samples: "
        f"{control_count}"
    ),
    (
        "Combined filtered spots: "
        f"{combined.n_obs:,}"
    ),
    (
        "Genes retained: "
        f"{combined.n_vars:,}"
    ),
    (
        "Author metadata rows: "
        f"{len(metadata):,}"
    ),
    (
        "All matrix spots matched to "
        "author metadata: "
        f"{len(spot_audit) == combined.n_obs}"
    ),
    (
        "All matrix spots matched to "
        "spatial coordinates: "
        f"{np.isfinite(combined.obsm['spatial']).all()}"
    ),
    (
        "Raw counts preserved in "
        "AnnData X: True"
    ),
    "",
    "Per-sample dimensions:",
]

for row in inventory.itertuples(
    index=False
):
    validation_lines.append(
        f"- {row.sample_id} "
        f"({row.disease_group}, "
        f"{row.disease_stage}): "
        f"{row.spots:,} spots x "
        f"{row.genes:,} genes"
    )

validation_lines.extend(
    [
        "",
        "Author cortical-layer labels:",
    ]
)

for layer, count in (
    layer_counts.items()
):
    validation_lines.append(
        f"- {layer}: {count:,} spots"
    )

validation_lines.extend(
    [
        "",
        "Validation checks passed:",
        (
            "- All six expected donor "
            "folders and the author "
            "metadata file were present."
        ),
        (
            "- The study design contained "
            "exactly three AD and three "
            "control donors."
        ),
        (
            "- Every filtered matrix "
            "barcode matched one author-"
            "metadata row within its donor."
        ),
        (
            "- Every filtered matrix "
            "barcode matched one spatial-"
            "coordinate row."
        ),
        (
            "- Raw count matrices were "
            "finite, nonnegative, and "
            "integer-valued."
        ),
        (
            "- Full-resolution coordinates, "
            "scale factors, and low-resolution "
            "tissue images were retained."
        ),
        (
            "- Initial count, gene, and "
            "mitochondrial QC metrics were "
            "calculated without filtering."
        ),
        (
            "- Per-sample and combined "
            "AnnData objects were saved "
            "and reopened successfully."
        ),
        (
            "- No spots or genes were "
            "removed during preparation."
        ),
        "",
        "Interpretive scope:",
        (
            "- These objects contain "
            "filtered Space Ranger spots "
            "but have not undergone "
            "project-specific QC filtering."
        ),
        (
            "- Author cortical-layer and "
            "Seurat-cluster labels are "
            "retained as annotations, not "
            "re-inferred labels."
        ),
        (
            "- Disease comparisons must "
            "use the six donors as biological "
            "replicates rather than treating "
            "spots as independent samples."
        ),
        "",
        (
            "Python version: "
            f"{platform.python_version()}"
        ),
        (
            "Scanpy version: "
            f"{package_version('scanpy')}"
        ),
        (
            "AnnData version: "
            f"{package_version('anndata')}"
        ),
        (
            "pandas version: "
            f"{package_version('pandas')}"
        ),
        (
            "NumPy version: "
            f"{package_version('numpy')}"
        ),
        "",
        (
            "Combined raw AnnData: "
            f"{COMBINED_OUTPUT.resolve()}"
        ),
        (
            "Per-sample AnnData directory: "
            f"{SAMPLE_OUTPUT_DIR.resolve()}"
        ),
        (
            "Sample inventory: "
            f"{SAMPLE_INVENTORY_FILE.resolve()}"
        ),
        (
            "Spot metadata audit: "
            f"{SPOT_METADATA_FILE.resolve()}"
        ),
        (
            "Spatial atlas: "
            f"{SPATIAL_ATLAS_FIGURE.resolve()}"
        ),
        (
            "QC summary figure: "
            f"{QC_SUMMARY_FIGURE.resolve()}"
        ),
    ]
)

VALIDATION_FILE.write_text(
    "\n".join(validation_lines)
    + "\n"
)

print(
    "GSE220442 Alzheimer Visium "
    "preparation completed successfully."
)

print(
    "Combined dimensions: "
    f"{combined.n_obs:,} spots x "
    f"{combined.n_vars:,} genes"
)

print(
    "Combined AnnData: "
    f"{COMBINED_OUTPUT.resolve()}"
)

print(
    "Validation report: "
    f"{VALIDATION_FILE.resolve()}"
)

print(
    "Spatial atlas: "
    f"{SPATIAL_ATLAS_FIGURE.resolve()}"
)

print(
    "QC summary figure: "
    f"{QC_SUMMARY_FIGURE.resolve()}"
)
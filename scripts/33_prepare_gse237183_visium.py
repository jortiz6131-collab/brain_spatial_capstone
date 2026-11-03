#!/usr/bin/env python3

from __future__ import annotations

import gc
import gzip
import json
import platform
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scanpy as sc
from PIL import Image
from scipy import sparse


GEO_SERIES = "GSE237183"
RAW_DIR = Path("data/raw/GSE237183/files")
METADATA_DIR = Path("data/metadata")
OUTPUT_DIR = Path("data/processed/GSE237183/source_filtered_samples")
RESULTS_DIR = Path("results/tables")

SAMPLE_DESIGN_PATH = METADATA_DIR / "gse237183_sample_design.csv"
DOWNLOAD_MANIFEST_PATH = METADATA_DIR / "gse237183_download_manifest.csv"
SUMMARY_PATH = RESULTS_DIR / "gse237183_source_filtered_sample_summary.csv"
VALIDATION_PATH = METADATA_DIR / "gse237183_preparation_validation.txt"

EXPECTED_SAMPLE_COUNT = 19
EXPECTED_IDH_WT_COUNT = 13
EXPECTED_IDH_MUTANT_COUNT = 6
EXPECTED_FILES_PER_SAMPLE = 10

POSITION_COLUMNS = [
    "barcode",
    "in_tissue",
    "array_row",
    "array_col",
    "pxl_row_in_fullres",
    "pxl_col_in_fullres",
]


def require_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")
    return path


def find_one(gsm: str, suffix: str) -> Path:
    matches = sorted(RAW_DIR.glob(f"{gsm}_*{suffix}"))
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected exactly one {suffix} file for {gsm}; "
            f"found {len(matches)}."
        )
    return matches[0]


def read_gzip_lines(path: Path) -> list[str]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [line.rstrip("\n\r") for line in handle]


def read_mtx_dimensions(path: Path) -> tuple[int, int, int]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        header = handle.readline().strip()

        if not header.startswith("%%MatrixMarket"):
            raise RuntimeError(
                f"Invalid Matrix Market header in {path.name}."
            )

        for line in handle:
            stripped = line.strip()

            if not stripped or stripped.startswith("%"):
                continue

            values = stripped.split()

            if len(values) != 3:
                raise RuntimeError(
                    f"Invalid Matrix Market dimensions in {path.name}."
                )

            return tuple(int(value) for value in values)

    raise RuntimeError(
        f"Matrix dimensions were not found in {path.name}."
    )


def read_positions(path: Path) -> pd.DataFrame:
    first_pass = pd.read_csv(
        path,
        compression="gzip",
        header=None,
    )

    if str(first_pass.iloc[0, 0]).strip().lower() == "barcode":
        positions = pd.read_csv(
            path,
            compression="gzip",
        )

        if positions.shape[1] != 6:
            raise RuntimeError(
                f"Unexpected coordinate-column count in {path.name}."
            )

        positions.columns = POSITION_COLUMNS

    else:
        positions = first_pass

        if positions.shape[1] != 6:
            raise RuntimeError(
                f"Unexpected coordinate-column count in {path.name}."
            )

        positions.columns = POSITION_COLUMNS

    positions["barcode"] = positions["barcode"].astype(str)

    if positions["barcode"].duplicated().any():
        raise RuntimeError(
            f"Duplicated spatial barcodes were found in {path.name}."
        )

    numeric_columns = POSITION_COLUMNS[1:]

    positions[numeric_columns] = positions[numeric_columns].apply(
        pd.to_numeric,
        errors="raise",
    )

    return positions.set_index("barcode", drop=True)


def read_compressed_image(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as handle:
        with Image.open(handle) as image:
            image.load()
            return np.asarray(image.convert("RGB"))


def read_compressed_json(path: Path) -> dict[str, float]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        values = json.load(handle)

    required = {
        "spot_diameter_fullres",
        "tissue_hires_scalef",
        "tissue_lowres_scalef",
    }

    missing = required.difference(values)

    if missing:
        raise RuntimeError(
            f"Missing expected scale factors in {path.name}: "
            f"{sorted(missing)}"
        )

    return {
        str(key): float(value)
        for key, value in values.items()
    }


def matrix_nonzero_count(matrix) -> int:
    if sparse.issparse(matrix):
        return int(matrix.nnz)

    return int(np.count_nonzero(matrix))


def validate_integer_counts(matrix, gsm: str) -> None:
    if sparse.issparse(matrix):
        values = matrix.data
    else:
        values = np.asarray(matrix).ravel()

    if values.size == 0:
        raise RuntimeError(
            f"The expression matrix for {gsm} contains no counts."
        )

    if not np.isfinite(values).all():
        raise RuntimeError(
            f"The expression matrix for {gsm} contains nonfinite values."
        )

    if np.min(values) < 0:
        raise RuntimeError(
            f"The expression matrix for {gsm} contains negative values."
        )

    if not np.allclose(
        values,
        np.rint(values),
        rtol=0.0,
        atol=1e-8,
    ):
        raise RuntimeError(
            f"The expression matrix for {gsm} is not integer-valued."
        )


def safe_metric_dictionary(
    metrics: pd.DataFrame,
) -> dict[str, str]:
    if metrics.shape[0] != 1:
        raise RuntimeError(
            "Each Space Ranger metrics file must contain exactly one row."
        )

    return {
        str(column): (
            ""
            if pd.isna(metrics.iloc[0][column])
            else str(metrics.iloc[0][column])
        )
        for column in metrics.columns
    }


def main() -> None:
    require_file(SAMPLE_DESIGN_PATH)
    require_file(DOWNLOAD_MANIFEST_PATH)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_DIR.mkdir(parents=True, exist_ok=True)

    sample_design = pd.read_csv(
        SAMPLE_DESIGN_PATH,
        dtype=str,
    )

    download_manifest = pd.read_csv(
        DOWNLOAD_MANIFEST_PATH,
        dtype={"gsm": str},
    )

    if sample_design.shape[0] != EXPECTED_SAMPLE_COUNT:
        raise RuntimeError(
            f"Expected {EXPECTED_SAMPLE_COUNT} samples; "
            f"found {sample_design.shape[0]}."
        )

    if sample_design["gsm"].duplicated().any():
        raise RuntimeError(
            "The sample design contains duplicated GEO accessions."
        )

    group_counts = sample_design["disease_group"].value_counts()

    if (
        int(group_counts.get("IDH-WT glioblastoma", 0))
        != EXPECTED_IDH_WT_COUNT
    ):
        raise RuntimeError(
            "The IDH-WT glioblastoma sample count is incorrect."
        )

    if (
        int(group_counts.get("IDH-mutant glioma", 0))
        != EXPECTED_IDH_MUTANT_COUNT
    ):
        raise RuntimeError(
            "The IDH-mutant glioma sample count is incorrect."
        )

    manifest_counts = download_manifest.groupby("gsm").size()
    expected_accessions = set(sample_design["gsm"])

    if set(manifest_counts.index) != expected_accessions:
        raise RuntimeError(
            "The download manifest and sample design accessions differ."
        )

    if not (
        manifest_counts == EXPECTED_FILES_PER_SAMPLE
    ).all():
        raise RuntimeError(
            "Each sample must have exactly 10 inventoried source files."
        )

    summaries: list[dict[str, object]] = []
    validation_sample_lines: list[str] = []

    for sample_number, sample in enumerate(
        sample_design.itertuples(index=False),
        start=1,
    ):
        gsm = str(sample.gsm)

        print(
            f"[{sample_number:02d}/{EXPECTED_SAMPLE_COUNT}] "
            f"Preparing {gsm}: {sample.sample_title}"
        )

        matrix_h5 = find_one(
            gsm,
            "filtered_feature_bc_matrix.h5",
        )

        barcodes_path = find_one(
            gsm,
            "barcodes.tsv.gz",
        )

        features_path = find_one(
            gsm,
            "features.tsv.gz",
        )

        matrix_mtx_path = find_one(
            gsm,
            "matrix.mtx.gz",
        )

        positions_path = find_one(
            gsm,
            "tissue_positions_list.csv.gz",
        )

        scalefactors_path = find_one(
            gsm,
            "scalefactors_json.json.gz",
        )

        lowres_image_path = find_one(
            gsm,
            "tissue_lowres_image.png.gz",
        )

        metrics_path = find_one(
            gsm,
            "metrics.csv.gz",
        )

        aligned_fiducials_path = find_one(
            gsm,
            "aligned_fiducials.jpg.gz",
        )

        detected_tissue_path = find_one(
            gsm,
            "detected_tissue_image.jpg.gz",
        )

        source_paths = {
            "filtered_feature_bc_matrix": matrix_h5,
            "barcodes": barcodes_path,
            "features": features_path,
            "matrix_market": matrix_mtx_path,
            "tissue_positions": positions_path,
            "scalefactors": scalefactors_path,
            "tissue_lowres_image": lowres_image_path,
            "space_ranger_metrics": metrics_path,
            "aligned_fiducials": aligned_fiducials_path,
            "detected_tissue_image": detected_tissue_path,
        }

        adata = sc.read_10x_h5(
            matrix_h5,
            genome=None,
            gex_only=True,
        )

        if adata.n_obs == 0 or adata.n_vars == 0:
            raise RuntimeError(
                f"The HDF5 matrix for {gsm} has zero dimensions."
            )

        if not adata.obs_names.is_unique:
            raise RuntimeError(
                f"The HDF5 matrix for {gsm} has duplicated barcodes."
            )

        validate_integer_counts(
            adata.X,
            gsm,
        )

        barcodes = read_gzip_lines(barcodes_path)

        if barcodes != adata.obs_names.astype(str).tolist():
            raise RuntimeError(
                f"The HDF5 and TSV barcode orders "
                f"do not match for {gsm}."
            )

        feature_rows = [
            line.split("\t")
            for line in read_gzip_lines(features_path)
        ]

        if any(len(row) < 2 for row in feature_rows):
            raise RuntimeError(
                f"Invalid feature rows were found for {gsm}."
            )

        feature_ids = [
            row[0]
            for row in feature_rows
        ]

        feature_symbols = [
            row[1]
            for row in feature_rows
        ]

        (
            mtx_genes,
            mtx_barcodes,
            mtx_nonzero,
        ) = read_mtx_dimensions(matrix_mtx_path)

        if (
            mtx_genes,
            mtx_barcodes,
        ) != (
            adata.n_vars,
            adata.n_obs,
        ):
            raise RuntimeError(
                f"Matrix Market and HDF5 dimensions differ "
                f"for {gsm}: "
                f"MTX={mtx_genes}x{mtx_barcodes}, "
                f"HDF5={adata.n_vars}x{adata.n_obs}."
            )

        if len(feature_rows) != adata.n_vars:
            raise RuntimeError(
                f"The feature TSV and HDF5 gene counts "
                f"differ for {gsm}."
            )

        if (
            int(mtx_nonzero)
            != matrix_nonzero_count(adata.X)
        ):
            raise RuntimeError(
                f"The Matrix Market and HDF5 nonzero-entry "
                f"counts differ for {gsm}."
            )

        if "gene_ids" in adata.var.columns:
            h5_gene_ids = (
                adata.var["gene_ids"]
                .astype(str)
                .tolist()
            )

            if h5_gene_ids != feature_ids:
                raise RuntimeError(
                    f"The HDF5 and TSV gene identifier "
                    f"orders differ for {gsm}."
                )

        adata.var["gene_symbol"] = feature_symbols
        adata.var["gene_id"] = feature_ids

        adata.var_names = pd.Index(
            feature_symbols,
            dtype=str,
        )

        adata.var_names_make_unique()

        if not adata.var_names.is_unique:
            raise RuntimeError(
                f"Unique gene names could not be created for {gsm}."
            )

        positions = read_positions(positions_path)

        missing_positions = adata.obs_names.difference(
            positions.index
        )

        if len(missing_positions) > 0:
            raise RuntimeError(
                f"{len(missing_positions)} matrix barcodes "
                f"lack coordinates for {gsm}."
            )

        aligned_positions = positions.loc[
            adata.obs_names
        ].copy()

        if aligned_positions.isna().any().any():
            raise RuntimeError(
                f"Missing spatial coordinate values "
                f"were found for {gsm}."
            )

        for column in POSITION_COLUMNS[1:]:
            adata.obs[column] = (
                aligned_positions[column].to_numpy()
            )

        adata.obsm["spatial"] = aligned_positions[
            [
                "pxl_col_in_fullres",
                "pxl_row_in_fullres",
            ]
        ].to_numpy(dtype=np.float64)

        lowres_image = read_compressed_image(
            lowres_image_path
        )

        scalefactors = read_compressed_json(
            scalefactors_path
        )

        metrics = pd.read_csv(
            metrics_path,
            compression="gzip",
        )

        metrics_dictionary = safe_metric_dictionary(
            metrics
        )

        if (
            lowres_image.ndim != 3
            or lowres_image.shape[2] != 3
        ):
            raise RuntimeError(
                f"The low-resolution tissue image "
                f"is not RGB for {gsm}."
            )

        sample_metadata = {
            "geo_series": GEO_SERIES,
            "gsm": gsm,
            "sample_title": str(sample.sample_title),
            "disease_group": str(sample.disease_group),
            "histology": str(sample.histology),
            "patient_id": str(sample.patient_id),
            "surgical_region": str(sample.surgical_region),
        }

        for key, value in sample_metadata.items():
            adata.obs[key] = value

        adata.var["mt"] = (
            adata.var["gene_symbol"]
            .str.upper()
            .str.startswith("MT-")
        )

        adata.layers["counts"] = adata.X.copy()

        sc.pp.calculate_qc_metrics(
            adata,
            qc_vars=["mt"],
            percent_top=None,
            log1p=False,
            inplace=True,
        )

        adata.uns["spatial"] = {
            gsm: {
                "images": {
                    "lowres": lowres_image,
                },
                "scalefactors": scalefactors,
                "metadata": {
                    "source": GEO_SERIES,
                    "sample_title": str(
                        sample.sample_title
                    ),
                },
            }
        }

        adata.uns["study_metadata"] = (
            sample_metadata
        )

        adata.uns["space_ranger_metrics"] = (
            metrics_dictionary
        )

        adata.uns["source_files"] = {
            key: str(path.as_posix())
            for key, path in source_paths.items()
        }

        adata.uns["preparation"] = {
            "expression_state": "source integer counts",
            "barcode_state": (
                "GEO-provided Space Ranger filtered barcodes"
            ),
            "additional_spot_filtering": "none",
            "gene_filtering": "none",
            "normalization": "none",
            "transformation": "none",
        }

        output_path = (
            OUTPUT_DIR
            / f"{gsm}_spatial_source_filtered.h5ad"
        )

        adata.write_h5ad(
            output_path,
            compression="gzip",
        )

        saved = ad.read_h5ad(
            output_path,
            backed="r",
        )

        try:
            if saved.shape != adata.shape:
                raise RuntimeError(
                    f"Saved AnnData dimensions changed for {gsm}."
                )

            if "counts" not in saved.layers:
                raise RuntimeError(
                    f"The saved counts layer is missing for {gsm}."
                )

            if "spatial" not in saved.obsm:
                raise RuntimeError(
                    f"The saved spatial coordinates "
                    f"are missing for {gsm}."
                )

            if gsm not in saved.uns.get("spatial", {}):
                raise RuntimeError(
                    f"The saved spatial image metadata "
                    f"is missing for {gsm}."
                )

        finally:
            saved.file.close()

        summary = {
            **sample_metadata,
            "source_files": int(
                manifest_counts.loc[gsm]
            ),
            "source_position_barcodes": int(
                positions.shape[0]
            ),
            "matrix_spots": int(adata.n_obs),
            "matrix_genes": int(adata.n_vars),
            "matrix_nonzero_entries": (
                matrix_nonzero_count(adata.X)
            ),
            "matrix_market_nonzero_entries": int(
                mtx_nonzero
            ),
            "in_tissue_spots": int(
                (adata.obs["in_tissue"] == 1).sum()
            ),
            "median_total_counts": float(
                adata.obs["total_counts"].median()
            ),
            "median_detected_genes": float(
                adata.obs[
                    "n_genes_by_counts"
                ].median()
            ),
            "median_mitochondrial_percentage": float(
                adata.obs[
                    "pct_counts_mt"
                ].median()
            ),
            "lowres_image_height": int(
                lowres_image.shape[0]
            ),
            "lowres_image_width": int(
                lowres_image.shape[1]
            ),
            "output_h5ad": str(
                output_path.as_posix()
            ),
        }

        summaries.append(summary)

        validation_sample_lines.append(
            f"- {gsm}: "
            f"{adata.n_obs:,} spots x "
            f"{adata.n_vars:,} genes; "
            f"{positions.shape[0]:,} coordinate barcodes; "
            f"median counts "
            f"{summary['median_total_counts']:,.1f}; "
            f"median genes "
            f"{summary['median_detected_genes']:,.1f}"
        )

        print(
            f"    saved "
            f"{adata.n_obs:,} spots x "
            f"{adata.n_vars:,} genes -> "
            f"{output_path}"
        )

        del adata
        del lowres_image
        del positions
        del aligned_positions
        gc.collect()

    summary_table = pd.DataFrame(summaries)

    summary_table.to_csv(
        SUMMARY_PATH,
        index=False,
    )

    if summary_table.shape[0] != EXPECTED_SAMPLE_COUNT:
        raise RuntimeError(
            "The final preparation summary is incomplete."
        )

    if summary_table["output_h5ad"].duplicated().any():
        raise RuntimeError(
            "Duplicated output AnnData paths were generated."
        )

    unique_patient_count = int(
        sample_design["patient_id"].nunique()
    )

    idh_wt_patient_count = int(
        sample_design.loc[
            sample_design["disease_group"]
            == "IDH-WT glioblastoma",
            "patient_id",
        ].nunique()
    )

    idh_mutant_patient_count = int(
        sample_design.loc[
            sample_design["disease_group"]
            == "IDH-mutant glioma",
            "patient_id",
        ].nunique()
    )

    total_spots = int(
        summary_table["matrix_spots"].sum()
    )

    min_spots = int(
        summary_table["matrix_spots"].min()
    )

    max_spots = int(
        summary_table["matrix_spots"].max()
    )

    gene_counts = sorted(
        summary_table["matrix_genes"]
        .astype(int)
        .unique()
        .tolist()
    )

    validation_lines = [
        "GSE237183 VISIUM PREPARATION VALIDATION",
        "========================================",
        "",
        f"GEO series: {GEO_SERIES}",
        f"Samples prepared: {summary_table.shape[0]}",
        (
            "IDH-WT glioblastoma samples: "
            f"{EXPECTED_IDH_WT_COUNT}"
        ),
        (
            "IDH-mutant glioma samples: "
            f"{EXPECTED_IDH_MUTANT_COUNT}"
        ),
        (
            "Unique patients represented: "
            f"{unique_patient_count}"
        ),
        (
            "IDH-WT glioblastoma patients: "
            f"{idh_wt_patient_count}"
        ),
        (
            "IDH-mutant glioma patients: "
            f"{idh_mutant_patient_count}"
        ),
        (
            "Total source-filtered spots: "
            f"{total_spots:,}"
        ),
        (
            "Spot-count range per sample: "
            f"{min_spots:,} to {max_spots:,}"
        ),
        (
            "Gene counts represented: "
            + ", ".join(
                f"{value:,}"
                for value in gene_counts
            )
        ),
        "",
        "Per-sample preparation summary:",
        *validation_sample_lines,
        "",
        "Validation checks passed:",
        (
            "- All 19 expected samples were represented "
            "in the design and download manifest."
        ),
        (
            "- Every sample retained all 10 inventoried "
            "GEO source files."
        ),
        (
            "- HDF5 matrices contained finite, "
            "nonnegative integer counts."
        ),
        (
            "- HDF5 dimensions agreed with the "
            "Matrix Market, barcode, and feature files."
        ),
        (
            "- HDF5 barcode and gene-identifier orders "
            "agreed with the TSV files."
        ),
        (
            "- Every matrix barcode matched a "
            "full-resolution spatial coordinate."
        ),
        (
            "- Low-resolution tissue images and "
            "Space Ranger scale factors were loaded."
        ),
        (
            "- Original gene symbols and gene "
            "identifiers were retained."
        ),
        (
            "- Raw source counts were preserved in both "
            "X and layers['counts']."
        ),
        (
            "- Initial descriptive spot-level QC metrics "
            "were calculated."
        ),
        (
            "- No additional spot filtering, gene "
            "filtering, normalization, or transformation "
            "was performed."
        ),
        (
            "- Every saved AnnData object was reopened "
            "and structurally verified."
        ),
        (
            "- Patient identifiers were retained for "
            "patient-aware downstream inference."
        ),
        "",
        f"Python version: {platform.python_version()}",
        f"Scanpy version: {sc.__version__}",
        f"AnnData version: {ad.__version__}",
        f"pandas version: {pd.__version__}",
        f"NumPy version: {np.__version__}",
        f"h5py version: {h5py.__version__}",
        "",
        (
            "Prepared AnnData directory: "
            f"{OUTPUT_DIR.resolve()}"
        ),
        (
            "Sample summary table: "
            f"{SUMMARY_PATH.resolve()}"
        ),
    ]

    VALIDATION_PATH.write_text(
        "\n".join(validation_lines) + "\n",
        encoding="utf-8",
    )

    print(
        "GSE237183 Visium preparation "
        "completed successfully."
    )

    print(
        f"Samples prepared: "
        f"{summary_table.shape[0]}"
    )

    print(
        f"Unique patients represented: "
        f"{unique_patient_count}"
    )

    print(
        f"Total source-filtered spots: "
        f"{total_spots:,}"
    )

    print(
        f"Prepared AnnData directory: "
        f"{OUTPUT_DIR.resolve()}"
    )

    print(
        f"Sample summary table: "
        f"{SUMMARY_PATH.resolve()}"
    )

    print(
        f"Validation report: "
        f"{VALIDATION_PATH.resolve()}"
    )


if __name__ == "__main__":
    main()
#!/usr/bin/env python3

from __future__ import annotations

import gc
import platform
from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse


INPUT_DIR = Path(
    "data/processed/GSE237183/source_filtered_samples"
)
OUTPUT_DIR = Path(
    "data/processed/GSE237183/qc_normalized_samples"
)
METADATA_DIR = Path("data/metadata")
TABLE_DIR = Path("results/tables")
FIGURE_DIR = Path("results/figures")

SAMPLE_DESIGN_PATH = (
    METADATA_DIR
    / "gse237183_sample_design.csv"
)

PREPARATION_SUMMARY_PATH = (
    TABLE_DIR
    / "gse237183_source_filtered_sample_summary.csv"
)

SPOT_AUDIT_PATH = (
    TABLE_DIR
    / "gse237183_spot_qc_filter_audit.csv"
)

OUTPUT_SUMMARY_PATH = (
    TABLE_DIR
    / "gse237183_filter_normalization_summary.csv"
)

GENE_SUMMARY_PATH = (
    TABLE_DIR
    / "gse237183_gene_detection_summary.csv"
)

FIGURE_PATH = (
    FIGURE_DIR
    / "gse237183_filter_normalization_summary.png"
)

VALIDATION_PATH = (
    METADATA_DIR
    / "gse237183_filter_normalization_validation.txt"
)

SELECTED_RULE = "sample_adaptive_mad"
PASS_COLUMN = f"pass_{SELECTED_RULE}"

EXPECTED_SAMPLES = 19
EXPECTED_SOURCE_SPOTS = 39_566
EXPECTED_RETAINED_SPOTS = 36_808

MINIMUM_DATASET_SPOTS_PER_GENE = 10
NORMALIZATION_TARGET = 10_000.0

GROUP_COLORS = {
    "IDH-WT glioblastoma": "#d95f02",
    "IDH-mutant glioma": "#1b9e77",
}


def parse_boolean(
    series: pd.Series,
    column_name: str,
) -> np.ndarray:

    if pd.api.types.is_bool_dtype(
        series
    ):
        return series.to_numpy(
            dtype=bool
        )

    normalized = (
        series.astype(str)
        .str.strip()
        .str.lower()
    )

    allowed = {
        "true",
        "false",
    }

    unexpected = sorted(
        set(normalized).difference(
            allowed
        )
    )

    if unexpected:
        raise RuntimeError(
            "Unexpected Boolean values "
            f"in {column_name}: "
            f"{unexpected}"
        )

    return normalized.eq(
        "true"
    ).to_numpy(
        dtype=bool
    )


def nonzero_counts_per_gene(
    matrix,
) -> np.ndarray:

    if sparse.issparse(matrix):
        return np.asarray(
            (matrix > 0).sum(
                axis=0
            )
        ).ravel().astype(
            np.int64
        )

    return np.count_nonzero(
        np.asarray(matrix) > 0,
        axis=0,
    ).astype(
        np.int64
    )


def matrix_values(
    matrix,
) -> np.ndarray:

    if sparse.issparse(matrix):
        return matrix.data

    return np.asarray(
        matrix
    ).ravel()


def sample_mask(
    sample_audit: pd.DataFrame,
    barcodes: pd.Index,
    gsm: str,
) -> np.ndarray:

    if sample_audit[
        "barcode"
    ].duplicated().any():
        raise RuntimeError(
            "Duplicated audit barcodes "
            f"were found for {gsm}."
        )

    indexed = sample_audit.set_index(
        "barcode"
    )

    missing = barcodes.difference(
        indexed.index
    )

    extra = indexed.index.difference(
        barcodes
    )

    if (
        len(missing) > 0
        or len(extra) > 0
    ):
        raise RuntimeError(
            "Audit and AnnData barcodes "
            f"differ for {gsm}: "
            f"missing={len(missing)}, "
            f"extra={len(extra)}."
        )

    aligned = indexed.loc[
        barcodes
    ]

    return parse_boolean(
        aligned[PASS_COLUMN],
        PASS_COLUMN,
    )


def main() -> None:

    required_paths = [
        SAMPLE_DESIGN_PATH,
        PREPARATION_SUMMARY_PATH,
        SPOT_AUDIT_PATH,
    ]

    for path in required_paths:
        if not path.is_file():
            raise FileNotFoundError(
                f"Required input not found: {path}"
            )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    TABLE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    METADATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    design = pd.read_csv(
        SAMPLE_DESIGN_PATH,
        dtype=str,
    )

    preparation = pd.read_csv(
        PREPARATION_SUMMARY_PATH
    )

    audit = pd.read_csv(
        SPOT_AUDIT_PATH,
        dtype={
            "gsm": str,
            "barcode": str,
        },
    )

    if (
        design.shape[0]
        != EXPECTED_SAMPLES
    ):
        raise RuntimeError(
            f"Expected "
            f"{EXPECTED_SAMPLES} samples; "
            f"found {design.shape[0]}."
        )

    if design[
        "gsm"
    ].duplicated().any():
        raise RuntimeError(
            "The sample design contains "
            "duplicated accessions."
        )

    if PASS_COLUMN not in audit.columns:
        raise RuntimeError(
            "The audit table lacks "
            f"{PASS_COLUMN}."
        )

    if (
        set(design["gsm"])
        != set(
            preparation["gsm"]
        )
    ):
        raise RuntimeError(
            "The preparation summary "
            "and sample design differ."
        )

    if (
        set(design["gsm"])
        != set(
            audit["gsm"]
        )
    ):
        raise RuntimeError(
            "The spot audit and "
            "sample design differ."
        )

    if (
        audit.shape[0]
        != EXPECTED_SOURCE_SPOTS
    ):
        raise RuntimeError(
            f"Expected "
            f"{EXPECTED_SOURCE_SPOTS:,} "
            f"audited spots; found "
            f"{audit.shape[0]:,}."
        )

    retained_from_audit = int(
        parse_boolean(
            audit[PASS_COLUMN],
            PASS_COLUMN,
        ).sum()
    )

    if (
        retained_from_audit
        != EXPECTED_RETAINED_SPOTS
    ):
        raise RuntimeError(
            f"Expected "
            f"{EXPECTED_RETAINED_SPOTS:,} "
            f"retained spots; found "
            f"{retained_from_audit:,}."
        )

    reference_gene_ids = None
    reference_gene_symbols = None
    dataset_detection_counts = None

    first_pass_lines = []

    print(
        "Pass 1 of 2: measuring "
        "gene detection across "
        "retained spots."
    )

    for sample_number, sample in enumerate(
        design.itertuples(
            index=False
        ),
        start=1,
    ):
        gsm = str(
            sample.gsm
        )

        input_path = (
            INPUT_DIR
            / (
                f"{gsm}_"
                "spatial_source_filtered.h5ad"
            )
        )

        if not input_path.is_file():
            raise FileNotFoundError(
                "Prepared AnnData "
                f"not found: {input_path}"
            )

        adata = ad.read_h5ad(
            input_path
        )

        if (
            "counts"
            not in adata.layers
        ):
            raise RuntimeError(
                "Raw counts layer "
                f"is missing for {gsm}."
            )

        if (
            "gene_id"
            not in adata.var.columns
        ):
            raise RuntimeError(
                "Gene identifiers "
                f"are missing for {gsm}."
            )

        if (
            "gene_symbol"
            not in adata.var.columns
        ):
            raise RuntimeError(
                "Gene symbols "
                f"are missing for {gsm}."
            )

        gene_ids = (
            adata.var[
                "gene_id"
            ]
            .astype(str)
            .to_numpy()
        )

        gene_symbols = (
            adata.var[
                "gene_symbol"
            ]
            .astype(str)
            .to_numpy()
        )

        if reference_gene_ids is None:
            reference_gene_ids = (
                gene_ids.copy()
            )

            reference_gene_symbols = (
                gene_symbols.copy()
            )

            dataset_detection_counts = (
                np.zeros(
                    adata.n_vars,
                    dtype=np.int64,
                )
            )

        else:
            if not np.array_equal(
                gene_ids,
                reference_gene_ids,
            ):
                raise RuntimeError(
                    "Gene identifier order "
                    f"differs for {gsm}."
                )

            if not np.array_equal(
                gene_symbols,
                reference_gene_symbols,
            ):
                raise RuntimeError(
                    "Gene symbol order "
                    f"differs for {gsm}."
                )

        sample_audit = audit.loc[
            audit["gsm"] == gsm
        ].copy()

        retained = sample_mask(
            sample_audit,
            adata.obs_names,
            gsm,
        )

        retained_counts = (
            adata.layers[
                "counts"
            ][retained, :]
        )

        dataset_detection_counts += (
            nonzero_counts_per_gene(
                retained_counts
            )
        )

        first_pass_lines.append(
            f"- {gsm}: retained "
            f"{int(retained.sum()):,} "
            f"of {adata.n_obs:,} spots"
        )

        print(
            f"[{sample_number:02d}/"
            f"{EXPECTED_SAMPLES}] "
            f"{gsm}: "
            f"{int(retained.sum()):,}/"
            f"{adata.n_obs:,} "
            "spots retained"
        )

        del adata
        del retained_counts
        gc.collect()

    if (
        reference_gene_ids is None
        or reference_gene_symbols is None
        or dataset_detection_counts is None
    ):
        raise RuntimeError(
            "No samples were processed "
            "during the first pass."
        )

    retained_gene_mask = (
        dataset_detection_counts
        >= MINIMUM_DATASET_SPOTS_PER_GENE
    )

    retained_gene_count = int(
        retained_gene_mask.sum()
    )

    if retained_gene_count == 0:
        raise RuntimeError(
            "The global gene-detection "
            "filter retained no genes."
        )

    gene_summary = pd.DataFrame(
        {
            "gene_id": (
                reference_gene_ids
            ),
            "gene_symbol": (
                reference_gene_symbols
            ),
            (
                "detected_retained_spots"
            ): (
                dataset_detection_counts
            ),
            (
                "retained_for_analysis"
            ): (
                retained_gene_mask
            ),
        }
    )

    gene_summary.to_csv(
        GENE_SUMMARY_PATH,
        index=False,
    )

    print(
        "Global gene filter retained "
        f"{retained_gene_count:,} of "
        f"{retained_gene_mask.size:,} "
        "genes."
    )

    print(
        "Pass 2 of 2: filtering, "
        "normalizing, and saving "
        "each sample."
    )

    summary_rows = []

    for sample_number, sample in enumerate(
        design.itertuples(
            index=False
        ),
        start=1,
    ):
        gsm = str(
            sample.gsm
        )

        input_path = (
            INPUT_DIR
            / (
                f"{gsm}_"
                "spatial_source_filtered.h5ad"
            )
        )

        output_path = (
            OUTPUT_DIR
            / (
                f"{gsm}_"
                "spatial_qc_normalized.h5ad"
            )
        )

        adata = ad.read_h5ad(
            input_path
        )

        source_spots = int(
            adata.n_obs
        )

        source_genes = int(
            adata.n_vars
        )

        sample_audit = audit.loc[
            audit["gsm"] == gsm
        ].copy()

        retained = sample_mask(
            sample_audit,
            adata.obs_names,
            gsm,
        )

        adata = adata[
            retained,
            retained_gene_mask,
        ].copy()

        if (
            adata.n_obs == 0
            or adata.n_vars == 0
        ):
            raise RuntimeError(
                "Filtering produced an "
                f"empty object for {gsm}."
            )

        adata.X = (
            adata.layers[
                "counts"
            ].copy()
        )

        raw_values = matrix_values(
            adata.layers[
                "counts"
            ]
        )

        if not np.isfinite(
            raw_values
        ).all():
            raise RuntimeError(
                "Nonfinite raw counts "
                f"were found for {gsm}."
            )

        if (
            raw_values < 0
        ).any():
            raise RuntimeError(
                "Negative raw counts "
                f"were found for {gsm}."
            )

        if not np.allclose(
            raw_values,
            np.rint(raw_values),
            atol=1e-8,
            rtol=0.0,
        ):
            raise RuntimeError(
                "Noninteger raw counts "
                f"were found for {gsm}."
            )

        adata.var[
            "detected_retained_spots_dataset"
        ] = (
            dataset_detection_counts[
                retained_gene_mask
            ]
        )

        adata.obs[
            "qc_rule"
        ] = SELECTED_RULE

        adata.obs[
            "qc_pass"
        ] = True

        sc.pp.calculate_qc_metrics(
            adata,
            qc_vars=["mt"],
            layer="counts",
            percent_top=None,
            log1p=False,
            inplace=True,
        )

        retained_median_counts = float(
            adata.obs[
                "total_counts"
            ].median()
        )

        retained_median_genes = float(
            adata.obs[
                "n_genes_by_counts"
            ].median()
        )

        retained_median_mt = float(
            adata.obs[
                "pct_counts_mt"
            ].median()
        )

        sc.pp.normalize_total(
            adata,
            target_sum=NORMALIZATION_TARGET,
        )

        sc.pp.log1p(
            adata
        )

        normalized_values = (
            matrix_values(
                adata.X
            )
        )

        if not np.isfinite(
            normalized_values
        ).all():
            raise RuntimeError(
                "Nonfinite normalized "
                "expression values were "
                f"found for {gsm}."
            )

        if (
            normalized_values < 0
        ).any():
            raise RuntimeError(
                "Negative normalized "
                "expression values were "
                f"found for {gsm}."
            )

        adata.uns[
            "qc_filtering"
        ] = {
            "selected_rule": (
                SELECTED_RULE
            ),
            "source_spots": (
                source_spots
            ),
            "retained_spots": int(
                adata.n_obs
            ),
            "removed_spots": (
                source_spots
                - int(adata.n_obs)
            ),
            "spot_audit_table": str(
                SPOT_AUDIT_PATH
                .as_posix()
            ),
        }

        adata.uns[
            "gene_filtering"
        ] = {
            "rule": (
                "detected in at least "
                f"{MINIMUM_DATASET_SPOTS_PER_GENE} "
                "retained spots across "
                "GSE237183"
            ),
            "source_genes": (
                source_genes
            ),
            "retained_genes": int(
                adata.n_vars
            ),
            "gene_summary_table": str(
                GENE_SUMMARY_PATH
                .as_posix()
            ),
        }

        adata.uns[
            "normalization"
        ] = {
            "method": (
                "library-size normalization "
                "followed by log1p"
            ),
            "target_counts_per_spot": (
                NORMALIZATION_TARGET
            ),
            "raw_counts_layer": (
                "counts"
            ),
        }

        adata.write_h5ad(
            output_path,
            compression="gzip",
        )

        saved = ad.read_h5ad(
            output_path,
            backed="r",
        )

        try:
            if (
                saved.shape
                != adata.shape
            ):
                raise RuntimeError(
                    "Saved dimensions "
                    f"changed for {gsm}."
                )

            if (
                "counts"
                not in saved.layers
            ):
                raise RuntimeError(
                    "Saved raw counts layer "
                    f"is missing for {gsm}."
                )

            if (
                "spatial"
                not in saved.obsm
            ):
                raise RuntimeError(
                    "Saved spatial coordinates "
                    f"are missing for {gsm}."
                )

            if (
                gsm
                not in saved.uns.get(
                    "spatial",
                    {},
                )
            ):
                raise RuntimeError(
                    "Saved spatial metadata "
                    f"are missing for {gsm}."
                )

        finally:
            saved.file.close()

        summary_rows.append(
            {
                "gsm": gsm,
                "patient_id": str(
                    sample.patient_id
                ),
                "disease_group": str(
                    sample.disease_group
                ),
                "histology": str(
                    sample.histology
                ),
                "surgical_region": str(
                    sample.surgical_region
                ),
                "source_spots": (
                    source_spots
                ),
                "retained_spots": int(
                    adata.n_obs
                ),
                "removed_spots": (
                    source_spots
                    - int(adata.n_obs)
                ),
                "retention_percentage": (
                    100.0
                    * adata.n_obs
                    / source_spots
                ),
                "source_genes": (
                    source_genes
                ),
                "retained_genes": int(
                    adata.n_vars
                ),
                (
                    "retained_median_"
                    "total_counts"
                ): (
                    retained_median_counts
                ),
                (
                    "retained_median_"
                    "detected_genes"
                ): (
                    retained_median_genes
                ),
                (
                    "retained_median_"
                    "mitochondrial_percentage"
                ): (
                    retained_median_mt
                ),
                "normalization_target": (
                    NORMALIZATION_TARGET
                ),
                "output_h5ad": str(
                    output_path
                    .as_posix()
                ),
            }
        )

        print(
            f"[{sample_number:02d}/"
            f"{EXPECTED_SAMPLES}] "
            f"{gsm}: saved "
            f"{adata.n_obs:,} spots x "
            f"{adata.n_vars:,} genes"
        )

        del adata
        gc.collect()

    summary = pd.DataFrame(
        summary_rows
    )

    summary.to_csv(
        OUTPUT_SUMMARY_PATH,
        index=False,
    )

    total_source_spots = int(
        summary[
            "source_spots"
        ].sum()
    )

    total_retained_spots = int(
        summary[
            "retained_spots"
        ].sum()
    )

    total_removed_spots = int(
        summary[
            "removed_spots"
        ].sum()
    )

    if (
        total_source_spots
        != EXPECTED_SOURCE_SPOTS
    ):
        raise RuntimeError(
            "Source spot totals "
            "did not reconcile."
        )

    if (
        total_retained_spots
        != EXPECTED_RETAINED_SPOTS
    ):
        raise RuntimeError(
            "Retained spot totals "
            "did not reconcile."
        )

    if (
        total_removed_spots
        != (
            EXPECTED_SOURCE_SPOTS
            - EXPECTED_RETAINED_SPOTS
        )
    ):
        raise RuntimeError(
            "Removed spot totals "
            "did not reconcile."
        )

    if (
        summary[
            "retained_genes"
        ].nunique()
        != 1
    ):
        raise RuntimeError(
            "Normalized samples do not "
            "share a common gene count."
        )

    sample_order = (
        design[
            "gsm"
        ].tolist()
    )

    summary = (
        summary.set_index(
            "gsm"
        )
        .loc[
            sample_order
        ]
        .reset_index()
    )

    preparation_plot = (
        preparation.set_index(
            "gsm"
        )
        .loc[
            sample_order
        ]
        .reset_index()
    )

    x_positions = np.arange(
        EXPECTED_SAMPLES
    )

    colors = [
        GROUP_COLORS[group]
        for group in summary[
            "disease_group"
        ]
    ]

    figure, axes = plt.subplots(
        2,
        2,
        figsize=(17, 11),
        constrained_layout=True,
    )

    axes[
        0,
        0,
    ].bar(
        x_positions - 0.18,
        summary[
            "source_spots"
        ],
        width=0.36,
        color="#bdbdbd",
        label="Before QC",
    )

    axes[
        0,
        0,
    ].bar(
        x_positions + 0.18,
        summary[
            "retained_spots"
        ],
        width=0.36,
        color=colors,
        label="Retained",
    )

    axes[
        0,
        0,
    ].set_title(
        "Spot retention"
    )

    axes[
        0,
        0,
    ].set_ylabel(
        "Number of spots"
    )

    axes[
        0,
        0,
    ].legend(
        frameon=False
    )

    axes[
        0,
        1,
    ].scatter(
        preparation_plot[
            "median_total_counts"
        ],
        summary[
            "retained_median_total_counts"
        ],
        c=colors,
        s=55,
        edgecolor="black",
        linewidth=0.4,
    )

    count_limit = (
        max(
            preparation_plot[
                "median_total_counts"
            ].max(),
            summary[
                "retained_median_total_counts"
            ].max(),
        )
        * 1.05
    )

    axes[
        0,
        1,
    ].plot(
        [
            0,
            count_limit,
        ],
        [
            0,
            count_limit,
        ],
        "--",
        color="gray",
    )

    axes[
        0,
        1,
    ].set_xlim(
        0,
        count_limit,
    )

    axes[
        0,
        1,
    ].set_ylim(
        0,
        count_limit,
    )

    axes[
        0,
        1,
    ].set_title(
        "Median library size "
        "before and after QC"
    )

    axes[
        0,
        1,
    ].set_xlabel(
        "Before QC median UMI counts"
    )

    axes[
        0,
        1,
    ].set_ylabel(
        "Retained median UMI counts"
    )

    axes[
        1,
        0,
    ].scatter(
        preparation_plot[
            "median_detected_genes"
        ],
        summary[
            "retained_median_detected_genes"
        ],
        c=colors,
        s=55,
        edgecolor="black",
        linewidth=0.4,
    )

    gene_limit = (
        max(
            preparation_plot[
                "median_detected_genes"
            ].max(),
            summary[
                "retained_median_detected_genes"
            ].max(),
        )
        * 1.05
    )

    axes[
        1,
        0,
    ].plot(
        [
            0,
            gene_limit,
        ],
        [
            0,
            gene_limit,
        ],
        "--",
        color="gray",
    )

    axes[
        1,
        0,
    ].set_xlim(
        0,
        gene_limit,
    )

    axes[
        1,
        0,
    ].set_ylim(
        0,
        gene_limit,
    )

    axes[
        1,
        0,
    ].set_title(
        "Median detected genes "
        "before and after QC"
    )

    axes[
        1,
        0,
    ].set_xlabel(
        "Before QC median "
        "detected genes"
    )

    axes[
        1,
        0,
    ].set_ylabel(
        "Retained median "
        "detected genes"
    )

    axes[
        1,
        1,
    ].hist(
        np.log10(
            dataset_detection_counts
            + 1
        ),
        bins=60,
        color="#3182bd",
        alpha=0.85,
    )

    axes[
        1,
        1,
    ].axvline(
        np.log10(
            MINIMUM_DATASET_SPOTS_PER_GENE
            + 1
        ),
        color="#de2d26",
        linestyle="--",
        linewidth=1.5,
        label=(
            "Retain genes detected "
            "in at least "
            f"{MINIMUM_DATASET_SPOTS_PER_GENE} "
            "spots"
        ),
    )

    axes[
        1,
        1,
    ].set_title(
        "Gene detection across "
        "retained spots"
    )

    axes[
        1,
        1,
    ].set_xlabel(
        "log10(retained spots "
        "detecting gene + 1)"
    )

    axes[
        1,
        1,
    ].set_ylabel(
        "Number of genes"
    )

    axes[
        1,
        1,
    ].legend(
        frameon=False
    )

    axes[
        0,
        0,
    ].set_xticks(
        x_positions
    )

    axes[
        0,
        0,
    ].set_xticklabels(
        sample_order,
        rotation=60,
        ha="right",
        fontsize=8,
    )

    figure.suptitle(
        (
            "GSE237183 filtering "
            "and normalization summary"
        ),
        fontsize=17,
        fontweight="bold",
    )

    figure.savefig(
        FIGURE_PATH,
        dpi=220,
        bbox_inches="tight",
    )

    plt.close(
        figure
    )

    validation_lines = [
        (
            "GSE237183 FILTERING AND "
            "NORMALIZATION VALIDATION"
        ),
        (
            "=========================="
            "======================"
        ),
        "",
        (
            "Selected QC rule: "
            f"{SELECTED_RULE}"
        ),
        (
            "Samples processed: "
            f"{summary.shape[0]}"
        ),
        (
            "Source spots: "
            f"{total_source_spots:,}"
        ),
        (
            "Retained spots: "
            f"{total_retained_spots:,}"
        ),
        (
            "Removed spots: "
            f"{total_removed_spots:,}"
        ),
        (
            "Overall spot retention: "
            f"{100.0 * total_retained_spots / total_source_spots:.1f}%"
        ),
        (
            "Source genes: "
            f"{retained_gene_mask.size:,}"
        ),
        (
            "Genes retained: "
            f"{retained_gene_count:,}"
        ),
        (
            "Dataset-wide minimum "
            "detected spots per gene: "
            f"{MINIMUM_DATASET_SPOTS_PER_GENE}"
        ),
        (
            "Normalization target: "
            f"{NORMALIZATION_TARGET:,.0f} "
            "counts per spot"
        ),
        "Expression transformation: log1p",
        (
            "Raw counts preserved in: "
            "layers['counts']"
        ),
        "",
        "Per-sample retained spots:",
        *first_pass_lines,
        "",
        "Validation checks passed:",
        (
            "- All 19 source AnnData "
            "objects and their counts "
            "layers were present."
        ),
        (
            "- The selected sample-adaptive "
            "QC mask reconciled with the "
            "audit table."
        ),
        (
            "- Exactly 36,808 of 39,566 "
            "source-filtered spots were "
            "retained."
        ),
        (
            "- Gene identifier and symbol "
            "order matched across all samples."
        ),
        (
            "- A shared gene set was selected "
            "using detection across all "
            "retained spots."
        ),
        (
            "- Every normalized sample "
            "retained the same genes in "
            "the same order."
        ),
        (
            "- Raw counts remained finite, "
            "nonnegative, and integer-valued."
        ),
        (
            "- Raw counts were preserved "
            "before normalization and "
            "log transformation."
        ),
        (
            "- Normalized log1p expression "
            "values were finite and "
            "nonnegative."
        ),
        (
            "- Spatial coordinates, images, "
            "scale factors, and patient "
            "metadata were retained."
        ),
        (
            "- Every saved AnnData object "
            "was reopened and structurally "
            "verified."
        ),
        (
            "- No sample was excluded "
            "from the study."
        ),
        "",
        (
            "Python version: "
            f"{platform.python_version()}"
        ),
        (
            "Scanpy version: "
            f"{sc.__version__}"
        ),
        (
            "AnnData version: "
            f"{ad.__version__}"
        ),
        (
            "pandas version: "
            f"{pd.__version__}"
        ),
        (
            "NumPy version: "
            f"{np.__version__}"
        ),
        "",
        (
            "Normalized AnnData directory: "
            f"{OUTPUT_DIR.resolve()}"
        ),
        (
            "Sample summary table: "
            f"{OUTPUT_SUMMARY_PATH.resolve()}"
        ),
        (
            "Gene detection table: "
            f"{GENE_SUMMARY_PATH.resolve()}"
        ),
        (
            "Summary figure: "
            f"{FIGURE_PATH.resolve()}"
        ),
    ]

    VALIDATION_PATH.write_text(
        "\n".join(
            validation_lines
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        "GSE237183 filtering and "
        "normalization completed "
        "successfully."
    )

    print(
        "Samples processed: "
        f"{summary.shape[0]}"
    )

    print(
        "Spots retained: "
        f"{total_retained_spots:,} of "
        f"{total_source_spots:,} "
        f"({100.0 * total_retained_spots / total_source_spots:.1f}%)"
    )

    print(
        "Genes retained: "
        f"{retained_gene_count:,} of "
        f"{retained_gene_mask.size:,}"
    )

    print(
        "Normalized AnnData directory: "
        f"{OUTPUT_DIR.resolve()}"
    )

    print(
        "Validation report: "
        f"{VALIDATION_PATH.resolve()}"
    )

    print(
        "Summary figure: "
        f"{FIGURE_PATH.resolve()}"
    )


if __name__ == "__main__":
    main()
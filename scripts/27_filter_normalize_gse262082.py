#!/usr/bin/env python3
"""
Filter, reconcile gene symbols, normalize, and identify
highly variable genes for GSE262082.

Selected QC rule:
    total counts >= 2,000
    detected genes >= 1,000
    mitochondrial percentage <= 15

Raw counts are retained in layers["counts"].
The normalized expression matrix in X is normalized to
10,000 counts per spot and log1p transformed.
"""

from __future__ import annotations

import copy
from pathlib import Path

import anndata as ad
import h5py
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse


# -----------------------------------------------------------------------------
# 1. Paths and analysis settings
# -----------------------------------------------------------------------------

PROJECT_ROOT = Path.cwd()
ACCESSION = "GSE262082"

PROCESSED_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / ACCESSION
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

METADATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "metadata"
)

for directory in (
    PROCESSED_DIR,
    TABLE_DIR,
    FIGURE_DIR,
    METADATA_DIR,
):
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

RAW_H5AD = (
    PROCESSED_DIR
    / "gse262082_spatial_raw.h5ad"
)

SOURCE_10X_H5 = (
    PROCESSED_DIR
    / "filtered_feature_bc_matrix.h5"
)

QC_AUDIT_FILE = (
    TABLE_DIR
    / "gse262082_spot_qc_filter_audit.csv"
)

THRESHOLD_FILE = (
    TABLE_DIR
    / "gse262082_qc_threshold_candidates.csv"
)

OUTPUT_H5AD = (
    PROCESSED_DIR
    / "gse262082_spatial_qc_normalized.h5ad"
)

COLLAPSE_MAP_FILE = (
    TABLE_DIR
    / "gse262082_gene_symbol_collapse_map.csv"
)

HVG_FILE = (
    TABLE_DIR
    / "gse262082_highly_variable_genes.csv"
)

SUMMARY_FILE = (
    TABLE_DIR
    / "gse262082_qc_normalization_summary.csv"
)

FIGURE_FILE = (
    FIGURE_DIR
    / "gse262082_filter_normalization_summary.png"
)

VALIDATION_FILE = (
    METADATA_DIR
    / "gse262082_filter_normalization_validation.txt"
)

SELECTED_RULE_ID = "balanced_fixed"

SELECTED_PASS_COLUMN = (
    f"pass_{SELECTED_RULE_ID}"
)

MIN_SPOTS_PER_GENE = 3
NORMALIZATION_TARGET = 10_000.0
REQUESTED_HVG_COUNT = 3_000


# -----------------------------------------------------------------------------
# 2. Helper functions
# -----------------------------------------------------------------------------

def decode_h5_strings(
    values: np.ndarray,
) -> np.ndarray:
    """
    Decode a 10x HDF5 byte-string array.
    """

    return np.asarray(
        [
            (
                value.decode("utf-8")
                if isinstance(value, bytes)
                else str(value)
            )
            for value in values
        ],
        dtype=object,
    )


def parse_boolean(
    values: pd.Series,
) -> pd.Series:
    """
    Read Boolean CSV values robustly.
    """

    if pd.api.types.is_bool_dtype(values):
        return values.astype(bool)

    normalized = (
        values
        .astype(str)
        .str.strip()
        .str.lower()
    )

    valid = normalized.isin(
        {"true", "false"}
    )

    if not valid.all():
        invalid_values = sorted(
            normalized.loc[~valid].unique()
        )

        raise ValueError(
            "Invalid Boolean values in QC audit: "
            f"{invalid_values}"
        )

    return normalized.eq("true")


def matrix_row_sums(
    matrix,
) -> np.ndarray:
    """
    Return row sums from sparse or dense matrices.
    """

    return np.asarray(
        matrix.sum(axis=1)
    ).ravel()


# -----------------------------------------------------------------------------
# 3. Read and verify inputs
# -----------------------------------------------------------------------------

required_inputs = [
    RAW_H5AD,
    SOURCE_10X_H5,
    QC_AUDIT_FILE,
    THRESHOLD_FILE,
]

missing_inputs = [
    str(path)
    for path in required_inputs
    if not path.exists()
]

if missing_inputs:
    raise FileNotFoundError(
        "Missing required inputs:\n- "
        + "\n- ".join(missing_inputs)
    )

raw_adata = ad.read_h5ad(
    RAW_H5AD
)

qc_audit = pd.read_csv(
    QC_AUDIT_FILE
)

thresholds = pd.read_csv(
    THRESHOLD_FILE
)

required_audit_columns = {
    "barcode",
    SELECTED_PASS_COLUMN,
}

missing_audit_columns = (
    required_audit_columns
    - set(qc_audit.columns)
)

if missing_audit_columns:
    raise ValueError(
        "QC audit is missing columns: "
        + ", ".join(
            sorted(missing_audit_columns)
        )
    )

if qc_audit["barcode"].duplicated().any():
    raise ValueError(
        "Duplicate barcodes were present "
        "in the QC audit table."
    )

selected_threshold = thresholds.loc[
    thresholds["rule_id"]
    == SELECTED_RULE_ID
]

if len(selected_threshold) != 1:
    raise ValueError(
        "Expected one threshold record for "
        f"{SELECTED_RULE_ID}; found "
        f"{len(selected_threshold)}."
    )

selected_threshold = (
    selected_threshold.iloc[0]
)

expected_thresholds = {
    "min_total_counts": 2000.0,
    "min_detected_genes": 1000.0,
    "max_pct_mito": 15.0,
}

for column, expected_value in (
    expected_thresholds.items()
):
    observed_value = float(
        selected_threshold[column]
    )

    if not np.isclose(
        observed_value,
        expected_value,
    ):
        raise ValueError(
            f"Unexpected {column} for the "
            "selected rule: "
            f"{observed_value}."
        )

qc_audit[SELECTED_PASS_COLUMN] = (
    parse_boolean(
        qc_audit[SELECTED_PASS_COLUMN]
    )
)

qc_audit = qc_audit.set_index(
    "barcode"
)

missing_audit_barcodes = (
    raw_adata.obs_names.difference(
        qc_audit.index
    )
)

if len(missing_audit_barcodes) > 0:
    raise ValueError(
        "The QC audit lacked "
        f"{len(missing_audit_barcodes)} "
        "expression barcodes."
    )

pass_mask = qc_audit.loc[
    raw_adata.obs_names,
    SELECTED_PASS_COLUMN,
].to_numpy(
    dtype=bool
)

spots_before_filtering = int(
    raw_adata.n_obs
)

spots_retained = int(
    pass_mask.sum()
)

spots_removed = int(
    (~pass_mask).sum()
)

if spots_retained == 0:
    raise ValueError(
        "The selected QC rule retained "
        "zero spots."
    )

filtered_adata = (
    raw_adata[pass_mask].copy()
)

filtered_adata.obs["qc_rule"] = (
    SELECTED_RULE_ID
)

filtered_adata.obs["qc_pass"] = True


# -----------------------------------------------------------------------------
# 4. Recover original gene symbols from 10x HDF5
# -----------------------------------------------------------------------------

with h5py.File(
    SOURCE_10X_H5,
    "r",
) as h5_handle:

    features = (
        h5_handle["matrix"]["features"]
    )

    all_gene_symbols = (
        decode_h5_strings(
            features["name"][:]
        )
    )

    all_gene_ids = (
        decode_h5_strings(
            features["id"][:]
        )
    )

    if "feature_type" in features:
        all_feature_types = (
            decode_h5_strings(
                features["feature_type"][:]
            )
        )
    else:
        all_feature_types = np.repeat(
            "Gene Expression",
            len(all_gene_symbols),
        )

if len(all_gene_symbols) != raw_adata.n_vars:

    gene_expression_mask = (
        all_feature_types
        == "Gene Expression"
    )

    all_gene_symbols = (
        all_gene_symbols[
            gene_expression_mask
        ]
    )

    all_gene_ids = (
        all_gene_ids[
            gene_expression_mask
        ]
    )

    all_feature_types = (
        all_feature_types[
            gene_expression_mask
        ]
    )

if len(all_gene_symbols) != raw_adata.n_vars:
    raise ValueError(
        "The number of 10x gene features "
        "did not match the AnnData variables: "
        f"{len(all_gene_symbols):,} versus "
        f"{raw_adata.n_vars:,}."
    )

if "gene_ids" in raw_adata.var.columns:

    adata_gene_ids = (
        raw_adata.var["gene_ids"]
        .astype(str)
        .to_numpy()
    )

    if not np.array_equal(
        adata_gene_ids,
        all_gene_ids.astype(str),
    ):
        raise ValueError(
            "10x HDF5 gene identifiers were "
            "not aligned with AnnData variables."
        )

empty_symbol_mask = (
    pd.Series(all_gene_symbols)
    .str.strip()
    .eq("")
    .to_numpy()
)

all_gene_symbols = (
    all_gene_symbols.astype(object)
)

all_gene_symbols[
    empty_symbol_mask
] = all_gene_ids[
    empty_symbol_mask
]

collapse_map = pd.DataFrame(
    {
        "source_feature_position": (
            np.arange(
                raw_adata.n_vars,
                dtype=int,
            )
        ),
        "source_var_name": (
            raw_adata.var_names.astype(str)
        ),
        "original_gene_symbol": (
            all_gene_symbols.astype(str)
        ),
        "gene_id": (
            all_gene_ids.astype(str)
        ),
        "feature_type": (
            all_feature_types.astype(str)
        ),
    }
)

collapse_map[
    "symbol_feature_count"
] = collapse_map.groupby(
    "original_gene_symbol",
    sort=False,
)["gene_id"].transform(
    "size"
)

collapse_map[
    "symbol_was_duplicated"
] = (
    collapse_map[
        "symbol_feature_count"
    ]
    > 1
)

collapse_map[
    "collapsed_gene_symbol"
] = collapse_map[
    "original_gene_symbol"
]

collapse_map.to_csv(
    COLLAPSE_MAP_FILE,
    index=False,
)


# -----------------------------------------------------------------------------
# 5. Sum features sharing the same gene symbol
# -----------------------------------------------------------------------------

symbol_codes, unique_symbols = (
    pd.factorize(
        collapse_map[
            "original_gene_symbol"
        ],
        sort=False,
    )
)

number_source_features = len(
    symbol_codes
)

number_unique_symbols = len(
    unique_symbols
)

aggregation_matrix = (
    sparse.csr_matrix(
        (
            np.ones(
                number_source_features,
                dtype=np.float32,
            ),
            (
                np.arange(
                    number_source_features
                ),
                symbol_codes,
            ),
        ),
        shape=(
            number_source_features,
            number_unique_symbols,
        ),
    )
)

source_counts = filtered_adata.X

if not sparse.issparse(source_counts):
    source_counts = (
        sparse.csr_matrix(
            source_counts
        )
    )
else:
    source_counts = (
        source_counts.tocsr()
    )

collapsed_counts = (
    source_counts
    @ aggregation_matrix
).tocsr()

grouped_features = (
    collapse_map.groupby(
        "original_gene_symbol",
        sort=False,
    )
)

collapsed_var = pd.DataFrame(
    {
        "n_source_features": (
            grouped_features
            .size()
            .to_numpy(dtype=int)
        ),
        "gene_ids": (
            grouped_features["gene_id"]
            .agg(
                lambda values: ";".join(
                    pd.unique(
                        values.astype(str)
                    )
                )
            )
            .to_numpy()
        ),
        "feature_types": (
            grouped_features["feature_type"]
            .agg(
                lambda values: ";".join(
                    pd.unique(
                        values.astype(str)
                    )
                )
            )
            .to_numpy()
        ),
    },
    index=pd.Index(
        unique_symbols.astype(str),
        name="gene_symbol",
    ),
)

collapsed_adata = ad.AnnData(
    X=collapsed_counts,
    obs=filtered_adata.obs.copy(),
    var=collapsed_var,
)

for key, value in (
    filtered_adata.obsm.items()
):
    collapsed_adata.obsm[key] = (
        value.copy()
    )

collapsed_adata.uns = (
    copy.deepcopy(
        filtered_adata.uns
    )
)

if not collapsed_adata.var_names.is_unique:
    raise ValueError(
        "Gene symbols remained duplicated "
        "after collapsing features."
    )


# -----------------------------------------------------------------------------
# 6. Remove genes detected in fewer than 3 spots
# -----------------------------------------------------------------------------

detected_spots_per_gene = np.asarray(
    (
        collapsed_adata.X > 0
    ).sum(axis=0)
).ravel()

collapsed_adata.var[
    "n_spots_by_counts"
] = detected_spots_per_gene

gene_keep_mask = (
    detected_spots_per_gene
    >= MIN_SPOTS_PER_GENE
)

genes_before_detection_filter = int(
    collapsed_adata.n_vars
)

genes_removed_by_detection_filter = int(
    (~gene_keep_mask).sum()
)

collapsed_adata = (
    collapsed_adata[
        :,
        gene_keep_mask,
    ].copy()
)

genes_after_detection_filter = int(
    collapsed_adata.n_vars
)

if genes_after_detection_filter == 0:
    raise ValueError(
        "No genes remained after the "
        "detection-frequency filter."
    )


# -----------------------------------------------------------------------------
# 7. Preserve counts, normalize and identify HVGs
# -----------------------------------------------------------------------------

collapsed_adata.layers["counts"] = (
    collapsed_adata.X.copy()
)

raw_library_sizes = matrix_row_sums(
    collapsed_adata.layers["counts"]
)

sc.pp.normalize_total(
    collapsed_adata,
    target_sum=NORMALIZATION_TARGET,
)

sc.pp.log1p(
    collapsed_adata
)

number_hvgs_requested = min(
    REQUESTED_HVG_COUNT,
    collapsed_adata.n_vars,
)

sc.pp.highly_variable_genes(
    collapsed_adata,
    flavor="seurat",
    n_top_genes=number_hvgs_requested,
    inplace=True,
)

number_hvgs_selected = int(
    collapsed_adata.var[
        "highly_variable"
    ].sum()
)

collapsed_adata.uns[
    "qc_filtering"
] = {
    "selected_rule": (
        SELECTED_RULE_ID
    ),
    "min_total_counts": float(
        selected_threshold[
            "min_total_counts"
        ]
    ),
    "min_detected_genes": float(
        selected_threshold[
            "min_detected_genes"
        ]
    ),
    "max_pct_mito": float(
        selected_threshold[
            "max_pct_mito"
        ]
    ),
    "spots_before_filtering": (
        spots_before_filtering
    ),
    "spots_retained": (
        spots_retained
    ),
    "spots_removed": (
        spots_removed
    ),
}

collapsed_adata.uns[
    "normalization"
] = {
    "method": (
        "library-size normalization "
        "followed by log1p"
    ),
    "target_sum": (
        NORMALIZATION_TARGET
    ),
    "raw_counts_layer": "counts",
    "minimum_spots_per_gene": (
        MIN_SPOTS_PER_GENE
    ),
    "hvg_flavor": "seurat",
    "hvg_count": (
        number_hvgs_selected
    ),
}


# -----------------------------------------------------------------------------
# 8. Save tables and AnnData object
# -----------------------------------------------------------------------------

hvg_columns = [
    column
    for column in [
        "highly_variable",
        "means",
        "dispersions",
        "dispersions_norm",
        "n_spots_by_counts",
        "n_source_features",
        "gene_ids",
    ]
    if column
    in collapsed_adata.var.columns
]

hvg_table = (
    collapsed_adata.var.loc[
        collapsed_adata.var[
            "highly_variable"
        ],
        hvg_columns,
    ].copy()
)

hvg_table.insert(
    0,
    "gene_symbol",
    hvg_table.index.astype(str),
)

hvg_table = (
    hvg_table.sort_values(
        "dispersions_norm",
        ascending=False,
    )
)

hvg_table.to_csv(
    HVG_FILE,
    index=False,
)

summary = pd.DataFrame(
    [
        {
            "metric": "spots_before_qc",
            "value": spots_before_filtering,
        },
        {
            "metric": "spots_retained",
            "value": spots_retained,
        },
        {
            "metric": "spots_removed",
            "value": spots_removed,
        },
        {
            "metric": (
                "spot_retention_percent"
            ),
            "value": (
                100.0
                * spots_retained
                / spots_before_filtering
            ),
        },
        {
            "metric": (
                "source_gene_features"
            ),
            "value": raw_adata.n_vars,
        },
        {
            "metric": (
                "unique_gene_symbols"
            ),
            "value": (
                number_unique_symbols
            ),
        },
        {
            "metric": (
                "features_collapsed_as_"
                "duplicate_symbols"
            ),
            "value": (
                number_source_features
                - number_unique_symbols
            ),
        },
        {
            "metric": (
                "genes_before_detection_filter"
            ),
            "value": (
                genes_before_detection_filter
            ),
        },
        {
            "metric": (
                "genes_removed_below_three_spots"
            ),
            "value": (
                genes_removed_by_detection_filter
            ),
        },
        {
            "metric": (
                "genes_after_detection_filter"
            ),
            "value": (
                genes_after_detection_filter
            ),
        },
        {
            "metric": (
                "highly_variable_genes"
            ),
            "value": (
                number_hvgs_selected
            ),
        },
        {
            "metric": (
                "normalization_target"
            ),
            "value": (
                NORMALIZATION_TARGET
            ),
        },
    ]
)

summary.to_csv(
    SUMMARY_FILE,
    index=False,
)

collapsed_adata.write_h5ad(
    OUTPUT_H5AD,
    compression="gzip",
)

saved_adata = ad.read_h5ad(
    OUTPUT_H5AD,
    backed="r",
)

saved_shape = (
    saved_adata.shape
)

saved_layers = list(
    saved_adata.layers.keys()
)

saved_adata.file.close()

if saved_shape != collapsed_adata.shape:
    raise RuntimeError(
        f"Saved shape {saved_shape} did not "
        "match the in-memory shape "
        f"{collapsed_adata.shape}."
    )

if "counts" not in saved_layers:
    raise RuntimeError(
        "The saved AnnData object lacked "
        "the raw counts layer."
    )


# -----------------------------------------------------------------------------
# 9. Summary figure
# -----------------------------------------------------------------------------

fig, axes = plt.subplots(
    2,
    2,
    figsize=(13, 10),
)

axes[0, 0].bar(
    [
        "Before QC",
        "Retained",
        "Removed",
    ],
    [
        spots_before_filtering,
        spots_retained,
        spots_removed,
    ],
    color=[
        "#969696",
        "#2C7FB8",
        "#D7301F",
    ],
)

axes[0, 0].set_title(
    "Spot retention"
)

axes[0, 0].set_ylabel(
    "Number of spots"
)

for index, value in enumerate(
    [
        spots_before_filtering,
        spots_retained,
        spots_removed,
    ]
):
    axes[0, 0].text(
        index,
        value,
        f"{value:,}",
        ha="center",
        va="bottom",
    )

axes[0, 1].hist(
    raw_adata.obs["total_counts"],
    bins=50,
    alpha=0.45,
    color="#969696",
    label="Before QC",
)

axes[0, 1].hist(
    filtered_adata.obs["total_counts"],
    bins=50,
    alpha=0.55,
    color="#2C7FB8",
    label="Retained",
)

axes[0, 1].axvline(
    2000,
    color="#D7301F",
    linestyle="--",
    label="QC cutoff",
)

axes[0, 1].set_title(
    "Total counts per spot"
)

axes[0, 1].set_xlabel(
    "UMI counts"
)

axes[0, 1].set_ylabel(
    "Number of spots"
)

axes[0, 1].legend(
    frameon=False
)

axes[1, 0].hist(
    raw_adata.obs[
        "n_genes_by_counts"
    ],
    bins=50,
    alpha=0.45,
    color="#969696",
    label="Before QC",
)

axes[1, 0].hist(
    filtered_adata.obs[
        "n_genes_by_counts"
    ],
    bins=50,
    alpha=0.55,
    color="#41AB5D",
    label="Retained",
)

axes[1, 0].axvline(
    1000,
    color="#D7301F",
    linestyle="--",
    label="QC cutoff",
)

axes[1, 0].set_title(
    "Detected genes per spot"
)

axes[1, 0].set_xlabel(
    "Detected genes"
)

axes[1, 0].set_ylabel(
    "Number of spots"
)

axes[1, 0].legend(
    frameon=False
)

non_hvg = (
    ~collapsed_adata.var[
        "highly_variable"
    ].to_numpy()
)

hvg = (
    collapsed_adata.var[
        "highly_variable"
    ].to_numpy()
)

axes[1, 1].scatter(
    collapsed_adata.var.loc[
        non_hvg,
        "means",
    ],
    collapsed_adata.var.loc[
        non_hvg,
        "dispersions_norm",
    ],
    s=5,
    alpha=0.25,
    color="#969696",
    label="Other genes",
)

axes[1, 1].scatter(
    collapsed_adata.var.loc[
        hvg,
        "means",
    ],
    collapsed_adata.var.loc[
        hvg,
        "dispersions_norm",
    ],
    s=7,
    alpha=0.55,
    color="#7A0177",
    label="Highly variable genes",
)

axes[1, 1].set_title(
    "Highly variable gene selection"
)

axes[1, 1].set_xlabel(
    "Mean log-normalized expression"
)

axes[1, 1].set_ylabel(
    "Normalized dispersion"
)

axes[1, 1].legend(
    frameon=False
)

fig.suptitle(
    "GSE262082 filtering and "
    "normalization summary",
    fontsize=15,
    fontweight="bold",
)

fig.tight_layout(
    rect=(0, 0, 1, 0.96)
)

fig.savefig(
    FIGURE_FILE,
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)


# -----------------------------------------------------------------------------
# 10. Validation report
# -----------------------------------------------------------------------------

if collapsed_adata.n_obs != spots_retained:
    raise RuntimeError(
        "Final spot count did not match "
        "the QC audit."
    )

if not collapsed_adata.var_names.is_unique:
    raise RuntimeError(
        "Final gene symbols were not unique."
    )

if (
    number_hvgs_selected
    != number_hvgs_requested
):
    raise RuntimeError(
        f"Expected {number_hvgs_requested} "
        "HVGs but selected "
        f"{number_hvgs_selected}."
    )

validation_lines = [
    (
        "GSE262082 FILTERING AND "
        "NORMALIZATION VALIDATION"
    ),
    (
        "================================"
        "================="
    ),
    "",
    (
        "Selected QC rule: "
        f"{SELECTED_RULE_ID}"
    ),
    "QC thresholds:",
    "- Minimum total counts: 2,000",
    "- Minimum detected genes: 1,000",
    (
        "- Maximum mitochondrial "
        "percentage: 15"
    ),
    "",
    (
        "Spots before filtering: "
        f"{spots_before_filtering:,}"
    ),
    (
        "Spots retained: "
        f"{spots_retained:,}"
    ),
    (
        "Spots removed: "
        f"{spots_removed:,}"
    ),
    (
        "Spot retention: "
        f"{100.0 * spots_retained / spots_before_filtering:.1f}%"
    ),
    "",
    (
        "Source gene features: "
        f"{raw_adata.n_vars:,}"
    ),
    (
        "Unique gene symbols after "
        "collapsing: "
        f"{number_unique_symbols:,}"
    ),
    (
        "Source features merged into "
        "duplicate-symbol groups: "
        f"{number_source_features - number_unique_symbols:,}"
    ),
    (
        "Genes removed because detected "
        "in fewer than 3 spots: "
        f"{genes_removed_by_detection_filter:,}"
    ),
    (
        "Genes retained: "
        f"{genes_after_detection_filter:,}"
    ),
    (
        "Highly variable genes selected: "
        f"{number_hvgs_selected:,}"
    ),
    "",
    (
        "Normalization target: "
        f"{NORMALIZATION_TARGET:,.0f} "
        "counts per spot"
    ),
    (
        "Expression transformation: "
        "log1p"
    ),
    (
        "Median retained raw library size: "
        f"{np.median(raw_library_sizes):,.1f}"
    ),
    (
        "Raw counts preserved in: "
        "layers['counts']"
    ),
    "",
    "Validation checks passed:",
    (
        "- Balanced QC thresholds matched "
        "the audited threshold table."
    ),
    (
        "- All raw expression barcodes were "
        "represented in the QC audit."
    ),
    (
        "- The retained spot count matched "
        "the balanced-rule audit."
    ),
    (
        "- Original gene symbols and Ensembl "
        "IDs were recovered from the 10x file."
    ),
    (
        "- Gene identifiers were aligned "
        "between HDF5 and AnnData."
    ),
    (
        "- Features sharing a gene symbol "
        "were summed reproducibly."
    ),
    (
        "- Final gene symbols were unique."
    ),
    (
        "- Genes detected in fewer than "
        "three spots were removed."
    ),
    (
        "- Raw counts were preserved "
        "before normalization."
    ),
    (
        "- Library-size normalization and "
        "log1p transformation were completed."
    ),
    (
        "- Highly variable genes were identified "
        "using the Seurat dispersion method."
    ),
    (
        "- The saved AnnData dimensions and "
        "counts layer were verified."
    ),
    "",
    (
        "Analysis-ready AnnData: "
        f"{OUTPUT_H5AD.resolve()}"
    ),
    (
        "Gene-symbol collapse map: "
        f"{COLLAPSE_MAP_FILE.resolve()}"
    ),
    (
        "Highly variable genes: "
        f"{HVG_FILE.resolve()}"
    ),
    (
        "Summary table: "
        f"{SUMMARY_FILE.resolve()}"
    ),
    (
        "Summary figure: "
        f"{FIGURE_FILE.resolve()}"
    ),
]

VALIDATION_FILE.write_text(
    "\n".join(validation_lines) + "\n",
    encoding="utf-8",
)


# -----------------------------------------------------------------------------
# 11. Console summary
# -----------------------------------------------------------------------------

print(
    "GSE262082 filtering and normalization "
    "completed successfully."
)

print(
    f"Spots retained: {spots_retained:,} "
    f"of {spots_before_filtering:,} "
    f"({100.0 * spots_retained / spots_before_filtering:.1f}%)"
)

print(
    "Source gene features: "
    f"{raw_adata.n_vars:,}"
)

print(
    "Unique symbols after collapsing: "
    f"{number_unique_symbols:,}"
)

print(
    "Genes retained after detection filter: "
    f"{genes_after_detection_filter:,}"
)

print(
    "Highly variable genes: "
    f"{number_hvgs_selected:,}"
)

print(
    "Analysis-ready AnnData: "
    f"{OUTPUT_H5AD.resolve()}"
)

print(
    "Validation report: "
    f"{VALIDATION_FILE.resolve()}"
)

print(
    "Summary figure: "
    f"{FIGURE_FILE.resolve()}"
)
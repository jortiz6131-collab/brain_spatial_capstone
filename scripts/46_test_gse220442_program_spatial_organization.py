#!/usr/bin/env python3

"""
Test spatial organization of developmental-program scores in GSE220442.

This script:
1. Reopens the developmental-program-scored AnnData from Script 45.
2. Builds a six-nearest-neighbor graph separately within every tissue section.
3. Calculates Moran's I for all 13 developmental programs.
4. Uses 499 within-section permutations per program.
5. Recalculates Moran's I after removing linear associations with:
      - author cortical-layer labels,
      - log1p total counts,
      - log1p detected genes,
      - mitochondrial percentage.
6. Pools Moran's I equally across the six tissue sections.
7. Quantifies program-score correlations with spot-level QC.
8. Saves complete sample-level and pooled spatial statistics.

No expression values, program scores, or AnnData files are overwritten.
"""

from __future__ import annotations

import platform
import textwrap
from importlib.metadata import version
from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.neighbors import NearestNeighbors


# ---------------------------------------------------------------------
# Paths and configuration
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_H5AD = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "GSE220442"
    / "gse220442_developmental_program_scores.h5ad"
)

COVERAGE_TABLE = (
    PROJECT_ROOT
    / "results"
    / "tables"
    / "gse220442_developmental_program_gene_coverage.csv"
)

TABLE_DIR = PROJECT_ROOT / "results" / "tables"
FIGURE_DIR = PROJECT_ROOT / "results" / "figures"
METADATA_DIR = PROJECT_ROOT / "data" / "metadata"

TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
METADATA_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_SPATIAL_TABLE = (
    TABLE_DIR
    / "gse220442_developmental_program_sample_spatial_statistics.csv"
)

POOLED_SPATIAL_TABLE = (
    TABLE_DIR
    / "gse220442_developmental_program_pooled_spatial_statistics.csv"
)

QC_CORRELATION_TABLE = (
    TABLE_DIR
    / "gse220442_developmental_program_qc_correlations.csv"
)

GRAPH_AUDIT_TABLE = (
    TABLE_DIR
    / "gse220442_spatial_neighbor_graph_audit.csv"
)

SUMMARY_FIGURE = (
    FIGURE_DIR
    / "gse220442_developmental_program_spatial_statistics.png"
)

VALIDATION_REPORT = (
    METADATA_DIR
    / "gse220442_developmental_program_spatial_validation.txt"
)

N_NEIGHBORS = 6
N_PERMUTATIONS = 499
RANDOM_SEED = 42


# ---------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------

def first_existing_column(
    frame: pd.DataFrame,
    candidates: list[str],
    description: str,
) -> str:
    """Return the first available column."""

    for column in candidates:
        if column in frame.columns:
            return column

    raise KeyError(
        f"Could not identify the {description} column. "
        f"Tried: {', '.join(candidates)}"
    )


def package_version(
    package_name: str,
) -> str:
    """Return the installed package version."""

    try:
        return version(package_name)
    except Exception:
        return "unknown"


def benjamini_hochberg(
    p_values: np.ndarray,
) -> np.ndarray:
    """Apply Benjamini-Hochberg correction."""

    p_values = np.asarray(
        p_values,
        dtype=float,
    )

    adjusted = np.full(
        p_values.shape,
        np.nan,
        dtype=float,
    )

    finite_mask = np.isfinite(
        p_values
    )

    finite_values = p_values[
        finite_mask
    ]

    if finite_values.size == 0:
        return adjusted

    order = np.argsort(
        finite_values
    )

    ordered = finite_values[
        order
    ]

    number_tests = len(
        ordered
    )

    ordered_adjusted = (
        ordered
        * number_tests
        / np.arange(
            1,
            number_tests + 1,
        )
    )

    ordered_adjusted = np.minimum.accumulate(
        ordered_adjusted[::-1]
    )[::-1]

    ordered_adjusted = np.clip(
        ordered_adjusted,
        0.0,
        1.0,
    )

    restored = np.empty_like(
        ordered_adjusted
    )

    restored[order] = (
        ordered_adjusted
    )

    adjusted[finite_mask] = (
        restored
    )

    return adjusted


def resolve_spatial_coordinates(
    adata: ad.AnnData,
) -> np.ndarray:
    """Find full-resolution or array coordinates."""

    if "spatial" in adata.obsm:
        coordinates = np.asarray(
            adata.obsm["spatial"],
            dtype=float,
        )

        if (
            coordinates.ndim == 2
            and coordinates.shape[0]
            == adata.n_obs
            and coordinates.shape[1] >= 2
            and np.isfinite(
                coordinates[:, :2]
            ).all()
        ):
            return coordinates[:, :2]

    coordinate_pairs = [
        (
            "pxl_col_in_fullres",
            "pxl_row_in_fullres",
        ),
        (
            "spatial_x",
            "spatial_y",
        ),
        (
            "image_col",
            "image_row",
        ),
        (
            "array_col",
            "array_row",
        ),
    ]

    for x_column, y_column in coordinate_pairs:
        if (
            x_column in adata.obs
            and y_column in adata.obs
        ):
            coordinates = (
                adata.obs[
                    [
                        x_column,
                        y_column,
                    ]
                ]
                .to_numpy(
                    dtype=float
                )
            )

            if np.isfinite(
                coordinates
            ).all():
                return coordinates

    raise RuntimeError(
        "Spatial coordinates could not be identified."
    )


def build_spatial_weights(
    coordinates: np.ndarray,
    requested_neighbors: int,
) -> tuple[sparse.csr_matrix, dict]:
    """
    Build a symmetric k-nearest-neighbor graph and row-standardize it.
    """

    coordinates = np.asarray(
        coordinates,
        dtype=float,
    )

    number_spots = coordinates.shape[0]

    if number_spots < 3:
        raise RuntimeError(
            "Too few spots to construct a spatial graph."
        )

    number_neighbors = min(
        requested_neighbors,
        number_spots - 1,
    )

    model = NearestNeighbors(
        n_neighbors=number_neighbors + 1,
        metric="euclidean",
        n_jobs=-1,
    )

    model.fit(
        coordinates
    )

    neighbor_indices = model.kneighbors(
        coordinates,
        return_distance=False,
    )[:, 1:]

    rows = np.repeat(
        np.arange(number_spots),
        number_neighbors,
    )

    columns = neighbor_indices.ravel()

    values = np.ones(
        len(rows),
        dtype=np.float64,
    )

    weights = sparse.csr_matrix(
        (
            values,
            (
                rows,
                columns,
            ),
        ),
        shape=(
            number_spots,
            number_spots,
        ),
    )

    # Make the graph symmetric.
    weights = weights.maximum(
        weights.T
    ).tocsr()

    weights.setdiag(0)
    weights.eliminate_zeros()

    binary_edge_count = int(
        weights.nnz
    )

    row_sums = np.asarray(
        weights.sum(axis=1)
    ).ravel()

    if np.any(
        row_sums <= 0
    ):
        raise RuntimeError(
            "At least one spot has no spatial neighbors."
        )

    inverse_row_sums = (
        1.0 / row_sums
    )

    weights = (
        sparse.diags(
            inverse_row_sums
        )
        @ weights
    ).tocsr()

    graph_information = {
        "spots": number_spots,
        "neighbors_requested": (
            requested_neighbors
        ),
        "neighbors_used": (
            number_neighbors
        ),
        "directed_nonzero_weights": (
            binary_edge_count
        ),
        "mean_symmetric_degree": float(
            binary_edge_count
            / number_spots
        ),
        "row_standardized_weight_sum": float(
            weights.sum()
        ),
    }

    return (
        weights,
        graph_information,
    )


def moran_with_permutations(
    values: np.ndarray,
    weights: sparse.csr_matrix,
    number_permutations: int,
    seed: int,
) -> tuple[float, float, np.ndarray]:
    """
    Calculate Moran's I and a one-sided positive-autocorrelation p-value.

    Permutations shuffle values only within the current tissue section.
    """

    values = np.asarray(
        values,
        dtype=float,
    )

    if not np.isfinite(
        values
    ).all():
        raise RuntimeError(
            "Moran's I input contains nonfinite values."
        )

    centered = (
        values - np.mean(values)
    )

    denominator = float(
        centered @ centered
    )

    if denominator <= 0:
        return (
            0.0,
            1.0,
            np.zeros(
                number_permutations,
                dtype=float,
            ),
        )

    number_spots = len(
        centered
    )

    total_weight = float(
        weights.sum()
    )

    scaling = (
        number_spots
        / total_weight
    )

    observed_numerator = float(
        centered
        @ (
            weights @ centered
        )
    )

    observed_i = (
        scaling
        * observed_numerator
        / denominator
    )

    random_generator = (
        np.random.default_rng(
            seed
        )
    )

    permuted_values = np.empty(
        (
            number_spots,
            number_permutations,
        ),
        dtype=np.float32,
    )

    centered_float32 = centered.astype(
        np.float32
    )

    for permutation_index in range(
        number_permutations
    ):
        permuted_values[
            :,
            permutation_index,
        ] = random_generator.permutation(
            centered_float32
        )

    weighted_permutations = (
        weights @ permuted_values
    )

    permutation_numerators = np.sum(
        permuted_values
        * weighted_permutations,
        axis=0,
    )

    permutation_i = (
        scaling
        * permutation_numerators
        / denominator
    )

    permutation_p = float(
        (
            1
            + np.sum(
                permutation_i
                >= observed_i
            )
        )
        / (
            number_permutations
            + 1
        )
    )

    return (
        float(observed_i),
        permutation_p,
        np.asarray(
            permutation_i,
            dtype=float,
        ),
    )


def eta_squared(
    values: np.ndarray,
    labels: np.ndarray,
) -> float:
    """Calculate descriptive categorical eta-squared."""

    values = np.asarray(
        values,
        dtype=float,
    )

    labels = np.asarray(
        labels
    ).astype(str)

    overall_mean = float(
        np.mean(values)
    )

    total_sum_squares = float(
        np.sum(
            (
                values
                - overall_mean
            )
            ** 2
        )
    )

    if total_sum_squares <= 0:
        return 0.0

    between_sum_squares = 0.0

    for label in pd.unique(
        labels
    ):
        group_values = values[
            labels == label
        ]

        group_mean = float(
            np.mean(
                group_values
            )
        )

        between_sum_squares += (
            len(group_values)
            * (
                group_mean
                - overall_mean
            )
            ** 2
        )

    return float(
        between_sum_squares
        / total_sum_squares
    )


def standardize_covariate(
    values: np.ndarray,
) -> np.ndarray:
    """Standardize a numeric covariate safely."""

    values = np.asarray(
        values,
        dtype=float,
    )

    mean_value = float(
        np.mean(values)
    )

    standard_deviation = float(
        np.std(
            values,
            ddof=0,
        )
    )

    if standard_deviation <= 0:
        return np.zeros_like(
            values,
            dtype=float,
        )

    return (
        values - mean_value
    ) / standard_deviation


def residualize_within_sample(
    values: np.ndarray,
    layer_labels: np.ndarray,
    total_counts: np.ndarray,
    detected_genes: np.ndarray,
    mitochondrial_percentage: np.ndarray,
) -> tuple[np.ndarray, int]:
    """
    Remove linear layer and QC associations within one tissue section.
    """

    values = np.asarray(
        values,
        dtype=float,
    )

    layer_labels = np.asarray(
        layer_labels
    ).astype(str)

    layer_dummies = pd.get_dummies(
        pd.Series(
            layer_labels
        ),
        drop_first=True,
        dtype=float,
    ).to_numpy()

    qc_design = np.column_stack(
        [
            standardize_covariate(
                np.log1p(
                    total_counts
                )
            ),
            standardize_covariate(
                np.log1p(
                    detected_genes
                )
            ),
            standardize_covariate(
                mitochondrial_percentage
            ),
        ]
    )

    design_components = [
        np.ones(
            len(values),
            dtype=float,
        )[:, None],
    ]

    if layer_dummies.shape[1] > 0:
        design_components.append(
            layer_dummies
        )

    design_components.append(
        qc_design
    )

    design_matrix = np.column_stack(
        design_components
    )

    coefficients, _, rank, _ = (
        np.linalg.lstsq(
            design_matrix,
            values,
            rcond=None,
        )
    )

    fitted_values = (
        design_matrix
        @ coefficients
    )

    residuals = (
        values
        - fitted_values
    )

    return (
        residuals,
        int(rank),
    )


def safe_spearman(
    x: np.ndarray,
    y: np.ndarray,
) -> float:
    """Calculate Spearman correlation while handling constant inputs."""

    result = spearmanr(
        x,
        y,
        nan_policy="omit",
    )

    value = float(
        result.statistic
    )

    return (
        value
        if np.isfinite(value)
        else 0.0
    )


# ---------------------------------------------------------------------
# Read and validate input
# ---------------------------------------------------------------------

if not INPUT_H5AD.exists():
    raise FileNotFoundError(
        f"Script 45 AnnData was not found: {INPUT_H5AD}"
    )

if not COVERAGE_TABLE.exists():
    raise FileNotFoundError(
        f"Program coverage table was not found: {COVERAGE_TABLE}"
    )

print(
    "Testing spatial organization of developmental programs "
    "in GSE220442."
)

adata = ad.read_h5ad(
    INPUT_H5AD
)

coverage = pd.read_csv(
    COVERAGE_TABLE
)

program_ids = (
    coverage[
        "program_id"
    ]
    .astype(str)
    .tolist()
)

if len(program_ids) != 13:
    raise RuntimeError(
        f"Expected 13 programs; found {len(program_ids)}."
    )

missing_score_columns = [
    program_id
    for program_id in program_ids
    if program_id
    not in adata.obs.columns
]

if missing_score_columns:
    raise RuntimeError(
        "Program-score columns are missing: "
        + ", ".join(
            missing_score_columns
        )
    )

sample_column = first_existing_column(
    adata.obs,
    [
        "sample_id",
        "sample",
        "donor_id",
        "patientID",
        "patient_id",
    ],
    "sample",
)

disease_column = first_existing_column(
    adata.obs,
    [
        "disease_group",
        "category",
        "diagnosis",
        "condition",
    ],
    "disease",
)

layer_column = first_existing_column(
    adata.obs,
    [
        "cortical_layer",
        "Layer",
        "layer",
    ],
    "cortical-layer",
)

count_column = first_existing_column(
    adata.obs,
    [
        "pre_qc_total_counts",
        "total_counts",
    ],
    "total-count",
)

gene_column = first_existing_column(
    adata.obs,
    [
        "pre_qc_detected_genes",
        "n_genes_by_counts",
    ],
    "detected-gene",
)

mitochondrial_column = first_existing_column(
    adata.obs,
    [
        "pre_qc_mitochondrial_percentage",
        "pct_counts_mt",
    ],
    "mitochondrial-percentage",
)

sample_values = (
    adata.obs[
        sample_column
    ]
    .astype(str)
    .to_numpy()
)

disease_values = (
    adata.obs[
        disease_column
    ]
    .astype(str)
    .to_numpy()
)

layer_values = (
    adata.obs[
        layer_column
    ]
    .astype(str)
    .to_numpy()
)

total_counts = pd.to_numeric(
    adata.obs[
        count_column
    ],
    errors="coerce",
).to_numpy(
    dtype=float
)

detected_genes = pd.to_numeric(
    adata.obs[
        gene_column
    ],
    errors="coerce",
).to_numpy(
    dtype=float
)

mitochondrial_percentage = pd.to_numeric(
    adata.obs[
        mitochondrial_column
    ],
    errors="coerce",
).to_numpy(
    dtype=float
)

if not (
    np.isfinite(
        total_counts
    ).all()
    and np.isfinite(
        detected_genes
    ).all()
    and np.isfinite(
        mitochondrial_percentage
    ).all()
):
    raise RuntimeError(
        "QC covariates contain nonfinite values."
    )

coordinates = resolve_spatial_coordinates(
    adata
)

preferred_sample_order = [
    "2_3",
    "2_8",
    "T4857",
    "18_64",
    "1_1",
    "2_5",
]

sample_order = [
    sample_id
    for sample_id in preferred_sample_order
    if sample_id
    in set(sample_values)
]

sample_order.extend(
    sorted(
        set(sample_values)
        - set(sample_order)
    )
)

if len(sample_order) != 6:
    raise RuntimeError(
        "Expected six tissue sections."
    )

display_lookup = (
    coverage.set_index(
        "program_id"
    )["display_label"]
    .astype(str)
    .to_dict()
)


# ---------------------------------------------------------------------
# Construct graphs and calculate Moran's I
# ---------------------------------------------------------------------

sample_spatial_records = []
qc_correlation_records = []
graph_records = []

raw_permutations_by_program = {
    program_id: []
    for program_id in program_ids
}

adjusted_permutations_by_program = {
    program_id: []
    for program_id in program_ids
}

print(
    f"Using {N_NEIGHBORS} neighbors and "
    f"{N_PERMUTATIONS} permutations per program and section."
)

for sample_index, sample_id in enumerate(
    sample_order
):
    sample_mask = (
        sample_values
        == sample_id
    )

    sample_indices = np.flatnonzero(
        sample_mask
    )

    sample_coordinates = coordinates[
        sample_indices
    ]

    sample_layers = layer_values[
        sample_indices
    ]

    sample_counts = total_counts[
        sample_indices
    ]

    sample_genes = detected_genes[
        sample_indices
    ]

    sample_mito = (
        mitochondrial_percentage[
            sample_indices
        ]
    )

    sample_disease = pd.unique(
        disease_values[
            sample_indices
        ]
    )

    if len(sample_disease) != 1:
        raise RuntimeError(
            f"Sample {sample_id} has multiple disease labels."
        )

    (
        weights,
        graph_information,
    ) = build_spatial_weights(
        sample_coordinates,
        N_NEIGHBORS,
    )

    graph_records.append(
        {
            "sample_id": sample_id,
            "disease_group": sample_disease[0],
            **graph_information,
        }
    )

    print(
        f"[{sample_index + 1:02d}/{len(sample_order):02d}] "
        f"{sample_id}: {len(sample_indices):,} spots"
    )

    for program_index, program_id in enumerate(
        program_ids
    ):
        program_values = (
            adata.obs[
                program_id
            ]
            .to_numpy(
                dtype=float
            )[
                sample_indices
            ]
        )

        (
            residual_values,
            design_rank,
        ) = residualize_within_sample(
            values=program_values,
            layer_labels=sample_layers,
            total_counts=sample_counts,
            detected_genes=sample_genes,
            mitochondrial_percentage=sample_mito,
        )

        raw_seed = (
            RANDOM_SEED
            + sample_index * 100_000
            + program_index * 1_000
        )

        adjusted_seed = (
            raw_seed + 500
        )

        (
            raw_moran,
            raw_p,
            raw_permutations,
        ) = moran_with_permutations(
            program_values,
            weights,
            N_PERMUTATIONS,
            raw_seed,
        )

        (
            adjusted_moran,
            adjusted_p,
            adjusted_permutations,
        ) = moran_with_permutations(
            residual_values,
            weights,
            N_PERMUTATIONS,
            adjusted_seed,
        )

        raw_permutations_by_program[
            program_id
        ].append(
            raw_permutations
        )

        adjusted_permutations_by_program[
            program_id
        ].append(
            adjusted_permutations
        )

        score_count_rho = safe_spearman(
            program_values,
            np.log1p(
                sample_counts
            ),
        )

        score_gene_rho = safe_spearman(
            program_values,
            np.log1p(
                sample_genes
            ),
        )

        score_mito_rho = safe_spearman(
            program_values,
            sample_mito,
        )

        maximum_absolute_qc_rho = float(
            max(
                abs(
                    score_count_rho
                ),
                abs(
                    score_gene_rho
                ),
                abs(
                    score_mito_rho
                ),
            )
        )

        layer_eta_squared = eta_squared(
            program_values,
            sample_layers,
        )

        sample_spatial_records.append(
            {
                "sample_id": sample_id,
                "disease_group": sample_disease[0],
                "program_id": program_id,
                "display_label": display_lookup[
                    program_id
                ],
                "spots_evaluated": len(
                    sample_indices
                ),
                "neighbors_requested": (
                    N_NEIGHBORS
                ),
                "permutations": (
                    N_PERMUTATIONS
                ),
                "raw_morans_i": raw_moran,
                "raw_permutation_p": raw_p,
                "adjusted_morans_i": (
                    adjusted_moran
                ),
                "adjusted_permutation_p": (
                    adjusted_p
                ),
                "adjusted_design_rank": (
                    design_rank
                ),
                "layer_eta_squared": (
                    layer_eta_squared
                ),
                "maximum_absolute_qc_spearman": (
                    maximum_absolute_qc_rho
                ),
            }
        )

        qc_correlation_records.append(
            {
                "sample_id": sample_id,
                "disease_group": sample_disease[0],
                "program_id": program_id,
                "display_label": display_lookup[
                    program_id
                ],
                "spearman_log1p_total_counts": (
                    score_count_rho
                ),
                "spearman_log1p_detected_genes": (
                    score_gene_rho
                ),
                "spearman_mitochondrial_percentage": (
                    score_mito_rho
                ),
                "maximum_absolute_qc_spearman": (
                    maximum_absolute_qc_rho
                ),
                "layer_eta_squared": (
                    layer_eta_squared
                ),
            }
        )

sample_spatial_statistics = pd.DataFrame(
    sample_spatial_records
)

sample_spatial_statistics[
    "raw_permutation_fdr"
] = benjamini_hochberg(
    sample_spatial_statistics[
        "raw_permutation_p"
    ].to_numpy()
)

sample_spatial_statistics[
    "adjusted_permutation_fdr"
] = benjamini_hochberg(
    sample_spatial_statistics[
        "adjusted_permutation_p"
    ].to_numpy()
)

sample_spatial_statistics.to_csv(
    SAMPLE_SPATIAL_TABLE,
    index=False,
)

qc_correlations = pd.DataFrame(
    qc_correlation_records
)

qc_correlations.to_csv(
    QC_CORRELATION_TABLE,
    index=False,
)

graph_audit = pd.DataFrame(
    graph_records
)

graph_audit.to_csv(
    GRAPH_AUDIT_TABLE,
    index=False,
)


# ---------------------------------------------------------------------
# Pool Moran's I equally across sections
# ---------------------------------------------------------------------

pooled_records = []

for program_id in program_ids:
    program_sample_rows = (
        sample_spatial_statistics.loc[
            sample_spatial_statistics[
                "program_id"
            ]
            == program_id
        ]
        .set_index(
            "sample_id"
        )
        .loc[
            sample_order
        ]
    )

    raw_observed_values = (
        program_sample_rows[
            "raw_morans_i"
        ]
        .to_numpy(
            dtype=float
        )
    )

    adjusted_observed_values = (
        program_sample_rows[
            "adjusted_morans_i"
        ]
        .to_numpy(
            dtype=float
        )
    )

    raw_permutation_matrix = np.vstack(
        raw_permutations_by_program[
            program_id
        ]
    )

    adjusted_permutation_matrix = np.vstack(
        adjusted_permutations_by_program[
            program_id
        ]
    )

    pooled_raw_observed = float(
        np.mean(
            raw_observed_values
        )
    )

    pooled_adjusted_observed = float(
        np.mean(
            adjusted_observed_values
        )
    )

    pooled_raw_permutations = np.mean(
        raw_permutation_matrix,
        axis=0,
    )

    pooled_adjusted_permutations = np.mean(
        adjusted_permutation_matrix,
        axis=0,
    )

    pooled_raw_p = float(
        (
            1
            + np.sum(
                pooled_raw_permutations
                >= pooled_raw_observed
            )
        )
        / (
            N_PERMUTATIONS + 1
        )
    )

    pooled_adjusted_p = float(
        (
            1
            + np.sum(
                pooled_adjusted_permutations
                >= pooled_adjusted_observed
            )
        )
        / (
            N_PERMUTATIONS + 1
        )
    )

    program_qc_rows = (
        qc_correlations.loc[
            qc_correlations[
                "program_id"
            ]
            == program_id
        ]
    )

    pooled_records.append(
        {
            "program_id": program_id,
            "display_label": display_lookup[
                program_id
            ],
            "samples_evaluated": len(
                raw_observed_values
            ),
            "mean_raw_morans_i": (
                pooled_raw_observed
            ),
            "median_raw_morans_i": float(
                np.median(
                    raw_observed_values
                )
            ),
            "minimum_raw_morans_i": float(
                np.min(
                    raw_observed_values
                )
            ),
            "maximum_raw_morans_i": float(
                np.max(
                    raw_observed_values
                )
            ),
            "positive_raw_sample_count": int(
                np.sum(
                    raw_observed_values > 0
                )
            ),
            "pooled_raw_permutation_p": (
                pooled_raw_p
            ),
            "mean_adjusted_morans_i": (
                pooled_adjusted_observed
            ),
            "median_adjusted_morans_i": float(
                np.median(
                    adjusted_observed_values
                )
            ),
            "minimum_adjusted_morans_i": float(
                np.min(
                    adjusted_observed_values
                )
            ),
            "maximum_adjusted_morans_i": float(
                np.max(
                    adjusted_observed_values
                )
            ),
            "positive_adjusted_sample_count": int(
                np.sum(
                    adjusted_observed_values
                    > 0
                )
            ),
            "pooled_adjusted_permutation_p": (
                pooled_adjusted_p
            ),
            "median_layer_eta_squared": float(
                program_qc_rows[
                    "layer_eta_squared"
                ].median()
            ),
            "maximum_layer_eta_squared": float(
                program_qc_rows[
                    "layer_eta_squared"
                ].max()
            ),
            "median_maximum_absolute_qc_spearman": float(
                program_qc_rows[
                    "maximum_absolute_qc_spearman"
                ].median()
            ),
            "maximum_absolute_qc_spearman": float(
                program_qc_rows[
                    "maximum_absolute_qc_spearman"
                ].max()
            ),
        }
    )

pooled_statistics = pd.DataFrame(
    pooled_records
)

pooled_statistics[
    "pooled_raw_permutation_fdr"
] = benjamini_hochberg(
    pooled_statistics[
        "pooled_raw_permutation_p"
    ].to_numpy()
)

pooled_statistics[
    "pooled_adjusted_permutation_fdr"
] = benjamini_hochberg(
    pooled_statistics[
        "pooled_adjusted_permutation_p"
    ].to_numpy()
)

pooled_statistics[
    "adjusted_to_raw_moran_ratio"
] = np.where(
    np.abs(
        pooled_statistics[
            "mean_raw_morans_i"
        ]
    )
    > 1e-12,
    pooled_statistics[
        "mean_adjusted_morans_i"
    ]
    / pooled_statistics[
        "mean_raw_morans_i"
    ],
    np.nan,
)

pooled_statistics = (
    pooled_statistics.sort_values(
        "mean_adjusted_morans_i",
        ascending=False,
    )
    .reset_index(
        drop=True
    )
)

pooled_statistics.to_csv(
    POOLED_SPATIAL_TABLE,
    index=False,
)


# ---------------------------------------------------------------------
# Create summary figure
# ---------------------------------------------------------------------

plot_order = (
    pooled_statistics
    .sort_values(
        "mean_adjusted_morans_i",
        ascending=True,
    )["program_id"]
    .tolist()
)

plot_statistics = (
    pooled_statistics
    .set_index(
        "program_id"
    )
    .loc[
        plot_order
    ]
)

wrapped_labels = [
    textwrap.fill(
        display_lookup[
            program_id
        ],
        width=38,
    )
    for program_id in plot_order
]

y_positions = np.arange(
    len(plot_order)
)

fig, axes = plt.subplots(
    2,
    2,
    figsize=(18, 13),
)

fig.suptitle(
    "Spatial organization of developmental programs in GSE220442",
    fontsize=17,
    fontweight="bold",
)

bar_width = 0.38

axes[0, 0].barh(
    y_positions - bar_width / 2,
    plot_statistics[
        "mean_raw_morans_i"
    ],
    height=bar_width,
    color="#9ECAE1",
    label="Raw",
)

axes[0, 0].barh(
    y_positions + bar_width / 2,
    plot_statistics[
        "mean_adjusted_morans_i"
    ],
    height=bar_width,
    color="#2171B5",
    label="Layer/QC adjusted",
)

axes[0, 0].set_yticks(
    y_positions
)

axes[0, 0].set_yticklabels(
    wrapped_labels,
    fontsize=8,
)

axes[0, 0].set_xlabel(
    "Equal-section mean Moran's I"
)

axes[0, 0].set_title(
    "Raw and adjusted spatial autocorrelation"
)

axes[0, 0].axvline(
    0.0,
    color="black",
    linewidth=1,
)

axes[0, 0].grid(
    axis="x",
    alpha=0.25,
)

axes[0, 0].legend(
    frameon=False,
)

axes[0, 1].scatter(
    pooled_statistics[
        "mean_raw_morans_i"
    ],
    pooled_statistics[
        "mean_adjusted_morans_i"
    ],
    s=55,
    color="#D95F02",
)

maximum_axis = float(
    max(
        pooled_statistics[
            "mean_raw_morans_i"
        ].max(),
        pooled_statistics[
            "mean_adjusted_morans_i"
        ].max(),
    )
)

minimum_axis = float(
    min(
        pooled_statistics[
            "mean_raw_morans_i"
        ].min(),
        pooled_statistics[
            "mean_adjusted_morans_i"
        ].min(),
        0.0,
    )
)

axes[0, 1].plot(
    [
        minimum_axis,
        maximum_axis,
    ],
    [
        minimum_axis,
        maximum_axis,
    ],
    linestyle="--",
    color="gray",
)

for _, row in pooled_statistics.iterrows():
    axes[0, 1].text(
        row["mean_raw_morans_i"],
        row["mean_adjusted_morans_i"],
        row["program_id"].replace(
            "developmental_program_",
            "DP",
        ),
        fontsize=7,
        ha="left",
        va="bottom",
    )

axes[0, 1].set_xlabel(
    "Raw mean Moran's I"
)

axes[0, 1].set_ylabel(
    "Adjusted mean Moran's I"
)

axes[0, 1].set_title(
    "Sensitivity to cortical layer and QC adjustment"
)

axes[0, 1].grid(
    alpha=0.25,
)

adjusted_heatmap = (
    sample_spatial_statistics
    .pivot(
        index="program_id",
        columns="sample_id",
        values="adjusted_morans_i",
    )
    .loc[
        plot_order,
        sample_order,
    ]
)

heatmap_image = axes[1, 0].imshow(
    adjusted_heatmap.to_numpy(),
    aspect="auto",
    interpolation="nearest",
    cmap="viridis",
)

axes[1, 0].set_yticks(
    np.arange(
        len(plot_order)
    )
)

axes[1, 0].set_yticklabels(
    wrapped_labels,
    fontsize=8,
)

axes[1, 0].set_xticks(
    np.arange(
        len(sample_order)
    )
)

axes[1, 0].set_xticklabels(
    sample_order,
    rotation=45,
    ha="right",
)

axes[1, 0].set_title(
    "Adjusted Moran's I by tissue section"
)

heatmap_colorbar = fig.colorbar(
    heatmap_image,
    ax=axes[1, 0],
    fraction=0.046,
    pad=0.04,
)

heatmap_colorbar.set_label(
    "Adjusted Moran's I"
)

qc_plot = (
    pooled_statistics
    .set_index(
        "program_id"
    )
    .loc[
        plot_order
    ]
)

axes[1, 1].barh(
    y_positions,
    qc_plot[
        "maximum_absolute_qc_spearman"
    ],
    color="#756BB1",
)

axes[1, 1].set_yticks(
    y_positions
)

axes[1, 1].set_yticklabels(
    wrapped_labels,
    fontsize=8,
)

axes[1, 1].set_xlabel(
    "Maximum absolute within-section QC correlation"
)

axes[1, 1].set_title(
    "Maximum observed program-score/QC association"
)

axes[1, 1].set_xlim(
    0,
    max(
        1.0,
        float(
            qc_plot[
                "maximum_absolute_qc_spearman"
            ].max()
            * 1.05
        ),
    ),
)

axes[1, 1].grid(
    axis="x",
    alpha=0.25,
)

fig.tight_layout(
    rect=(0, 0, 1, 0.96)
)

fig.savefig(
    SUMMARY_FIGURE,
    dpi=200,
    bbox_inches="tight",
)

plt.close(fig)


# ---------------------------------------------------------------------
# Summarize and validate results
# ---------------------------------------------------------------------

raw_significant_count = int(
    (
        pooled_statistics[
            "pooled_raw_permutation_fdr"
        ]
        < 0.05
    ).sum()
)

adjusted_significant_count = int(
    (
        pooled_statistics[
            "pooled_adjusted_permutation_fdr"
        ]
        < 0.05
    ).sum()
)

positive_adjusted_all_samples = int(
    (
        pooled_statistics[
            "positive_adjusted_sample_count"
        ]
        == len(sample_order)
    ).sum()
)

highest_adjusted_program = (
    pooled_statistics.iloc[0]
)

median_adjusted_ratio = float(
    np.nanmedian(
        pooled_statistics[
            "adjusted_to_raw_moran_ratio"
        ]
    )
)

maximum_qc_correlation = float(
    qc_correlations[
        "maximum_absolute_qc_spearman"
    ].max()
)

maximum_layer_eta_squared = float(
    qc_correlations[
        "layer_eta_squared"
    ].max()
)


# ---------------------------------------------------------------------
# Write validation report
# ---------------------------------------------------------------------

report_lines = [
    "GSE220442 DEVELOPMENTAL-PROGRAM SPATIAL VALIDATION",
    "==================================================",
    "",
    f"Input scored AnnData: {INPUT_H5AD}",
    f"Spots represented: {adata.n_obs:,}",
    f"Samples represented: {len(sample_order)}",
    f"Programs evaluated: {len(program_ids)}",
    f"Sample-program combinations: {len(sample_spatial_statistics)}",
    f"Within-section spatial neighbors requested: {N_NEIGHBORS}",
    f"Within-section permutations per program: {N_PERMUTATIONS}",
    "",
    "Spatial-testing design:",
    "- Spatial graphs were constructed independently within every tissue section.",
    "- Graphs used symmetric six-nearest-neighbor edges and row-standardized weights.",
    "- Program scores were never connected across tissue sections.",
    "- Permutations shuffled scores only within the corresponding tissue section.",
    "- Positive-autocorrelation permutation p-values were calculated.",
    "- Sample Moran's I values were equally averaged across the six sections.",
    "- Pooled permutation distributions equally averaged one permutation from every section.",
    "- Raw and adjusted spatial p-values received separate BH correction.",
    "",
    "Adjustment design:",
    "- Program scores were residualized separately within each tissue section.",
    "- Adjustment included author cortical-layer indicators.",
    "- Adjustment included log1p total counts, log1p detected genes, and mitochondrial percentage.",
    "- Adjusted Moran's I therefore tests residual spatial organization beyond these measured variables.",
    "",
    f"Programs with raw pooled spatial FDR < 0.05: {raw_significant_count}/{len(program_ids)}",
    f"Programs with adjusted pooled spatial FDR < 0.05: {adjusted_significant_count}/{len(program_ids)}",
    f"Programs with positive adjusted Moran's I in all six sections: {positive_adjusted_all_samples}/{len(program_ids)}",
    f"Median adjusted-to-raw Moran's I ratio: {median_adjusted_ratio:.3f}",
    f"Maximum absolute within-section score/QC Spearman correlation: {maximum_qc_correlation:.3f}",
    f"Maximum observed layer eta-squared: {maximum_layer_eta_squared:.3f}",
    (
        "Highest adjusted spatial program: "
        f"{highest_adjusted_program['display_label']} "
        f"(mean adjusted Moran's I = "
        f"{highest_adjusted_program['mean_adjusted_morans_i']:.3f}, "
        f"FDR = "
        f"{highest_adjusted_program['pooled_adjusted_permutation_fdr']:.4f})"
    ),
    "",
    "Validation checks passed:",
    "- The Script 45 scored AnnData and program coverage table were present.",
    "- All six tissue sections and all 13 programs were represented.",
    "- Spatial coordinates and QC covariates were finite.",
    "- Neighbor graphs were restricted to individual tissue sections.",
    "- Every spot had at least one spatial neighbor.",
    "- Raw and adjusted Moran's I values were calculated for all 78 sample-program combinations.",
    "- Permutations remained within tissue sections.",
    "- Pooled statistics equally weighted the six sections.",
    "- Raw and adjusted spatial p-values received separate BH correction.",
    "- The scored AnnData object was not overwritten.",
    "",
    "Interpretive scope:",
    "- Positive Moran's I indicates that similar program scores occur near one another.",
    "- Raw spatial organization can reflect cortical layers, RNA quality, biological state, or combinations of these factors.",
    "- Persistence after adjustment supports spatial organization beyond measured layer and QC variables.",
    "- Residual spatial patterns remain associative and do not establish mechanism or cell identity.",
    "- Programs can share genes and should not be interpreted as statistically independent biological mechanisms.",
    "",
    f"Python version: {platform.python_version()}",
    f"AnnData version: {package_version('anndata')}",
    f"pandas version: {package_version('pandas')}",
    f"NumPy version: {package_version('numpy')}",
    f"SciPy version: {package_version('scipy')}",
    f"scikit-learn version: {package_version('scikit-learn')}",
    f"matplotlib version: {package_version('matplotlib')}",
    "",
    f"Sample spatial statistics: {SAMPLE_SPATIAL_TABLE}",
    f"Pooled spatial statistics: {POOLED_SPATIAL_TABLE}",
    f"QC-correlation table: {QC_CORRELATION_TABLE}",
    f"Spatial-graph audit: {GRAPH_AUDIT_TABLE}",
    f"Summary figure: {SUMMARY_FIGURE}",
]

VALIDATION_REPORT.write_text(
    "\n".join(report_lines) + "\n",
    encoding="utf-8",
)


# ---------------------------------------------------------------------
# Terminal summary
# ---------------------------------------------------------------------

print(
    "GSE220442 developmental-program spatial analysis completed successfully."
)

print(
    f"Raw pooled spatial FDR < 0.05: "
    f"{raw_significant_count}/{len(program_ids)}"
)

print(
    f"Adjusted pooled spatial FDR < 0.05: "
    f"{adjusted_significant_count}/{len(program_ids)}"
)

print(
    "Programs positive after adjustment in every section: "
    f"{positive_adjusted_all_samples}/{len(program_ids)}"
)

print(
    "Median adjusted-to-raw Moran's I ratio: "
    f"{median_adjusted_ratio:.3f}"
)

print(
    "Highest adjusted spatial program: "
    f"{highest_adjusted_program['display_label']} "
    f"(I = "
    f"{highest_adjusted_program['mean_adjusted_morans_i']:.3f})"
)

print(
    f"Validation report: {VALIDATION_REPORT}"
)

print(
    f"Summary figure: {SUMMARY_FIGURE}"
)
#!/usr/bin/env python3

"""
Score CELLxGENE-derived developmental programs in GSE220442 Alzheimer tissue.

This script:
1. Reopens the Script 44 AnnData object.
2. Loads the same 13 developmental programs used in the glioma analysis.
3. Matches program genes to the Alzheimer Visium expression matrix.
4. Scores each program using equally weighted standardized expression.
5. Aggregates scores by donor and cortical layer.
6. Calculates equal-layer-weighted donor means.
7. Compares three AD donors with three control donors using every possible
   3-versus-3 donor-label assignment.
8. Performs overall and layer-specific descriptive comparisons.
9. Creates a donor heatmap, effect-size summary, and spatial atlas.

Important:
- Scores are calculated from normalized expression, not Harmony coordinates.
- Harmony is not used for disease inference.
- Donors, rather than individual spots, are the biological replicates.
- With three AD and three controls, there are only 20 unique label
  assignments, so the smallest attainable two-sided exact p-value is 0.05.
"""

from __future__ import annotations

import math
import platform
import re
import textwrap
from importlib.metadata import version
from itertools import combinations
from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse


# ---------------------------------------------------------------------
# Paths and configuration
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_H5AD = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "GSE220442"
    / "gse220442_dimensionality.h5ad"
)

PROGRAM_FILE = (
    PROJECT_ROOT
    / "results"
    / "tables"
    / "cellxgene_developmental_report_pathways_annotated.csv"
)

OUTPUT_H5AD = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "GSE220442"
    / "gse220442_developmental_program_scores.h5ad"
)

TABLE_DIR = PROJECT_ROOT / "results" / "tables"
FIGURE_DIR = PROJECT_ROOT / "results" / "figures"
METADATA_DIR = PROJECT_ROOT / "data" / "metadata"

TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
METADATA_DIR.mkdir(parents=True, exist_ok=True)

COVERAGE_TABLE = (
    TABLE_DIR
    / "gse220442_developmental_program_gene_coverage.csv"
)

SPOT_SCORE_TABLE = (
    TABLE_DIR
    / "gse220442_developmental_program_spot_scores.csv"
)

SAMPLE_MEAN_TABLE = (
    TABLE_DIR
    / "gse220442_developmental_program_sample_means.csv"
)

SAMPLE_LAYER_TABLE = (
    TABLE_DIR
    / "gse220442_developmental_program_sample_layer_means.csv"
)

EQUAL_LAYER_PATIENT_TABLE = (
    TABLE_DIR
    / "gse220442_developmental_program_equal_layer_patient_means.csv"
)

PATIENT_STATISTICS_TABLE = (
    TABLE_DIR
    / "gse220442_developmental_program_patient_statistics.csv"
)

LAYER_STATISTICS_TABLE = (
    TABLE_DIR
    / "gse220442_developmental_program_layer_statistics.csv"
)

SUMMARY_FIGURE = (
    FIGURE_DIR
    / "gse220442_developmental_program_disease_summary.png"
)

SPATIAL_ATLAS_FIGURE = (
    FIGURE_DIR
    / "gse220442_developmental_program_spatial_atlas.png"
)

VALIDATION_REPORT = (
    METADATA_DIR
    / "gse220442_developmental_program_validation.txt"
)

EXPECTED_PROGRAMS = 13
EXPECTED_SAMPLES = 6
MIN_MATCHED_GENES = 3
N_SPATIAL_ATLAS_PROGRAMS = 4

ANALYSIS_LAYERS = [
    "Layer 1",
    "Layer 2",
    "Layer 3",
    "Layer 4",
    "Layer 5",
    "Layer 6",
    "White Matter",
]


# ---------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------

def first_existing_column(
    frame: pd.DataFrame,
    candidates: list[str],
    description: str,
) -> str:
    """Return the first available column from a list."""

    for column in candidates:
        if column in frame.columns:
            return column

    raise KeyError(
        f"Could not identify the {description} column. "
        f"Tried: {', '.join(candidates)}"
    )


def package_version(package_name: str) -> str:
    """Return an installed package version."""

    try:
        return version(package_name)
    except Exception:
        return "unknown"


def parse_gene_list(
    value: object,
) -> list[str]:
    """Parse a semicolon-, comma-, or pipe-separated gene list."""

    if pd.isna(value):
        return []

    genes = [
        gene.strip()
        for gene in re.split(
            r"[;,|]",
            str(value),
        )
        if gene.strip()
    ]

    return list(
        dict.fromkeys(genes)
    )


def benjamini_hochberg(
    p_values: np.ndarray,
) -> np.ndarray:
    """Apply Benjamini-Hochberg multiple-testing correction."""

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

    ordered_values = finite_values[
        order
    ]

    number_tests = len(
        ordered_values
    )

    ordered_adjusted = (
        ordered_values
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

    adjusted[finite_mask] = restored

    return adjusted


def hedges_g(
    group_one: np.ndarray,
    group_zero: np.ndarray,
) -> float:
    """Calculate Hedges' g for two independent donor groups."""

    group_one = np.asarray(
        group_one,
        dtype=float,
    )

    group_zero = np.asarray(
        group_zero,
        dtype=float,
    )

    group_one = group_one[
        np.isfinite(group_one)
    ]

    group_zero = group_zero[
        np.isfinite(group_zero)
    ]

    n_one = len(group_one)
    n_zero = len(group_zero)

    if n_one < 2 or n_zero < 2:
        return float("nan")

    variance_one = np.var(
        group_one,
        ddof=1,
    )

    variance_zero = np.var(
        group_zero,
        ddof=1,
    )

    pooled_denominator = (
        n_one + n_zero - 2
    )

    if pooled_denominator <= 0:
        return float("nan")

    pooled_variance = (
        (n_one - 1) * variance_one
        + (n_zero - 1) * variance_zero
    ) / pooled_denominator

    if pooled_variance <= 0:
        return float("nan")

    cohen_d = (
        np.mean(group_one)
        - np.mean(group_zero)
    ) / np.sqrt(pooled_variance)

    correction_denominator = (
        4 * (n_one + n_zero) - 9
    )

    if correction_denominator <= 0:
        correction = 1.0
    else:
        correction = (
            1.0
            - 3.0 / correction_denominator
        )

    return float(
        correction * cohen_d
    )


def exact_three_vs_three_test(
    values: np.ndarray,
    disease_labels: np.ndarray,
) -> dict:
    """
    Perform an exhaustive exact 3-versus-3 label test.

    The observed statistic is:
        mean AD - mean control

    Every possible assignment of three of six donors to the AD group is used.
    """

    values = np.asarray(
        values,
        dtype=float,
    )

    disease_labels = np.asarray(
        disease_labels
    ).astype(str)

    finite_mask = np.isfinite(
        values
    )

    values = values[
        finite_mask
    ]

    disease_labels = disease_labels[
        finite_mask
    ]

    disease_labels_upper = np.asarray(
        [
            str(label).upper()
            for label in disease_labels
        ],
        dtype=str,
    )

    ad_mask = (
        disease_labels_upper
        == "AD"
    )

    control_mask = ~ad_mask

    n_ad = int(
        ad_mask.sum()
    )

    n_control = int(
        control_mask.sum()
    )

    if (
        len(values) != 6
        or n_ad != 3
        or n_control != 3
    ):
        return {
            "n_ad": n_ad,
            "n_control": n_control,
            "mean_ad": float("nan"),
            "mean_control": float("nan"),
            "mean_difference_ad_minus_control": float("nan"),
            "hedges_g_ad_minus_control": float("nan"),
            "exact_permutation_p": float("nan"),
            "assignments_evaluated": 0,
        }

    observed_difference = float(
        np.mean(values[ad_mask])
        - np.mean(values[control_mask])
    )

    permutation_differences = []

    all_indices = np.arange(
        len(values)
    )

    for selected_indices in combinations(
        all_indices,
        n_ad,
    ):
        permuted_ad_mask = np.zeros(
            len(values),
            dtype=bool,
        )

        permuted_ad_mask[
            list(selected_indices)
        ] = True

        permuted_control_mask = (
            ~permuted_ad_mask
        )

        difference = float(
            np.mean(
                values[
                    permuted_ad_mask
                ]
            )
            - np.mean(
                values[
                    permuted_control_mask
                ]
            )
        )

        permutation_differences.append(
            difference
        )

    permutation_differences = np.asarray(
        permutation_differences,
        dtype=float,
    )

    tolerance = 1e-12

    exact_p = float(
        np.mean(
            np.abs(
                permutation_differences
            )
            >= (
                abs(observed_difference)
                - tolerance
            )
        )
    )

    return {
        "n_ad": n_ad,
        "n_control": n_control,
        "mean_ad": float(
            np.mean(values[ad_mask])
        ),
        "mean_control": float(
            np.mean(values[control_mask])
        ),
        "mean_difference_ad_minus_control": (
            observed_difference
        ),
        "hedges_g_ad_minus_control": hedges_g(
            values[ad_mask],
            values[control_mask],
        ),
        "exact_permutation_p": exact_p,
        "assignments_evaluated": int(
            len(
                permutation_differences
            )
        ),
    }


def resolve_spatial_coordinates(
    adata: ad.AnnData,
) -> np.ndarray:
    """Resolve spot coordinates for spatial plotting."""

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


# ---------------------------------------------------------------------
# Load and validate inputs
# ---------------------------------------------------------------------

if not INPUT_H5AD.exists():
    raise FileNotFoundError(
        f"Script 44 AnnData was not found: {INPUT_H5AD}"
    )

if not PROGRAM_FILE.exists():
    raise FileNotFoundError(
        f"Developmental-program table was not found: {PROGRAM_FILE}"
    )

print(
    "Scoring CELLxGENE developmental programs "
    "in GSE220442 Alzheimer tissue."
)

adata = ad.read_h5ad(
    INPUT_H5AD
)

programs = pd.read_csv(
    PROGRAM_FILE
)

if len(programs) != EXPECTED_PROGRAMS:
    raise RuntimeError(
        f"Expected {EXPECTED_PROGRAMS} programs; "
        f"found {len(programs)}."
    )

if adata.n_obs == 0 or adata.n_vars == 0:
    raise RuntimeError(
        "The Script 44 AnnData object is empty."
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

gene_column = first_existing_column(
    programs,
    [
        "representative_overlap_genes",
        "overlap_genes",
        "genes",
        "gene_symbols",
    ],
    "program-gene",
)

label_column = first_existing_column(
    programs,
    [
        "final_pathway_label",
        "representative_pathway_display",
        "representative_gs_name",
        "representative_gs_description",
    ],
    "program-label",
)

query_column = first_existing_column(
    programs,
    [
        "compact_query_label",
        "query_display",
        "contrast_label",
        "query_id",
    ],
    "query-label",
)

sample_values = (
    adata.obs[sample_column]
    .astype(str)
    .to_numpy()
)

disease_values = (
    adata.obs[disease_column]
    .astype(str)
    .to_numpy()
)

layer_values = (
    adata.obs[layer_column]
    .astype(str)
    .to_numpy()
)

if len(pd.unique(sample_values)) != EXPECTED_SAMPLES:
    raise RuntimeError(
        f"Expected {EXPECTED_SAMPLES} donors."
    )

disease_upper = np.asarray(
    [
        str(value).upper()
        for value in disease_values
    ],
    dtype=str,
)

if set(pd.unique(disease_upper)) != {
    "AD",
    "CONTROL",
}:
    raise RuntimeError(
        "Expected disease labels AD and control."
    )

sample_disease_table = (
    pd.DataFrame(
        {
            "sample_id": sample_values,
            "disease_group": disease_values,
        }
    )
    .drop_duplicates()
)

disease_counts = (
    sample_disease_table[
        "disease_group"
    ]
    .str.upper()
    .value_counts()
)

if (
    disease_counts.get("AD", 0) != 3
    or disease_counts.get(
        "CONTROL",
        0,
    )
    != 3
):
    raise RuntimeError(
        "Expected three AD and three control donors."
    )

if not adata.var_names.is_unique:
    raise RuntimeError(
        "Gene identifiers are not unique."
    )

expression_values = (
    adata.X.data
    if sparse.issparse(
        adata.X
    )
    else np.asarray(
        adata.X
    )
)

if not np.isfinite(
    expression_values
).all():
    raise RuntimeError(
        "Normalized expression contains nonfinite values."
    )


# ---------------------------------------------------------------------
# Prepare program metadata
# ---------------------------------------------------------------------

programs = programs.copy()

programs["program_id"] = [
    f"developmental_program_{index:02d}"
    for index in range(
        1,
        len(programs) + 1,
    )
]

programs["program_label"] = (
    programs[label_column]
    .fillna("")
    .astype(str)
    .str.strip()
)

programs["query_label"] = (
    programs[query_column]
    .fillna("")
    .astype(str)
    .str.strip()
)

programs["display_label"] = (
    programs["program_label"]
)

missing_display = (
    programs["display_label"]
    == ""
)

programs.loc[
    missing_display,
    "display_label",
] = (
    programs.loc[
        missing_display,
        "query_label",
    ]
)

if (
    programs["display_label"]
    == ""
).any():
    raise RuntimeError(
        "One or more programs lack display labels."
    )


# ---------------------------------------------------------------------
# Match genes and calculate program scores
# ---------------------------------------------------------------------

var_lookup = {}

for gene_name in adata.var_names.astype(str):
    uppercase_name = gene_name.upper()

    if uppercase_name not in var_lookup:
        var_lookup[
            uppercase_name
        ] = gene_name

program_ids = []
coverage_records = []
score_matrix = np.zeros(
    (
        adata.n_obs,
        len(programs),
    ),
    dtype=np.float32,
)

for program_index, row in enumerate(
    programs.itertuples(
        index=False
    )
):
    program_id = row.program_id
    display_label = row.display_label
    query_label = row.query_label

    requested_genes = parse_gene_list(
        getattr(
            row,
            gene_column,
        )
    )

    matched_genes = [
        var_lookup[
            gene.upper()
        ]
        for gene in requested_genes
        if gene.upper()
        in var_lookup
    ]

    matched_genes = list(
        dict.fromkeys(
            matched_genes
        )
    )

    missing_genes = [
        gene
        for gene in requested_genes
        if gene.upper()
        not in var_lookup
    ]

    if len(matched_genes) < MIN_MATCHED_GENES:
        raise RuntimeError(
            f"{display_label} matched only "
            f"{len(matched_genes)} genes."
        )

    program_expression = adata[
        :,
        matched_genes,
    ].X

    if sparse.issparse(
        program_expression
    ):
        program_expression = (
            program_expression.toarray()
        )
    else:
        program_expression = np.asarray(
            program_expression
        )

    program_expression = np.asarray(
        program_expression,
        dtype=np.float64,
    )

    gene_means = np.mean(
        program_expression,
        axis=0,
    )

    gene_standard_deviations = np.std(
        program_expression,
        axis=0,
        ddof=0,
    )

    variable_gene_mask = (
        gene_standard_deviations > 0
    )

    variable_genes = [
        matched_genes[index]
        for index in np.flatnonzero(
            variable_gene_mask
        )
    ]

    constant_genes = [
        matched_genes[index]
        for index in np.flatnonzero(
            ~variable_gene_mask
        )
    ]

    if len(variable_genes) < MIN_MATCHED_GENES:
        raise RuntimeError(
            f"{display_label} retained only "
            f"{len(variable_genes)} variable genes."
        )

    standardized_expression = (
        (
            program_expression[
                :,
                variable_gene_mask,
            ]
            - gene_means[
                variable_gene_mask
            ]
        )
        / gene_standard_deviations[
            variable_gene_mask
        ]
    )

    program_score = np.mean(
        standardized_expression,
        axis=1,
    )

    if not np.isfinite(
        program_score
    ).all():
        raise RuntimeError(
            f"Nonfinite score for {display_label}."
        )

    score_matrix[
        :,
        program_index,
    ] = program_score.astype(
        np.float32
    )

    adata.obs[
        program_id
    ] = score_matrix[
        :,
        program_index,
    ]

    program_ids.append(
        program_id
    )

    coverage_records.append(
        {
            "program_id": program_id,
            "query_label": query_label,
            "program_label": row.program_label,
            "display_label": display_label,
            "requested_gene_count": len(
                requested_genes
            ),
            "matched_gene_count": len(
                matched_genes
            ),
            "variable_gene_count": len(
                variable_genes
            ),
            "missing_gene_count": len(
                missing_genes
            ),
            "coverage_percentage": (
                100.0
                * len(matched_genes)
                / len(requested_genes)
                if requested_genes
                else float("nan")
            ),
            "requested_genes": ";".join(
                requested_genes
            ),
            "matched_genes": ";".join(
                matched_genes
            ),
            "variable_genes_scored": ";".join(
                variable_genes
            ),
            "missing_genes": ";".join(
                missing_genes
            ),
            "constant_genes_excluded": ";".join(
                constant_genes
            ),
        }
    )

    print(
        f"[{program_index + 1:02d}/"
        f"{len(programs):02d}] "
        f"{display_label}: "
        f"{len(matched_genes)}/"
        f"{len(requested_genes)} genes matched"
    )

coverage = pd.DataFrame(
    coverage_records
)

coverage.to_csv(
    COVERAGE_TABLE,
    index=False,
)


# ---------------------------------------------------------------------
# Construct spot-level score table
# ---------------------------------------------------------------------

spot_scores = pd.DataFrame(
    score_matrix,
    columns=program_ids,
)

spot_scores.insert(
    0,
    "cortical_layer",
    layer_values,
)

spot_scores.insert(
    0,
    "disease_group",
    disease_values,
)

spot_scores.insert(
    0,
    "sample_id",
    sample_values,
)

spot_scores.insert(
    0,
    "spot_id",
    adata.obs_names.astype(str),
)

spot_scores.to_csv(
    SPOT_SCORE_TABLE,
    index=False,
)


# ---------------------------------------------------------------------
# Aggregate scores by donor and layer
# ---------------------------------------------------------------------

sample_means = (
    spot_scores
    .groupby(
        [
            "sample_id",
            "disease_group",
        ],
        observed=False,
    )[program_ids]
    .mean()
    .reset_index()
)

sample_spot_counts = (
    spot_scores
    .groupby(
        [
            "sample_id",
            "disease_group",
        ],
        observed=False,
    )
    .size()
    .rename("spots_contributed")
    .reset_index()
)

sample_means = sample_means.merge(
    sample_spot_counts,
    on=[
        "sample_id",
        "disease_group",
    ],
    how="left",
)

sample_means.to_csv(
    SAMPLE_MEAN_TABLE,
    index=False,
)

sample_layer_means = (
    spot_scores
    .groupby(
        [
            "sample_id",
            "disease_group",
            "cortical_layer",
        ],
        observed=False,
    )[program_ids]
    .mean()
    .reset_index()
)

sample_layer_counts = (
    spot_scores
    .groupby(
        [
            "sample_id",
            "disease_group",
            "cortical_layer",
        ],
        observed=False,
    )
    .size()
    .rename("spots_contributed")
    .reset_index()
)

sample_layer_means = (
    sample_layer_means.merge(
        sample_layer_counts,
        on=[
            "sample_id",
            "disease_group",
            "cortical_layer",
        ],
        how="left",
    )
)

sample_layer_means.to_csv(
    SAMPLE_LAYER_TABLE,
    index=False,
)


# ---------------------------------------------------------------------
# Calculate equal-layer-weighted donor means
# ---------------------------------------------------------------------

anatomical_layer_means = (
    sample_layer_means.loc[
        sample_layer_means[
            "cortical_layer"
        ].isin(
            ANALYSIS_LAYERS
        )
    ]
    .copy()
)

equal_layer_patient_means = (
    anatomical_layer_means
    .groupby(
        [
            "sample_id",
            "disease_group",
        ],
        observed=False,
    )[program_ids]
    .mean()
    .reset_index()
)

layers_contributed = (
    anatomical_layer_means
    .groupby(
        [
            "sample_id",
            "disease_group",
        ],
        observed=False,
    )["cortical_layer"]
    .nunique()
    .rename(
        "anatomical_layers_contributed"
    )
    .reset_index()
)

equal_layer_patient_means = (
    equal_layer_patient_means.merge(
        layers_contributed,
        on=[
            "sample_id",
            "disease_group",
        ],
        how="left",
    )
)

if len(
    equal_layer_patient_means
) != EXPECTED_SAMPLES:
    raise RuntimeError(
        "Equal-layer donor table is incomplete."
    )

equal_layer_patient_means.to_csv(
    EQUAL_LAYER_PATIENT_TABLE,
    index=False,
)


# ---------------------------------------------------------------------
# Overall donor-level disease comparisons
# ---------------------------------------------------------------------

patient_statistics_records = []

coverage_lookup = coverage.set_index(
    "program_id"
)

for program_id in program_ids:
    test_result = exact_three_vs_three_test(
        equal_layer_patient_means[
            program_id
        ].to_numpy(),
        equal_layer_patient_means[
            "disease_group"
        ].to_numpy(),
    )

    metadata = coverage_lookup.loc[
        program_id
    ]

    patient_statistics_records.append(
        {
            "program_id": program_id,
            "query_label": metadata[
                "query_label"
            ],
            "program_label": metadata[
                "program_label"
            ],
            "display_label": metadata[
                "display_label"
            ],
            "requested_gene_count": metadata[
                "requested_gene_count"
            ],
            "matched_gene_count": metadata[
                "matched_gene_count"
            ],
            "variable_gene_count": metadata[
                "variable_gene_count"
            ],
            "anatomical_weighting": (
                "equal mean across Layer 1-6 "
                "and White Matter"
            ),
            **test_result,
        }
    )

patient_statistics = pd.DataFrame(
    patient_statistics_records
)

patient_statistics[
    "exact_permutation_fdr"
] = benjamini_hochberg(
    patient_statistics[
        "exact_permutation_p"
    ].to_numpy()
)

patient_statistics[
    "direction"
] = np.where(
    patient_statistics[
        "mean_difference_ad_minus_control"
    ]
    > 0,
    "higher in AD",
    np.where(
        patient_statistics[
            "mean_difference_ad_minus_control"
        ]
        < 0,
        "lower in AD",
        "no difference",
    ),
)

patient_statistics = (
    patient_statistics.sort_values(
        [
            "exact_permutation_p",
            "mean_difference_ad_minus_control",
        ],
        ascending=[
            True,
            False,
        ],
    )
    .reset_index(
        drop=True
    )
)

patient_statistics.to_csv(
    PATIENT_STATISTICS_TABLE,
    index=False,
)


# ---------------------------------------------------------------------
# Layer-specific donor-level comparisons
# ---------------------------------------------------------------------

layer_statistics_records = []

for cortical_layer in ANALYSIS_LAYERS:
    layer_table = (
        sample_layer_means.loc[
            sample_layer_means[
                "cortical_layer"
            ]
            == cortical_layer
        ]
        .copy()
    )

    for program_id in program_ids:
        test_result = (
            exact_three_vs_three_test(
                layer_table[
                    program_id
                ].to_numpy(),
                layer_table[
                    "disease_group"
                ].to_numpy(),
            )
        )

        metadata = coverage_lookup.loc[
            program_id
        ]

        layer_statistics_records.append(
            {
                "cortical_layer": cortical_layer,
                "program_id": program_id,
                "query_label": metadata[
                    "query_label"
                ],
                "program_label": metadata[
                    "program_label"
                ],
                "display_label": metadata[
                    "display_label"
                ],
                **test_result,
            }
        )

layer_statistics = pd.DataFrame(
    layer_statistics_records
)

layer_statistics[
    "exact_permutation_fdr"
] = benjamini_hochberg(
    layer_statistics[
        "exact_permutation_p"
    ].to_numpy()
)

layer_statistics[
    "direction"
] = np.where(
    layer_statistics[
        "mean_difference_ad_minus_control"
    ]
    > 0,
    "higher in AD",
    np.where(
        layer_statistics[
            "mean_difference_ad_minus_control"
        ]
        < 0,
        "lower in AD",
        "no difference",
    ),
)

layer_statistics = (
    layer_statistics.sort_values(
        [
            "exact_permutation_p",
            "cortical_layer",
            "mean_difference_ad_minus_control",
        ],
        ascending=[
            True,
            True,
            False,
        ],
    )
    .reset_index(
        drop=True
    )
)

layer_statistics.to_csv(
    LAYER_STATISTICS_TABLE,
    index=False,
)


# ---------------------------------------------------------------------
# Add analysis metadata and save AnnData
# ---------------------------------------------------------------------

adata.uns[
    "gse220442_developmental_program_scoring"
] = {
    "program_source": str(
        PROGRAM_FILE.resolve()
    ),
    "programs_supplied": int(
        len(programs)
    ),
    "programs_scored": int(
        len(program_ids)
    ),
    "gene_column": gene_column,
    "label_column": label_column,
    "query_column": query_column,
    "score_method": (
        "mean of spot-wise standardized "
        "log-normalized expression with "
        "equal gene weighting"
    ),
    "minimum_matched_genes": (
        MIN_MATCHED_GENES
    ),
    "disease_inference_unit": (
        "donor"
    ),
    "patient_summary_method": (
        "equal mean across Layer 1-6 "
        "and White Matter"
    ),
    "exact_assignments": int(
        math.comb(6, 3)
    ),
    "minimum_exact_p_value": (
        1.0 / math.comb(6, 3)
    ),
    "harmony_used_for_scoring": False,
    "harmony_used_for_disease_testing": False,
}

adata.write_h5ad(
    OUTPUT_H5AD,
    compression="gzip",
)


# ---------------------------------------------------------------------
# Create disease-comparison summary figure
# ---------------------------------------------------------------------

effect_order = (
    patient_statistics
    .sort_values(
        "mean_difference_ad_minus_control",
        ascending=True,
    )["program_id"]
    .tolist()
)

display_lookup = (
    coverage.set_index(
        "program_id"
    )["display_label"]
    .to_dict()
)

sample_order_table = (
    equal_layer_patient_means[
        [
            "sample_id",
            "disease_group",
        ]
    ]
    .copy()
)

sample_order_table[
    "disease_priority"
] = np.where(
    sample_order_table[
        "disease_group"
    ]
    .str.upper()
    == "AD",
    0,
    1,
)

sample_order = (
    sample_order_table
    .sort_values(
        [
            "disease_priority",
            "sample_id",
        ]
    )["sample_id"]
    .tolist()
)

patient_matrix = (
    equal_layer_patient_means
    .set_index("sample_id")
    .loc[
        sample_order,
        effect_order,
    ]
    .T
    .to_numpy()
)

maximum_absolute_score = float(
    np.nanpercentile(
        np.abs(
            patient_matrix
        ),
        98,
    )
)

if (
    not np.isfinite(
        maximum_absolute_score
    )
    or maximum_absolute_score
    <= 0
):
    maximum_absolute_score = 1.0

ordered_statistics = (
    patient_statistics
    .set_index("program_id")
    .loc[effect_order]
)

effect_values = (
    ordered_statistics[
        "mean_difference_ad_minus_control"
    ]
    .to_numpy()
)

effect_colors = np.where(
    effect_values >= 0,
    "#D95F02",
    "#1B9E77",
)

wrapped_labels = [
    textwrap.fill(
        display_lookup[
            program_id
        ],
        width=43,
    )
    for program_id in effect_order
]

fig, axes = plt.subplots(
    1,
    2,
    figsize=(18, 10),
    gridspec_kw={
        "width_ratios": [
            1.25,
            1.0,
        ]
    },
)

fig.suptitle(
    "Developmental-program activity in GSE220442 Alzheimer tissue",
    fontsize=17,
    fontweight="bold",
)

heatmap = axes[0].imshow(
    patient_matrix,
    aspect="auto",
    interpolation="nearest",
    cmap="coolwarm",
    vmin=-maximum_absolute_score,
    vmax=maximum_absolute_score,
)

axes[0].set_xticks(
    np.arange(
        len(sample_order)
    )
)

axes[0].set_xticklabels(
    sample_order,
    rotation=45,
    ha="right",
)

axes[0].set_yticks(
    np.arange(
        len(effect_order)
    )
)

axes[0].set_yticklabels(
    wrapped_labels,
    fontsize=8,
)

axes[0].axvline(
    2.5,
    color="black",
    linewidth=1.5,
)

axes[0].set_title(
    "Equal-layer-weighted donor scores\n"
    "(AD donors left; controls right)"
)

heatmap_colorbar = fig.colorbar(
    heatmap,
    ax=axes[0],
    fraction=0.046,
    pad=0.04,
)

heatmap_colorbar.set_label(
    "Relative program score"
)

y_positions = np.arange(
    len(effect_order)
)

axes[1].barh(
    y_positions,
    effect_values,
    color=effect_colors,
)

axes[1].axvline(
    0.0,
    color="black",
    linewidth=1,
)

axes[1].set_yticks(
    y_positions
)

axes[1].set_yticklabels(
    []
)

# Match the heatmap's top-to-bottom program order.
axes[1].invert_yaxis()

axes[1].set_xlabel(
    "Mean AD minus control score"
)

axes[1].set_title(
    "Donor-level effect estimates"
)

axes[1].grid(
    axis="x",
    alpha=0.25,
)

x_range = (
    np.nanmax(
        effect_values
    )
    - np.nanmin(
        effect_values
    )
)

annotation_offset = (
    0.02 * x_range
    if x_range > 0
    else 0.01
)

for position, program_id in enumerate(
    effect_order
):
    row = ordered_statistics.loc[
        program_id
    ]

    value = float(
        row[
            "mean_difference_ad_minus_control"
        ]
    )

    horizontal_alignment = (
        "left"
        if value >= 0
        else "right"
    )

    text_x = (
        value + annotation_offset
        if value >= 0
        else value - annotation_offset
    )

    axes[1].text(
        text_x,
        position,
        (
            f"p={row['exact_permutation_p']:.2f}; "
            f"g={row['hedges_g_ad_minus_control']:.2f}"
        ),
        va="center",
        ha=horizontal_alignment,
        fontsize=7,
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
# Create spatial atlas for strongest effects
# ---------------------------------------------------------------------

coordinates = resolve_spatial_coordinates(
    adata
)

atlas_programs = (
    patient_statistics.assign(
        absolute_effect=lambda frame: (
            frame[
                "mean_difference_ad_minus_control"
            ].abs()
        )
    )
    .sort_values(
        "absolute_effect",
        ascending=False,
    )
    .head(
        N_SPATIAL_ATLAS_PROGRAMS
    )["program_id"]
    .tolist()
)

figure, axes = plt.subplots(
    len(atlas_programs),
    len(sample_order),
    figsize=(
        3.25 * len(sample_order),
        3.15 * len(atlas_programs),
    ),
    squeeze=False,
    constrained_layout=True,
)

for row_index, program_id in enumerate(
    atlas_programs
):
    all_program_values = (
        adata.obs[
            program_id
        ].to_numpy(
            dtype=float
        )
    )

    color_limit = float(
        np.nanpercentile(
            np.abs(
                all_program_values
            ),
            98,
        )
    )

    if (
        not np.isfinite(
            color_limit
        )
        or color_limit <= 0
    ):
        color_limit = 1.0

    row_scatter = None

    for column_index, sample_id in enumerate(
        sample_order
    ):
        axis = axes[
            row_index,
            column_index,
        ]

        sample_mask = (
            sample_values
            == sample_id
        )

        sample_coordinates = coordinates[
            sample_mask
        ]

        sample_program_values = (
            all_program_values[
                sample_mask
            ]
        )

        row_scatter = axis.scatter(
            sample_coordinates[
                :,
                0,
            ],
            sample_coordinates[
                :,
                1,
            ],
            c=sample_program_values,
            cmap="coolwarm",
            vmin=-color_limit,
            vmax=color_limit,
            s=5,
            linewidths=0,
            rasterized=True,
        )

        axis.invert_yaxis()
        axis.set_aspect(
            "equal"
        )
        axis.set_xticks([])
        axis.set_yticks([])

        if row_index == 0:
            sample_disease = (
                sample_disease_table.loc[
                    sample_disease_table[
                        "sample_id"
                    ]
                    == sample_id,
                    "disease_group",
                ]
                .iloc[0]
            )

            axis.set_title(
                f"{sample_id} | {sample_disease}"
            )

        if column_index == 0:
            axis.set_ylabel(
                textwrap.fill(
                    display_lookup[
                        program_id
                    ],
                    width=35,
                ),
                fontsize=8,
            )

    if row_scatter is not None:
        row_colorbar = figure.colorbar(
            row_scatter,
            ax=list(
                axes[
                    row_index,
                    :,
                ]
            ),
            fraction=0.012,
            pad=0.01,
        )

        row_colorbar.set_label(
            "Program score",
            fontsize=8,
        )

figure.suptitle(
    "Spatial distribution of developmental programs with the largest donor-level effects",
    fontsize=16,
    fontweight="bold",
)

figure.savefig(
    SPATIAL_ATLAS_FIGURE,
    dpi=200,
    bbox_inches="tight",
)

plt.close(figure)


# ---------------------------------------------------------------------
# Prepare validation summary
# ---------------------------------------------------------------------

median_coverage = float(
    coverage[
        "coverage_percentage"
    ].median()
)

minimum_coverage = float(
    coverage[
        "coverage_percentage"
    ].min()
)

significant_overall = int(
    (
        patient_statistics[
            "exact_permutation_fdr"
        ]
        < 0.05
    ).sum()
)

significant_layers = int(
    (
        layer_statistics[
            "exact_permutation_fdr"
        ]
        < 0.05
    ).sum()
)

top_effect = (
    patient_statistics.assign(
        absolute_effect=lambda frame: (
            frame[
                "mean_difference_ad_minus_control"
            ].abs()
        )
    )
    .sort_values(
        "absolute_effect",
        ascending=False,
    )
    .iloc[0]
)

lowest_p = (
    patient_statistics
    .sort_values(
        "exact_permutation_p"
    )
    .iloc[0]
)


# ---------------------------------------------------------------------
# Write validation report
# ---------------------------------------------------------------------

report_lines = [
    "GSE220442 DEVELOPMENTAL-PROGRAM SCORING VALIDATION",
    "==================================================",
    "",
    f"Input AnnData: {INPUT_H5AD}",
    f"Program source: {PROGRAM_FILE}",
    f"Output scored AnnData: {OUTPUT_H5AD}",
    "",
    f"Spots scored: {adata.n_obs:,}",
    f"Genes available: {adata.n_vars:,}",
    f"Samples represented: {len(pd.unique(sample_values))}",
    f"AD donors: 3",
    f"Control donors: 3",
    f"Programs supplied: {len(programs)}",
    f"Programs scored: {len(program_ids)}",
    f"Median gene coverage: {median_coverage:.1f}%",
    f"Minimum gene coverage: {minimum_coverage:.1f}%",
    f"Minimum matched genes required: {MIN_MATCHED_GENES}",
    "",
    "Scoring method:",
    "- Program genes were matched case-insensitively to the normalized Alzheimer expression matrix.",
    "- Each matched gene was standardized across retained spots.",
    "- Program scores are the equal-weight mean of variable matched-gene z-scores.",
    "- Harmony coordinates were not used to calculate program scores.",
    "- Harmony coordinates were not used for disease testing.",
    "",
    "Disease-comparison design:",
    "- Individual donors are the biological replicates.",
    "- Spot-level scores were first averaged within donor and cortical layer.",
    "- Layer 1-6 and White Matter means were equally averaged within each donor.",
    "- Equal layer weighting prevents large anatomical regions from dominating donor means.",
    "- All 20 possible 3-versus-3 donor-label assignments were evaluated.",
    "- The minimum attainable two-sided exact p-value is 0.05.",
    "- Overall and layer-specific p-values received separate BH correction.",
    "",
    f"Overall programs at exact-permutation FDR < 0.05: {significant_overall}/{len(program_ids)}",
    f"Layer-specific comparisons at FDR < 0.05: {significant_layers}/{len(layer_statistics)}",
    (
        "Largest absolute donor-level effect: "
        f"{top_effect['display_label']} "
        f"(AD-control = "
        f"{top_effect['mean_difference_ad_minus_control']:.3f}, "
        f"Hedges g = "
        f"{top_effect['hedges_g_ad_minus_control']:.3f}, "
        f"exact p = "
        f"{top_effect['exact_permutation_p']:.3f})"
    ),
    (
        "Lowest exact p-value: "
        f"{lowest_p['display_label']} "
        f"(p = "
        f"{lowest_p['exact_permutation_p']:.3f}, "
        f"FDR = "
        f"{lowest_p['exact_permutation_fdr']:.3f})"
    ),
    "",
    "Validation checks passed:",
    "- The Script 44 AnnData object and developmental-program table were present.",
    "- Exactly 13 nonredundant developmental programs were supplied.",
    "- All six donors and both disease groups were represented.",
    "- Every program met the minimum matched-gene requirement.",
    "- Constant-expression genes were excluded before scoring.",
    "- All program scores were finite.",
    "- Spot-, donor-, donor-layer-, and equal-layer patient tables were saved.",
    "- Disease testing used donors rather than spots as independent replicates.",
    "- All exact 3-versus-3 patient-label assignments were evaluated.",
    "- Overall and layer-specific p-values received BH correction.",
    "- The normalized expression matrix and existing embeddings were not overwritten.",
    "",
    "Interpretive scope:",
    "- Scores represent relative developmental-program activity within GSE220442.",
    "- Scores do not establish fetal cell identity in adult Alzheimer tissue.",
    "- Similar programs may share genes and should not be treated as independent mechanisms.",
    "- The six-donor design provides limited inferential resolution.",
    "- Exact p-values cannot be smaller than 0.05 with three AD and three controls.",
    "- Effect sizes, consistency across layers, and spatial organization are emphasized.",
    "- Results require independent biological and dataset-level validation.",
    "",
    f"Python version: {platform.python_version()}",
    f"AnnData version: {package_version('anndata')}",
    f"pandas version: {package_version('pandas')}",
    f"NumPy version: {package_version('numpy')}",
    f"SciPy version: {package_version('scipy')}",
    f"matplotlib version: {package_version('matplotlib')}",
    "",
    f"Scored AnnData: {OUTPUT_H5AD}",
    f"Gene coverage table: {COVERAGE_TABLE}",
    f"Spot-score table: {SPOT_SCORE_TABLE}",
    f"Sample-mean table: {SAMPLE_MEAN_TABLE}",
    f"Sample-layer table: {SAMPLE_LAYER_TABLE}",
    f"Equal-layer patient table: {EQUAL_LAYER_PATIENT_TABLE}",
    f"Patient statistics table: {PATIENT_STATISTICS_TABLE}",
    f"Layer statistics table: {LAYER_STATISTICS_TABLE}",
    f"Disease summary figure: {SUMMARY_FIGURE}",
    f"Spatial atlas figure: {SPATIAL_ATLAS_FIGURE}",
]

VALIDATION_REPORT.write_text(
    "\n".join(report_lines) + "\n",
    encoding="utf-8",
)


# ---------------------------------------------------------------------
# Terminal summary
# ---------------------------------------------------------------------

print(
    "GSE220442 developmental-program scoring completed successfully."
)

print(
    f"Programs scored: {len(program_ids)}/{len(programs)}"
)

print(
    f"Median program gene coverage: {median_coverage:.1f}%"
)

print(
    f"Overall programs at exact FDR < 0.05: "
    f"{significant_overall}/{len(program_ids)}"
)

print(
    f"Layer-specific comparisons at FDR < 0.05: "
    f"{significant_layers}/{len(layer_statistics)}"
)

print(
    "Largest absolute effect: "
    f"{top_effect['display_label']} "
    f"(AD-control = "
    f"{top_effect['mean_difference_ad_minus_control']:.3f})"
)

print(
    f"Scored AnnData: {OUTPUT_H5AD}"
)

print(
    f"Validation report: {VALIDATION_REPORT}"
)

print(
    f"Disease summary figure: {SUMMARY_FIGURE}"
)

print(
    f"Spatial atlas figure: {SPATIAL_ATLAS_FIGURE}"
)
#!/usr/bin/env python3
"""
Map CELLxGENE-derived fetal developmental programs onto GSE237183 glioma.

Program scores use the mean of spot-wise standardized log-normalized expression
for matched genes. Spatial autocorrelation is evaluated after removing sample
means, using six-nearest-neighbor graphs constructed within each tissue section.
Disease-group comparisons use equally weighted patient-level summaries and exact
permutation tests, so individual spots are not treated as biological replicates.
"""

from __future__ import annotations

import gc
import math
import platform
import re
import textwrap
from importlib.metadata import version
from itertools import combinations
from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.neighbors import NearestNeighbors


# -----------------------------------------------------------------------------
# 1. Paths and settings
# -----------------------------------------------------------------------------

PROJECT_ROOT = Path.cwd()
ACCESSION = "GSE237183"
RANDOM_SEED = 2026
SPATIAL_NEIGHBORS = 6
N_SPATIAL_PERMUTATIONS = 499
MIN_MATCHED_GENES = 3
N_SPATIAL_ATLAS_PROGRAMS = 4
N_REPRESENTATIVE_SAMPLES_PER_GROUP = 3

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / ACCESSION
TABLE_DIR = PROJECT_ROOT / "results" / "tables"
FIGURE_DIR = PROJECT_ROOT / "results" / "figures"
METADATA_DIR = PROJECT_ROOT / "data" / "metadata"

for directory in (PROCESSED_DIR, TABLE_DIR, FIGURE_DIR, METADATA_DIR):
    directory.mkdir(parents=True, exist_ok=True)

INPUT_H5AD = PROCESSED_DIR / "gse237183_integrated_embedding.h5ad"
PROGRAM_FILE = TABLE_DIR / "cellxgene_developmental_report_pathways_annotated.csv"
SAMPLE_DESIGN_FILE = METADATA_DIR / "gse237183_sample_design.csv"
OUTPUT_H5AD = PROCESSED_DIR / "gse237183_developmental_program_scores.h5ad"

COVERAGE_FILE = TABLE_DIR / "gse237183_developmental_program_gene_coverage.csv"
SPOT_SCORE_FILE = TABLE_DIR / "gse237183_developmental_program_spot_scores.csv"
SAMPLE_MEAN_FILE = TABLE_DIR / "gse237183_developmental_program_sample_means.csv"
PATIENT_MEAN_FILE = TABLE_DIR / "gse237183_developmental_program_patient_means.csv"
SPATIAL_STATISTICS_FILE = (
    TABLE_DIR / "gse237183_developmental_program_spatial_statistics.csv"
)
SAMPLE_SPATIAL_FILE = (
    TABLE_DIR / "gse237183_developmental_program_sample_spatial_statistics.csv"
)
PATIENT_GROUP_FILE = (
    TABLE_DIR / "gse237183_developmental_program_patient_group_statistics.csv"
)
SPATIAL_MAP_SELECTION_FILE = (
    TABLE_DIR / "gse237183_developmental_program_spatial_map_selection.csv"
)

PATIENT_FIGURE = FIGURE_DIR / "gse237183_developmental_program_patient_comparison.png"
SPATIAL_SUMMARY_FIGURE = (
    FIGURE_DIR / "gse237183_developmental_program_spatial_summary.png"
)
SPATIAL_ATLAS_FIGURE = (
    FIGURE_DIR / "gse237183_developmental_program_spatial_atlas.png"
)
VALIDATION_FILE = METADATA_DIR / "gse237183_developmental_program_validation.txt"

EXPECTED_SAMPLES = 19
EXPECTED_PATIENTS = 11
EXPECTED_SPOTS = 36_808
EXPECTED_GENES = 21_942
EXPECTED_PROGRAMS = 13
EXPECTED_IDH_WT_PATIENTS = 5
EXPECTED_IDH_MUTANT_PATIENTS = 6

IDH_WT = "IDH-WT glioblastoma"
IDH_MUTANT = "IDH-mutant glioma"
GROUP_ORDER = [IDH_WT, IDH_MUTANT]

GROUP_COLORS = {
    IDH_WT: "#d95f02",
    IDH_MUTANT: "#1b9e77",
}

QC_COLUMNS = [
    "total_counts",
    "n_genes_by_counts",
    "pct_counts_mt",
]


# -----------------------------------------------------------------------------
# 2. Helper functions
# -----------------------------------------------------------------------------


def choose_column(
    frame: pd.DataFrame,
    candidates: list[str],
    purpose: str,
) -> str:
    for candidate in candidates:
        if candidate in frame.columns:
            return candidate

    raise ValueError(
        f"Could not identify the {purpose} column. Available columns: "
        + ", ".join(frame.columns)
    )


def optional_column(
    frame: pd.DataFrame,
    candidates: list[str],
) -> str | None:
    for candidate in candidates:
        if candidate in frame.columns:
            return candidate

    return None


def parse_gene_list(value: object) -> list[str]:
    if pd.isna(value):
        return []

    genes = [
        gene.strip()
        for gene in re.split(r"[;,|]", str(value))
        if gene.strip()
    ]

    return list(dict.fromkeys(genes))


def bh_adjust(
    p_values: np.ndarray,
) -> np.ndarray:
    p_values = np.asarray(
        p_values,
        dtype=float,
    )

    adjusted = np.full_like(
        p_values,
        np.nan,
        dtype=float,
    )

    valid = np.isfinite(p_values)
    valid_values = p_values[valid]

    if valid_values.size == 0:
        return adjusted

    order = np.argsort(valid_values)
    ranked = valid_values[order]
    n_tests = ranked.size

    corrected = (
        ranked
        * n_tests
        / np.arange(1, n_tests + 1)
    )

    corrected = np.minimum.accumulate(
        corrected[::-1]
    )[::-1]

    corrected = np.clip(
        corrected,
        0.0,
        1.0,
    )

    restored = np.empty_like(corrected)
    restored[order] = corrected
    adjusted[valid] = restored

    return adjusted


def morans_i(
    values: np.ndarray,
    weights: sparse.csr_matrix,
) -> float:
    values = np.asarray(
        values,
        dtype=float,
    )

    centered = values - values.mean()
    denominator = float(
        centered @ centered
    )

    if denominator <= 0:
        return float("nan")

    weight_sum = float(
        weights.sum()
    )

    numerator = float(
        centered @ (weights @ centered)
    )

    return float(
        (values.size / weight_sum)
        * numerator
        / denominator
    )


def center_within_groups(
    values: np.ndarray,
    group_indices: list[np.ndarray],
) -> np.ndarray:
    centered = np.asarray(
        values,
        dtype=float,
    ).copy()

    for indices in group_indices:
        centered[indices] -= (
            centered[indices].mean()
        )

    return centered


def spatial_permutation_p(
    centered_values: np.ndarray,
    weights: sparse.csr_matrix,
    sample_indices: list[np.ndarray],
    observed: float,
    seed: int,
) -> float:
    if not np.isfinite(observed):
        return float("nan")

    rng = np.random.default_rng(seed)
    greater_or_equal = 0

    for _ in range(
        N_SPATIAL_PERMUTATIONS
    ):
        permuted = centered_values.copy()

        for indices in sample_indices:
            permuted[indices] = rng.permutation(
                permuted[indices]
            )

        permuted_i = morans_i(
            permuted,
            weights,
        )

        if (
            np.isfinite(permuted_i)
            and permuted_i >= observed
        ):
            greater_or_equal += 1

    return float(
        (greater_or_equal + 1)
        / (N_SPATIAL_PERMUTATIONS + 1)
    )


def build_sample_blocked_weights(
    coordinates: np.ndarray,
    sample_indices: list[np.ndarray],
) -> sparse.csr_matrix:
    edge_rows: list[int] = []
    edge_columns: list[int] = []

    for indices in sample_indices:
        if indices.size < 2:
            raise RuntimeError(
                "A tissue section contains "
                "fewer than two spots."
            )

        neighbors_to_use = min(
            SPATIAL_NEIGHBORS,
            indices.size - 1,
        )

        model = NearestNeighbors(
            n_neighbors=neighbors_to_use + 1,
            metric="euclidean",
        )

        local_coordinates = (
            coordinates[indices]
        )

        model.fit(local_coordinates)

        neighbor_rows = model.kneighbors(
            local_coordinates,
            return_distance=False,
        )

        for (
            local_source,
            local_neighbors,
        ) in enumerate(neighbor_rows):
            source = int(
                indices[local_source]
            )

            nonself = local_neighbors[
                local_neighbors != local_source
            ]

            for local_target in nonself[
                :neighbors_to_use
            ]:
                target = int(
                    indices[int(local_target)]
                )

                edge_rows.append(source)
                edge_columns.append(target)

    weights = sparse.csr_matrix(
        (
            np.ones(
                len(edge_rows),
                dtype=float,
            ),
            (
                edge_rows,
                edge_columns,
            ),
        ),
        shape=(
            coordinates.shape[0],
            coordinates.shape[0],
        ),
    )

    weights = weights.maximum(
        weights.T
    ).tocsr()

    weights.data[:] = 1.0

    row_sums = np.asarray(
        weights.sum(axis=1)
    ).ravel()

    if np.any(row_sums == 0):
        raise RuntimeError(
            "One or more spots lack "
            "within-sample spatial neighbors."
        )

    weights = (
        sparse.diags(1.0 / row_sums)
        @ weights
    )

    return weights.tocsr()


def safe_spearman(
    x: np.ndarray,
    y: np.ndarray,
) -> float:
    result = spearmanr(
        x,
        y,
        nan_policy="omit",
    )

    value = float(result.statistic)

    if np.isfinite(value):
        return value

    return 0.0


def hedges_g(
    group_one: np.ndarray,
    group_two: np.ndarray,
) -> float:
    group_one = np.asarray(
        group_one,
        dtype=float,
    )

    group_two = np.asarray(
        group_two,
        dtype=float,
    )

    n_one = group_one.size
    n_two = group_two.size
    degrees_freedom = (
        n_one + n_two - 2
    )

    if degrees_freedom <= 0:
        return float("nan")

    pooled_variance = (
        (
            (n_one - 1)
            * group_one.var(ddof=1)
        )
        + (
            (n_two - 1)
            * group_two.var(ddof=1)
        )
    ) / degrees_freedom

    if pooled_variance <= 0:
        return float("nan")

    cohen_d = (
        group_one.mean()
        - group_two.mean()
    ) / math.sqrt(pooled_variance)

    correction = (
        1.0
        - 3.0
        / (
            4.0
            * degrees_freedom
            - 1.0
        )
    )

    return float(
        correction * cohen_d
    )


def exact_patient_permutation_test(
    values: np.ndarray,
    observed_wt_indices: np.ndarray,
) -> tuple[float, float, int]:
    values = np.asarray(
        values,
        dtype=float,
    )

    n_patients = values.size
    n_wt = observed_wt_indices.size

    observed_mask = np.zeros(
        n_patients,
        dtype=bool,
    )

    observed_mask[
        observed_wt_indices
    ] = True

    observed_difference = float(
        values[observed_mask].mean()
        - values[~observed_mask].mean()
    )

    extreme = 0
    total_permutations = 0
    tolerance = 1e-12

    for wt_combination in combinations(
        range(n_patients),
        n_wt,
    ):
        permuted_mask = np.zeros(
            n_patients,
            dtype=bool,
        )

        permuted_mask[
            list(wt_combination)
        ] = True

        difference = float(
            values[permuted_mask].mean()
            - values[~permuted_mask].mean()
        )

        if (
            abs(difference)
            >= abs(observed_difference)
            - tolerance
        ):
            extreme += 1

        total_permutations += 1

    exact_p = float(
        extreme / total_permutations
    )

    return (
        observed_difference,
        exact_p,
        total_permutations,
    )


def standardized_rows(
    frame: pd.DataFrame,
) -> np.ndarray:
    matrix = frame.to_numpy(
        dtype=float
    )

    means = matrix.mean(
        axis=1,
        keepdims=True,
    )

    standard_deviations = matrix.std(
        axis=1,
        ddof=0,
        keepdims=True,
    )

    standard_deviations[
        standard_deviations == 0
    ] = 1.0

    return (
        matrix - means
    ) / standard_deviations


def select_representative_samples(
    sample_metadata: pd.DataFrame,
) -> list[str]:
    selected: list[str] = []

    for disease_group in GROUP_ORDER:
        group_rows = sample_metadata.loc[
            sample_metadata[
                "disease_group"
            ] == disease_group
        ].copy()

        group_median = float(
            group_rows[
                "spot_count"
            ].median()
        )

        group_rows[
            "distance_from_group_median_spots"
        ] = (
            group_rows["spot_count"]
            - group_median
        ).abs()

        group_rows = group_rows.sort_values(
            [
                "distance_from_group_median_spots",
                "gsm",
            ]
        )

        used_patients: set[str] = set()
        group_selected: list[str] = []

        for row in group_rows.itertuples(
            index=False
        ):
            patient_id = str(
                row.patient_id
            )

            if patient_id in used_patients:
                continue

            group_selected.append(
                str(row.gsm)
            )

            used_patients.add(
                patient_id
            )

            if (
                len(group_selected)
                == N_REPRESENTATIVE_SAMPLES_PER_GROUP
            ):
                break

        if (
            len(group_selected)
            < N_REPRESENTATIVE_SAMPLES_PER_GROUP
        ):
            raise RuntimeError(
                "Could not select enough "
                "representative samples for "
                f"{disease_group}."
            )

        selected.extend(group_selected)

    return selected


# -----------------------------------------------------------------------------
# 3. Read and validate inputs
# -----------------------------------------------------------------------------

for required_path in (
    INPUT_H5AD,
    PROGRAM_FILE,
    SAMPLE_DESIGN_FILE,
):
    if not required_path.is_file():
        raise FileNotFoundError(
            "Required input not found: "
            f"{required_path}"
        )

adata = ad.read_h5ad(
    INPUT_H5AD
)

programs = pd.read_csv(
    PROGRAM_FILE
)

design = pd.read_csv(
    SAMPLE_DESIGN_FILE,
    dtype=str,
)

if adata.shape != (
    EXPECTED_SPOTS,
    EXPECTED_GENES,
):
    raise RuntimeError(
        "Expected "
        f"{(EXPECTED_SPOTS, EXPECTED_GENES)}; "
        f"found {adata.shape}."
    )

if design.shape[0] != EXPECTED_SAMPLES:
    raise RuntimeError(
        f"Expected {EXPECTED_SAMPLES} "
        "design rows; found "
        f"{design.shape[0]}."
    )

if design["gsm"].duplicated().any():
    raise RuntimeError(
        "The sample design contains "
        "duplicated accessions."
    )

if (
    design["patient_id"].nunique()
    != EXPECTED_PATIENTS
):
    raise RuntimeError(
        f"Expected {EXPECTED_PATIENTS} "
        "patients; found "
        f"{design['patient_id'].nunique()}."
    )

if len(programs) != EXPECTED_PROGRAMS:
    raise RuntimeError(
        f"Expected {EXPECTED_PROGRAMS} "
        "developmental programs; found "
        f"{len(programs)}."
    )

if "counts" not in adata.layers:
    raise RuntimeError(
        "The integrated object lacks "
        "the preserved raw-count layer."
    )

if "spatial" not in adata.obsm:
    raise RuntimeError(
        "The integrated object lacks "
        "full-resolution coordinates."
    )

for column in [
    "gsm",
    "patient_id",
    "disease_group",
    *QC_COLUMNS,
]:
    if column not in adata.obs.columns:
        raise RuntimeError(
            "The integrated object lacks "
            f"obs['{column}']."
        )

observed_samples = set(
    adata.obs["gsm"].astype(str)
)

if observed_samples != set(
    design["gsm"]
):
    raise RuntimeError(
        "The integrated object and "
        "sample design contain "
        "different samples."
    )

patient_groups = design.groupby(
    "patient_id"
)["disease_group"].nunique()

if not (patient_groups == 1).all():
    raise RuntimeError(
        "At least one patient has "
        "inconsistent disease-group labels."
    )

patient_design = (
    design[
        [
            "patient_id",
            "disease_group",
        ]
    ]
    .drop_duplicates()
    .reset_index(drop=True)
)

patient_group_counts = (
    patient_design[
        "disease_group"
    ].value_counts()
)

if (
    int(
        patient_group_counts.get(
            IDH_WT,
            0,
        )
    )
    != EXPECTED_IDH_WT_PATIENTS
):
    raise RuntimeError(
        "The number of IDH-WT "
        "patients is incorrect."
    )

if (
    int(
        patient_group_counts.get(
            IDH_MUTANT,
            0,
        )
    )
    != EXPECTED_IDH_MUTANT_PATIENTS
):
    raise RuntimeError(
        "The number of IDH-mutant "
        "patients is incorrect."
    )

    # -----------------------------------------------------------------------------
# 4. Identify program fields and calculate spot-level scores
# -----------------------------------------------------------------------------

gene_column = choose_column(
    programs,
    [
        "representative_overlap_genes",
        "overlap_genes",
        "genes",
        "gene_symbols",
    ],
    "program-gene",
)

label_column = choose_column(
    programs,
    [
        "representative_pathway_display",
        "pathway_display",
        "gs_name",
        "representative_pathway",
    ],
    "program-label",
)

query_column = optional_column(
    programs,
    [
        "query_display",
        "query_label",
        "direction_display",
        "query_id",
    ],
)

caution_column = optional_column(
    programs,
    [
        "interpretation_caution",
        "caution_flag",
        "flagged_for_cautious_interpretation",
        "annotation_caution",
    ],
)

programs = (
    programs.copy()
    .reset_index(drop=True)
)

programs["program_id"] = [
    f"devprog_{index:02d}"
    for index in range(
        1,
        len(programs) + 1,
    )
]

programs["program_label"] = (
    programs[label_column].astype(str)
)

programs["query_label"] = (
    programs[query_column].astype(str)
    if query_column
    else "Developmental program"
)

programs["display_label"] = (
    programs["query_label"]
    + ": "
    + programs["program_label"]
)

var_lookup = {
    str(gene).upper(): str(gene)
    for gene in adata.var_names
}

coverage_rows: list[
    dict[str, object]
] = []

score_columns: list[str] = []

print(
    "Scoring CELLxGENE developmental "
    "programs in GSE237183 glioma spots."
)

for program_number, row in enumerate(
    programs.itertuples(index=False),
    start=1,
):
    requested_genes = parse_gene_list(
        getattr(row, gene_column)
    )

    matched_genes = [
        var_lookup[gene.upper()]
        for gene in requested_genes
        if gene.upper() in var_lookup
    ]

    matched_genes = list(
        dict.fromkeys(matched_genes)
    )

    missing_genes = [
        gene
        for gene in requested_genes
        if gene.upper() not in var_lookup
    ]

    constant_genes: list[str] = []

    score_available = (
        len(matched_genes)
        >= MIN_MATCHED_GENES
    )

    if score_available:
        expression = adata[
            :,
            matched_genes,
        ].X

        if sparse.issparse(expression):
            expression = (
                expression.toarray()
            )

        expression = np.asarray(
            expression,
            dtype=float,
        )

        gene_means = expression.mean(
            axis=0
        )

        gene_sds = expression.std(
            axis=0,
            ddof=0,
        )

        variable_mask = gene_sds > 0

        constant_genes = [
            matched_genes[index]
            for index in np.where(
                ~variable_mask
            )[0]
        ]

        if (
            int(variable_mask.sum())
            < MIN_MATCHED_GENES
        ):
            score_available = False

        else:
            standardized = (
                expression[
                    :,
                    variable_mask,
                ]
                - gene_means[
                    variable_mask
                ]
            ) / gene_sds[
                variable_mask
            ]

            adata.obs[
                row.program_id
            ] = standardized.mean(
                axis=1
            )

            score_columns.append(
                row.program_id
            )

    caution_value = (
        str(
            getattr(
                row,
                caution_column,
            )
        )
        if caution_column
        else ""
    )

    coverage_rows.append(
        {
            "program_id": (
                row.program_id
            ),
            "query_label": (
                row.query_label
            ),
            "program_label": (
                row.program_label
            ),
            "display_label": (
                row.display_label
            ),
            "requested_gene_count": (
                len(requested_genes)
            ),
            "matched_gene_count": (
                len(matched_genes)
            ),
            "missing_gene_count": (
                len(missing_genes)
            ),
            "coverage_percent": (
                100.0
                * len(matched_genes)
                / len(requested_genes)
                if requested_genes
                else 0.0
            ),
            "requested_genes": (
                "; ".join(
                    requested_genes
                )
            ),
            "matched_genes": (
                "; ".join(
                    matched_genes
                )
            ),
            "missing_genes": (
                "; ".join(
                    missing_genes
                )
            ),
            "constant_genes_excluded": (
                "; ".join(
                    constant_genes
                )
            ),
            "score_available": (
                score_available
            ),
            "interpretation_caution": (
                caution_value
            ),
        }
    )

    print(
        f"[{program_number:02d}/"
        f"{len(programs):02d}] "
        f"{row.program_label}: "
        f"{len(matched_genes)}/"
        f"{len(requested_genes)} "
        "genes matched"
    )

    if "expression" in locals():
        del expression

    if "standardized" in locals():
        del standardized

    gc.collect()

coverage = pd.DataFrame(
    coverage_rows
)

coverage.to_csv(
    COVERAGE_FILE,
    index=False,
)

available_programs = coverage.loc[
    coverage["score_available"]
].copy()

if (
    len(available_programs)
    != EXPECTED_PROGRAMS
):
    raise RuntimeError(
        f"Expected all {EXPECTED_PROGRAMS} "
        "programs to be scoreable; "
        f"scored {len(available_programs)}."
    )


# -----------------------------------------------------------------------------
# 5. Sample- and patient-level summaries
# -----------------------------------------------------------------------------

sample_metadata = (
    adata.obs[
        [
            "gsm",
            "patient_id",
            "disease_group",
        ]
    ]
    .astype(str)
    .drop_duplicates()
)

sample_spot_counts = (
    adata.obs["gsm"]
    .astype(str)
    .value_counts()
    .rename("spot_count")
)

sample_metadata = (
    sample_metadata.merge(
        sample_spot_counts,
        left_on="gsm",
        right_index=True,
        how="left",
    )
)

sample_metadata = (
    sample_metadata
    .set_index("gsm")
    .loc[design["gsm"]]
    .reset_index()
)

sample_means = (
    adata.obs.assign(
        gsm_string=(
            adata.obs["gsm"]
            .astype(str)
        )
    )
    .groupby(
        "gsm_string",
        observed=True,
    )[score_columns]
    .mean()
    .reset_index()
    .rename(
        columns={
            "gsm_string": "gsm"
        }
    )
)

sample_means = (
    sample_metadata.merge(
        sample_means,
        on="gsm",
        how="left",
    )
)

sample_means.to_csv(
    SAMPLE_MEAN_FILE,
    index=False,
)

patient_means = (
    sample_means.groupby(
        [
            "patient_id",
            "disease_group",
        ],
        observed=True,
    )[score_columns]
    .mean()
    .reset_index()
)

patient_means[
    "sample_count"
] = patient_means[
    "patient_id"
].map(
    sample_means[
        "patient_id"
    ].value_counts()
)

patient_means = (
    patient_design.merge(
        patient_means,
        on=[
            "patient_id",
            "disease_group",
        ],
        how="left",
    )
)

patient_means.to_csv(
    PATIENT_MEAN_FILE,
    index=False,
)

if (
    patient_means.shape[0]
    != EXPECTED_PATIENTS
):
    raise RuntimeError(
        "The patient-level "
        "program-score table is incomplete."
    )


# -----------------------------------------------------------------------------
# 6. Patient-level exact disease-group comparisons
# -----------------------------------------------------------------------------

patient_groups_array = (
    patient_means[
        "disease_group"
    ]
    .astype(str)
    .to_numpy()
)

wt_indices = np.where(
    patient_groups_array == IDH_WT
)[0]

mutant_indices = np.where(
    patient_groups_array == IDH_MUTANT
)[0]

disease_rows: list[
    dict[str, object]
] = []

for program in (
    available_programs.itertuples(
        index=False
    )
):
    values = patient_means[
        program.program_id
    ].to_numpy(dtype=float)

    (
        difference,
        exact_p,
        total_permutations,
    ) = exact_patient_permutation_test(
        values,
        wt_indices,
    )

    wt_values = values[wt_indices]

    mutant_values = values[
        mutant_indices
    ]

    disease_rows.append(
        {
            "program_id": (
                program.program_id
            ),
            "query_label": (
                program.query_label
            ),
            "program_label": (
                program.program_label
            ),
            "display_label": (
                program.display_label
            ),
            "matched_gene_count": (
                program.matched_gene_count
            ),
            "idh_wt_patient_count": (
                wt_values.size
            ),
            "idh_mutant_patient_count": (
                mutant_values.size
            ),
            "idh_wt_mean_score": float(
                wt_values.mean()
            ),
            "idh_mutant_mean_score": float(
                mutant_values.mean()
            ),
            "mean_difference_wt_minus_mutant": (
                difference
            ),
            "hedges_g_wt_minus_mutant": (
                hedges_g(
                    wt_values,
                    mutant_values,
                )
            ),
            "exact_permutation_p": (
                exact_p
            ),
            "exact_label_assignments": (
                total_permutations
            ),
            "higher_mean_group": (
                IDH_WT
                if difference > 0
                else IDH_MUTANT
            ),
            "interpretation_caution": (
                program.interpretation_caution
            ),
        }
    )

patient_group_statistics = (
    pd.DataFrame(disease_rows)
)

patient_group_statistics[
    "exact_permutation_fdr"
] = bh_adjust(
    patient_group_statistics[
        "exact_permutation_p"
    ].to_numpy()
)

patient_group_statistics[
    "disease_associated_fdr_0_05"
] = (
    patient_group_statistics[
        "exact_permutation_fdr"
    ]
    < 0.05
)

patient_group_statistics = (
    patient_group_statistics.sort_values(
        [
            "exact_permutation_fdr",
            "exact_permutation_p",
            "mean_difference_wt_minus_mutant",
        ],
        ascending=[
            True,
            True,
            False,
        ],
    )
    .reset_index(drop=True)
)

patient_group_statistics.to_csv(
    PATIENT_GROUP_FILE,
    index=False,
)


# -----------------------------------------------------------------------------
# 7. Within-sample spatial autocorrelation and QC sensitivity
# -----------------------------------------------------------------------------

coordinates = np.asarray(
    adata.obsm["spatial"],
    dtype=float,
)

sample_values = (
    adata.obs["gsm"]
    .astype(str)
    .to_numpy()
)

sample_order = (
    design["gsm"]
    .astype(str)
    .tolist()
)

sample_indices = [
    np.where(
        sample_values == gsm
    )[0]
    for gsm in sample_order
]

weights = build_sample_blocked_weights(
    coordinates,
    sample_indices,
)

centered_qc = {
    qc_column: center_within_groups(
        adata.obs[
            qc_column
        ].to_numpy(dtype=float),
        sample_indices,
    )
    for qc_column in QC_COLUMNS
}

spatial_rows: list[
    dict[str, object]
] = []

sample_spatial_rows: list[
    dict[str, object]
] = []

print(
    "Testing developmental-program "
    "spatial organization within "
    "tissue sections."
)

for program_number, program in enumerate(
    available_programs.itertuples(
        index=False
    ),
    start=1,
):
    values = adata.obs[
        program.program_id
    ].to_numpy(dtype=float)

    centered_values = (
        center_within_groups(
            values,
            sample_indices,
        )
    )

    pooled_moran = morans_i(
        centered_values,
        weights,
    )

    pooled_p = spatial_permutation_p(
        centered_values,
        weights,
        sample_indices,
        pooled_moran,
        seed=(
            RANDOM_SEED
            + program_number
        ),
    )

    qc_correlations = {
        qc_column: safe_spearman(
            centered_values,
            centered_qc[qc_column],
        )
        for qc_column in QC_COLUMNS
    }

    sample_morans: list[float] = []

    for gsm, indices in zip(
        sample_order,
        sample_indices,
    ):
        sample_weights = weights[
            indices
        ][
            :,
            indices,
        ].tocsr()

        sample_moran = morans_i(
            values[indices],
            sample_weights,
        )

        sample_morans.append(
            sample_moran
        )

        sample_row = (
            sample_metadata.loc[
                sample_metadata[
                    "gsm"
                ] == gsm
            ].iloc[0]
        )

        sample_spatial_rows.append(
            {
                "program_id": (
                    program.program_id
                ),
                "query_label": (
                    program.query_label
                ),
                "program_label": (
                    program.program_label
                ),
                "display_label": (
                    program.display_label
                ),
                "gsm": gsm,
                "patient_id": (
                    sample_row[
                        "patient_id"
                    ]
                ),
                "disease_group": (
                    sample_row[
                        "disease_group"
                    ]
                ),
                "spot_count": int(
                    indices.size
                ),
                "sample_morans_i": (
                    sample_moran
                ),
            }
        )

    finite_sample_morans = np.asarray(
        sample_morans,
        dtype=float,
    )

    finite_sample_morans = (
        finite_sample_morans[
            np.isfinite(
                finite_sample_morans
            )
        ]
    )

    spatial_rows.append(
        {
            "program_id": (
                program.program_id
            ),
            "query_label": (
                program.query_label
            ),
            "program_label": (
                program.program_label
            ),
            "display_label": (
                program.display_label
            ),
            "matched_gene_count": (
                program.matched_gene_count
            ),
            "coverage_percent": (
                program.coverage_percent
            ),
            "pooled_within_sample_morans_i": (
                pooled_moran
            ),
            "spatial_permutation_p": (
                pooled_p
            ),
            "positive_sample_moran_count": int(
                np.sum(
                    finite_sample_morans
                    > 0
                )
            ),
            "samples_with_finite_moran": int(
                finite_sample_morans.size
            ),
            "median_sample_morans_i": float(
                np.median(
                    finite_sample_morans
                )
            ),
            "minimum_sample_morans_i": float(
                np.min(
                    finite_sample_morans
                )
            ),
            "maximum_sample_morans_i": float(
                np.max(
                    finite_sample_morans
                )
            ),
            "within_sample_rho_total_counts": (
                qc_correlations[
                    "total_counts"
                ]
            ),
            "within_sample_rho_detected_genes": (
                qc_correlations[
                    "n_genes_by_counts"
                ]
            ),
            "within_sample_rho_pct_mito": (
                qc_correlations[
                    "pct_counts_mt"
                ]
            ),
            "maximum_absolute_within_sample_qc_correlation": (
                max(
                    abs(value)
                    for value in (
                        qc_correlations.values()
                    )
                )
            ),
            "interpretation_caution": (
                program.interpretation_caution
            ),
        }
    )

    print(
        f"[{program_number:02d}/"
        f"{len(available_programs):02d}] "
        f"{program.program_label}: "
        "Moran's I = "
        f"{pooled_moran:.3f}"
    )

spatial_statistics = pd.DataFrame(
    spatial_rows
)

spatial_statistics[
    "spatial_permutation_fdr"
] = bh_adjust(
    spatial_statistics[
        "spatial_permutation_p"
    ].to_numpy()
)

spatial_statistics[
    "spatially_autocorrelated_fdr_0_05"
] = (
    spatial_statistics[
        "spatial_permutation_fdr"
    ]
    < 0.05
)

spatial_statistics = (
    spatial_statistics.sort_values(
        "pooled_within_sample_morans_i",
        ascending=False,
    )
    .reset_index(drop=True)
)

spatial_statistics.to_csv(
    SPATIAL_STATISTICS_FILE,
    index=False,
)

sample_spatial_statistics = (
    pd.DataFrame(
        sample_spatial_rows
    )
)

sample_spatial_statistics.to_csv(
    SAMPLE_SPATIAL_FILE,
    index=False,
)

# -----------------------------------------------------------------------------
# 8. Save spot scores and scored AnnData
# -----------------------------------------------------------------------------

spot_scores = pd.DataFrame(
    {
        "spot_id": (
            adata.obs_names.astype(str)
        ),
        "gsm": sample_values,
        "patient_id": (
            adata.obs["patient_id"]
            .astype(str)
            .to_numpy()
        ),
        "disease_group": (
            adata.obs["disease_group"]
            .astype(str)
            .to_numpy()
        ),
        "pxl_col_in_fullres": (
            coordinates[:, 0]
        ),
        "pxl_row_in_fullres": (
            coordinates[:, 1]
        ),
    }
)

for program_id in score_columns:
    spot_scores[
        program_id
    ] = adata.obs[
        program_id
    ].to_numpy(dtype=float)

spot_scores.to_csv(
    SPOT_SCORE_FILE,
    index=False,
)

adata.uns[
    "glioma_developmental_program_mapping"
] = {
    "program_source": str(
        PROGRAM_FILE.resolve()
    ),
    "score_method": (
        "mean spot-wise z score of "
        "matched log-normalized genes"
    ),
    "minimum_matched_genes": (
        MIN_MATCHED_GENES
    ),
    "spatial_neighbors_within_sample": (
        SPATIAL_NEIGHBORS
    ),
    "spatial_permutations": (
        N_SPATIAL_PERMUTATIONS
    ),
    "spatial_permutation_scheme": (
        "shuffle sample-centered "
        "scores within sample"
    ),
    "disease_comparison_unit": (
        "patient"
    ),
    "patient_aggregation": (
        "equal mean of sample means "
        "within patient"
    ),
    "disease_permutation_scheme": (
        "all patient-label assignments "
        "preserving 5 IDH-WT and "
        "6 IDH-mutant patients"
    ),
    "harmony_use": (
        "visualization only; program "
        "scores use normalized expression"
    ),
    "random_seed": RANDOM_SEED,
    "programs_scored": int(
        len(available_programs)
    ),
}

adata.write_h5ad(
    OUTPUT_H5AD,
    compression="gzip",
)


# -----------------------------------------------------------------------------
# 9. Patient-level comparison figure
# -----------------------------------------------------------------------------

comparison_order = (
    patient_group_statistics
    .sort_values(
        "mean_difference_wt_minus_mutant",
        ascending=True,
    )["program_id"]
    .tolist()
)

comparison_table = (
    patient_group_statistics
    .set_index("program_id")
    .loc[comparison_order]
)

comparison_labels = [
    textwrap.fill(
        label,
        width=38,
    )
    for label in comparison_table[
        "display_label"
    ]
]

patient_order = (
    patient_means.assign(
        group_order=pd.Categorical(
            patient_means[
                "disease_group"
            ],
            categories=GROUP_ORDER,
            ordered=True,
        )
    )
    .sort_values(
        [
            "group_order",
            "patient_id",
        ]
    )["patient_id"]
    .tolist()
)

patient_matrix = (
    patient_means
    .set_index("patient_id")[
        comparison_order
    ]
    .loc[patient_order]
    .T
)

patient_heatmap = standardized_rows(
    patient_matrix
)

figure, axes = plt.subplots(
    1,
    2,
    figsize=(
        20,
        max(
            8,
            0.62
            * len(comparison_order),
        ),
    ),
    gridspec_kw={
        "width_ratios": [
            1.05,
            1.55,
        ]
    },
    constrained_layout=True,
)

effect_values = comparison_table[
    "mean_difference_wt_minus_mutant"
].to_numpy()

effect_limit = max(
    float(
        np.max(
            np.abs(effect_values)
        )
    ),
    0.1,
)

effect_normalizer = TwoSlopeNorm(
    vmin=-effect_limit,
    vcenter=0.0,
    vmax=effect_limit,
)

effect_colors = plt.get_cmap(
    "coolwarm"
)(
    effect_normalizer(
        effect_values
    )
)

effect_sizes = (
    55
    + 35
    * -np.log10(
        np.maximum(
            comparison_table[
                "exact_permutation_fdr"
            ].to_numpy(),
            1e-6,
        )
    )
)

axes[0].scatter(
    effect_values,
    np.arange(
        len(comparison_order)
    ),
    c=effect_colors,
    s=effect_sizes,
    edgecolor="black",
    linewidth=0.5,
)

axes[0].axvline(
    0,
    color="#666666",
    linestyle="--",
    linewidth=1,
)

axes[0].set_yticks(
    np.arange(
        len(comparison_order)
    )
)

axes[0].set_yticklabels(
    comparison_labels,
    fontsize=8,
)

axes[0].set_xlabel(
    "Patient-level mean difference\n"
    "IDH-WT minus IDH-mutant"
)

axes[0].set_title(
    "Patient-level disease comparison"
)

heatmap = axes[1].imshow(
    patient_heatmap,
    cmap="coolwarm",
    vmin=-2,
    vmax=2,
    aspect="auto",
)

axes[1].set_xticks(
    np.arange(
        len(patient_order)
    )
)

axes[1].set_xticklabels(
    patient_order,
    rotation=45,
    ha="right",
    fontsize=8,
)

axes[1].set_yticks(
    np.arange(
        len(comparison_order)
    )
)

axes[1].set_yticklabels(
    comparison_labels,
    fontsize=8,
)

axes[1].set_title(
    "Relative developmental-program "
    "score by patient"
)

patient_group_lookup = (
    patient_means
    .set_index("patient_id")[
        "disease_group"
    ]
    .astype(str)
)

for tick_label, patient_id in zip(
    axes[1].get_xticklabels(),
    patient_order,
):
    tick_label.set_color(
        GROUP_COLORS[
            patient_group_lookup.loc[
                patient_id
            ]
        ]
    )

colorbar = figure.colorbar(
    heatmap,
    ax=axes[1],
    fraction=0.03,
    pad=0.02,
)

colorbar.set_label(
    "Within-program standardized "
    "patient mean"
)

figure.suptitle(
    "Developmental-program activity "
    "across GSE237183 glioma patients",
    fontsize=17,
    fontweight="bold",
)

figure.savefig(
    PATIENT_FIGURE,
    dpi=250,
    bbox_inches="tight",
)

plt.close(figure)


# -----------------------------------------------------------------------------
# 10. Spatial-statistics and sample-mean figure
# -----------------------------------------------------------------------------

spatial_order = (
    spatial_statistics
    .sort_values(
        "pooled_within_sample_morans_i",
        ascending=True,
    )["program_id"]
    .tolist()
)

spatial_table = (
    spatial_statistics
    .set_index("program_id")
    .loc[spatial_order]
)

spatial_labels = [
    textwrap.fill(
        label,
        width=38,
    )
    for label in spatial_table[
        "display_label"
    ]
]

sample_matrix = (
    sample_means
    .set_index("gsm")[
        spatial_order
    ]
    .loc[sample_order]
    .T
)

sample_heatmap = standardized_rows(
    sample_matrix
)

figure, axes = plt.subplots(
    1,
    2,
    figsize=(
        23,
        max(
            8,
            0.62
            * len(spatial_order),
        ),
    ),
    gridspec_kw={
        "width_ratios": [
            1.0,
            1.8,
        ]
    },
    constrained_layout=True,
)

spatial_significance = -np.log10(
    np.maximum(
        spatial_table[
            "spatial_permutation_fdr"
        ].to_numpy(),
        1e-12,
    )
)

spatial_scatter = axes[0].scatter(
    spatial_table[
        "pooled_within_sample_morans_i"
    ],
    np.arange(
        len(spatial_order)
    ),
    c=spatial_significance,
    s=(
        45
        + 4
        * spatial_table[
            "matched_gene_count"
        ].to_numpy()
    ),
    cmap="viridis",
    edgecolor="black",
    linewidth=0.5,
)

axes[0].axvline(
    0,
    color="#666666",
    linestyle="--",
    linewidth=1,
)

axes[0].set_yticks(
    np.arange(
        len(spatial_order)
    )
)

axes[0].set_yticklabels(
    spatial_labels,
    fontsize=8,
)

axes[0].set_xlabel(
    "Pooled within-sample Moran's I"
)

axes[0].set_title(
    "Within-section spatial organization"
)

colorbar = figure.colorbar(
    spatial_scatter,
    ax=axes[0],
    fraction=0.04,
    pad=0.03,
)

colorbar.set_label(
    "-log10(spatial FDR)"
)

heatmap = axes[1].imshow(
    sample_heatmap,
    cmap="coolwarm",
    vmin=-2,
    vmax=2,
    aspect="auto",
)

axes[1].set_xticks(
    np.arange(
        len(sample_order)
    )
)

axes[1].set_xticklabels(
    sample_order,
    rotation=60,
    ha="right",
    fontsize=7,
)

axes[1].set_yticks(
    np.arange(
        len(spatial_order)
    )
)

axes[1].set_yticklabels(
    spatial_labels,
    fontsize=8,
)

axes[1].set_title(
    "Relative developmental-program "
    "score by tissue section"
)

sample_group_lookup = (
    sample_metadata
    .set_index("gsm")[
        "disease_group"
    ]
    .astype(str)
)

for tick_label, gsm in zip(
    axes[1].get_xticklabels(),
    sample_order,
):
    tick_label.set_color(
        GROUP_COLORS[
            sample_group_lookup.loc[
                gsm
            ]
        ]
    )

colorbar = figure.colorbar(
    heatmap,
    ax=axes[1],
    fraction=0.025,
    pad=0.02,
)

colorbar.set_label(
    "Within-program standardized "
    "sample mean"
)

figure.suptitle(
    "Spatial organization of "
    "developmental programs in "
    "GSE237183 glioma",
    fontsize=17,
    fontweight="bold",
)

figure.savefig(
    SPATIAL_SUMMARY_FIGURE,
    dpi=250,
    bbox_inches="tight",
)

plt.close(figure)

# -----------------------------------------------------------------------------
# 11. Systematically selected spatial atlas
# -----------------------------------------------------------------------------

selected_program_rows: list[
    dict[str, object]
] = []

selected_program_ids: list[str] = []

for program_id in spatial_statistics.head(
    2
)["program_id"]:
    if (
        program_id
        not in selected_program_ids
    ):
        selected_program_ids.append(
            program_id
        )

        selected_program_rows.append(
            {
                "program_id": (
                    program_id
                ),
                "selection_reason": (
                    "high spatial "
                    "autocorrelation"
                ),
            }
        )

effect_ranked = (
    patient_group_statistics.assign(
        absolute_patient_effect=(
            patient_group_statistics[
                "mean_difference_wt_minus_mutant"
            ].abs()
        )
    )
    .sort_values(
        [
            "absolute_patient_effect",
            "exact_permutation_fdr",
        ],
        ascending=[
            False,
            True,
        ],
    )
)

for program_id in effect_ranked[
    "program_id"
]:
    if (
        program_id
        not in selected_program_ids
    ):
        selected_program_ids.append(
            program_id
        )

        selected_program_rows.append(
            {
                "program_id": (
                    program_id
                ),
                "selection_reason": (
                    "large patient-level "
                    "group difference"
                ),
            }
        )

    if (
        len(selected_program_ids)
        == N_SPATIAL_ATLAS_PROGRAMS
    ):
        break

if (
    len(selected_program_ids)
    < N_SPATIAL_ATLAS_PROGRAMS
):
    raise RuntimeError(
        "Could not select enough programs "
        "for the spatial atlas."
    )

selected_samples = (
    select_representative_samples(
        sample_metadata
    )
)

selection_table = (
    pd.DataFrame(
        selected_program_rows
    )
    .merge(
        available_programs[
            [
                "program_id",
                "query_label",
                "program_label",
                "display_label",
            ]
        ],
        on="program_id",
        how="left",
    )
)

selection_table[
    "representative_samples"
] = "; ".join(selected_samples)

selection_table[
    "sample_selection_rule"
] = (
    "three distinct patients per "
    "disease group, selected by "
    "proximity to group median "
    "spot count"
)

selection_table.to_csv(
    SPATIAL_MAP_SELECTION_FILE,
    index=False,
)

figure, axes = plt.subplots(
    len(selected_program_ids),
    len(selected_samples),
    figsize=(
        3.6 * len(selected_samples),
        3.6 * len(selected_program_ids),
    ),
    squeeze=False,
)

available_lookup = (
    available_programs.set_index(
        "program_id"
    )
)

for row_index, program_id in enumerate(
    selected_program_ids
):
    all_values = adata.obs[
        program_id
    ].to_numpy(dtype=float)

    color_limit = max(
        float(
            np.quantile(
                np.abs(all_values),
                0.98,
            )
        ),
        0.1,
    )

    normalizer = TwoSlopeNorm(
        vmin=-color_limit,
        vcenter=0.0,
        vmax=color_limit,
    )

    row_scatter = None

    for column_index, gsm in enumerate(
        selected_samples
    ):
        axis = axes[
            row_index,
            column_index,
        ]

        indices = np.where(
            sample_values == gsm
        )[0]

        spatial_entry = adata.uns[
            "spatial"
        ][gsm]

        lowres_image = spatial_entry[
            "images"
        ]["lowres"]

        lowres_scale = float(
            spatial_entry[
                "scalefactors"
            ][
                "tissue_lowres_scalef"
            ]
        )

        plot_coordinates = (
            coordinates[indices]
            * lowres_scale
        )

        axis.imshow(
            lowres_image
        )

        row_scatter = axis.scatter(
            plot_coordinates[:, 0],
            plot_coordinates[:, 1],
            c=all_values[indices],
            cmap="coolwarm",
            norm=normalizer,
            s=4,
            alpha=0.82,
            linewidths=0,
            rasterized=True,
        )

        axis.set_axis_off()

        if row_index == 0:
            group_short = (
                "IDH-WT"
                if sample_group_lookup.loc[
                    gsm
                ] == IDH_WT
                else "IDH-mutant"
            )

            axis.set_title(
                f"{gsm}\n{group_short}",
                fontsize=9,
            )

        if column_index == 0:
            program_label = str(
                available_lookup.loc[
                    program_id,
                    "display_label",
                ]
            )

            axis.text(
                -0.08,
                0.5,
                textwrap.fill(
                    program_label,
                    width=28,
                ),
                rotation=90,
                va="center",
                ha="right",
                transform=axis.transAxes,
                fontsize=8,
            )

    if row_scatter is not None:
        colorbar = figure.colorbar(
            row_scatter,
            ax=list(
                axes[row_index, :]
            ),
            fraction=0.012,
            pad=0.006,
        )

        colorbar.ax.tick_params(
            labelsize=7
        )

figure.suptitle(
    "Selected developmental-program "
    "landscapes across GSE237183 "
    "glioma sections",
    fontsize=17,
    fontweight="bold",
)

figure.subplots_adjust(
    top=0.93,
    left=0.08,
    right=0.94,
    wspace=0.03,
    hspace=0.10,
)

figure.savefig(
    SPATIAL_ATLAS_FIGURE,
    dpi=250,
    bbox_inches="tight",
)

plt.close(figure)


# -----------------------------------------------------------------------------
# 12. Validate saved object and write report
# -----------------------------------------------------------------------------

saved = ad.read_h5ad(
    OUTPUT_H5AD,
    backed="r",
)

try:
    if saved.shape != adata.shape:
        raise RuntimeError(
            "Saved scored AnnData "
            "dimensions changed."
        )

    if "counts" not in saved.layers:
        raise RuntimeError(
            "Saved scored AnnData lacks "
            "the raw-count layer."
        )

    missing_saved_scores = [
        program_id
        for program_id in score_columns
        if program_id
        not in saved.obs.columns
    ]

    if missing_saved_scores:
        raise RuntimeError(
            "Saved scored AnnData lacks "
            "program scores: "
            f"{missing_saved_scores}"
        )

finally:
    saved.file.close()

significant_spatial = (
    spatial_statistics.loc[
        spatial_statistics[
            "spatially_autocorrelated_fdr_0_05"
        ]
    ]
)

significant_disease = (
    patient_group_statistics.loc[
        patient_group_statistics[
            "disease_associated_fdr_0_05"
        ]
    ]
)

top_spatial = (
    spatial_statistics.iloc[0]
)

top_disease = (
    patient_group_statistics.iloc[0]
)

validation_lines = [
    (
        "GSE237183 DEVELOPMENTAL "
        "PROGRAM MAPPING VALIDATION"
    ),
    (
        "=========================="
        "========================"
    ),
    "",
    (
        "Samples represented: "
        f"{sample_means.shape[0]}"
    ),
    (
        "Patients represented: "
        f"{patient_means.shape[0]}"
    ),
    (
        "IDH-WT glioblastoma patients: "
        f"{EXPECTED_IDH_WT_PATIENTS}"
    ),
    (
        "IDH-mutant glioma patients: "
        f"{EXPECTED_IDH_MUTANT_PATIENTS}"
    ),
    (
        "Spots scored: "
        f"{adata.n_obs:,}"
    ),
    (
        "Genes available: "
        f"{adata.n_vars:,}"
    ),
    (
        "Programs supplied: "
        f"{len(programs)}"
    ),
    (
        "Programs scored: "
        f"{len(available_programs)}"
    ),
    (
        "Median program gene coverage: "
        f"{coverage['coverage_percent'].median():.1f}%"
    ),
    (
        "Minimum matched genes required: "
        f"{MIN_MATCHED_GENES}"
    ),
    "",
    (
        "Within-sample spatial neighbors "
        "requested: "
        f"{SPATIAL_NEIGHBORS}"
    ),
    (
        "Within-sample spatial permutations "
        "per program: "
        f"{N_SPATIAL_PERMUTATIONS}"
    ),
    (
        "Programs with positive spatial "
        "Moran's I at FDR < 0.05: "
        f"{len(significant_spatial)}"
    ),
    (
        "Highest pooled within-sample "
        "Moran's I program: "
        f"{top_spatial['display_label']}"
    ),
    (
        "Highest pooled within-sample "
        "Moran's I: "
        f"{top_spatial['pooled_within_sample_morans_i']:.3f}"
    ),
    "",
    "Patient-level disease comparison:",
    (
        "- Exact patient-label assignments "
        "evaluated per program: "
        f"{int(top_disease['exact_label_assignments'])}"
    ),
    (
        "- Programs associated with disease "
        "group at FDR < 0.05: "
        f"{len(significant_disease)}"
    ),
    (
        "- Lowest-FDR program: "
        f"{top_disease['display_label']}"
    ),
    (
        "- IDH-WT minus IDH-mutant "
        "mean difference: "
        f"{top_disease['mean_difference_wt_minus_mutant']:.3f}"
    ),
    (
        "- Exact permutation FDR: "
        f"{top_disease['exact_permutation_fdr']:.4f}"
    ),
    "",
    "Validation checks passed:",
    (
        "- The 13 nonredundant CELLxGENE "
        "developmental programs were present."
    ),
    (
        "- Program genes were matched against "
        "the 21,942 filtered glioma genes."
    ),
    (
        "- Scores used uncorrected "
        "log-normalized expression and "
        "equal gene weighting."
    ),
    (
        "- Harmony coordinates were not used "
        "to calculate program scores or "
        "disease tests."
    ),
    (
        "- Spatial neighbor edges were "
        "restricted to individual "
        "tissue sections."
    ),
    (
        "- Sample means were removed before "
        "pooled spatial autocorrelation testing."
    ),
    (
        "- Spatial permutations shuffled "
        "scores only within tissue sections."
    ),
    (
        "- Patient scores equally averaged "
        "sample means, preventing large "
        "sections from dominating."
    ),
    (
        "- Disease testing used all exact "
        "patient-label assignments preserving "
        "group sizes."
    ),
    (
        "- Disease and spatial p-values "
        "received separate BH correction."
    ),
    (
        "- Within-sample program-score/QC "
        "correlations were quantified."
    ),
    (
        "- The complete spot, sample, patient, "
        "spatial and disease tables were saved."
    ),
    (
        "- Spatial atlas selections were "
        "recorded in a separate audit table."
    ),
    (
        "- The scored AnnData object was "
        "reopened and structurally verified."
    ),
    "",
    "Interpretive scope:",
    (
        "- Scores represent relative "
        "developmental-program activity "
        "within the glioma dataset."
    ),
    (
        "- They do not establish that glioma "
        "spots are fetal cells or have "
        "identical fetal expression states."
    ),
    (
        "- Programs may share genes and "
        "should not be interpreted as "
        "independent mechanisms."
    ),
    (
        "- The patient sample size is limited "
        "to five IDH-WT and six "
        "IDH-mutant patients."
    ),
    (
        "- Results are associative and require "
        "independent biological validation."
    ),
    "",
    (
        "Python version: "
        f"{platform.python_version()}"
    ),
    (
        "Scanpy version: "
        f"{version('scanpy')}"
    ),
    (
        "AnnData version: "
        f"{version('anndata')}"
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
        "Scored AnnData: "
        f"{OUTPUT_H5AD.resolve()}"
    ),
    (
        "Gene coverage table: "
        f"{COVERAGE_FILE.resolve()}"
    ),
    (
        "Spot-level score table: "
        f"{SPOT_SCORE_FILE.resolve()}"
    ),
    (
        "Sample-mean table: "
        f"{SAMPLE_MEAN_FILE.resolve()}"
    ),
    (
        "Patient-mean table: "
        f"{PATIENT_MEAN_FILE.resolve()}"
    ),
    (
        "Spatial-statistics table: "
        f"{SPATIAL_STATISTICS_FILE.resolve()}"
    ),
    (
        "Per-sample spatial table: "
        f"{SAMPLE_SPATIAL_FILE.resolve()}"
    ),
    (
        "Patient-group table: "
        f"{PATIENT_GROUP_FILE.resolve()}"
    ),
    (
        "Spatial-map selection table: "
        f"{SPATIAL_MAP_SELECTION_FILE.resolve()}"
    ),
    (
        "Patient comparison figure: "
        f"{PATIENT_FIGURE.resolve()}"
    ),
    (
        "Spatial summary figure: "
        f"{SPATIAL_SUMMARY_FIGURE.resolve()}"
    ),
    (
        "Spatial atlas figure: "
        f"{SPATIAL_ATLAS_FIGURE.resolve()}"
    ),
]

VALIDATION_FILE.write_text(
    "\n".join(
        validation_lines
    ) + "\n",
    encoding="utf-8",
)

print(
    "GSE237183 developmental-program "
    "mapping completed successfully."
)

print(
    "Programs scored: "
    f"{len(available_programs)}"
)

print(
    "Median program gene coverage: "
    f"{coverage['coverage_percent'].median():.1f}%"
)

print(
    "Programs spatially autocorrelated "
    "at FDR < 0.05: "
    f"{len(significant_spatial)}"
)

print(
    "Programs associated with disease "
    "group at patient-level FDR < 0.05: "
    f"{len(significant_disease)}"
)

print(
    "Top spatial program: "
    f"{top_spatial['display_label']} "
    "(Moran's I = "
    f"{top_spatial['pooled_within_sample_morans_i']:.3f})"
)

print(
    "Lowest-FDR disease comparison: "
    f"{top_disease['display_label']} "
    "(FDR = "
    f"{top_disease['exact_permutation_fdr']:.4f})"
)

print(
    "Scored AnnData: "
    f"{OUTPUT_H5AD.resolve()}"
)

print(
    "Validation report: "
    f"{VALIDATION_FILE.resolve()}"
)

print(
    "Patient comparison figure: "
    f"{PATIENT_FIGURE.resolve()}"
)

print(
    "Spatial summary figure: "
    f"{SPATIAL_SUMMARY_FIGURE.resolve()}"
)

print(
    "Spatial atlas figure: "
    f"{SPATIAL_ATLAS_FIGURE.resolve()}"
)
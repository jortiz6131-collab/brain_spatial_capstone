#!/usr/bin/env python3
"""
Characterize the biology underlying GSE262082 developmental-program maps.

This script performs three complementary analyses:
1. Scores broad fetal-cortex marker panels without assigning definitive cell types.
2. Tests individual genes contributing to the CELLxGENE developmental programs.
3. Recalculates program spatial autocorrelation after adjustment for computational
   tissue section and spot-level quality-control measures.

The marker panels provide descriptive biological evidence for mixed-cell Visium
spots. They are not treated as single-cell identities or anatomical annotations.
"""

from __future__ import annotations

import math
import re
import textwrap
from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import kruskal, spearmanr
from sklearn.neighbors import NearestNeighbors


# -----------------------------------------------------------------------------
# 1. Paths and settings
# -----------------------------------------------------------------------------

PROJECT_ROOT = Path.cwd()
ACCESSION = "GSE262082"
RANDOM_SEED = 2026
SPATIAL_NEIGHBORS = 6
PROGRAM_PERMUTATIONS = 499
PANEL_PERMUTATIONS = 499
GENE_PERMUTATIONS = 199
MIN_PANEL_GENES = 3
MAX_PRIORITY_GENES = 12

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
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

INPUT_H5AD = (
    PROCESSED_DIR
    / "gse262082_spatial_program_scores.h5ad"
)

OUTPUT_H5AD = (
    PROCESSED_DIR
    / "gse262082_spatial_biological_characterization.h5ad"
)

PROGRAM_FILE = (
    TABLE_DIR
    / "cellxgene_developmental_report_pathways_annotated.csv"
)

PROGRAM_STATISTICS_FILE = (
    TABLE_DIR
    / "gse262082_developmental_program_spatial_statistics.csv"
)

PANEL_COVERAGE_FILE = (
    TABLE_DIR
    / "gse262082_fetal_cortex_marker_panel_coverage.csv"
)

PANEL_SCORE_FILE = (
    TABLE_DIR
    / "gse262082_fetal_cortex_marker_panel_scores.csv"
)

PANEL_STATISTICS_FILE = (
    TABLE_DIR
    / "gse262082_fetal_cortex_marker_panel_statistics.csv"
)

PANEL_SECTION_MEANS_FILE = (
    TABLE_DIR
    / "gse262082_fetal_cortex_marker_panel_section_means.csv"
)

PROGRAM_SENSITIVITY_FILE = (
    TABLE_DIR
    / "gse262082_program_qc_adjusted_spatial_sensitivity.csv"
)

GENE_STATISTICS_FILE = (
    TABLE_DIR
    / "gse262082_developmental_program_gene_spatial_statistics.csv"
)

PRIORITY_GENE_FILE = (
    TABLE_DIR
    / "gse262082_priority_spatial_developmental_genes.csv"
)

PANEL_MAP_FIGURE = (
    FIGURE_DIR
    / "gse262082_fetal_cortex_marker_panel_spatial_maps.png"
)

PANEL_SUMMARY_FIGURE = (
    FIGURE_DIR
    / "gse262082_fetal_cortex_marker_panel_summary.png"
)

PROGRAM_SENSITIVITY_FIGURE = (
    FIGURE_DIR
    / "gse262082_program_qc_adjusted_spatial_sensitivity.png"
)

PRIORITY_GENE_FIGURE = (
    FIGURE_DIR
    / "gse262082_priority_developmental_gene_spatial_maps.png"
)

VALIDATION_FILE = (
    METADATA_DIR
    / "gse262082_spatial_biological_characterization_validation.txt"
)


# -----------------------------------------------------------------------------
# 2. Broad fetal-cortex marker panels
# -----------------------------------------------------------------------------

# These panels describe broad fetal-cortex cellular programs.
# Overlap between panels is intentional because Visium spots contain mixtures
# of cells and developmental states. The results are marker-panel evidence,
# not definitive cell-type assignments.

MARKER_PANELS = {
    "Radial glia and neural progenitors": [
        "SOX2",
        "PAX6",
        "HES1",
        "HES5",
        "VIM",
        "FABP7",
        "SLC1A3",
        "GLI3",
    ],
    "Intermediate progenitors": [
        "EOMES",
        "HES6",
        "NEUROG2",
        "INSM1",
        "NHLH1",
        "NEUROD4",
    ],
    "Cycling progenitors": [
        "MKI67",
        "TOP2A",
        "CENPF",
        "UBE2C",
        "CDC20",
        "PCNA",
        "MCM2",
        "MCM5",
    ],
    "Immature and migrating neurons": [
        "DCX",
        "TUBB3",
        "NEUROD1",
        "NEUROD2",
        "STMN2",
        "GAP43",
        "ROBO2",
        "UNC5D",
    ],
    "Excitatory neurons": [
        "SLC17A7",
        "SATB2",
        "TBR1",
        "BCL11B",
        "CUX1",
        "CUX2",
        "FOXP2",
        "CAMK2B",
    ],
    "Inhibitory interneurons": [
        "GAD1",
        "GAD2",
        "DLX1",
        "DLX2",
        "DLX5",
        "DLX6",
        "SLC6A1",
        "ARX",
    ],
    "Astroglial": [
        "GFAP",
        "AQP4",
        "ALDH1L1",
        "S100B",
        "SLC1A3",
        "SOX9",
        "GLUL",
    ],
    "Oligodendrocyte lineage": [
        "OLIG1",
        "OLIG2",
        "PDGFRA",
        "CSPG4",
        "SOX10",
        "NKX2-2",
        "MBP",
        "PLP1",
    ],
    "Microglia": [
        "AIF1",
        "C1QA",
        "C1QB",
        "C1QC",
        "CX3CR1",
        "P2RY12",
        "TYROBP",
        "CSF1R",
    ],
    "Endothelial": [
        "PECAM1",
        "VWF",
        "EMCN",
        "KDR",
        "CLDN5",
        "RAMP2",
        "EGFL7",
    ],
    "Pericyte and mural": [
        "RGS5",
        "CSPG4",
        "MCAM",
        "PDGFRB",
        "COL4A1",
        "COL4A2",
        "NOTCH3",
        "DES",
    ],
}


# -----------------------------------------------------------------------------
# 3. Helper functions
# -----------------------------------------------------------------------------


def choose_column(
    frame: pd.DataFrame,
    candidates: list[str],
    purpose: str,
) -> str:
    """Return the first available candidate column."""

    for candidate in candidates:
        if candidate in frame.columns:
            return candidate

    raise ValueError(
        f"Could not identify the {purpose} column. "
        f"Available columns: {', '.join(frame.columns)}"
    )


def optional_column(
    frame: pd.DataFrame,
    candidates: list[str],
) -> str | None:
    """Return the first available optional column."""

    for candidate in candidates:
        if candidate in frame.columns:
            return candidate

    return None


def parse_gene_list(value: object) -> list[str]:
    """Parse semicolon-, comma-, or pipe-delimited genes."""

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


def safe_name(label: str) -> str:
    """Create a stable identifier from a display label."""

    value = re.sub(
        r"[^A-Za-z0-9]+",
        "_",
        label,
    )

    return value.strip("_").lower()


def bh_adjust(
    p_values: np.ndarray,
) -> np.ndarray:
    """Perform Benjamini-Hochberg FDR correction."""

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
    values = p_values[valid]

    if len(values) == 0:
        return adjusted

    order = np.argsort(values)
    ranked = values[order]
    n_tests = len(ranked)

    corrected = (
        ranked
        * n_tests
        / np.arange(
            1,
            n_tests + 1,
        )
    )

    corrected = np.minimum.accumulate(
        corrected[::-1]
    )[::-1]

    corrected = np.clip(
        corrected,
        0.0,
        1.0,
    )

    restored = np.empty_like(
        corrected
    )

    restored[order] = corrected
    adjusted[valid] = restored

    return adjusted


def dense_values(
    adata_object: ad.AnnData,
    gene: str,
) -> np.ndarray:
    """Extract one gene as a dense vector."""

    values = adata_object[:, gene].X

    if sparse.issparse(values):
        values = values.toarray()

    return np.asarray(
        values,
        dtype=float,
    ).ravel()


def morans_i(
    values: np.ndarray,
    weights: sparse.csr_matrix,
) -> float:
    """Calculate Moran's I."""

    values = np.asarray(
        values,
        dtype=float,
    )

    centered = values - values.mean()

    denominator = float(
        centered @ centered
    )

    if denominator == 0:
        return float("nan")

    numerator = float(
        centered @ (
            weights @ centered
        )
    )

    weight_sum = float(
        weights.sum()
    )

    return float(
        (len(values) / weight_sum)
        * numerator
        / denominator
    )


def stratified_permutation_p(
    values: np.ndarray,
    weights: sparse.csr_matrix,
    section_indices: list[np.ndarray],
    observed: float,
    permutations: int,
    seed: int,
) -> float:
    """
    Perform a one-sided Moran permutation test.

    Shuffling is restricted within each computational tissue section.
    """

    if not np.isfinite(observed):
        return float("nan")

    rng = np.random.default_rng(seed)
    greater_or_equal = 0

    for _ in range(permutations):
        permuted = np.asarray(
            values,
            dtype=float,
        ).copy()

        for indices in section_indices:
            permuted[indices] = (
                rng.permutation(
                    permuted[indices]
                )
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
        / (permutations + 1)
    )


def section_test(
    values: np.ndarray,
    section_indices: list[np.ndarray],
) -> tuple[float, float, float]:
    """
    Calculate a Kruskal-Wallis section test and epsilon-squared effect size.
    """

    groups = [
        values[indices]
        for indices in section_indices
    ]

    try:
        result = kruskal(*groups)

        epsilon_squared = max(
            0.0,
            float(
                (
                    result.statistic
                    - len(groups)
                    + 1
                )
                / (
                    len(values)
                    - len(groups)
                )
            ),
        )

        return (
            float(result.statistic),
            float(result.pvalue),
            epsilon_squared,
        )

    except ValueError:
        return (
            float("nan"),
            float("nan"),
            float("nan"),
        )


def qc_correlations(
    values: np.ndarray,
    obs: pd.DataFrame,
) -> dict[str, float]:
    """Calculate correlations with spot-level QC measures."""

    results = {}

    for metric in (
        "total_counts",
        "n_genes_by_counts",
        "pct_counts_mt",
    ):
        rho, _ = spearmanr(
            values,
            obs[metric].to_numpy(
                dtype=float
            ),
        )

        results[metric] = (
            float(rho)
            if np.isfinite(rho)
            else float("nan")
        )

    return results


def residualize(
    values: np.ndarray,
    design: np.ndarray,
) -> tuple[np.ndarray, float]:
    """
    Remove linear associations with the design matrix.

    Returns model residuals and ordinary R-squared.
    """

    values = np.asarray(
        values,
        dtype=float,
    )

    coefficients, _, _, _ = (
        np.linalg.lstsq(
            design,
            values,
            rcond=None,
        )
    )

    fitted = design @ coefficients
    residuals = values - fitted

    total_sum_squares = float(
        (
            (
                values
                - values.mean()
            )
            ** 2
        ).sum()
    )

    residual_sum_squares = float(
        (
            residuals
            ** 2
        ).sum()
    )

    r_squared = (
        1.0
        - residual_sum_squares
        / total_sum_squares
        if total_sum_squares > 0
        else float("nan")
    )

    return residuals, r_squared


# -----------------------------------------------------------------------------
# 4. Read and validate inputs
# -----------------------------------------------------------------------------

for required_file in (
    INPUT_H5AD,
    PROGRAM_FILE,
    PROGRAM_STATISTICS_FILE,
):
    if not required_file.exists():
        raise FileNotFoundError(
            f"Required input was not found: "
            f"{required_file}"
        )

adata = ad.read_h5ad(
    INPUT_H5AD
)

programs = pd.read_csv(
    PROGRAM_FILE
)

program_statistics = pd.read_csv(
    PROGRAM_STATISTICS_FILE
)

required_obs_columns = {
    "spatial_section",
    "total_counts",
    "n_genes_by_counts",
    "pct_counts_mt",
}

missing_obs = (
    required_obs_columns
    .difference(
        adata.obs.columns
    )
)

if missing_obs:
    raise ValueError(
        "Missing required spot fields: "
        f"{sorted(missing_obs)}"
    )

if "spatial" not in adata.obsm:
    raise ValueError(
        "The AnnData object lacks "
        "full-resolution spatial coordinates."
    )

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
    programs[label_column]
    .astype(str)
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

missing_program_scores = [
    program_id
    for program_id
    in programs["program_id"]
    if program_id
    not in adata.obs.columns
]

if missing_program_scores:
    raise ValueError(
        "Missing developmental-program "
        "score columns: "
        f"{missing_program_scores}"
    )


# -----------------------------------------------------------------------------
# 5. Build the section-blocked spatial graph
# -----------------------------------------------------------------------------

coordinates = np.asarray(
    adata.obsm["spatial"],
    dtype=float,
)

section_values = (
    adata.obs["spatial_section"]
    .astype(str)
    .to_numpy()
)

section_names = list(
    pd.unique(
        section_values
    )
)

section_indices = [
    np.where(
        section_values == section
    )[0]
    for section in section_names
]

edge_rows: list[int] = []
edge_columns: list[int] = []

for indices in section_indices:
    if len(indices) < 2:
        continue

    neighbors_to_use = min(
        SPATIAL_NEIGHBORS,
        len(indices) - 1,
    )

    model = NearestNeighbors(
        n_neighbors=neighbors_to_use,
        metric="euclidean",
    )

    model.fit(
        coordinates[indices]
    )

    local_neighbors = (
        model.kneighbors(
            return_distance=False
        )
    )

    for local_row, neighbor_rows in enumerate(
        local_neighbors
    ):
        source = int(
            indices[local_row]
        )

        for local_neighbor in neighbor_rows:
            target = int(
                indices[local_neighbor]
            )

            if source != target:
                edge_rows.append(source)
                edge_columns.append(target)

weights = sparse.csr_matrix(
    (
        np.ones(
            len(edge_rows)
        ),
        (
            edge_rows,
            edge_columns,
        ),
    ),
    shape=(
        adata.n_obs,
        adata.n_obs,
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
    raise ValueError(
        "One or more spots had no "
        "within-section spatial neighbors."
    )

weights = (
    sparse.diags(
        1.0 / row_sums
    )
    @ weights
)

weights = weights.tocsr()


# -----------------------------------------------------------------------------
# 6. Score broad fetal-cortex marker panels
# -----------------------------------------------------------------------------

var_lookup = {
    str(gene).upper(): str(gene)
    for gene in adata.var_names
}

panel_coverage_rows = []
panel_statistics_rows = []
panel_section_rows = []
available_panels = []

for panel_index, (
    panel_label,
    requested_genes,
) in enumerate(
    MARKER_PANELS.items()
):
    panel_id = (
        "panel_"
        + safe_name(panel_label)
    )

    matched_genes = [
        var_lookup[gene.upper()]
        for gene in requested_genes
        if gene.upper() in var_lookup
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

    usable = (
        len(matched_genes)
        >= MIN_PANEL_GENES
    )

    constant_genes: list[str] = []

    if usable:
        expression = (
            adata[
                :,
                matched_genes,
            ].X
        )

        if sparse.issparse(
            expression
        ):
            expression = (
                expression.toarray()
            )

        expression = np.asarray(
            expression,
            dtype=float,
        )

        gene_means = (
            expression.mean(axis=0)
        )

        gene_sds = (
            expression.std(
                axis=0,
                ddof=0,
            )
        )

        variable_mask = (
            gene_sds > 0
        )

        constant_genes = [
            matched_genes[index]
            for index
            in np.where(
                ~variable_mask
            )[0]
        ]

        if (
            int(
                variable_mask.sum()
            )
            < MIN_PANEL_GENES
        ):
            usable = False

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

            scores = (
                standardized.mean(
                    axis=1
                )
            )

            adata.obs[
                panel_id
            ] = scores

            available_panels.append(
                {
                    "panel_id": panel_id,
                    "panel_label": panel_label,
                    "matched_gene_count": int(
                        variable_mask.sum()
                    ),
                }
            )

            observed_moran = morans_i(
                scores,
                weights,
            )

            moran_p = (
                stratified_permutation_p(
                    scores,
                    weights,
                    section_indices,
                    observed_moran,
                    PANEL_PERMUTATIONS,
                    RANDOM_SEED
                    + 1000
                    + panel_index,
                )
            )

            (
                section_h,
                section_p,
                epsilon_squared,
            ) = section_test(
                scores,
                section_indices,
            )

            correlations = (
                qc_correlations(
                    scores,
                    adata.obs,
                )
            )

            finite_correlations = [
                abs(value)
                for value
                in correlations.values()
                if np.isfinite(value)
            ]

            panel_statistics_rows.append(
                {
                    "panel_id": panel_id,
                    "panel_label": panel_label,
                    "matched_gene_count": int(
                        variable_mask.sum()
                    ),
                    "morans_i": observed_moran,
                    "morans_i_permutation_p": moran_p,
                    "section_kruskal_h": section_h,
                    "section_kruskal_p": section_p,
                    "section_epsilon_squared": (
                        epsilon_squared
                    ),
                    "rho_total_counts": (
                        correlations[
                            "total_counts"
                        ]
                    ),
                    "rho_detected_genes": (
                        correlations[
                            "n_genes_by_counts"
                        ]
                    ),
                    "rho_pct_mito": (
                        correlations[
                            "pct_counts_mt"
                        ]
                    ),
                    "maximum_absolute_qc_correlation": (
                        max(
                            finite_correlations
                        )
                        if finite_correlations
                        else float("nan")
                    ),
                }
            )

            for section, indices in zip(
                section_names,
                section_indices,
            ):
                panel_section_rows.append(
                    {
                        "panel_id": panel_id,
                        "panel_label": (
                            panel_label
                        ),
                        "spatial_section": (
                            section
                        ),
                        "spot_count": (
                            len(indices)
                        ),
                        "mean_panel_score": float(
                            scores[
                                indices
                            ].mean()
                        ),
                        "median_panel_score": float(
                            np.median(
                                scores[
                                    indices
                                ]
                            )
                        ),
                        "standard_deviation": float(
                            scores[
                                indices
                            ].std(
                                ddof=1
                            )
                        ),
                    }
                )

    panel_coverage_rows.append(
        {
            "panel_id": panel_id,
            "panel_label": panel_label,
            "requested_gene_count": len(
                requested_genes
            ),
            "matched_gene_count": len(
                matched_genes
            ),
            "missing_gene_count": len(
                missing_genes
            ),
            "coverage_percent": (
                100.0
                * len(matched_genes)
                / len(requested_genes)
            ),
            "requested_genes": "; ".join(
                requested_genes
            ),
            "matched_genes": "; ".join(
                matched_genes
            ),
            "missing_genes": "; ".join(
                missing_genes
            ),
            "constant_genes_excluded": "; ".join(
                constant_genes
            ),
            "score_available": usable,
        }
    )

panel_coverage = pd.DataFrame(
    panel_coverage_rows
)

panel_coverage.to_csv(
    PANEL_COVERAGE_FILE,
    index=False,
)

panel_statistics = pd.DataFrame(
    panel_statistics_rows
)

if panel_statistics.empty:
    raise ValueError(
        "No fetal-cortex marker panel "
        "had enough matched variable genes."
    )

panel_statistics[
    "morans_i_fdr"
] = bh_adjust(
    panel_statistics[
        "morans_i_permutation_p"
    ].to_numpy()
)

panel_statistics[
    "section_kruskal_fdr"
] = bh_adjust(
    panel_statistics[
        "section_kruskal_p"
    ].to_numpy()
)

panel_statistics[
    "spatially_autocorrelated_fdr_0_05"
] = (
    panel_statistics[
        "morans_i_fdr"
    ]
    < 0.05
)

panel_statistics[
    "section_associated_fdr_0_05"
] = (
    panel_statistics[
        "section_kruskal_fdr"
    ]
    < 0.05
)

panel_statistics = (
    panel_statistics
    .sort_values(
        "morans_i",
        ascending=False,
    )
)

panel_statistics.to_csv(
    PANEL_STATISTICS_FILE,
    index=False,
)

panel_section_means = pd.DataFrame(
    panel_section_rows
)

panel_section_means.to_csv(
    PANEL_SECTION_MEANS_FILE,
    index=False,
)

panel_score_output = pd.DataFrame(
    {
        "barcode": (
            adata.obs_names
            .astype(str)
        ),
        "spatial_section": (
            section_values
        ),
        "pxl_col_in_fullres": (
            coordinates[:, 0]
        ),
        "pxl_row_in_fullres": (
            coordinates[:, 1]
        ),
    }
)

for panel in available_panels:
    panel_score_output[
        panel["panel_id"]
    ] = (
        adata.obs[
            panel["panel_id"]
        ].to_numpy()
    )

panel_score_output.to_csv(
    PANEL_SCORE_FILE,
    index=False,
)


# -----------------------------------------------------------------------------
# 7. Adjust developmental programs for section and QC measures
# -----------------------------------------------------------------------------

qc_matrix = (
    adata.obs[
        [
            "total_counts",
            "n_genes_by_counts",
            "pct_counts_mt",
        ]
    ]
    .to_numpy(
        dtype=float
    )
)

qc_means = (
    qc_matrix.mean(axis=0)
)

qc_sds = (
    qc_matrix.std(
        axis=0,
        ddof=0,
    )
)

qc_sds[
    qc_sds == 0
] = 1.0

qc_standardized = (
    qc_matrix - qc_means
) / qc_sds

section_dummies = (
    pd.get_dummies(
        adata.obs[
            "spatial_section"
        ].astype(str),
        drop_first=True,
        dtype=float,
    )
    .to_numpy()
)

full_design = np.column_stack(
    [
        np.ones(
            adata.n_obs
        ),
        qc_standardized,
        section_dummies,
    ]
)

program_sensitivity_rows = []

for program_index, program in enumerate(
    programs.itertuples(
        index=False
    )
):
    values = (
        adata.obs[
            program.program_id
        ]
        .to_numpy(
            dtype=float
        )
    )

    (
        adjusted_values,
        full_r_squared,
    ) = residualize(
        values,
        full_design,
    )

    adjusted_moran = morans_i(
        adjusted_values,
        weights,
    )

    adjusted_p = (
        stratified_permutation_p(
            adjusted_values,
            weights,
            section_indices,
            adjusted_moran,
            PROGRAM_PERMUTATIONS,
            RANDOM_SEED
            + 2000
            + program_index,
        )
    )

    raw_row = (
        program_statistics.loc[
            program_statistics[
                "program_id"
            ]
            == program.program_id
        ]
    )

    if len(raw_row) != 1:
        raise ValueError(
            "Could not uniquely match "
            f"{program.program_id} "
            "to the Script 29 statistics."
        )

    raw_moran = float(
        raw_row[
            "morans_i"
        ].iloc[0]
    )

    program_sensitivity_rows.append(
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
            "raw_morans_i": (
                raw_moran
            ),
            "adjusted_morans_i": (
                adjusted_moran
            ),
            "adjusted_morans_i_permutation_p": (
                adjusted_p
            ),
            "adjusted_to_raw_moran_ratio": (
                adjusted_moran
                / raw_moran
                if raw_moran != 0
                else float("nan")
            ),
            "variance_explained_by_section_and_qc": (
                full_r_squared
            ),
        }
    )

program_sensitivity = pd.DataFrame(
    program_sensitivity_rows
)

program_sensitivity[
    "adjusted_morans_i_fdr"
] = bh_adjust(
    program_sensitivity[
        "adjusted_morans_i_permutation_p"
    ].to_numpy()
)

program_sensitivity[
    "adjusted_spatial_signal_fdr_0_05"
] = (
    (
        program_sensitivity[
            "adjusted_morans_i_fdr"
        ]
        < 0.05
    )
    & (
        program_sensitivity[
            "adjusted_morans_i"
        ]
        > 0
    )
)

program_sensitivity = (
    program_sensitivity
    .sort_values(
        "adjusted_morans_i",
        ascending=False,
    )
)

program_sensitivity.to_csv(
    PROGRAM_SENSITIVITY_FILE,
    index=False,
)


# -----------------------------------------------------------------------------
# 8. Test individual genes in the developmental programs
# -----------------------------------------------------------------------------

gene_to_program_ids: dict[
    str,
    set[str],
] = {}

gene_to_program_labels: dict[
    str,
    set[str],
] = {}

for program in programs.itertuples(
    index=False
):
    program_genes = parse_gene_list(
        getattr(
            program,
            gene_column,
        )
    )

    for gene in program_genes:
        upper_gene = gene.upper()

        if upper_gene in var_lookup:
            matched_gene = (
                var_lookup[
                    upper_gene
                ]
            )

            gene_to_program_ids.setdefault(
                matched_gene,
                set(),
            ).add(
                program.program_id
            )

            gene_to_program_labels.setdefault(
                matched_gene,
                set(),
            ).add(
                program.program_label
            )

gene_statistics_rows = []

program_genes = sorted(
    gene_to_program_ids
)

for gene_index, gene in enumerate(
    program_genes
):
    values = dense_values(
        adata,
        gene,
    )

    observed_moran = morans_i(
        values,
        weights,
    )

    moran_p = (
        stratified_permutation_p(
            values,
            weights,
            section_indices,
            observed_moran,
            GENE_PERMUTATIONS,
            RANDOM_SEED
            + 3000
            + gene_index,
        )
    )

    (
        section_h,
        section_p,
        epsilon_squared,
    ) = section_test(
        values,
        section_indices,
    )

    correlations = qc_correlations(
        values,
        adata.obs,
    )

    finite_correlations = [
        abs(value)
        for value
        in correlations.values()
        if np.isfinite(value)
    ]

    gene_statistics_rows.append(
        {
            "gene": gene,
            "program_ids": "; ".join(
                sorted(
                    gene_to_program_ids[
                        gene
                    ]
                )
            ),
            "program_labels": "; ".join(
                sorted(
                    gene_to_program_labels[
                        gene
                    ]
                )
            ),
            "program_count": len(
                gene_to_program_ids[
                    gene
                ]
            ),
            "detection_fraction": float(
                np.mean(
                    values > 0
                )
            ),
            "mean_log_normalized_expression": float(
                values.mean()
            ),
            "morans_i": (
                observed_moran
            ),
            "morans_i_permutation_p": (
                moran_p
            ),
            "section_kruskal_h": (
                section_h
            ),
            "section_kruskal_p": (
                section_p
            ),
            "section_epsilon_squared": (
                epsilon_squared
            ),
            "rho_total_counts": (
                correlations[
                    "total_counts"
                ]
            ),
            "rho_detected_genes": (
                correlations[
                    "n_genes_by_counts"
                ]
            ),
            "rho_pct_mito": (
                correlations[
                    "pct_counts_mt"
                ]
            ),
            "maximum_absolute_qc_correlation": (
                max(
                    finite_correlations
                )
                if finite_correlations
                else float("nan")
            ),
            "ribosomal_gene": bool(
                re.match(
                    r"^RP[SL]",
                    gene.upper(),
                )
            ),
        }
    )

gene_statistics = pd.DataFrame(
    gene_statistics_rows
)

gene_statistics[
    "morans_i_fdr"
] = bh_adjust(
    gene_statistics[
        "morans_i_permutation_p"
    ].to_numpy()
)

gene_statistics[
    "section_kruskal_fdr"
] = bh_adjust(
    gene_statistics[
        "section_kruskal_p"
    ].to_numpy()
)

# Select non-ribosomal genes that are adequately detected and have
# significant positive spatial autocorrelation.

candidates = (
    gene_statistics.loc[
        (
            ~gene_statistics[
                "ribosomal_gene"
            ]
        )
        & (
            gene_statistics[
                "detection_fraction"
            ]
            >= 0.05
        )
        & (
            gene_statistics[
                "morans_i_fdr"
            ]
            < 0.05
        )
        & (
            gene_statistics[
                "morans_i"
            ]
            > 0
        )
    ]
    .sort_values(
        "morans_i",
        ascending=False,
    )
)

selected_genes: list[str] = []
represented_programs: set[str] = set()

# The first pass favors coverage of different programs.

for row in candidates.itertuples(
    index=False
):
    row_programs = set(
        str(
            row.program_ids
        ).split("; ")
    )

    if row_programs.difference(
        represented_programs
    ):
        selected_genes.append(
            row.gene
        )

        represented_programs.update(
            row_programs
        )

    if (
        len(selected_genes)
        >= MAX_PRIORITY_GENES
    ):
        break

# Fill remaining positions by Moran's I rank.

if (
    len(selected_genes)
    < MAX_PRIORITY_GENES
):
    for gene in candidates["gene"]:
        if gene not in selected_genes:
            selected_genes.append(
                gene
            )

        if (
            len(selected_genes)
            >= MAX_PRIORITY_GENES
        ):
            break

gene_statistics[
    "selected_for_spatial_figure"
] = (
    gene_statistics["gene"]
    .isin(selected_genes)
)

gene_statistics = (
    gene_statistics
    .sort_values(
        "morans_i",
        ascending=False,
    )
)

gene_statistics.to_csv(
    GENE_STATISTICS_FILE,
    index=False,
)

priority_genes = (
    gene_statistics.loc[
        gene_statistics[
            "selected_for_spatial_figure"
        ]
    ]
    .copy()
)

priority_genes[
    "figure_order"
] = (
    priority_genes["gene"]
    .map(
        {
            gene: index + 1
            for index, gene
            in enumerate(
                selected_genes
            )
        }
    )
)

priority_genes = (
    priority_genes
    .sort_values(
        "figure_order"
    )
)

priority_genes.to_csv(
    PRIORITY_GENE_FILE,
    index=False,
)


# -----------------------------------------------------------------------------
# 9. Prepare spatial-image coordinates
# -----------------------------------------------------------------------------

library_id = next(
    iter(
        adata.uns["spatial"]
    )
)

spatial_metadata = (
    adata.uns[
        "spatial"
    ][library_id]
)

hires_image = (
    spatial_metadata[
        "images"
    ]["hires"]
)

hires_scale = float(
    spatial_metadata[
        "scalefactors"
    ]["tissue_hires_scalef"]
)

plot_x = (
    coordinates[:, 0]
    * hires_scale
)

plot_y = (
    coordinates[:, 1]
    * hires_scale
)


# -----------------------------------------------------------------------------
# 10. Marker-panel spatial maps
# -----------------------------------------------------------------------------

panel_score_values = np.concatenate(
    [
        adata.obs[
            panel["panel_id"]
        ].to_numpy(
            dtype=float
        )
        for panel
        in available_panels
    ]
)

panel_limit = max(
    float(
        np.quantile(
            np.abs(
                panel_score_values
            ),
            0.98,
        )
    ),
    0.1,
)

panel_norm = TwoSlopeNorm(
    vmin=-panel_limit,
    vcenter=0.0,
    vmax=panel_limit,
)

n_panels = len(
    available_panels
)

n_columns = 4

n_rows = math.ceil(
    n_panels
    / n_columns
)

fig, axes = plt.subplots(
    n_rows,
    n_columns,
    figsize=(
        18,
        4.4 * n_rows,
    ),
)

axes = np.asarray(
    axes
).reshape(-1)

last_scatter = None

for axis, panel in zip(
    axes,
    available_panels,
):
    axis.imshow(
        hires_image
    )

    values = (
        adata.obs[
            panel["panel_id"]
        ]
        .to_numpy(
            dtype=float
        )
    )

    last_scatter = axis.scatter(
        plot_x,
        plot_y,
        c=values,
        cmap="coolwarm",
        norm=panel_norm,
        s=9,
        alpha=0.82,
        linewidths=0,
    )

    axis.set_title(
        textwrap.fill(
            panel[
                "panel_label"
            ],
            width=32,
        ),
        fontsize=10,
    )

    axis.set_axis_off()

for axis in axes[n_panels:]:
    axis.set_visible(False)

if last_scatter is not None:
    colorbar = fig.colorbar(
        last_scatter,
        ax=[
            axis
            for axis
            in axes[:n_panels]
        ],
        fraction=0.018,
        pad=0.01,
    )

    colorbar.set_label(
        "Standardized marker-panel score"
    )

fig.suptitle(
    "Broad fetal-cortex marker-panel evidence in GSE262082",
    fontsize=16,
    fontweight="bold",
)

fig.text(
    0.5,
    0.01,
    (
        "Marker panels describe mixed-cell Visium spots "
        "and are not definitive cell-type assignments."
    ),
    ha="center",
    fontsize=10,
)

fig.subplots_adjust(
    top=0.94,
    bottom=0.04,
    wspace=0.05,
    hspace=0.20,
)

fig.savefig(
    PANEL_MAP_FIGURE,
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)


# -----------------------------------------------------------------------------
# 11. Marker-panel statistical summary
# -----------------------------------------------------------------------------

panel_plot = (
    panel_statistics
    .sort_values(
        "morans_i",
        ascending=True,
    )
    .copy()
)

panel_labels = [
    textwrap.fill(
        label,
        width=28,
    )
    for label
    in panel_plot[
        "panel_label"
    ]
]

fig, axes = plt.subplots(
    1,
    2,
    figsize=(
        17,
        max(
            7,
            0.55
            * len(panel_plot),
        ),
    ),
)

panel_color = -np.log10(
    np.maximum(
        panel_plot[
            "morans_i_fdr"
        ],
        1e-12,
    )
)

panel_sizes = (
    45
    + 8
    * panel_plot[
        "matched_gene_count"
    ].to_numpy()
)

scatter = axes[0].scatter(
    panel_plot[
        "morans_i"
    ],
    np.arange(
        len(panel_plot)
    ),
    c=panel_color,
    s=panel_sizes,
    cmap="viridis",
    edgecolor="black",
    linewidth=0.4,
)

axes[0].axvline(
    0,
    color="#666666",
    linestyle="--",
    linewidth=1,
)

axes[0].set_yticks(
    np.arange(
        len(panel_plot)
    )
)

axes[0].set_yticklabels(
    panel_labels,
    fontsize=9,
)

axes[0].set_xlabel(
    "Section-aware Moran's I"
)

axes[0].set_title(
    "Marker-panel spatial autocorrelation"
)

colorbar = fig.colorbar(
    scatter,
    ax=axes[0],
    fraction=0.046,
    pad=0.04,
)

colorbar.set_label(
    "-log10(FDR)"
)

panel_mean_matrix = (
    panel_section_means
    .pivot(
        index="panel_id",
        columns="spatial_section",
        values="mean_panel_score",
    )
    .loc[
        panel_plot[
            "panel_id"
        ]
    ]
)

row_means = (
    panel_mean_matrix
    .mean(axis=1)
    .to_numpy()[:, None]
)

row_sds = (
    panel_mean_matrix
    .std(
        axis=1,
        ddof=0,
    )
    .replace(0, 1)
    .to_numpy()[:, None]
)

standardized_panel_means = (
    panel_mean_matrix.to_numpy()
    - row_means
) / row_sds

heatmap = axes[1].imshow(
    standardized_panel_means,
    cmap="coolwarm",
    vmin=-2,
    vmax=2,
    aspect="auto",
)

axes[1].set_xticks(
    np.arange(
        panel_mean_matrix.shape[1]
    )
)

axes[1].set_xticklabels(
    panel_mean_matrix.columns,
    rotation=30,
    ha="right",
)

axes[1].set_yticks(
    np.arange(
        len(panel_plot)
    )
)

axes[1].set_yticklabels(
    panel_labels,
    fontsize=9,
)

axes[1].set_title(
    "Relative marker-panel score by section"
)

colorbar = fig.colorbar(
    heatmap,
    ax=axes[1],
    fraction=0.046,
    pad=0.04,
)

colorbar.set_label(
    "Within-panel standardized mean"
)

fig.suptitle(
    "Spatial organization of broad fetal-cortex marker panels",
    fontsize=15,
    fontweight="bold",
)

fig.tight_layout(
    rect=(
        0,
        0,
        1,
        0.96,
    )
)

fig.savefig(
    PANEL_SUMMARY_FIGURE,
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)


# -----------------------------------------------------------------------------
# 12. Program sensitivity figure
# -----------------------------------------------------------------------------

sensitivity_plot = (
    program_sensitivity
    .sort_values(
        "adjusted_morans_i",
        ascending=True,
    )
)

display_labels = [
    textwrap.fill(
        label,
        width=38,
    )
    for label
    in sensitivity_plot[
        "display_label"
    ]
]

fig, axes = plt.subplots(
    1,
    2,
    figsize=(
        19,
        max(
            8,
            0.62
            * len(
                sensitivity_plot
            ),
        ),
    ),
)

scatter = axes[0].scatter(
    sensitivity_plot[
        "raw_morans_i"
    ],
    sensitivity_plot[
        "adjusted_morans_i"
    ],
    c=sensitivity_plot[
        "variance_explained_by_section_and_qc"
    ],
    cmap="plasma",
    s=85,
    edgecolor="black",
    linewidth=0.5,
)

limit_min = min(
    float(
        sensitivity_plot[
            "raw_morans_i"
        ].min()
    ),
    float(
        sensitivity_plot[
            "adjusted_morans_i"
        ].min()
    ),
    0.0,
)

limit_max = max(
    float(
        sensitivity_plot[
            "raw_morans_i"
        ].max()
    ),
    float(
        sensitivity_plot[
            "adjusted_morans_i"
        ].max()
    ),
)

axes[0].plot(
    [
        limit_min,
        limit_max,
    ],
    [
        limit_min,
        limit_max,
    ],
    "--",
    color="#666666",
)

axes[0].set_xlim(
    limit_min - 0.03,
    limit_max + 0.03,
)

axes[0].set_ylim(
    limit_min - 0.03,
    limit_max + 0.03,
)

axes[0].set_xlabel(
    "Raw section-aware Moran's I"
)

axes[0].set_ylabel(
    "Moran's I after section and QC adjustment"
)

axes[0].set_title(
    "Raw versus adjusted spatial signal"
)

colorbar = fig.colorbar(
    scatter,
    ax=axes[0],
    fraction=0.046,
    pad=0.04,
)

colorbar.set_label(
    "Variance explained by section and QC"
)

bar_colors = np.where(
    sensitivity_plot[
        "adjusted_spatial_signal_fdr_0_05"
    ],
    "#2b8cbe",
    "#bdbdbd",
)

axes[1].barh(
    np.arange(
        len(sensitivity_plot)
    ),
    sensitivity_plot[
        "adjusted_morans_i"
    ],
    color=bar_colors,
)

axes[1].axvline(
    0,
    color="#555555",
    linewidth=1,
)

axes[1].set_yticks(
    np.arange(
        len(sensitivity_plot)
    )
)

axes[1].set_yticklabels(
    display_labels,
    fontsize=8,
)

axes[1].set_xlabel(
    "Adjusted section-aware Moran's I"
)

axes[1].set_title(
    "Residual spatial autocorrelation"
)

fig.suptitle(
    (
        "Sensitivity of developmental-program spatial patterns "
        "to section and QC adjustment"
    ),
    fontsize=15,
    fontweight="bold",
)

fig.tight_layout(
    rect=(
        0,
        0,
        1,
        0.96,
    )
)

fig.savefig(
    PROGRAM_SENSITIVITY_FIGURE,
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)


# -----------------------------------------------------------------------------
# 13. Priority individual-gene spatial maps
# -----------------------------------------------------------------------------

if len(priority_genes) > 0:
    n_genes = len(
        priority_genes
    )

    n_columns = 4

    n_rows = math.ceil(
        n_genes
        / n_columns
    )

    fig, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(
            18,
            4.4 * n_rows,
        ),
    )

    axes = np.asarray(
        axes
    ).reshape(-1)

    for axis, gene_row in zip(
        axes,
        priority_genes.itertuples(
            index=False
        ),
    ):
        values = dense_values(
            adata,
            gene_row.gene,
        )

        upper_limit = float(
            np.quantile(
                values,
                0.99,
            )
        )

        upper_limit = max(
            upper_limit,
            0.01,
        )

        axis.imshow(
            hires_image
        )

        scatter = axis.scatter(
            plot_x,
            plot_y,
            c=values,
            cmap="viridis",
            vmin=0,
            vmax=upper_limit,
            s=9,
            alpha=0.82,
            linewidths=0,
        )

        axis.set_title(
            (
                f"{gene_row.gene}\n"
                f"Moran's I = "
                f"{gene_row.morans_i:.3f}"
            ),
            fontsize=10,
        )

        axis.set_axis_off()

        colorbar = fig.colorbar(
            scatter,
            ax=axis,
            fraction=0.046,
            pad=0.02,
        )

        colorbar.ax.tick_params(
            labelsize=7
        )

    for axis in axes[n_genes:]:
        axis.set_visible(False)

    fig.suptitle(
        (
            "Priority non-ribosomal developmental genes "
            "in GSE262082 fetal cortex"
        ),
        fontsize=16,
        fontweight="bold",
    )

    fig.subplots_adjust(
        top=0.94,
        wspace=0.10,
        hspace=0.20,
    )

    fig.savefig(
        PRIORITY_GENE_FIGURE,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


# -----------------------------------------------------------------------------
# 14. Save characterized AnnData
# -----------------------------------------------------------------------------

adata.uns[
    "fetal_cortex_marker_panels"
] = {
    panel["panel_id"]: {
        "label": (
            panel["panel_label"]
        ),
        "requested_genes": (
            MARKER_PANELS[
                panel["panel_label"]
            ]
        ),
    }
    for panel
    in available_panels
}

adata.uns[
    "spatial_biological_characterization"
] = {
    "interpretation": (
        "Marker panels are descriptive evidence "
        "for mixed-cell Visium spots, not definitive "
        "cell-type assignments."
    ),
    "spatial_neighbors_within_section": (
        SPATIAL_NEIGHBORS
    ),
    "program_permutations": (
        PROGRAM_PERMUTATIONS
    ),
    "panel_permutations": (
        PANEL_PERMUTATIONS
    ),
    "gene_permutations": (
        GENE_PERMUTATIONS
    ),
    "program_adjustment_covariates": [
        "computational spatial section",
        "total counts",
        "detected genes",
        "mitochondrial percentage",
    ],
}

adata.write_h5ad(
    OUTPUT_H5AD,
    compression="gzip",
)


# -----------------------------------------------------------------------------
# 15. Validate saved results
# -----------------------------------------------------------------------------

saved = ad.read_h5ad(
    OUTPUT_H5AD,
    backed="r",
)

saved_shape = saved.shape

saved_panels = [
    panel["panel_id"]
    for panel
    in available_panels
    if panel["panel_id"]
    in saved.obs
]

saved.file.close()

if saved_shape != adata.shape:
    raise RuntimeError(
        "Saved AnnData dimensions "
        "did not match the input object."
    )

if (
    len(saved_panels)
    != len(available_panels)
):
    raise RuntimeError(
        "Not all marker-panel scores "
        "were saved in the AnnData object."
    )

significant_panels = (
    panel_statistics.loc[
        panel_statistics[
            "spatially_autocorrelated_fdr_0_05"
        ]
    ]
)

significant_adjusted_programs = (
    program_sensitivity.loc[
        program_sensitivity[
            "adjusted_spatial_signal_fdr_0_05"
        ]
    ]
)

significant_genes = (
    gene_statistics.loc[
        (
            gene_statistics[
                "morans_i_fdr"
            ]
            < 0.05
        )
        & (
            gene_statistics[
                "morans_i"
            ]
            > 0
        )
    ]
)

top_panel = (
    panel_statistics.iloc[0]
)

top_adjusted_program = (
    program_sensitivity.iloc[0]
)

validation_lines = [
    (
        "GSE262082 SPATIAL BIOLOGICAL "
        "CHARACTERIZATION VALIDATION"
    ),
    (
        "================================"
        "========================"
    ),
    "",
    f"Input spots: {adata.n_obs:,}",
    f"Input genes: {adata.n_vars:,}",
    (
        "Marker panels defined: "
        f"{len(MARKER_PANELS)}"
    ),
    (
        "Marker panels scored: "
        f"{len(available_panels)}"
    ),
    (
        "Marker panels spatially autocorrelated "
        "at FDR < 0.05: "
        f"{len(significant_panels)}"
    ),
    (
        "Developmental programs adjusted: "
        f"{len(program_sensitivity)}"
    ),
    (
        "Programs retaining positive adjusted "
        "spatial signal at FDR < 0.05: "
        f"{len(significant_adjusted_programs)}"
    ),
    (
        "Unique developmental-program genes tested: "
        f"{len(gene_statistics)}"
    ),
    (
        "Individual genes with positive spatial "
        "autocorrelation at FDR < 0.05: "
        f"{len(significant_genes)}"
    ),
    (
        "Priority non-ribosomal genes mapped: "
        f"{len(priority_genes)}"
    ),
    "",
    (
        "Highest marker-panel Moran's I: "
        f"{top_panel['panel_label']} "
        f"({top_panel['morans_i']:.3f})"
    ),
    (
        "Highest adjusted program Moran's I: "
        f"{top_adjusted_program['display_label']} "
        f"({top_adjusted_program['adjusted_morans_i']:.3f})"
    ),
    "",
    "Interpretation boundary:",
    (
        "- Marker panels describe broad cellular "
        "programs in mixed-cell Visium spots."
    ),
    (
        "- Marker-panel scores are not definitive "
        "cell-type or anatomical assignments."
    ),
    (
        "- Computational sections are physical "
        "tissue regions, not donor or age labels."
    ),
    "",
    "Validation checks passed:",
    (
        "- Required AnnData, developmental-program "
        "and spatial-statistics inputs were present."
    ),
    (
        "- Marker genes were matched against unique "
        "spatial gene symbols."
    ),
    (
        "- Marker panels used equal-weight standardized "
        "log-normalized expression."
    ),
    (
        "- Spatial graphs and permutations were "
        "restricted within tissue section."
    ),
    (
        "- Program sensitivity models included "
        "section and three QC covariates."
    ),
    (
        "- Individual-gene results retained ribosomal "
        "flags and complete statistics."
    ),
    (
        "- Main individual-gene maps excluded ribosomal "
        "genes without deleting them from results."
    ),
    (
        "- Complete score, coverage, statistical and "
        "validation outputs were saved."
    ),
    (
        "- The saved AnnData dimensions and marker-panel "
        "columns were verified."
    ),
    "",
    (
        "Characterized AnnData: "
        f"{OUTPUT_H5AD.resolve()}"
    ),
    (
        "Marker-panel coverage: "
        f"{PANEL_COVERAGE_FILE.resolve()}"
    ),
    (
        "Marker-panel statistics: "
        f"{PANEL_STATISTICS_FILE.resolve()}"
    ),
    (
        "Program sensitivity table: "
        f"{PROGRAM_SENSITIVITY_FILE.resolve()}"
    ),
    (
        "Individual-gene statistics: "
        f"{GENE_STATISTICS_FILE.resolve()}"
    ),
    (
        "Priority-gene table: "
        f"{PRIORITY_GENE_FILE.resolve()}"
    ),
    (
        "Marker-panel spatial maps: "
        f"{PANEL_MAP_FIGURE.resolve()}"
    ),
    (
        "Marker-panel summary: "
        f"{PANEL_SUMMARY_FIGURE.resolve()}"
    ),
    (
        "Program sensitivity figure: "
        f"{PROGRAM_SENSITIVITY_FIGURE.resolve()}"
    ),
    (
        "Priority-gene maps: "
        f"{PRIORITY_GENE_FIGURE.resolve()}"
    ),
]

VALIDATION_FILE.write_text(
    "\n".join(
        validation_lines
    )
    + "\n",
    encoding="utf-8",
)

print(
    "GSE262082 spatial biological "
    "characterization completed successfully."
)

print(
    "Marker panels scored: "
    f"{len(available_panels)} "
    f"of {len(MARKER_PANELS)}"
)

print(
    "Marker panels spatially autocorrelated "
    "at FDR < 0.05: "
    f"{len(significant_panels)}"
)

print(
    "Programs retaining adjusted spatial signal "
    "at FDR < 0.05: "
    f"{len(significant_adjusted_programs)} "
    f"of {len(program_sensitivity)}"
)

print(
    "Developmental-program genes tested: "
    f"{len(gene_statistics)}"
)

print(
    "Priority non-ribosomal genes mapped: "
    f"{len(priority_genes)}"
)

print(
    f"Validation report: "
    f"{VALIDATION_FILE.resolve()}"
)

print(
    f"Marker-panel maps: "
    f"{PANEL_MAP_FIGURE.resolve()}"
)

print(
    f"Program sensitivity figure: "
    f"{PROGRAM_SENSITIVITY_FIGURE.resolve()}"
)

print(
    f"Priority-gene maps: "
    f"{PRIORITY_GENE_FIGURE.resolve()}"
)
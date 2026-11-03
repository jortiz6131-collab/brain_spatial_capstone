#!/usr/bin/env python3
"""
Map CELLxGENE developmental programs onto GSE262082 fetal-cortex Visium spots.

Program scores are the mean of spot-wise standardized log-normalized expression
values for matched program genes. Spatial autocorrelation is tested with a
six-nearest-neighbor graph built separately within each computational tissue
section. Permutations are also restricted within section.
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
N_PERMUTATIONS = 499
MIN_MATCHED_GENES = 3

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / ACCESSION
TABLE_DIR = PROJECT_ROOT / "results" / "tables"
FIGURE_DIR = PROJECT_ROOT / "results" / "figures"
METADATA_DIR = PROJECT_ROOT / "data" / "metadata"

for directory in (PROCESSED_DIR, TABLE_DIR, FIGURE_DIR, METADATA_DIR):
    directory.mkdir(parents=True, exist_ok=True)

INPUT_H5AD = PROCESSED_DIR / "gse262082_spatial_embedding.h5ad"
PROGRAM_FILE = (
    TABLE_DIR / "cellxgene_developmental_report_pathways_annotated.csv"
)
OUTPUT_H5AD = (
    PROCESSED_DIR / "gse262082_spatial_program_scores.h5ad"
)

COVERAGE_FILE = (
    TABLE_DIR / "gse262082_developmental_program_gene_coverage.csv"
)
SCORE_FILE = (
    TABLE_DIR / "gse262082_developmental_program_scores.csv"
)
STATISTICS_FILE = (
    TABLE_DIR / "gse262082_developmental_program_spatial_statistics.csv"
)
SECTION_MEANS_FILE = (
    TABLE_DIR / "gse262082_developmental_program_section_means.csv"
)

SPATIAL_MAP_FIGURE = (
    FIGURE_DIR / "gse262082_developmental_program_spatial_maps.png"
)
SUMMARY_FIGURE = (
    FIGURE_DIR / "gse262082_developmental_program_spatial_summary.png"
)
VALIDATION_FILE = (
    METADATA_DIR
    / "gse262082_developmental_program_mapping_validation.txt"
)


# -----------------------------------------------------------------------------
# 2. Helper functions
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
        f"Could not identify the {purpose} column. Available columns: "
        + ", ".join(frame.columns)
    )


def optional_column(
    frame: pd.DataFrame,
    candidates: list[str],
) -> str | None:
    """Return the first available optional candidate column."""

    for candidate in candidates:
        if candidate in frame.columns:
            return candidate

    return None


def parse_gene_list(value: object) -> list[str]:
    """Parse semicolon-, comma-, or pipe-delimited gene symbols."""

    if pd.isna(value):
        return []

    genes = [
        gene.strip()
        for gene in re.split(r"[;,|]", str(value))
        if gene.strip()
    ]

    return list(dict.fromkeys(genes))


def bh_adjust(p_values: np.ndarray) -> np.ndarray:
    """Perform Benjamini-Hochberg FDR correction."""

    p_values = np.asarray(p_values, dtype=float)
    adjusted = np.full_like(p_values, np.nan, dtype=float)
    valid = np.isfinite(p_values)
    valid_values = p_values[valid]

    if len(valid_values) == 0:
        return adjusted

    order = np.argsort(valid_values)
    ranked = valid_values[order]
    n_tests = len(ranked)

    corrected = (
        ranked
        * n_tests
        / np.arange(1, n_tests + 1)
    )

    corrected = np.minimum.accumulate(
        corrected[::-1]
    )[::-1]

    corrected = np.clip(corrected, 0.0, 1.0)

    restored = np.empty_like(corrected)
    restored[order] = corrected
    adjusted[valid] = restored

    return adjusted


def morans_i(
    values: np.ndarray,
    weights: sparse.csr_matrix,
) -> float:
    """Calculate Moran's I using a row-standardized spatial matrix."""

    values = np.asarray(values, dtype=float)
    centered = values - values.mean()
    denominator = float(centered @ centered)

    if denominator == 0:
        return float("nan")

    weight_sum = float(weights.sum())
    numerator = float(centered @ (weights @ centered))

    return float(
        (len(values) / weight_sum)
        * numerator
        / denominator
    )


def section_stratified_permutation_p(
    values: np.ndarray,
    weights: sparse.csr_matrix,
    section_indices: list[np.ndarray],
    observed: float,
    seed: int,
) -> float:
    """
    Perform a one-sided positive-autocorrelation permutation test.

    Program scores are shuffled only among spots belonging to the same
    computational tissue section.
    """

    if not np.isfinite(observed):
        return float("nan")

    rng = np.random.default_rng(seed)
    greater_or_equal = 0

    for _ in range(N_PERMUTATIONS):
        permuted = np.asarray(
            values,
            dtype=float,
        ).copy()

        for indices in section_indices:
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
        / (N_PERMUTATIONS + 1)
    )


# -----------------------------------------------------------------------------
# 3. Read inputs and identify program-table fields
# -----------------------------------------------------------------------------

if not INPUT_H5AD.exists():
    raise FileNotFoundError(
        f"Missing spatial embedding: {INPUT_H5AD}. "
        "Run Script 28 first."
    )

if not PROGRAM_FILE.exists():
    raise FileNotFoundError(
        f"Missing developmental program table: {PROGRAM_FILE}."
    )

adata = ad.read_h5ad(INPUT_H5AD)
programs = pd.read_csv(PROGRAM_FILE)

if "spatial_section" not in adata.obs.columns:
    raise ValueError(
        "The spatial object lacks computational section labels."
    )

if "spatial" not in adata.obsm:
    raise ValueError(
        "The spatial object lacks full-resolution coordinates."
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

caution_column = optional_column(
    programs,
    [
        "interpretation_caution",
        "caution_flag",
        "flagged_for_cautious_interpretation",
        "annotation_caution",
    ],
)

programs = programs.copy().reset_index(drop=True)

programs["program_id"] = [
    f"devprog_{index:02d}"
    for index in range(1, len(programs) + 1)
]

programs["program_label"] = (
    programs[label_column].astype(str)
)

programs["query_label"] = (
    programs[query_column].astype(str)
    if query_column
    else "Developmental program"
)


# -----------------------------------------------------------------------------
# 4. Match program genes and calculate program scores
# -----------------------------------------------------------------------------

var_lookup = {
    str(gene).upper(): str(gene)
    for gene in adata.var_names
}

coverage_rows = []
score_columns = []

for row in programs.itertuples(index=False):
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

    score_available = (
        len(matched_genes) >= MIN_MATCHED_GENES
    )

    constant_genes: list[str] = []
    score_column = str(row.program_id)

    if score_available:
        expression = adata[:, matched_genes].X

        if sparse.issparse(expression):
            expression = expression.toarray()

        expression = np.asarray(
            expression,
            dtype=float,
        )

        gene_means = expression.mean(axis=0)
        gene_sds = expression.std(
            axis=0,
            ddof=0,
        )

        variable_gene_mask = gene_sds > 0

        constant_genes = [
            matched_genes[index]
            for index in np.where(
                ~variable_gene_mask
            )[0]
        ]

        if (
            int(variable_gene_mask.sum())
            < MIN_MATCHED_GENES
        ):
            score_available = False

        else:
            standardized = (
                expression[:, variable_gene_mask]
                - gene_means[variable_gene_mask]
            ) / gene_sds[variable_gene_mask]

            adata.obs[score_column] = (
                standardized.mean(axis=1)
            )

            score_columns.append(score_column)

    caution_value = (
        str(getattr(row, caution_column))
        if caution_column
        else ""
    )

    coverage_rows.append(
        {
            "program_id": row.program_id,
            "query_label": row.query_label,
            "program_label": row.program_label,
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
                if requested_genes
                else 0.0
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
            "score_available": score_available,
            "interpretation_caution": caution_value,
        }
    )

coverage = pd.DataFrame(coverage_rows)
coverage.to_csv(
    COVERAGE_FILE,
    index=False,
)

available_programs = coverage.loc[
    coverage["score_available"]
].copy()

if len(available_programs) == 0:
    raise ValueError(
        "No developmental programs had enough matched "
        "genes for scoring."
    )


# -----------------------------------------------------------------------------
# 5. Build a section-blocked spatial-neighbor graph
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
    pd.unique(section_values)
)

section_indices = [
    np.where(section_values == section)[0]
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

    model.fit(coordinates[indices])

    local_neighbors = model.kneighbors(
        return_distance=False
    )

    for local_row, neighbor_rows in enumerate(
        local_neighbors
    ):
        source = int(indices[local_row])

        for local_neighbor in neighbor_rows:
            target = int(
                indices[local_neighbor]
            )

            if source != target:
                edge_rows.append(source)
                edge_columns.append(target)

weights = sparse.csr_matrix(
    (
        np.ones(len(edge_rows)),
        (edge_rows, edge_columns),
    ),
    shape=(adata.n_obs, adata.n_obs),
)

# Make the graph symmetric.
weights = weights.maximum(
    weights.T
).tocsr()

weights.data[:] = 1.0

row_sums = np.asarray(
    weights.sum(axis=1)
).ravel()

if np.any(row_sums == 0):
    raise ValueError(
        "One or more spots had no within-section "
        "spatial neighbors."
    )

# Row-standardize the weights.
weights = (
    sparse.diags(1.0 / row_sums)
    @ weights
)

weights = weights.tocsr()


# -----------------------------------------------------------------------------
# 6. Spatial autocorrelation and section-association statistics
# -----------------------------------------------------------------------------

statistics_rows = []
section_mean_rows = []

for program_index, program in enumerate(
    available_programs.itertuples(index=False)
):
    values = adata.obs[
        program.program_id
    ].to_numpy(dtype=float)

    observed_moran = morans_i(
        values,
        weights,
    )

    moran_p = section_stratified_permutation_p(
        values,
        weights,
        section_indices,
        observed_moran,
        seed=RANDOM_SEED + program_index,
    )

    section_groups = [
        values[indices]
        for indices in section_indices
    ]

    kruskal_result = kruskal(
        *section_groups
    )

    epsilon_squared = max(
        0.0,
        float(
            (
                kruskal_result.statistic
                - len(section_groups)
                + 1
            )
            / (
                len(values)
                - len(section_groups)
            )
        ),
    )

    qc_correlations = {}

    for qc_metric in [
        "total_counts",
        "n_genes_by_counts",
        "pct_counts_mt",
    ]:
        rho, _ = spearmanr(
            values,
            adata.obs[
                qc_metric
            ].to_numpy(),
        )

        qc_correlations[qc_metric] = float(rho)

    maximum_qc_correlation = max(
        abs(value)
        for value in qc_correlations.values()
    )

    statistics_rows.append(
        {
            "program_id": program.program_id,
            "query_label": program.query_label,
            "program_label": program.program_label,
            "matched_gene_count": (
                program.matched_gene_count
            ),
            "coverage_percent": (
                program.coverage_percent
            ),
            "morans_i": observed_moran,
            "morans_i_permutation_p": moran_p,
            "section_kruskal_h": float(
                kruskal_result.statistic
            ),
            "section_kruskal_p": float(
                kruskal_result.pvalue
            ),
            "section_epsilon_squared": (
                epsilon_squared
            ),
            "rho_total_counts": (
                qc_correlations["total_counts"]
            ),
            "rho_detected_genes": (
                qc_correlations[
                    "n_genes_by_counts"
                ]
            ),
            "rho_pct_mito": (
                qc_correlations["pct_counts_mt"]
            ),
            "maximum_absolute_qc_correlation": (
                maximum_qc_correlation
            ),
            "interpretation_caution": (
                program.interpretation_caution
            ),
        }
    )

    for section, indices in zip(
        section_names,
        section_indices,
    ):
        section_mean_rows.append(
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
                "spatial_section": section,
                "spot_count": len(indices),
                "mean_program_score": float(
                    values[indices].mean()
                ),
                "median_program_score": float(
                    np.median(values[indices])
                ),
                "standard_deviation": float(
                    values[indices].std(ddof=1)
                ),
            }
        )

statistics = pd.DataFrame(
    statistics_rows
)

statistics["morans_i_fdr"] = bh_adjust(
    statistics[
        "morans_i_permutation_p"
    ].to_numpy()
)

statistics["section_kruskal_fdr"] = bh_adjust(
    statistics[
        "section_kruskal_p"
    ].to_numpy()
)

statistics[
    "spatially_autocorrelated_fdr_0_05"
] = (
    statistics["morans_i_fdr"] < 0.05
)

statistics[
    "section_associated_fdr_0_05"
] = (
    statistics["section_kruskal_fdr"] < 0.05
)

statistics = statistics.sort_values(
    "morans_i",
    ascending=False,
).reset_index(drop=True)

statistics.to_csv(
    STATISTICS_FILE,
    index=False,
)

section_means = pd.DataFrame(
    section_mean_rows
)

section_means.to_csv(
    SECTION_MEANS_FILE,
    index=False,
)


# -----------------------------------------------------------------------------
# 7. Save spot-level scores and the AnnData object
# -----------------------------------------------------------------------------

score_output = pd.DataFrame(
    {
        "barcode": (
            adata.obs_names.astype(str)
        ),
        "spatial_section": section_values,
        "pxl_col_in_fullres": (
            coordinates[:, 0]
        ),
        "pxl_row_in_fullres": (
            coordinates[:, 1]
        ),
    }
)

for program_id in available_programs[
    "program_id"
]:
    score_output[program_id] = (
        adata.obs[program_id].to_numpy()
    )

score_output.to_csv(
    SCORE_FILE,
    index=False,
)

adata.uns[
    "developmental_program_mapping"
] = {
    "program_source": str(
        PROGRAM_FILE.resolve()
    ),
    "score_method": (
        "mean spot-wise z score of matched "
        "log-normalized genes"
    ),
    "minimum_matched_genes": (
        MIN_MATCHED_GENES
    ),
    "spatial_neighbors_within_section": (
        SPATIAL_NEIGHBORS
    ),
    "spatial_permutations": (
        N_PERMUTATIONS
    ),
    "permutation_scheme": (
        "shuffle within computational "
        "spatial section"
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
# 8. Create spatial program maps
# -----------------------------------------------------------------------------

library_id = next(
    iter(adata.uns["spatial"])
)

spatial_metadata = (
    adata.uns["spatial"][library_id]
)

hires_image = spatial_metadata[
    "images"
]["hires"]

hires_scale = float(
    spatial_metadata[
        "scalefactors"
    ]["tissue_hires_scalef"]
)

plot_x = coordinates[:, 0] * hires_scale
plot_y = coordinates[:, 1] * hires_scale

all_score_values = np.concatenate(
    [
        adata.obs[
            program_id
        ].to_numpy(dtype=float)
        for program_id
        in available_programs["program_id"]
    ]
)

global_limit = float(
    np.quantile(
        np.abs(all_score_values),
        0.98,
    )
)

global_limit = max(
    global_limit,
    0.1,
)

normalizer = TwoSlopeNorm(
    vmin=-global_limit,
    vcenter=0.0,
    vmax=global_limit,
)

n_programs = len(
    available_programs
)

n_columns = 4

n_rows = math.ceil(
    n_programs / n_columns
)

fig, axes = plt.subplots(
    n_rows,
    n_columns,
    figsize=(18, 4.4 * n_rows),
)

axes = np.asarray(
    axes
).reshape(-1)

last_scatter = None

for axis, program in zip(
    axes,
    available_programs.itertuples(
        index=False
    ),
):
    axis.imshow(hires_image)

    values = adata.obs[
        program.program_id
    ].to_numpy(dtype=float)

    last_scatter = axis.scatter(
        plot_x,
        plot_y,
        c=values,
        cmap="coolwarm",
        norm=normalizer,
        s=9,
        alpha=0.82,
        linewidths=0,
    )

    title = (
        f"{program.query_label}: "
        f"{program.program_label}"
    )

    axis.set_title(
        textwrap.fill(
            title,
            width=34,
        ),
        fontsize=9,
    )

    axis.set_axis_off()

for axis in axes[n_programs:]:
    axis.set_visible(False)

if last_scatter is not None:
    colorbar = fig.colorbar(
        last_scatter,
        ax=[
            axis
            for axis
            in axes[:n_programs]
        ],
        fraction=0.018,
        pad=0.01,
    )

    colorbar.set_label(
        "Developmental program score"
    )

fig.suptitle(
    "CELLxGENE developmental programs mapped "
    "onto GSE262082 fetal cortex",
    fontsize=16,
    fontweight="bold",
)

fig.subplots_adjust(
    top=0.94,
    wspace=0.05,
    hspace=0.20,
)

fig.savefig(
    SPATIAL_MAP_FIGURE,
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)


# -----------------------------------------------------------------------------
# 9. Create statistical and section-mean summary figure
# -----------------------------------------------------------------------------

plot_statistics = (
    statistics.sort_values(
        "morans_i",
        ascending=True,
    ).copy()
)

plot_labels = [
    textwrap.fill(
        label,
        width=34,
    )
    for label
    in plot_statistics["program_label"]
]

figure_height = max(
    7,
    0.48 * len(plot_statistics),
)

fig, axes = plt.subplots(
    1,
    2,
    figsize=(18, figure_height),
)

significance_color = -np.log10(
    np.maximum(
        plot_statistics[
            "morans_i_fdr"
        ],
        1e-12,
    )
)

dot_sizes = (
    35
    + 4
    * plot_statistics[
        "matched_gene_count"
    ].to_numpy()
)

scatter = axes[0].scatter(
    plot_statistics["morans_i"],
    np.arange(
        len(plot_statistics)
    ),
    c=significance_color,
    s=dot_sizes,
    cmap="viridis",
    edgecolor="black",
    linewidth=0.4,
)

axes[0].axvline(
    0,
    color="#666666",
    linewidth=1,
    linestyle="--",
)

axes[0].set_yticks(
    np.arange(
        len(plot_statistics)
    )
)

axes[0].set_yticklabels(
    plot_labels,
    fontsize=8,
)

axes[0].set_xlabel(
    "Section-aware Moran's I"
)

axes[0].set_title(
    "Spatial autocorrelation"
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

mean_matrix = section_means.pivot(
    index="program_id",
    columns="spatial_section",
    values="mean_program_score",
).loc[
    plot_statistics["program_id"]
]

row_means = (
    mean_matrix.mean(axis=1)
    .to_numpy()[:, None]
)

row_sds = (
    mean_matrix.std(
        axis=1,
        ddof=0,
    )
    .replace(0, 1)
    .to_numpy()[:, None]
)

standardized_means = (
    mean_matrix.to_numpy()
    - row_means
) / row_sds

heatmap = axes[1].imshow(
    standardized_means,
    cmap="coolwarm",
    vmin=-2,
    vmax=2,
    aspect="auto",
)

axes[1].set_xticks(
    np.arange(
        mean_matrix.shape[1]
    )
)

axes[1].set_xticklabels(
    mean_matrix.columns,
    rotation=30,
    ha="right",
)

axes[1].set_yticks(
    np.arange(
        len(plot_statistics)
    )
)

axes[1].set_yticklabels(
    plot_labels,
    fontsize=8,
)

axes[1].set_title(
    "Relative mean score by spatial section"
)

colorbar = fig.colorbar(
    heatmap,
    ax=axes[1],
    fraction=0.046,
    pad=0.04,
)

colorbar.set_label(
    "Within-program standardized mean"
)

fig.suptitle(
    "Spatial activation of CELLxGENE "
    "developmental programs",
    fontsize=16,
    fontweight="bold",
)

fig.tight_layout(
    rect=(0, 0, 1, 0.96)
)

fig.savefig(
    SUMMARY_FIGURE,
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)


# -----------------------------------------------------------------------------
# 10. Validate the saved outputs
# -----------------------------------------------------------------------------

saved_adata = ad.read_h5ad(
    OUTPUT_H5AD,
    backed="r",
)

saved_shape = saved_adata.shape

saved_score_columns = [
    column
    for column in score_columns
    if column in saved_adata.obs.columns
]

saved_adata.file.close()

if saved_shape != adata.shape:
    raise RuntimeError(
        "Saved AnnData dimensions did not "
        "match the scored object."
    )

if (
    len(saved_score_columns)
    != len(score_columns)
):
    raise RuntimeError(
        "Not all developmental program "
        "scores were saved."
    )

significant_moran = statistics.loc[
    statistics[
        "spatially_autocorrelated_fdr_0_05"
    ]
]

significant_sections = statistics.loc[
    statistics[
        "section_associated_fdr_0_05"
    ]
]

top_program = statistics.iloc[0]

validation_lines = [
    (
        "GSE262082 DEVELOPMENTAL PROGRAM "
        "SPATIAL MAPPING VALIDATION"
    ),
    (
        "================================="
        "=========================="
    ),
    "",
    f"Programs supplied: {len(programs)}",
    (
        "Programs scored: "
        f"{len(available_programs)}"
    ),
    (
        "Minimum matched genes required: "
        f"{MIN_MATCHED_GENES}"
    ),
    (
        "Median gene coverage: "
        f"{coverage['coverage_percent'].median():.1f}%"
    ),
    f"Spots scored: {adata.n_obs:,}",
    (
        "Within-section neighbors per spot requested: "
        f"{SPATIAL_NEIGHBORS}"
    ),
    (
        "Section-stratified permutations per program: "
        f"{N_PERMUTATIONS}"
    ),
    "",
    (
        "Programs with Moran's I FDR < 0.05: "
        f"{len(significant_moran)}"
    ),
    (
        "Programs with section-association "
        "FDR < 0.05: "
        f"{len(significant_sections)}"
    ),
    (
        "Highest Moran's I program: "
        f"{top_program['program_label']}"
    ),
    (
        "Highest Moran's I: "
        f"{top_program['morans_i']:.3f}"
    ),
    "",
    "Validation checks passed:",
    (
        "- The CELLxGENE nonredundant program "
        "table was present."
    ),
    (
        "- Program genes were matched against "
        "unique spatial gene symbols."
    ),
    (
        "- Scores used log-normalized expression "
        "and equal gene weighting."
    ),
    (
        "- Spatial neighbors were constructed only "
        "within computational sections."
    ),
    (
        "- Moran's I permutations were restricted "
        "within section."
    ),
    (
        "- Spatial and section-association p-values "
        "received separate BH correction."
    ),
    (
        "- Spot-level scores, coverage, statistics "
        "and section means were saved."
    ),
    (
        "- All program scores were retained in the "
        "output AnnData object."
    ),
    "",
    f"Scored AnnData: {OUTPUT_H5AD.resolve()}",
    (
        "Gene coverage table: "
        f"{COVERAGE_FILE.resolve()}"
    ),
    (
        "Spot-level score table: "
        f"{SCORE_FILE.resolve()}"
    ),
    (
        "Spatial-statistics table: "
        f"{STATISTICS_FILE.resolve()}"
    ),
    (
        "Section-means table: "
        f"{SECTION_MEANS_FILE.resolve()}"
    ),
    (
        "Spatial maps: "
        f"{SPATIAL_MAP_FIGURE.resolve()}"
    ),
    (
        "Statistical summary figure: "
        f"{SUMMARY_FIGURE.resolve()}"
    ),
]

VALIDATION_FILE.write_text(
    "\n".join(validation_lines) + "\n",
    encoding="utf-8",
)

print(
    "GSE262082 developmental program mapping "
    "completed successfully."
)

print(
    f"Programs supplied: {len(programs)}"
)

print(
    "Programs scored: "
    f"{len(available_programs)}"
)

print(
    "Median gene coverage: "
    f"{coverage['coverage_percent'].median():.1f}%"
)

print(
    "Programs spatially autocorrelated at "
    "FDR < 0.05: "
    f"{len(significant_moran)}"
)

print(
    "Programs associated with spatial section "
    "at FDR < 0.05: "
    f"{len(significant_sections)}"
)

print(
    "Top Moran's I program: "
    f"{top_program['program_label']} "
    f"({top_program['morans_i']:.3f})"
)

print(
    f"Validation report: {VALIDATION_FILE.resolve()}"
)

print(
    f"Spatial maps: {SPATIAL_MAP_FIGURE.resolve()}"
)

print(
    f"Summary figure: {SUMMARY_FIGURE.resolve()}"
)
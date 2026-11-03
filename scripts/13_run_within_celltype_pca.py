#!/usr/bin/env python3

"""
Run within-cell-type PCA and candidate outlier diagnostics.

The analysis is restricted to:
- Pseudobulk samples containing at least 20 cells
- Analysis Tiers 1 through 3

For each cell type, the script:
1. Normalizes raw counts to log2 counts per million.
2. Selects up to 1,000 variable genes.
3. Performs a separate PCA.
4. Centers PCA scores by developmental group when at least
   three samples are available in that group.
5. Flags unusual PCA profiles and extreme technical QC values.

Candidate flags are for manual review only. No samples are removed.
"""

from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from scipy import sparse
from sklearn.decomposition import PCA


# ---------------------------------------------------------------------
# 1. Project paths
# ---------------------------------------------------------------------

PROJECT_DIR = Path.home() / "projects" / "brain_spatial_capstone"

H5AD_PATH = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "cellxgene_fine_pseudobulk_raw_counts.h5ad"
)

MANIFEST_PATH = (
    PROJECT_DIR
    / "results"
    / "tables"
    / "cellxgene_pseudobulk_qc_manifest.csv"
)

TABLE_DIR = PROJECT_DIR / "results" / "tables"
FIGURE_DIR = PROJECT_DIR / "results" / "figures"
METADATA_DIR = PROJECT_DIR / "data" / "metadata"

TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
METADATA_DIR.mkdir(parents=True, exist_ok=True)

SCORES_PATH = (
    TABLE_DIR
    / "cellxgene_within_celltype_pca_scores.csv"
)

SUMMARY_PATH = (
    TABLE_DIR
    / "cellxgene_within_celltype_pca_summary.csv"
)

CANDIDATE_PATH = (
    TABLE_DIR
    / "cellxgene_within_celltype_pca_candidate_review.csv"
)

OVERVIEW_PNG_PATH = (
    FIGURE_DIR
    / "cellxgene_within_celltype_pca_overview.png"
)

OVERVIEW_PDF_PATH = (
    FIGURE_DIR
    / "cellxgene_within_celltype_pca_overview.pdf"
)

DIAGNOSTIC_PDF_PATH = (
    FIGURE_DIR
    / "cellxgene_within_celltype_pca_diagnostics.pdf"
)

VALIDATION_PATH = (
    METADATA_DIR
    / "cellxgene_within_celltype_pca_validation.txt"
)


# ---------------------------------------------------------------------
# 2. Analysis settings
# ---------------------------------------------------------------------

FORMAL_TIERS = [
    "Tier 1: Primary cell-type analysis",
    "Tier 2: Broad-label sensitivity analysis",
    "Tier 3: Exploratory temporal analysis",
]

DEVELOPMENTAL_ORDER = [
    "Prenatal",
    "Neonatal and infancy",
    "Early childhood",
    "Middle childhood",
    "Adolescence",
    "Young adulthood",
    "Adult",
]

STAGE_COLORS = {
    "Prenatal": "#440154",
    "Neonatal and infancy": "#414487",
    "Early childhood": "#2a788e",
    "Middle childhood": "#22a884",
    "Adolescence": "#7ad151",
    "Young adulthood": "#bddf26",
    "Adult": "#fde725",
}

TIER_COLORS = {
    "Tier 1: Primary cell-type analysis": "#2c7fb8",
    "Tier 2: Broad-label sensitivity analysis": "#7b2cbf",
    "Tier 3: Exploratory temporal analysis": "#f4a259",
}

MINIMUM_SAMPLES_PER_CELLTYPE = 8
MINIMUM_GENE_SAMPLE_FRACTION = 0.10
MINIMUM_GENE_SAMPLE_COUNT = 3
MAXIMUM_VARIABLE_GENES = 1000
MAXIMUM_PCS = 5

PCA_DISTANCE_MULTIPLIER = 5.0
TECHNICAL_Z_THRESHOLD = 5.0
RANDOM_SEED = 42


# ---------------------------------------------------------------------
# 3. Helper functions
# ---------------------------------------------------------------------

def parse_boolean_column(series):
    """Convert text or numeric Boolean values into True and False."""

    if pd.api.types.is_bool_dtype(series):
        return series.astype(bool)

    converted = (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map(
            {
                "true": True,
                "false": False,
                "1": True,
                "0": False,
                "yes": True,
                "no": False,
            }
        )
    )

    if converted.isna().any():
        invalid_values = series.loc[converted.isna()].unique()

        raise ValueError(
            "Could not interpret Boolean values: "
            + ", ".join(map(str, invalid_values))
        )

    return converted.astype(bool)


def robust_scale(values):
    """
    Estimate variability using the median absolute deviation.

    Standard deviation is used only if the median absolute
    deviation equals zero.
    """

    values = np.asarray(values, dtype=float)
    finite_values = values[np.isfinite(values)]

    if finite_values.size < 2:
        return 0.0

    median_value = np.median(finite_values)

    median_absolute_deviation = np.median(
        np.abs(finite_values - median_value)
    )

    scale = 1.4826 * median_absolute_deviation

    if not np.isfinite(scale) or scale <= 1e-12:
        scale = np.std(finite_values, ddof=1)

    if not np.isfinite(scale) or scale <= 1e-12:
        return 0.0

    return float(scale)


def robust_z_score(values):
    """Calculate robust z-scores using the median and robust scale."""

    values = np.asarray(values, dtype=float)
    median_value = np.nanmedian(values)
    scale = robust_scale(values)

    if scale <= 0:
        return np.zeros(values.shape, dtype=float)

    return (values - median_value) / scale


def readable_label(value):
    """Replace underscores with spaces for plot labels."""

    return str(value).replace("_", " ")


# ---------------------------------------------------------------------
# 4. Load inputs
# ---------------------------------------------------------------------

print("Loading pseudobulk raw-count H5AD...")
adata = ad.read_h5ad(H5AD_PATH)

print("Loading pseudobulk QC manifest...")
metadata = pd.read_csv(MANIFEST_PATH, low_memory=False)

required_columns = [
    "pseudobulk_id",
    "donor_id",
    "developmental_group",
    "analysis_lineage",
    "analysis_cell_type",
    "analysis_tier",
    "n_cells",
    "total_raw_counts",
    "detected_genes",
    "mean_counts_per_cell",
    "eligible_min_20_cells",
]

missing_columns = [
    column
    for column in required_columns
    if column not in metadata.columns
]

if missing_columns:
    raise ValueError(
        "The QC manifest is missing required columns: "
        + ", ".join(missing_columns)
    )

if len(metadata) != adata.n_obs:
    raise ValueError(
        f"H5AD contains {adata.n_obs:,} samples, but the QC "
        f"manifest contains {len(metadata):,} rows."
    )


# ---------------------------------------------------------------------
# 5. Confirm sample alignment
# ---------------------------------------------------------------------

adata_ids = adata.obs_names.astype(str).to_numpy()
metadata_ids = metadata["pseudobulk_id"].astype(str).to_numpy()

if not np.array_equal(adata_ids, metadata_ids):

    if set(adata_ids) != set(metadata_ids):
        raise ValueError(
            "The pseudobulk IDs in the H5AD and manifest do not match."
        )

    print("Reordering metadata to match the H5AD...")

    metadata = (
        metadata.set_index("pseudobulk_id")
        .loc[adata_ids]
        .reset_index()
    )

metadata["eligible_min_20_cells"] = parse_boolean_column(
    metadata["eligible_min_20_cells"]
)

print("H5AD and QC manifest are aligned.")


# ---------------------------------------------------------------------
# 6. Select formal-analysis samples
# ---------------------------------------------------------------------

formal_mask = (
    metadata["eligible_min_20_cells"]
    & metadata["analysis_tier"].isin(FORMAL_TIERS)
).to_numpy()

number_formal_samples = int(formal_mask.sum())

if number_formal_samples != 1398:
    raise ValueError(
        "Expected 1,398 formal-analysis samples, but found "
        f"{number_formal_samples:,}."
    )

formal_cell_types = (
    metadata.loc[formal_mask, "analysis_cell_type"]
    .drop_duplicates()
    .tolist()
)

print(f"Formal-analysis samples: {number_formal_samples:,}")
print(f"Cell types to process: {len(formal_cell_types):,}")


# ---------------------------------------------------------------------
# 7. Prepare output containers
# ---------------------------------------------------------------------

score_tables = []
summary_records = []
skipped_records = []

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "legend.fontsize": 8,
    }
)


# ---------------------------------------------------------------------
# 8. Run PCA separately for each cell type
# ---------------------------------------------------------------------

print()
print("Running within-cell-type PCA...")

with PdfPages(DIAGNOSTIC_PDF_PATH) as diagnostic_pdf:

    for cell_type_number, cell_type in enumerate(
        formal_cell_types,
        start=1,
    ):

        cell_type_mask = (
            formal_mask
            & (
                metadata["analysis_cell_type"].astype(str)
                == str(cell_type)
            ).to_numpy()
        )

        row_indices = np.flatnonzero(cell_type_mask)

        cell_metadata = (
            metadata.iloc[row_indices]
            .copy()
            .reset_index(drop=True)
        )

        number_samples = len(cell_metadata)

        print(
            f"[{cell_type_number}/{len(formal_cell_types)}] "
            f"{cell_type}: {number_samples} samples"
        )

        if number_samples < MINIMUM_SAMPLES_PER_CELLTYPE:

            skipped_records.append(
                {
                    "analysis_cell_type": cell_type,
                    "reason": (
                        "Fewer than "
                        f"{MINIMUM_SAMPLES_PER_CELLTYPE} samples"
                    ),
                }
            )

            continue

        cell_counts = adata.X[row_indices, :]

        if sparse.issparse(cell_counts):
            cell_counts = cell_counts.tocsr()
        else:
            cell_counts = sparse.csr_matrix(cell_counts)

        library_sizes = np.asarray(
            cell_counts.sum(axis=1)
        ).ravel()

        recorded_library_sizes = (
            cell_metadata["total_raw_counts"]
            .astype(float)
            .to_numpy()
        )

        if not np.allclose(
            library_sizes,
            recorded_library_sizes,
            rtol=0,
            atol=0,
        ):
            raise ValueError(
                f"Library-size mismatch for {cell_type}."
            )

        if np.any(library_sizes <= 0):
            raise ValueError(
                f"Zero-count pseudobulk sample found in {cell_type}."
            )

        # -------------------------------------------------------------
        # Normalize counts to log2-CPM
        # -------------------------------------------------------------

        sample_scaling_factors = (
            1_000_000.0 / library_sizes
        )

        log2_cpm = cell_counts.multiply(
            sample_scaling_factors[:, np.newaxis]
        ).tocsr()

        log2_cpm.data = np.log2(
            log2_cpm.data + 1.0
        ).astype(np.float32)

        log2_cpm.eliminate_zeros()

        # -------------------------------------------------------------
        # Select genes detected within this cell type
        # -------------------------------------------------------------

        detected_sample_counts = np.asarray(
            (cell_counts > 0).sum(axis=0)
        ).ravel()

        minimum_detected_samples = max(
            MINIMUM_GENE_SAMPLE_COUNT,
            int(
                np.ceil(
                    number_samples
                    * MINIMUM_GENE_SAMPLE_FRACTION
                )
            ),
        )

        gene_detection_mask = (
            detected_sample_counts
            >= minimum_detected_samples
        )

        eligible_gene_indices = np.flatnonzero(
            gene_detection_mask
        )

        if len(eligible_gene_indices) < 10:

            skipped_records.append(
                {
                    "analysis_cell_type": cell_type,
                    "reason": (
                        "Fewer than 10 sufficiently detected genes"
                    ),
                }
            )

            continue

        # -------------------------------------------------------------
        # Select the most variable genes
        # -------------------------------------------------------------

        gene_means = np.asarray(
            log2_cpm.mean(axis=0)
        ).ravel()

        gene_squared_means = np.asarray(
            log2_cpm.power(2).mean(axis=0)
        ).ravel()

        gene_variances = np.maximum(
            gene_squared_means - np.square(gene_means),
            0,
        )

        number_variable_genes = min(
            MAXIMUM_VARIABLE_GENES,
            len(eligible_gene_indices),
        )

        variance_order = np.argsort(
            gene_variances[eligible_gene_indices]
        )[::-1]

        variable_gene_indices = eligible_gene_indices[
            variance_order[:number_variable_genes]
        ]

        pca_matrix = (
            log2_cpm[:, variable_gene_indices]
            .toarray()
            .astype(np.float32)
        )

        number_components = min(
            MAXIMUM_PCS,
            number_samples - 1,
            number_variable_genes,
        )

        pca_model = PCA(
            n_components=number_components,
            svd_solver="randomized",
            random_state=RANDOM_SEED,
        )

        pca_scores = pca_model.fit_transform(pca_matrix)
        variance_explained = pca_model.explained_variance_ratio_

        if not np.isfinite(pca_scores).all():
            raise ValueError(
                f"Non-finite PCA scores found for {cell_type}."
            )

        # -------------------------------------------------------------
        # Center PCA scores by developmental group
        # -------------------------------------------------------------
        # Developmental groups with at least three samples use their
        # own group median. Smaller groups use the overall cell-type
        # median. This reduces the risk of flagging genuine age-related
        # expression shifts as technical outliers.
        # -------------------------------------------------------------

        developmental_groups = (
            cell_metadata["developmental_group"]
            .astype(str)
            .to_numpy()
        )

        group_counts = (
            pd.Series(developmental_groups)
            .value_counts()
            .to_dict()
        )

        global_pc_median = np.median(
            pca_scores,
            axis=0,
        )

        centered_scores = np.zeros_like(
            pca_scores,
            dtype=float,
        )

        used_group_center = np.zeros(
            number_samples,
            dtype=bool,
        )

        for developmental_group in np.unique(
            developmental_groups
        ):

            group_mask = (
                developmental_groups
                == developmental_group
            )

            if group_counts[developmental_group] >= 3:
                center_value = np.median(
                    pca_scores[group_mask, :],
                    axis=0,
                )

                used_group_center[group_mask] = True

            else:
                center_value = global_pc_median

            centered_scores[group_mask, :] = (
                pca_scores[group_mask, :]
                - center_value
            )

        # -------------------------------------------------------------
        # Calculate robust PCA distance
        # -------------------------------------------------------------

        robust_pc_z_scores = np.column_stack(
            [
                robust_z_score(
                    centered_scores[:, component_index]
                )
                for component_index in range(
                    number_components
                )
            ]
        )

        pca_robust_distance = np.sqrt(
            np.sum(
                np.square(robust_pc_z_scores),
                axis=1,
            )
        )

        distance_median = np.median(
            pca_robust_distance
        )

        distance_scale = robust_scale(
            pca_robust_distance
        )

        if distance_scale > 0:
            pca_distance_threshold = (
                distance_median
                + PCA_DISTANCE_MULTIPLIER
                * distance_scale
            )
        else:
            pca_distance_threshold = np.inf

        candidate_pca_outlier = (
            pca_robust_distance
            > pca_distance_threshold
        )

        # -------------------------------------------------------------
        # Calculate within-cell-type technical robust z-scores
        # -------------------------------------------------------------

        technical_values = {
            "log10_n_cells": np.log10(
                np.maximum(
                    cell_metadata["n_cells"]
                    .astype(float)
                    .to_numpy(),
                    1.0,
                )
            ),
            "log10_total_raw_counts": np.log10(
                np.maximum(
                    cell_metadata["total_raw_counts"]
                    .astype(float)
                    .to_numpy(),
                    1.0,
                )
            ),
            "detected_genes": (
                cell_metadata["detected_genes"]
                .astype(float)
                .to_numpy()
            ),
            "log10_mean_counts_per_cell": np.log10(
                np.maximum(
                    cell_metadata["mean_counts_per_cell"]
                    .astype(float)
                    .to_numpy(),
                    1.0,
                )
            ),
        }

        technical_z_scores = {
            variable_name: robust_z_score(values)
            for variable_name, values
            in technical_values.items()
        }

        technical_z_matrix = np.column_stack(
            list(technical_z_scores.values())
        )

        maximum_absolute_technical_z = np.max(
            np.abs(technical_z_matrix),
            axis=1,
        )

        candidate_technical_outlier = (
            maximum_absolute_technical_z
            > TECHNICAL_Z_THRESHOLD
        )

        candidate_review = (
            candidate_pca_outlier
            | candidate_technical_outlier
        )

        # -------------------------------------------------------------
        # Record reasons for candidate flags
        # -------------------------------------------------------------

        candidate_reasons = []

        for sample_index in range(number_samples):

            reasons = []

            if candidate_pca_outlier[sample_index]:
                reasons.append("PCA distance")

            for variable_name, z_values in (
                technical_z_scores.items()
            ):
                if (
                    abs(z_values[sample_index])
                    > TECHNICAL_Z_THRESHOLD
                ):
                    reasons.append(variable_name)

            if reasons:
                candidate_reasons.append(
                    "; ".join(reasons)
                )
            else:
                candidate_reasons.append("None")

        # -------------------------------------------------------------
        # Save sample-level results
        # -------------------------------------------------------------

        cell_score_table = cell_metadata.copy()

        for component_index in range(MAXIMUM_PCS):

            score_column = (
                f"within_celltype_PC"
                f"{component_index + 1}"
            )

            robust_column = (
                f"stage_centered_PC"
                f"{component_index + 1}_robust_z"
            )

            if component_index < number_components:

                cell_score_table[score_column] = (
                    pca_scores[:, component_index]
                )

                cell_score_table[robust_column] = (
                    robust_pc_z_scores[
                        :,
                        component_index,
                    ]
                )

            else:
                cell_score_table[score_column] = np.nan
                cell_score_table[robust_column] = np.nan

        cell_score_table[
            "pca_robust_distance"
        ] = pca_robust_distance

        cell_score_table[
            "pca_distance_threshold"
        ] = pca_distance_threshold

        cell_score_table[
            "stage_center_reference"
        ] = np.where(
            used_group_center,
            "developmental_group_median",
            "cell_type_median",
        )

        for variable_name, z_values in (
            technical_z_scores.items()
        ):
            cell_score_table[
                f"{variable_name}_robust_z"
            ] = z_values

        cell_score_table[
            "maximum_absolute_technical_z"
        ] = maximum_absolute_technical_z

        cell_score_table[
            "candidate_pca_outlier"
        ] = candidate_pca_outlier

        cell_score_table[
            "candidate_technical_outlier"
        ] = candidate_technical_outlier

        cell_score_table[
            "candidate_review"
        ] = candidate_review

        cell_score_table[
            "candidate_reason"
        ] = candidate_reasons

        score_tables.append(cell_score_table)

        # -------------------------------------------------------------
        # Save cell-type summary
        # -------------------------------------------------------------

        summary_records.append(
            {
                "analysis_lineage": (
                    cell_metadata[
                        "analysis_lineage"
                    ].iloc[0]
                ),
                "analysis_cell_type": cell_type,
                "analysis_tier": (
                    cell_metadata[
                        "analysis_tier"
                    ].iloc[0]
                ),
                "pseudobulk_samples": number_samples,
                "developmental_groups_present": (
                    cell_metadata[
                        "developmental_group"
                    ].nunique()
                ),
                "minimum_detected_samples_per_gene": (
                    minimum_detected_samples
                ),
                "genes_passing_detection": (
                    len(eligible_gene_indices)
                ),
                "variable_genes_used": (
                    number_variable_genes
                ),
                "principal_components_used": (
                    number_components
                ),
                "PC1_variance_percent": (
                    variance_explained[0] * 100
                ),
                "PC2_variance_percent": (
                    variance_explained[1] * 100
                    if number_components >= 2
                    else np.nan
                ),
                "first_five_PC_variance_percent": (
                    np.sum(variance_explained) * 100
                ),
                "pca_distance_threshold": (
                    pca_distance_threshold
                ),
                "candidate_PCA_count": int(
                    candidate_pca_outlier.sum()
                ),
                "candidate_technical_count": int(
                    candidate_technical_outlier.sum()
                ),
                "candidate_review_count": int(
                    candidate_review.sum()
                ),
                "maximum_PCA_robust_distance": float(
                    np.max(pca_robust_distance)
                ),
                "maximum_absolute_technical_z": float(
                    np.max(
                        maximum_absolute_technical_z
                    )
                ),
            }
        )

        # -------------------------------------------------------------
        # Add one diagnostic page per cell type
        # -------------------------------------------------------------

        figure, axes = plt.subplots(
            1,
            2,
            figsize=(14, 5.5),
            constrained_layout=True,
        )

        axis_stage = axes[0]
        axis_candidates = axes[1]

        pc1_label = (
            "PC1 "
            f"({variance_explained[0] * 100:.1f}%)"
        )

        pc2_label = (
            "PC2 "
            f"({variance_explained[1] * 100:.1f}%)"
        )

        for developmental_group in DEVELOPMENTAL_ORDER:

            group_mask = (
                developmental_groups
                == developmental_group
            )

            if not group_mask.any():
                continue

            axis_stage.scatter(
                pca_scores[group_mask, 0],
                pca_scores[group_mask, 1],
                s=35,
                alpha=0.75,
                color=STAGE_COLORS[
                    developmental_group
                ],
                edgecolors="none",
                label=developmental_group,
            )

        if candidate_review.any():
            axis_stage.scatter(
                pca_scores[
                    candidate_review,
                    0,
                ],
                pca_scores[
                    candidate_review,
                    1,
                ],
                s=90,
                facecolors="none",
                edgecolors="black",
                linewidths=1.5,
                label="Candidate review",
            )

        axis_stage.set_title(
            "Developmental-group distribution"
        )
        axis_stage.set_xlabel(pc1_label)
        axis_stage.set_ylabel(pc2_label)
        axis_stage.grid(alpha=0.20)
        axis_stage.legend(
            loc="best",
            frameon=True,
        )

        axis_candidates.scatter(
            pca_scores[:, 0],
            pca_scores[:, 1],
            s=35,
            alpha=0.55,
            color="#808080",
            edgecolors="none",
        )

        if candidate_review.any():

            axis_candidates.scatter(
                pca_scores[
                    candidate_review,
                    0,
                ],
                pca_scores[
                    candidate_review,
                    1,
                ],
                s=85,
                color="#d62728",
                edgecolors="black",
                linewidths=0.8,
                label="Candidate review",
            )

            candidate_indices = np.flatnonzero(
                candidate_review
            )

            for sample_index in candidate_indices:

                axis_candidates.annotate(
                    str(
                        cell_metadata[
                            "donor_id"
                        ].iloc[sample_index]
                    ),
                    (
                        pca_scores[
                            sample_index,
                            0,
                        ],
                        pca_scores[
                            sample_index,
                            1,
                        ],
                    ),
                    xytext=(4, 4),
                    textcoords="offset points",
                    fontsize=7,
                )

            axis_candidates.legend(
                loc="best",
                frameon=True,
            )

        else:
            axis_candidates.text(
                0.5,
                0.95,
                "No candidate samples",
                transform=axis_candidates.transAxes,
                ha="center",
                va="top",
                fontsize=10,
            )

        axis_candidates.set_title(
            "Candidate-review screening"
        )
        axis_candidates.set_xlabel(pc1_label)
        axis_candidates.set_ylabel(pc2_label)
        axis_candidates.grid(alpha=0.20)

        figure.suptitle(
            readable_label(cell_type),
            fontsize=16,
            fontweight="bold",
        )

        diagnostic_pdf.savefig(
            figure,
            bbox_inches="tight",
        )

        plt.close(figure)


# ---------------------------------------------------------------------
# 9. Combine and save results
# ---------------------------------------------------------------------

if not score_tables:
    raise RuntimeError(
        "No cell types were successfully processed."
    )

score_table = pd.concat(
    score_tables,
    ignore_index=True,
)

summary_table = pd.DataFrame(
    summary_records
)

tier_rank = {
    tier_name: tier_number
    for tier_number, tier_name
    in enumerate(FORMAL_TIERS)
}

summary_table["_tier_rank"] = (
    summary_table["analysis_tier"]
    .map(tier_rank)
)

summary_table = (
    summary_table.sort_values(
        [
            "_tier_rank",
            "analysis_lineage",
            "analysis_cell_type",
        ]
    )
    .drop(columns="_tier_rank")
    .reset_index(drop=True)
)

candidate_table = (
    score_table.loc[
        score_table["candidate_review"]
    ]
    .copy()
    .reset_index(drop=True)
)

score_table.to_csv(
    SCORES_PATH,
    index=False,
)

summary_table.to_csv(
    SUMMARY_PATH,
    index=False,
)

candidate_table.to_csv(
    CANDIDATE_PATH,
    index=False,
)


# ---------------------------------------------------------------------
# 10. Create the overview figure
# ---------------------------------------------------------------------

print("Creating within-cell-type PCA overview...")

plot_summary = summary_table.copy()

plot_labels = (
    plot_summary["analysis_cell_type"]
    .map(readable_label)
    .tolist()
)

y_positions = np.arange(
    len(plot_summary)
)

bar_colors = [
    TIER_COLORS.get(tier, "#808080")
    for tier in plot_summary["analysis_tier"]
]

figure, axes = plt.subplots(
    2,
    2,
    figsize=(18, 16),
    constrained_layout=True,
)

axis_samples = axes[0, 0]
axis_variance = axes[0, 1]
axis_candidates = axes[1, 0]
axis_technical = axes[1, 1]


# Panel A
axis_samples.barh(
    y_positions,
    plot_summary["pseudobulk_samples"],
    color=bar_colors,
)

axis_samples.set_yticks(y_positions)
axis_samples.set_yticklabels(plot_labels)
axis_samples.invert_yaxis()
axis_samples.set_xlabel("Retained pseudobulk samples")
axis_samples.set_title(
    "A. Samples analyzed within each cell type"
)
axis_samples.grid(axis="x", alpha=0.25)

legend_handles = [
    mpatches.Patch(
        color=TIER_COLORS[tier],
        label=tier.split(":")[0],
    )
    for tier in FORMAL_TIERS
]

axis_samples.legend(
    handles=legend_handles,
    title="Analysis tier",
    loc="lower right",
)


# Panel B
combined_pc_variance = (
    plot_summary["PC1_variance_percent"]
    + plot_summary["PC2_variance_percent"]
)

axis_variance.barh(
    y_positions,
    combined_pc_variance,
    color="#4c78a8",
)

axis_variance.set_yticks(y_positions)
axis_variance.set_yticklabels(plot_labels)
axis_variance.invert_yaxis()
axis_variance.set_xlabel(
    "Variance explained by PC1 and PC2 (%)"
)
axis_variance.set_title(
    "B. Within-cell-type PCA variance"
)
axis_variance.grid(axis="x", alpha=0.25)


# Panel C
candidate_counts = (
    plot_summary["candidate_review_count"]
)

candidate_colors = [
    "#d62728" if count > 0 else "#bdbdbd"
    for count in candidate_counts
]

axis_candidates.barh(
    y_positions,
    candidate_counts,
    color=candidate_colors,
)

axis_candidates.set_yticks(y_positions)
axis_candidates.set_yticklabels(plot_labels)
axis_candidates.invert_yaxis()
axis_candidates.set_xlabel(
    "Samples flagged for manual review"
)
axis_candidates.set_title(
    "C. Candidate-review counts"
)
axis_candidates.grid(axis="x", alpha=0.25)


# Panel D
axis_technical.barh(
    y_positions,
    plot_summary[
        "maximum_absolute_technical_z"
    ],
    color="#f4a259",
)

axis_technical.axvline(
    TECHNICAL_Z_THRESHOLD,
    color="#d62728",
    linestyle="--",
    linewidth=1.5,
    label=(
        f"Review threshold = "
        f"{TECHNICAL_Z_THRESHOLD:g}"
    ),
)

axis_technical.set_yticks(y_positions)
axis_technical.set_yticklabels(plot_labels)
axis_technical.invert_yaxis()
axis_technical.set_xlabel(
    "Maximum absolute technical robust z-score"
)
axis_technical.set_title(
    "D. Strongest technical deviation by cell type"
)
axis_technical.grid(axis="x", alpha=0.25)
axis_technical.legend(loc="lower right")

figure.suptitle(
    "CELLxGENE within-cell-type PCA diagnostics",
    fontsize=20,
    fontweight="bold",
)

figure.savefig(
    OVERVIEW_PNG_PATH,
    dpi=300,
    bbox_inches="tight",
)

figure.savefig(
    OVERVIEW_PDF_PATH,
    bbox_inches="tight",
)

plt.close(figure)


# ---------------------------------------------------------------------
# 11. Write validation report
# ---------------------------------------------------------------------

number_processed_cell_types = len(
    summary_table
)

number_candidate_samples = len(
    candidate_table
)

number_pca_candidates = int(
    score_table["candidate_pca_outlier"].sum()
)

number_technical_candidates = int(
    score_table[
        "candidate_technical_outlier"
    ].sum()
)

with open(
    VALIDATION_PATH,
    "w",
    encoding="utf-8",
) as report:

    report.write(
        "CELLxGENE WITHIN-CELL-TYPE PCA VALIDATION\n"
    )
    report.write(
        "=========================================\n\n"
    )

    report.write("INPUT AND ANALYSIS SCOPE\n")
    report.write(
        f"Formal-analysis pseudobulk samples: "
        f"{number_formal_samples:,}\n"
    )
    report.write(
        "Included tiers: Tier 1, Tier 2, and Tier 3\n"
    )
    report.write(
        "Minimum pseudobulk size: 20 cells\n"
    )
    report.write(
        f"Cell types processed: "
        f"{number_processed_cell_types:,}\n"
    )
    report.write(
        f"Cell types skipped: "
        f"{len(skipped_records):,}\n\n"
    )

    report.write("NORMALIZATION AND PCA\n")
    report.write(
        "Normalization: log2(counts per million + 1)\n"
    )
    report.write(
        "Maximum variable genes per cell type: "
        f"{MAXIMUM_VARIABLE_GENES:,}\n"
    )
    report.write(
        "Maximum principal components per cell type: "
        f"{MAXIMUM_PCS}\n"
    )
    report.write(
        "PCA scores were centered by developmental-group "
        "median when at least three samples were available.\n\n"
    )

    report.write("CANDIDATE-REVIEW RULES\n")
    report.write(
        "PCA-distance threshold: median plus "
        f"{PCA_DISTANCE_MULTIPLIER:g} robust scales\n"
    )
    report.write(
        "Technical threshold: absolute robust z-score above "
        f"{TECHNICAL_Z_THRESHOLD:g}\n"
    )
    report.write(
        "Candidate flags are screening flags only.\n"
    )
    report.write(
        "No samples were automatically excluded.\n\n"
    )

    report.write("CANDIDATE-REVIEW RESULTS\n")
    report.write(
        f"Samples flagged by PCA distance: "
        f"{number_pca_candidates:,}\n"
    )
    report.write(
        f"Samples flagged by technical metrics: "
        f"{number_technical_candidates:,}\n"
    )
    report.write(
        f"Unique samples flagged for review: "
        f"{number_candidate_samples:,}\n\n"
    )

    if skipped_records:

        report.write("SKIPPED CELL TYPES\n")

        for skipped_record in skipped_records:
            report.write(
                f"{skipped_record['analysis_cell_type']}: "
                f"{skipped_record['reason']}\n"
            )

        report.write("\n")

    report.write("INTERPRETATION\n")
    report.write(
        "Candidate samples require biological and technical "
        "review before any exclusion decision.\n"
    )
    report.write(
        "Developmental position alone is not considered "
        "evidence of poor sample quality.\n"
    )
    report.write(
        "The raw pseudobulk count H5AD was not modified.\n\n"
    )

    report.write("OUTPUT FILES\n")
    report.write(f"{SCORES_PATH}\n")
    report.write(f"{SUMMARY_PATH}\n")
    report.write(f"{CANDIDATE_PATH}\n")
    report.write(f"{OVERVIEW_PNG_PATH}\n")
    report.write(f"{OVERVIEW_PDF_PATH}\n")
    report.write(f"{DIAGNOSTIC_PDF_PATH}\n")


# ---------------------------------------------------------------------
# 12. Completion message
# ---------------------------------------------------------------------

print()
print("Within-cell-type PCA completed.")
print(
    f"Formal-analysis samples: "
    f"{number_formal_samples:,}"
)
print(
    f"Cell types processed: "
    f"{number_processed_cell_types:,}"
)
print(
    f"Samples flagged by PCA distance: "
    f"{number_pca_candidates:,}"
)
print(
    f"Samples flagged by technical metrics: "
    f"{number_technical_candidates:,}"
)
print(
    f"Unique samples flagged for review: "
    f"{number_candidate_samples:,}"
)
print()
print("Overview figure:")
print(OVERVIEW_PNG_PATH)
print()
print("Validation report:")
print(VALIDATION_PATH)
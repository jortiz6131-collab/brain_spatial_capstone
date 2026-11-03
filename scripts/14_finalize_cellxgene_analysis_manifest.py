#!/usr/bin/env python3

"""
Finalize the CELLxGENE pseudobulk analysis manifest.

Primary QC decision:
- Exclude donor 1547 from the core analysis because of systematic
  low-complexity expression profiles across multiple cell types.
- Retain donor 1547 in a full-retention sensitivity analysis.
- Retain all other PCA candidate samples in the core analysis.
- Create an additional strict-QC sensitivity cohort that excludes
  the remaining candidate-review samples.

The raw pseudobulk H5AD is not modified.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# 1. Project paths
# ---------------------------------------------------------------------

PROJECT_DIR = Path.home() / "projects" / "brain_spatial_capstone"

QC_MANIFEST_PATH = (
    PROJECT_DIR
    / "results"
    / "tables"
    / "cellxgene_pseudobulk_qc_manifest.csv"
)

PCA_SCORES_PATH = (
    PROJECT_DIR
    / "results"
    / "tables"
    / "cellxgene_within_celltype_pca_scores.csv"
)

TABLE_DIR = PROJECT_DIR / "results" / "tables"
FIGURE_DIR = PROJECT_DIR / "results" / "figures"
METADATA_DIR = PROJECT_DIR / "data" / "metadata"

TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
METADATA_DIR.mkdir(parents=True, exist_ok=True)

FINAL_MANIFEST_PATH = (
    TABLE_DIR
    / "cellxgene_final_analysis_manifest.csv"
)

EXCLUSION_AUDIT_PATH = (
    TABLE_DIR
    / "cellxgene_final_qc_exclusion_audit.csv"
)

COUNT_SUMMARY_PATH = (
    TABLE_DIR
    / "cellxgene_final_analysis_sample_counts.csv"
)

FIGURE_PNG_PATH = (
    FIGURE_DIR
    / "cellxgene_final_qc_decision.png"
)

FIGURE_PDF_PATH = (
    FIGURE_DIR
    / "cellxgene_final_qc_decision.pdf"
)

VALIDATION_PATH = (
    METADATA_DIR
    / "cellxgene_final_analysis_manifest_validation.txt"
)


# ---------------------------------------------------------------------
# 2. Locked analysis settings
# ---------------------------------------------------------------------

EXCLUDED_CORE_DONOR = "1547"

EXCLUSION_REASON = (
    "Donor 1547 showed systematic low-complexity expression "
    "profiles across multiple cell types."
)

FORMAL_TIERS = [
    "Tier 1: Primary cell-type analysis",
    "Tier 2: Broad-label sensitivity analysis",
    "Tier 3: Exploratory temporal analysis",
]

TIER_1 = "Tier 1: Primary cell-type analysis"
TIER_2 = "Tier 2: Broad-label sensitivity analysis"
TIER_3 = "Tier 3: Exploratory temporal analysis"
TIER_4 = "Tier 4: Descriptive developmental population"

DEVELOPMENTAL_ORDER = [
    "Prenatal",
    "Neonatal and infancy",
    "Early childhood",
    "Middle childhood",
    "Adolescence",
    "Young adulthood",
    "Adult",
]


# ---------------------------------------------------------------------
# 3. Helper function
# ---------------------------------------------------------------------

def parse_boolean_column(series):
    """Convert Boolean-like values into True and False."""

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


def readable_label(value):
    """Replace underscores with spaces for figures."""

    return str(value).replace("_", " ")


# ---------------------------------------------------------------------
# 4. Load inputs
# ---------------------------------------------------------------------

print("Loading pseudobulk QC manifest...")
manifest = pd.read_csv(
    QC_MANIFEST_PATH,
    low_memory=False,
)

print("Loading within-cell-type PCA scores...")
pca_scores = pd.read_csv(
    PCA_SCORES_PATH,
    low_memory=False,
)

required_manifest_columns = [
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

missing_manifest_columns = [
    column
    for column in required_manifest_columns
    if column not in manifest.columns
]

if missing_manifest_columns:
    raise ValueError(
        "The QC manifest is missing required columns: "
        + ", ".join(missing_manifest_columns)
    )

required_pca_columns = [
    "pseudobulk_id",
    "pca_robust_distance",
    "pca_distance_threshold",
    "maximum_absolute_technical_z",
    "candidate_pca_outlier",
    "candidate_technical_outlier",
    "candidate_review",
    "candidate_reason",
    "stage_center_reference",
]

missing_pca_columns = [
    column
    for column in required_pca_columns
    if column not in pca_scores.columns
]

if missing_pca_columns:
    raise ValueError(
        "The PCA score table is missing required columns: "
        + ", ".join(missing_pca_columns)
    )

if manifest["pseudobulk_id"].duplicated().any():
    raise ValueError(
        "Duplicate pseudobulk IDs were found in the QC manifest."
    )

if pca_scores["pseudobulk_id"].duplicated().any():
    raise ValueError(
        "Duplicate pseudobulk IDs were found in the PCA scores."
    )


# ---------------------------------------------------------------------
# 5. Standardize data types
# ---------------------------------------------------------------------

manifest["donor_id"] = (
    manifest["donor_id"]
    .astype(str)
)

manifest["eligible_min_20_cells"] = parse_boolean_column(
    manifest["eligible_min_20_cells"]
)

for column in [
    "candidate_pca_outlier",
    "candidate_technical_outlier",
    "candidate_review",
]:
    pca_scores[column] = parse_boolean_column(
        pca_scores[column]
    )


# ---------------------------------------------------------------------
# 6. Merge PCA diagnostics into the full QC manifest
# ---------------------------------------------------------------------

pca_merge_columns = [
    "pseudobulk_id",
    "pca_robust_distance",
    "pca_distance_threshold",
    "maximum_absolute_technical_z",
    "candidate_pca_outlier",
    "candidate_technical_outlier",
    "candidate_review",
    "candidate_reason",
    "stage_center_reference",
]

manifest = manifest.merge(
    pca_scores[pca_merge_columns],
    on="pseudobulk_id",
    how="left",
    validate="one_to_one",
)

for column in [
    "candidate_pca_outlier",
    "candidate_technical_outlier",
    "candidate_review",
]:
    manifest[column] = (
        manifest[column]
        .fillna(False)
        .astype(bool)
    )

manifest["candidate_reason"] = (
    manifest["candidate_reason"]
    .fillna("Not evaluated outside formal-analysis tiers")
)

manifest["stage_center_reference"] = (
    manifest["stage_center_reference"]
    .fillna("Not evaluated outside formal-analysis tiers")
)


# ---------------------------------------------------------------------
# 7. Reconstruct the base formal-analysis cohort
# ---------------------------------------------------------------------

base_formal_analysis = (
    manifest["eligible_min_20_cells"]
    & manifest["analysis_tier"].isin(FORMAL_TIERS)
)

if int(base_formal_analysis.sum()) != 1398:
    raise ValueError(
        "Expected 1,398 base formal-analysis samples, but found "
        f"{int(base_formal_analysis.sum()):,}."
    )

if len(pca_scores) != 1398:
    raise ValueError(
        "Expected 1,398 rows in the within-cell-type PCA scores, "
        f"but found {len(pca_scores):,}."
    )


# ---------------------------------------------------------------------
# 8. Calculate within-cell-type QC percentiles
# ---------------------------------------------------------------------

percentile_metrics = [
    "mean_counts_per_cell",
    "total_raw_counts",
    "detected_genes",
]

for metric in percentile_metrics:

    percentile_column = (
        f"{metric}_percentile_within_celltype"
    )

    manifest[percentile_column] = np.nan

    formal_percentiles = (
        manifest.loc[base_formal_analysis]
        .groupby("analysis_cell_type")[metric]
        .rank(
            pct=True,
            method="average",
        )
        * 100
    )

    manifest.loc[
        base_formal_analysis,
        percentile_column,
    ] = formal_percentiles


# ---------------------------------------------------------------------
# 9. Define the three final analysis cohorts
# ---------------------------------------------------------------------

donor_level_qc_exclusion = (
    base_formal_analysis
    & (
        manifest["donor_id"]
        == EXCLUDED_CORE_DONOR
    )
)

core_analysis_include = (
    base_formal_analysis
    & ~donor_level_qc_exclusion
)

full_retention_sensitivity_include = (
    base_formal_analysis
)

strict_qc_sensitivity_include = (
    core_analysis_include
    & ~manifest["candidate_review"]
)

manifest[
    "base_formal_analysis_include"
] = base_formal_analysis

manifest[
    "donor_level_qc_exclusion"
] = donor_level_qc_exclusion

manifest[
    "donor_level_qc_exclusion_reason"
] = np.where(
    donor_level_qc_exclusion,
    EXCLUSION_REASON,
    "",
)

manifest[
    "core_analysis_include"
] = core_analysis_include

manifest[
    "full_retention_sensitivity_include"
] = full_retention_sensitivity_include

manifest[
    "strict_qc_sensitivity_include"
] = strict_qc_sensitivity_include

manifest[
    "candidate_review_retained_in_core"
] = (
    core_analysis_include
    & manifest["candidate_review"]
)


# ---------------------------------------------------------------------
# 10. Define tier-specific cohorts
# ---------------------------------------------------------------------

manifest[
    "final_primary_marker_discovery_include"
] = (
    core_analysis_include
    & (
        manifest["analysis_tier"]
        == TIER_1
    )
)

manifest[
    "final_broad_label_sensitivity_include"
] = (
    core_analysis_include
    & (
        manifest["analysis_tier"]
        == TIER_2
    )
)

manifest[
    "final_exploratory_temporal_include"
] = (
    core_analysis_include
    & (
        manifest["analysis_tier"]
        == TIER_3
    )
)

manifest[
    "final_descriptive_only_include"
] = (
    manifest["eligible_min_20_cells"]
    & (
        manifest["analysis_tier"]
        == TIER_4
    )
)


# ---------------------------------------------------------------------
# 11. Assign a final analysis status
# ---------------------------------------------------------------------

status_conditions = [
    ~manifest["eligible_min_20_cells"],
    (
        manifest["eligible_min_20_cells"]
        & (
            manifest["analysis_tier"]
            == TIER_4
        )
    ),
    donor_level_qc_exclusion,
    (
        core_analysis_include
        & manifest["candidate_review"]
    ),
    core_analysis_include,
]

status_values = [
    "Excluded from modeling: fewer than 20 cells",
    "Retained for descriptive analysis only",
    (
        "Excluded from core analysis; retained in "
        "full-retention sensitivity analysis"
    ),
    (
        "Included in core analysis; candidate-review "
        "flag retained"
    ),
    "Included in core analysis",
]

manifest["final_analysis_status"] = np.select(
    status_conditions,
    status_values,
    default=(
        "Retained in manifest but outside the "
        "defined analysis cohorts"
    ),
)


# ---------------------------------------------------------------------
# 12. Validate expected cohort sizes
# ---------------------------------------------------------------------

number_donor_exclusions = int(
    donor_level_qc_exclusion.sum()
)

number_core_samples = int(
    core_analysis_include.sum()
)

number_full_retention_samples = int(
    full_retention_sensitivity_include.sum()
)

number_strict_qc_samples = int(
    strict_qc_sensitivity_include.sum()
)

number_primary_marker_samples = int(
    manifest[
        "final_primary_marker_discovery_include"
    ].sum()
)

number_broad_sensitivity_samples = int(
    manifest[
        "final_broad_label_sensitivity_include"
    ].sum()
)

number_exploratory_samples = int(
    manifest[
        "final_exploratory_temporal_include"
    ].sum()
)

number_descriptive_samples = int(
    manifest[
        "final_descriptive_only_include"
    ].sum()
)

expected_counts = {
    "Donor-level excluded samples": (
        number_donor_exclusions,
        10,
    ),
    "Core analysis samples": (
        number_core_samples,
        1388,
    ),
    "Full-retention sensitivity samples": (
        number_full_retention_samples,
        1398,
    ),
    "Strict-QC sensitivity samples": (
        number_strict_qc_samples,
        1357,
    ),
    "Primary marker-discovery samples": (
        number_primary_marker_samples,
        1139,
    ),
    "Broad-label sensitivity samples": (
        number_broad_sensitivity_samples,
        180,
    ),
    "Exploratory temporal samples": (
        number_exploratory_samples,
        69,
    ),
    "Descriptive-only samples": (
        number_descriptive_samples,
        42,
    ),
}

for label, (observed, expected) in expected_counts.items():

    if observed != expected:
        raise ValueError(
            f"{label}: expected {expected:,}, "
            f"but found {observed:,}."
        )


# ---------------------------------------------------------------------
# 13. Create donor 1547 exclusion audit
# ---------------------------------------------------------------------

exclusion_audit = (
    manifest.loc[donor_level_qc_exclusion]
    .copy()
    .sort_values(
        [
            "analysis_tier",
            "analysis_cell_type",
        ]
    )
    .reset_index(drop=True)
)

audit_columns = [
    "pseudobulk_id",
    "donor_id",
    "developmental_group",
    "sex",
    "analysis_lineage",
    "analysis_cell_type",
    "analysis_tier",
    "n_cells",
    "total_raw_counts",
    "detected_genes",
    "mean_counts_per_cell",
    "mean_counts_per_cell_percentile_within_celltype",
    "total_raw_counts_percentile_within_celltype",
    "detected_genes_percentile_within_celltype",
    "candidate_pca_outlier",
    "candidate_technical_outlier",
    "candidate_review",
    "candidate_reason",
    "donor_level_qc_exclusion_reason",
]

exclusion_audit = exclusion_audit[
    audit_columns
]

exclusion_audit.to_csv(
    EXCLUSION_AUDIT_PATH,
    index=False,
)


# ---------------------------------------------------------------------
# 14. Create developmental-group and tier count summary
# ---------------------------------------------------------------------

count_records = []

for developmental_group in DEVELOPMENTAL_ORDER:

    for analysis_tier in FORMAL_TIERS:

        group_mask = (
            manifest["developmental_group"]
            == developmental_group
        )

        tier_mask = (
            manifest["analysis_tier"]
            == analysis_tier
        )

        subset_mask = group_mask & tier_mask

        count_records.append(
            {
                "developmental_group": (
                    developmental_group
                ),
                "analysis_tier": analysis_tier,
                "base_formal_samples": int(
                    (
                        subset_mask
                        & base_formal_analysis
                    ).sum()
                ),
                "core_analysis_samples": int(
                    (
                        subset_mask
                        & core_analysis_include
                    ).sum()
                ),
                "full_retention_sensitivity_samples": int(
                    (
                        subset_mask
                        & full_retention_sensitivity_include
                    ).sum()
                ),
                "strict_qc_sensitivity_samples": int(
                    (
                        subset_mask
                        & strict_qc_sensitivity_include
                    ).sum()
                ),
                "donor_1547_excluded_samples": int(
                    (
                        subset_mask
                        & donor_level_qc_exclusion
                    ).sum()
                ),
                "core_analysis_unique_donors": int(
                    manifest.loc[
                        (
                            subset_mask
                            & core_analysis_include
                        ),
                        "donor_id",
                    ].nunique()
                ),
            }
        )

count_summary = pd.DataFrame(count_records)

count_summary.to_csv(
    COUNT_SUMMARY_PATH,
    index=False,
)


# ---------------------------------------------------------------------
# 15. Save the final full manifest
# ---------------------------------------------------------------------

manifest.to_csv(
    FINAL_MANIFEST_PATH,
    index=False,
)


# ---------------------------------------------------------------------
# 16. Create report-ready QC decision figure
# ---------------------------------------------------------------------

print("Creating final QC decision figure...")

stage_count_records = []

for developmental_group in DEVELOPMENTAL_ORDER:

    stage_mask = (
        manifest["developmental_group"]
        == developmental_group
    )

    stage_count_records.append(
        {
            "developmental_group": developmental_group,
            "before_exclusion": int(
                (
                    stage_mask
                    & base_formal_analysis
                ).sum()
            ),
            "core_analysis": int(
                (
                    stage_mask
                    & core_analysis_include
                ).sum()
            ),
        }
    )

stage_counts = pd.DataFrame(
    stage_count_records
)

figure, axes = plt.subplots(
    1,
    2,
    figsize=(18, 7),
    constrained_layout=True,
)

axis_counts = axes[0]
axis_percentiles = axes[1]


# Panel A: before and after donor-level exclusion
x_positions = np.arange(
    len(stage_counts)
)

bar_width = 0.38

axis_counts.bar(
    x_positions - bar_width / 2,
    stage_counts["before_exclusion"],
    width=bar_width,
    color="#9ecae1",
    label="Before donor-level exclusion",
)

axis_counts.bar(
    x_positions + bar_width / 2,
    stage_counts["core_analysis"],
    width=bar_width,
    color="#2171b5",
    label="Core analysis",
)

axis_counts.set_xticks(x_positions)

axis_counts.set_xticklabels(
    stage_counts["developmental_group"],
    rotation=35,
    ha="right",
)

axis_counts.set_ylabel(
    "Formal-analysis pseudobulk samples"
)

axis_counts.set_title(
    "A. Developmental-group coverage is preserved"
)

axis_counts.grid(
    axis="y",
    alpha=0.25,
)

axis_counts.legend(
    loc="best",
    frameon=True,
)


# Panel B: donor 1547 percentiles
plot_audit = exclusion_audit.sort_values(
    "mean_counts_per_cell_percentile_within_celltype",
    ascending=True,
).reset_index(drop=True)

y_positions = np.arange(
    len(plot_audit)
)

axis_percentiles.scatter(
    plot_audit[
        "mean_counts_per_cell_percentile_within_celltype"
    ],
    y_positions,
    s=65,
    color="#d62728",
    label="Mean counts per cell",
)

axis_percentiles.scatter(
    plot_audit[
        "detected_genes_percentile_within_celltype"
    ],
    y_positions,
    s=65,
    color="#ff7f0e",
    marker="s",
    label="Detected genes",
)

axis_percentiles.axvline(
    10,
    color="#4d4d4d",
    linestyle="--",
    linewidth=1.3,
    label="10th percentile",
)

axis_percentiles.set_yticks(
    y_positions
)

axis_percentiles.set_yticklabels(
    plot_audit["analysis_cell_type"]
    .map(readable_label)
)

axis_percentiles.set_xlim(
    0,
    100,
)

axis_percentiles.set_xlabel(
    "Percentile within the same cell type"
)

axis_percentiles.set_title(
    "B. Donor 1547 profiles show consistently low complexity"
)

axis_percentiles.grid(
    axis="x",
    alpha=0.25,
)

axis_percentiles.legend(
    loc="lower right",
    frameon=True,
)

figure.suptitle(
    "CELLxGENE final pseudobulk QC decision",
    fontsize=20,
    fontweight="bold",
)

figure.savefig(
    FIGURE_PNG_PATH,
    dpi=300,
    bbox_inches="tight",
)

figure.savefig(
    FIGURE_PDF_PATH,
    bbox_inches="tight",
)

plt.close(figure)


# ---------------------------------------------------------------------
# 17. Write validation report
# ---------------------------------------------------------------------

donor_audit_medians = (
    exclusion_audit[
        [
            "mean_counts_per_cell_percentile_within_celltype",
            "total_raw_counts_percentile_within_celltype",
            "detected_genes_percentile_within_celltype",
        ]
    ]
    .median()
)

with open(
    VALIDATION_PATH,
    "w",
    encoding="utf-8",
) as report:

    report.write(
        "CELLxGENE FINAL ANALYSIS MANIFEST VALIDATION\n"
    )
    report.write(
        "===========================================\n\n"
    )

    report.write("INPUT ALIGNMENT\n")
    report.write(
        f"Full pseudobulk manifest rows: "
        f"{len(manifest):,}\n"
    )
    report.write(
        f"Within-cell-type PCA rows: "
        f"{len(pca_scores):,}\n"
    )
    report.write(
        "Pseudobulk IDs unique: True\n"
    )
    report.write(
        "PCA diagnostics merged successfully: True\n\n"
    )

    report.write("FINAL QC DECISION\n")
    report.write(
        f"Donor excluded from core analysis: "
        f"{EXCLUDED_CORE_DONOR}\n"
    )
    report.write(
        f"Formal pseudobulk profiles excluded: "
        f"{number_donor_exclusions:,}\n"
    )
    report.write(
        f"Reason: {EXCLUSION_REASON}\n"
    )
    report.write(
        "The excluded donor remains available in the "
        "full-retention sensitivity cohort.\n\n"
    )

    report.write("DONOR 1547 MEDIAN WITHIN-CELL-TYPE PERCENTILES\n")
    report.write(
        "Mean counts per cell: "
        f"{donor_audit_medians['mean_counts_per_cell_percentile_within_celltype']:.2f}\n"
    )
    report.write(
        "Total raw counts: "
        f"{donor_audit_medians['total_raw_counts_percentile_within_celltype']:.2f}\n"
    )
    report.write(
        "Detected genes: "
        f"{donor_audit_medians['detected_genes_percentile_within_celltype']:.2f}\n\n"
    )

    report.write("FINAL COHORT SIZES\n")
    report.write(
        f"Base formal-analysis cohort: "
        f"{int(base_formal_analysis.sum()):,}\n"
    )
    report.write(
        f"Core analysis cohort: "
        f"{number_core_samples:,}\n"
    )
    report.write(
        f"Full-retention sensitivity cohort: "
        f"{number_full_retention_samples:,}\n"
    )
    report.write(
        f"Strict-QC sensitivity cohort: "
        f"{number_strict_qc_samples:,}\n"
    )
    report.write(
        f"Tier 1 primary marker-discovery cohort: "
        f"{number_primary_marker_samples:,}\n"
    )
    report.write(
        f"Tier 2 broad-label sensitivity cohort: "
        f"{number_broad_sensitivity_samples:,}\n"
    )
    report.write(
        f"Tier 3 exploratory temporal cohort: "
        f"{number_exploratory_samples:,}\n"
    )
    report.write(
        f"Tier 4 descriptive-only cohort: "
        f"{number_descriptive_samples:,}\n\n"
    )

    report.write("DATA PRESERVATION\n")
    report.write(
        "The raw pseudobulk count H5AD was not modified.\n"
    )
    report.write(
        "All inclusion and exclusion decisions are encoded "
        "as Boolean manifest columns.\n"
    )
    report.write(
        "No source data were deleted.\n\n"
    )

    report.write("OUTPUT FILES\n")
    report.write(f"{FINAL_MANIFEST_PATH}\n")
    report.write(f"{EXCLUSION_AUDIT_PATH}\n")
    report.write(f"{COUNT_SUMMARY_PATH}\n")
    report.write(f"{FIGURE_PNG_PATH}\n")
    report.write(f"{FIGURE_PDF_PATH}\n")


# ---------------------------------------------------------------------
# 18. Completion message
# ---------------------------------------------------------------------

print()
print("Final analysis manifest completed.")
print(
    f"Base formal-analysis samples: "
    f"{int(base_formal_analysis.sum()):,}"
)
print(
    f"Core analysis samples: "
    f"{number_core_samples:,}"
)
print(
    f"Full-retention sensitivity samples: "
    f"{number_full_retention_samples:,}"
)
print(
    f"Strict-QC sensitivity samples: "
    f"{number_strict_qc_samples:,}"
)
print(
    f"Donor 1547 profiles excluded from core analysis: "
    f"{number_donor_exclusions:,}"
)
print()
print("Final QC figure:")
print(FIGURE_PNG_PATH)
print()
print("Validation report:")
print(VALIDATION_PATH)
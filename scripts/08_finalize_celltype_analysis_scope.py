"""
Finalize the CELLxGENE fine-cell-type analysis scope.

This script:
1. Assigns each cell type to a predefined analysis tier.
2. Summarizes donor coverage across developmental groups.
3. Creates a report-ready donor-coverage heatmap.
4. Writes a validation record documenting the final decisions.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch


# ---------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[1]

TABLE_DIR = PROJECT_DIR / "results/tables"
FIGURE_DIR = PROJECT_DIR / "results/figures"
METADATA_DIR = PROJECT_DIR / "data/metadata"

STAGE_INPUT = (
    TABLE_DIR
    / "cellxgene_fine_celltype_stage_eligibility.csv"
)

TEMPORAL_INPUT = (
    TABLE_DIR
    / "cellxgene_fine_celltype_temporal_eligibility.csv"
)

LINEAGE_INPUT = (
    TABLE_DIR
    / "cellxgene_lineage_stage_eligibility.csv"
)

SCOPE_OUTPUT = (
    TABLE_DIR
    / "cellxgene_final_analysis_scope.csv"
)

STAGE_SUMMARY_OUTPUT = (
    TABLE_DIR
    / "cellxgene_final_stage_summary.csv"
)

COVERAGE_MATRIX_OUTPUT = (
    TABLE_DIR
    / "cellxgene_final_donor_coverage_matrix.csv"
)

HEATMAP_PNG = (
    FIGURE_DIR
    / "cellxgene_fine_celltype_donor_coverage_heatmap.png"
)

HEATMAP_PDF = (
    FIGURE_DIR
    / "cellxgene_fine_celltype_donor_coverage_heatmap.pdf"
)

VALIDATION_OUTPUT = (
    METADATA_DIR
    / "cellxgene_final_analysis_scope_validation.txt"
)


DEVELOPMENTAL_GROUP_ORDER = [
    "Prenatal",
    "Neonatal and infancy",
    "Early childhood",
    "Middle childhood",
    "Adolescence",
    "Young adulthood",
    "Adult",
]

LINEAGE_ORDER = [
    "Excitatory_neuron",
    "Interneuron",
    "Glia",
    "Microglia",
    "Vascular",
]


# ---------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------

def require_columns(dataframe, columns, table_name):
    """Confirm that all required columns are present."""

    missing = [
        column
        for column in columns
        if column not in dataframe.columns
    ]

    if missing:
        raise KeyError(
            f"{table_name} is missing required columns: {missing}"
        )


def ensure_boolean(series):
    """Convert common Boolean representations to true/false values."""

    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)

    normalized = series.astype("string").str.strip().str.lower()

    mapping = {
        "true": True,
        "false": False,
        "1": True,
        "0": False,
        "yes": True,
        "no": False,
    }

    converted = normalized.map(mapping)

    if converted.isna().any():
        unknown = sorted(
            normalized[converted.isna()].dropna().unique()
        )
        raise ValueError(
            "Unrecognized Boolean values were found: "
            f"{unknown}"
        )

    return converted.astype(bool)


def assign_analysis_tier(row):
    """Assign a reproducible analysis tier to one cell type."""

    cell_type = str(row["analysis_cell_type"])

    is_unspecified = cell_type.endswith("_unspecified")

    if row["preferred_pairwise_eligible"] and not is_unspecified:
        return "Tier 1: Primary cell-type analysis"

    if row["preferred_pairwise_eligible"] and is_unspecified:
        return "Tier 2: Broad-label sensitivity analysis"

    if row["pairwise_temporal_eligible"]:
        return "Tier 3: Exploratory temporal analysis"

    return "Tier 4: Descriptive developmental population"


def assign_recommended_analysis(row):
    """Describe the appropriate use of each analysis tier."""

    tier = row["analysis_tier"]

    if tier == "Tier 1: Primary cell-type analysis":
        return (
            "Primary marker discovery and temporal "
            "differential-expression analysis"
        )

    if tier == "Tier 2: Broad-label sensitivity analysis":
        return (
            "Lineage-level or sensitivity analysis; do not interpret "
            "as a precise cellular subtype"
        )

    if tier == "Tier 3: Exploratory temporal analysis":
        return (
            "Exploratory temporal analysis with donor-count "
            "limitations stated explicitly"
        )

    return (
        "Descriptive abundance and stage-restriction analysis only; "
        "exclude from formal temporal differential-expression tests"
    )


# ---------------------------------------------------------------------
# Load and validate input tables
# ---------------------------------------------------------------------

for required_path in [
    STAGE_INPUT,
    TEMPORAL_INPUT,
    LINEAGE_INPUT,
]:
    if not required_path.exists():
        raise FileNotFoundError(
            f"Required input file was not found:\n{required_path}"
        )

TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
METADATA_DIR.mkdir(parents=True, exist_ok=True)

print("Loading eligibility tables...")

stage = pd.read_csv(STAGE_INPUT, low_memory=False)
temporal = pd.read_csv(TEMPORAL_INPUT, low_memory=False)
lineage = pd.read_csv(LINEAGE_INPUT, low_memory=False)

require_columns(
    stage,
    [
        "analysis_lineage",
        "analysis_cell_type",
        "developmental_group",
        "total_cells",
        "total_donors",
        "donors_with_20_cells",
        "donors_with_50_cells",
        "donors_with_100_cells",
        "eligible_exploratory_min3_donors_20_cells",
        "eligible_preferred_min5_donors_20_cells",
        "eligible_sensitivity_min3_donors_50_cells",
        "eligible_sensitivity_min3_donors_100_cells",
    ],
    "Cell-type stage eligibility table",
)

require_columns(
    temporal,
    [
        "analysis_lineage",
        "analysis_cell_type",
        "developmental_groups_observed",
        "groups_with_min3_donors_20_cells",
        "groups_with_min5_donors_20_cells",
        "groups_with_min3_donors_50_cells",
        "groups_with_min3_donors_100_cells",
        "total_cells",
        "pairwise_temporal_eligible",
        "multistage_temporal_eligible",
        "preferred_pairwise_eligible",
    ],
    "Cell-type temporal eligibility table",
)

require_columns(
    lineage,
    [
        "analysis_lineage",
        "developmental_group",
        "total_donors",
        "eligible_exploratory_min3_donors_20_cells",
    ],
    "Lineage stage eligibility table",
)

boolean_columns_stage = [
    "eligible_exploratory_min3_donors_20_cells",
    "eligible_preferred_min5_donors_20_cells",
    "eligible_sensitivity_min3_donors_50_cells",
    "eligible_sensitivity_min3_donors_100_cells",
]

for column in boolean_columns_stage:
    stage[column] = ensure_boolean(stage[column])

boolean_columns_temporal = [
    "pairwise_temporal_eligible",
    "multistage_temporal_eligible",
    "preferred_pairwise_eligible",
]

for column in boolean_columns_temporal:
    temporal[column] = ensure_boolean(temporal[column])

lineage[
    "eligible_exploratory_min3_donors_20_cells"
] = ensure_boolean(
    lineage[
        "eligible_exploratory_min3_donors_20_cells"
    ]
)

if temporal["analysis_cell_type"].duplicated().any():
    raise ValueError(
        "The temporal eligibility table contains duplicate cell types."
    )

if temporal["analysis_cell_type"].nunique() != 29:
    raise ValueError(
        "Expected 29 analysis cell types, but found "
        f"{temporal['analysis_cell_type'].nunique()}."
    )


# ---------------------------------------------------------------------
# Assign final analysis tiers
# ---------------------------------------------------------------------

print("Assigning final analysis tiers...")

scope = temporal.copy()

scope["analysis_tier"] = scope.apply(
    assign_analysis_tier,
    axis=1,
)

scope["recommended_analysis"] = scope.apply(
    assign_recommended_analysis,
    axis=1,
)

scope["include_primary_marker_discovery"] = (
    scope["analysis_tier"]
    == "Tier 1: Primary cell-type analysis"
)

scope["include_broad_sensitivity_analysis"] = (
    scope["analysis_tier"]
    == "Tier 2: Broad-label sensitivity analysis"
)

scope["include_exploratory_analysis"] = (
    scope["analysis_tier"]
    == "Tier 3: Exploratory temporal analysis"
)

scope["descriptive_only"] = (
    scope["analysis_tier"]
    == "Tier 4: Descriptive developmental population"
)

scope["lineage_order"] = scope["analysis_lineage"].map(
    {
        lineage_name: position
        for position, lineage_name in enumerate(LINEAGE_ORDER)
    }
)

scope = scope.sort_values(
    ["lineage_order", "analysis_cell_type"]
).drop(columns="lineage_order")

tier_order = [
    "Tier 1: Primary cell-type analysis",
    "Tier 2: Broad-label sensitivity analysis",
    "Tier 3: Exploratory temporal analysis",
    "Tier 4: Descriptive developmental population",
]

scope["analysis_tier"] = pd.Categorical(
    scope["analysis_tier"],
    categories=tier_order,
    ordered=True,
)

scope.to_csv(SCOPE_OUTPUT, index=False)


# ---------------------------------------------------------------------
# Create developmental-stage summary
# ---------------------------------------------------------------------

print("Summarizing developmental-stage coverage...")

stage_summary_rows = []

for developmental_group in DEVELOPMENTAL_GROUP_ORDER:
    stage_subset = stage.loc[
        stage["developmental_group"] == developmental_group
    ].copy()

    lineage_subset = lineage.loc[
        lineage["developmental_group"] == developmental_group
    ].copy()

    stage_summary_rows.append(
        {
            "developmental_group": developmental_group,
            "maximum_available_donors": int(
                lineage_subset["total_donors"].max()
            ),
            "observed_cell_types": int(
                stage_subset["analysis_cell_type"].nunique()
            ),
            "cell_types_exploratory_eligible": int(
                stage_subset[
                    "eligible_exploratory_min3_donors_20_cells"
                ].sum()
            ),
            "cell_types_preferred_eligible": int(
                stage_subset[
                    "eligible_preferred_min5_donors_20_cells"
                ].sum()
            ),
            "cell_types_eligible_at_50_cells": int(
                stage_subset[
                    "eligible_sensitivity_min3_donors_50_cells"
                ].sum()
            ),
            "cell_types_eligible_at_100_cells": int(
                stage_subset[
                    "eligible_sensitivity_min3_donors_100_cells"
                ].sum()
            ),
            "lineages_exploratory_eligible": int(
                lineage_subset[
                    "eligible_exploratory_min3_donors_20_cells"
                ].sum()
            ),
        }
    )

stage_summary = pd.DataFrame(stage_summary_rows)
stage_summary.to_csv(STAGE_SUMMARY_OUTPUT, index=False)


# ---------------------------------------------------------------------
# Construct donor-coverage matrix
# ---------------------------------------------------------------------

coverage_matrix = (
    stage.pivot_table(
        index="analysis_cell_type",
        columns="developmental_group",
        values="donors_with_20_cells",
        aggfunc="max",
        fill_value=0,
    )
    .reindex(columns=DEVELOPMENTAL_GROUP_ORDER, fill_value=0)
)

celltype_metadata = (
    scope[
        [
            "analysis_cell_type",
            "analysis_lineage",
            "analysis_tier",
        ]
    ]
    .copy()
)

celltype_metadata["lineage_order"] = (
    celltype_metadata["analysis_lineage"].map(
        {
            lineage_name: position
            for position, lineage_name in enumerate(LINEAGE_ORDER)
        }
    )
)

celltype_metadata = celltype_metadata.sort_values(
    ["lineage_order", "analysis_cell_type"]
)

ordered_cell_types = celltype_metadata[
    "analysis_cell_type"
].tolist()

coverage_matrix = coverage_matrix.reindex(
    ordered_cell_types,
    fill_value=0,
)

coverage_matrix.index.name = "analysis_cell_type"
coverage_matrix.reset_index().to_csv(
    COVERAGE_MATRIX_OUTPUT,
    index=False,
)


# ---------------------------------------------------------------------
# Convert donor counts into visual eligibility categories
# ---------------------------------------------------------------------

def donor_category(value):
    """
    Convert donor counts to categories:
    0 = no eligible donors
    1 = one or two donors
    2 = three or four donors
    3 = five or more donors
    """

    if value == 0:
        return 0

    if value < 3:
        return 1

    if value < 5:
        return 2

    return 3


category_matrix = coverage_matrix.map(donor_category)

coverage_colors = ListedColormap(
    [
        "#E5E7EB",  # No eligible donors
        "#E76F51",  # Fewer than 3 donors
        "#F4A261",  # 3–4 donors
        "#2A9D8F",  # 5 or more donors
    ]
)


# ---------------------------------------------------------------------
# Create report-ready heatmap
# ---------------------------------------------------------------------

print("Creating donor-coverage heatmap...")

number_rows = coverage_matrix.shape[0]
figure_height = max(12, number_rows * 0.42)

fig, ax = plt.subplots(
    figsize=(14, figure_height)
)

image = ax.imshow(
    category_matrix.to_numpy(),
    cmap=coverage_colors,
    vmin=0,
    vmax=3,
    aspect="auto",
)

ax.set_xticks(
    np.arange(len(DEVELOPMENTAL_GROUP_ORDER))
)

ax.set_xticklabels(
    DEVELOPMENTAL_GROUP_ORDER,
    rotation=35,
    ha="right",
    fontsize=10,
)

ax.set_yticks(
    np.arange(len(ordered_cell_types))
)

display_cell_types = [
    cell_type.replace("_", " ")
    for cell_type in ordered_cell_types
]

ax.set_yticklabels(
    display_cell_types,
    fontsize=9,
)

ax.set_xlabel(
    "Developmental group",
    fontsize=11,
    fontweight="bold",
)

ax.set_ylabel(
    "Analysis cell type",
    fontsize=11,
    fontweight="bold",
)

ax.set_title(
    "Donor coverage for fine-cell-type developmental comparisons",
    fontsize=15,
    fontweight="bold",
    pad=18,
)

ax.text(
    0.5,
    1.01,
    (
        "Numbers indicate donors with at least 20 cells "
        "for the corresponding cell type"
    ),
    transform=ax.transAxes,
    ha="center",
    va="bottom",
    fontsize=10,
)

# Add donor-count labels to every heatmap cell.
for row_index in range(coverage_matrix.shape[0]):
    for column_index in range(coverage_matrix.shape[1]):
        donor_count = int(
            coverage_matrix.iloc[row_index, column_index]
        )

        category = int(
            category_matrix.iloc[row_index, column_index]
        )

        text_color = (
            "white"
            if category in {1, 3}
            else "black"
        )

        ax.text(
            column_index,
            row_index,
            str(donor_count),
            ha="center",
            va="center",
            fontsize=8,
            color=text_color,
            fontweight="bold",
        )

# Add white grid lines between cells.
ax.set_xticks(
    np.arange(-0.5, coverage_matrix.shape[1], 1),
    minor=True,
)

ax.set_yticks(
    np.arange(-0.5, coverage_matrix.shape[0], 1),
    minor=True,
)

ax.grid(
    which="minor",
    color="white",
    linestyle="-",
    linewidth=1.2,
)

ax.tick_params(
    which="minor",
    bottom=False,
    left=False,
)

# Add separators between biological lineages.
ordered_metadata = (
    celltype_metadata
    .set_index("analysis_cell_type")
    .loc[ordered_cell_types]
)

lineages_in_order = ordered_metadata[
    "analysis_lineage"
].tolist()

for index in range(1, len(lineages_in_order)):
    if lineages_in_order[index] != lineages_in_order[index - 1]:
        ax.axhline(
            index - 0.5,
            color="#1F2937",
            linewidth=2.5,
        )

legend_elements = [
    Patch(
        facecolor="#E5E7EB",
        label="No eligible donors",
    ),
    Patch(
        facecolor="#E76F51",
        label="1–2 donors: insufficient",
    ),
    Patch(
        facecolor="#F4A261",
        label="3–4 donors: exploratory",
    ),
    Patch(
        facecolor="#2A9D8F",
        label="≥5 donors: preferred",
    ),
]

ax.legend(
    handles=legend_elements,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.20),
    ncol=2,
    frameon=False,
    fontsize=9,
    title_fontsize=10,
)

fig.subplots_adjust(
    left=0.32,
    right=0.97,
    top=0.92,
    bottom=0.28,
)

fig.savefig(
    HEATMAP_PNG,
    dpi=300,
    bbox_inches="tight",
    facecolor="white",
)

fig.savefig(
    HEATMAP_PDF,
    bbox_inches="tight",
    facecolor="white",
)

plt.close(fig)


# ---------------------------------------------------------------------
# Validate tier counts and write reproducibility record
# ---------------------------------------------------------------------

tier_counts = (
    scope["analysis_tier"]
    .value_counts()
    .reindex(tier_order, fill_value=0)
)

tier_1_count = int(tier_counts.iloc[0])
tier_2_count = int(tier_counts.iloc[1])
tier_3_count = int(tier_counts.iloc[2])
tier_4_count = int(tier_counts.iloc[3])

if (
    tier_1_count
    + tier_2_count
    + tier_3_count
    + tier_4_count
    != 29
):
    raise ValueError(
        "The final analysis tiers do not sum to 29 cell types."
    )

tier_1_types = scope.loc[
    scope["analysis_tier"]
    == "Tier 1: Primary cell-type analysis",
    "analysis_cell_type",
].tolist()

tier_2_types = scope.loc[
    scope["analysis_tier"]
    == "Tier 2: Broad-label sensitivity analysis",
    "analysis_cell_type",
].tolist()

tier_3_types = scope.loc[
    scope["analysis_tier"]
    == "Tier 3: Exploratory temporal analysis",
    "analysis_cell_type",
].tolist()

tier_4_types = scope.loc[
    scope["analysis_tier"]
    == "Tier 4: Descriptive developmental population",
    "analysis_cell_type",
].tolist()

validation_lines = [
    "CELLxGENE FINAL CELL-TYPE ANALYSIS SCOPE",
    "========================================",
    "",
    "PURPOSE",
    (
        "Freeze the fine-cell-type eligibility rules before "
        "expression modeling and marker discovery."
    ),
    "",
    "ELIGIBILITY DEFINITIONS",
    (
        "Exploratory stage eligibility: at least 3 donors with "
        "at least 20 cells each."
    ),
    (
        "Preferred stage eligibility: at least 5 donors with "
        "at least 20 cells each."
    ),
    (
        "Pairwise temporal eligibility: at least 2 exploratory-"
        "eligible developmental groups."
    ),
    (
        "Multistage temporal eligibility: at least 3 exploratory-"
        "eligible developmental groups."
    ),
    "",
    "FINAL TIER COUNTS",
    f"Tier 1 primary specific cell types: {tier_1_count}",
    f"Tier 2 broad-label sensitivity cell types: {tier_2_count}",
    f"Tier 3 exploratory temporal cell types: {tier_3_count}",
    f"Tier 4 descriptive-only populations: {tier_4_count}",
    "",
    "TIER 1: PRIMARY CELL-TYPE ANALYSIS",
    *tier_1_types,
    "",
    "TIER 2: BROAD-LABEL SENSITIVITY ANALYSIS",
    *tier_2_types,
    "",
    "TIER 3: EXPLORATORY TEMPORAL ANALYSIS",
    *tier_3_types,
    "",
    "TIER 4: DESCRIPTIVE DEVELOPMENTAL POPULATIONS",
    *tier_4_types,
    "",
    "OUTPUT FILES",
    str(SCOPE_OUTPUT),
    str(STAGE_SUMMARY_OUTPUT),
    str(COVERAGE_MATRIX_OUTPUT),
    str(HEATMAP_PNG),
    str(HEATMAP_PDF),
]

VALIDATION_OUTPUT.write_text(
    "\n".join(validation_lines) + "\n",
    encoding="utf-8",
)


# ---------------------------------------------------------------------
# Terminal summary
# ---------------------------------------------------------------------

print()
print("Final cell-type analysis scope completed.")
print(f"Tier 1 primary cell types: {tier_1_count}")
print(f"Tier 2 broad-label sensitivity types: {tier_2_count}")
print(f"Tier 3 exploratory temporal types: {tier_3_count}")
print(f"Tier 4 descriptive-only populations: {tier_4_count}")
print()
print("Heatmap:")
print(HEATMAP_PNG)
print()
print("Validation report:")
print(VALIDATION_OUTPUT)
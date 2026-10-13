"""
Assess the statistical design of the CELLxGENE developmental dataset.

This script uses the cached observation metadata and does not contact
CELLxGENE or download an expression matrix.
"""

from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# File locations
# ---------------------------------------------------------------------

METADATA_FILE = Path(
    "data/interim/cellxgene_developmental_obs.parquet"
)

TABLE_DIRECTORY = Path("results/tables")
FIGURE_DIRECTORY = Path("results/figures")

TABLE_DIRECTORY.mkdir(parents=True, exist_ok=True)
FIGURE_DIRECTORY.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------
# Developmental grouping
# ---------------------------------------------------------------------

GROUP_ORDER = [
    "Prenatal",
    "Neonatal and infancy",
    "Early childhood",
    "Middle childhood",
    "Adolescence",
    "Young adulthood",
    "Adult",
]


def assign_developmental_group(stage):
    """Map the detailed CELLxGENE stage to a broader period."""

    stage = str(stage)

    if "LMP month" in stage:
        return "Prenatal"

    if (
        stage == "infant stage"
        or stage.startswith("newborn")
        or "-month-old stage" in stage
    ):
        return "Neonatal and infancy"

    year_match = re.match(
        r"(\d+)-year-old stage",
        stage,
    )

    if year_match:
        age = int(year_match.group(1))

        if 1 <= age <= 5:
            return "Early childhood"

        if 6 <= age <= 12:
            return "Middle childhood"

        if 13 <= age <= 19:
            return "Adolescence"

        if 20 <= age <= 29:
            return "Young adulthood"

        if 30 <= age <= 54:
            return "Adult"

    return pd.NA


# ---------------------------------------------------------------------
# Load and validate metadata
# ---------------------------------------------------------------------

if not METADATA_FILE.exists():
    raise FileNotFoundError(
        "Cached CELLxGENE metadata were not found. "
        "Run script 02 first."
    )

observations = pd.read_parquet(METADATA_FILE)

required_columns = [
    "soma_joinid",
    "donor_id",
    "development_stage",
    "cell_type",
    "tissue",
    "sex",
    "assay",
    "is_primary_data",
]

missing_columns = [
    column
    for column in required_columns
    if column not in observations.columns
]

if missing_columns:
    raise RuntimeError(
        f"Required columns are missing: {missing_columns}"
    )

# Retain canonical observations
observations = observations.loc[
    observations["is_primary_data"].fillna(False)
].copy()

observations["developmental_group"] = (
    observations["development_stage"].map(
        assign_developmental_group
    )
)

unmapped_stages = sorted(
    observations.loc[
        observations["developmental_group"].isna(),
        "development_stage",
    ]
    .dropna()
    .unique()
)

if unmapped_stages:
    raise RuntimeError(
        "Some stages were not assigned to a group: "
        f"{unmapped_stages}"
    )

observations["developmental_group"] = pd.Categorical(
    observations["developmental_group"],
    categories=GROUP_ORDER,
    ordered=True,
)


# ---------------------------------------------------------------------
# Classify anatomical regions and primary-analysis candidates
# ---------------------------------------------------------------------

is_ganglionic = observations["tissue"].str.contains(
    "ganglionic eminence",
    case=False,
    na=False,
)

observations["region_class"] = np.where(
    is_ganglionic,
    "Ganglionic eminence",
    "Cortical region",
)

observations["primary_analysis_candidate"] = (
    observations["region_class"].eq("Cortical region")
    & observations["assay"].isin(
        ["10x 3' v2", "10x 3' v3"]
    )
    & observations["cell_type"].ne("unknown")
)


# ---------------------------------------------------------------------
# Developmental-group summaries
# ---------------------------------------------------------------------

group_summary = (
    observations.groupby(
        "developmental_group",
        observed=True,
    )
    .agg(
        n_cells=("soma_joinid", "size"),
        n_donors=("donor_id", "nunique"),
        n_tissues=("tissue", "nunique"),
        n_assays=("assay", "nunique"),
    )
    .reset_index()
)

group_summary["percent_cells"] = (
    100
    * group_summary["n_cells"]
    / group_summary["n_cells"].sum()
).round(3)

group_summary.to_csv(
    TABLE_DIRECTORY
    / "cellxgene_developmental_group_summary.csv",
    index=False,
)


# ---------------------------------------------------------------------
# Developmental group by assay
# ---------------------------------------------------------------------

group_assay = (
    observations.groupby(
        ["developmental_group", "assay"],
        observed=True,
    )
    .agg(
        n_cells=("soma_joinid", "size"),
        n_donors=("donor_id", "nunique"),
    )
    .reset_index()
)

group_assay.to_csv(
    TABLE_DIRECTORY / "cellxgene_group_by_assay.csv",
    index=False,
)


# ---------------------------------------------------------------------
# Developmental group by tissue
# ---------------------------------------------------------------------

group_tissue = (
    observations.groupby(
        [
            "developmental_group",
            "region_class",
            "tissue",
        ],
        observed=True,
    )
    .agg(
        n_cells=("soma_joinid", "size"),
        n_donors=("donor_id", "nunique"),
    )
    .reset_index()
)

group_tissue.to_csv(
    TABLE_DIRECTORY / "cellxgene_group_by_tissue.csv",
    index=False,
)


# ---------------------------------------------------------------------
# Developmental group by cell type
# ---------------------------------------------------------------------

group_cell_type = (
    observations.groupby(
        ["developmental_group", "cell_type"],
        observed=True,
    )
    .agg(
        n_cells=("soma_joinid", "size"),
        n_donors=("donor_id", "nunique"),
    )
    .reset_index()
)

group_cell_type["percent_within_group"] = (
    100
    * group_cell_type["n_cells"]
    / group_cell_type.groupby(
        "developmental_group",
        observed=True,
    )["n_cells"].transform("sum")
).round(3)

group_cell_type.to_csv(
    TABLE_DIRECTORY
    / "cellxgene_group_by_cell_type.csv",
    index=False,
)


# ---------------------------------------------------------------------
# Construct donor-tissue-cell-type pseudobulk design
# ---------------------------------------------------------------------

design_columns = [
    "donor_id",
    "developmental_group",
    "development_stage",
    "sex",
    "assay",
    "tissue",
    "region_class",
    "cell_type",
    "primary_analysis_candidate",
]

pseudobulk_design = (
    observations.groupby(
        design_columns,
        observed=True,
        dropna=False,
    )
    .agg(
        n_cells=("soma_joinid", "size"),
    )
    .reset_index()
)

for threshold in [20, 50, 100]:
    pseudobulk_design[
        f"eligible_min_{threshold}_cells"
    ] = pseudobulk_design["n_cells"] >= threshold

pseudobulk_design.to_csv(
    TABLE_DIRECTORY
    / "cellxgene_pseudobulk_design.csv",
    index=False,
)


# ---------------------------------------------------------------------
# Evaluate pseudobulk eligibility
# ---------------------------------------------------------------------

candidate_design = pseudobulk_design.loc[
    pseudobulk_design["primary_analysis_candidate"]
].copy()

cell_types = sorted(
    candidate_design["cell_type"].dropna().unique()
)

complete_grid = pd.MultiIndex.from_product(
    [
        GROUP_ORDER,
        cell_types,
    ],
    names=[
        "developmental_group",
        "cell_type",
    ],
).to_frame(index=False)

eligibility_tables = []

for threshold in [20, 50, 100]:

    eligible = candidate_design.loc[
        candidate_design["n_cells"] >= threshold
    ]

    summary = (
        eligible.groupby(
            ["developmental_group", "cell_type"],
            observed=True,
        )
        .agg(
            n_eligible_donor_tissue_strata=(
                "donor_id",
                "size",
            ),
            n_eligible_donors=(
                "donor_id",
                "nunique",
            ),
            n_cells=(
                "n_cells",
                "sum",
            ),
        )
        .reset_index()
    )

    summary = complete_grid.merge(
        summary,
        on=[
            "developmental_group",
            "cell_type",
        ],
        how="left",
    )

    summary[
        [
            "n_eligible_donor_tissue_strata",
            "n_eligible_donors",
            "n_cells",
        ]
    ] = summary[
        [
            "n_eligible_donor_tissue_strata",
            "n_eligible_donors",
            "n_cells",
        ]
    ].fillna(0).astype(int)

    summary.insert(
        0,
        "minimum_cells_per_stratum",
        threshold,
    )

    eligibility_tables.append(summary)

eligibility = pd.concat(
    eligibility_tables,
    ignore_index=True,
)

eligibility.to_csv(
    TABLE_DIRECTORY
    / "cellxgene_pseudobulk_eligibility.csv",
    index=False,
)


# ---------------------------------------------------------------------
# Figure 1: donors per developmental group
# ---------------------------------------------------------------------

figure_data = group_summary.copy()

fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.bar(
    figure_data["developmental_group"].astype(str),
    figure_data["n_donors"],
    color="#3B6FB6",
)

ax.set_title(
    "Donor Representation Across Developmental Periods"
)
ax.set_xlabel("Developmental period")
ax.set_ylabel("Number of donors")
ax.tick_params(axis="x", rotation=35)

for bar in bars:
    height = int(bar.get_height())
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        height + 0.5,
        str(height),
        ha="center",
        va="bottom",
    )

fig.tight_layout()

fig.savefig(
    FIGURE_DIRECTORY
    / "cellxgene_donors_by_developmental_group.png",
    dpi=300,
    bbox_inches="tight",
)

fig.savefig(
    FIGURE_DIRECTORY
    / "cellxgene_donors_by_developmental_group.pdf",
    bbox_inches="tight",
)

plt.close(fig)


# ---------------------------------------------------------------------
# Figure 2: cell-type composition by developmental group
# ---------------------------------------------------------------------

composition = (
    group_cell_type.pivot(
        index="developmental_group",
        columns="cell_type",
        values="n_cells",
    )
    .reindex(GROUP_ORDER)
    .fillna(0)
)

composition = (
    100
    * composition.div(
        composition.sum(axis=1),
        axis=0,
    )
)

cell_type_colors = {
    "neural cell": "#3B6FB6",
    "astrocyte": "#E69F00",
    "oligodendrocyte": "#009E73",
    "oligodendrocyte precursor cell": "#56B4E9",
    "microglial cell": "#CC79A7",
    "unknown": "#999999",
}

fig, ax = plt.subplots(figsize=(11, 7))

composition.plot(
    kind="bar",
    stacked=True,
    ax=ax,
    color=[
        cell_type_colors.get(column, "#666666")
        for column in composition.columns
    ],
)

ax.set_title(
    "Cell-Type Composition Across Developmental Periods"
)
ax.set_xlabel("Developmental period")
ax.set_ylabel("Percentage of observations")
ax.set_ylim(0, 100)
ax.tick_params(axis="x", rotation=35)

ax.legend(
    title="Cell type",
    bbox_to_anchor=(1.02, 1),
    loc="upper left",
)

fig.tight_layout()

fig.savefig(
    FIGURE_DIRECTORY
    / "cellxgene_cell_type_composition.png",
    dpi=300,
    bbox_inches="tight",
)

fig.savefig(
    FIGURE_DIRECTORY
    / "cellxgene_cell_type_composition.pdf",
    bbox_inches="tight",
)

plt.close(fig)


# ---------------------------------------------------------------------
# Figure 3: eligible donors by cell type
# ---------------------------------------------------------------------

eligibility_50 = eligibility.loc[
    eligibility["minimum_cells_per_stratum"] == 50
]

heatmap_data = (
    eligibility_50.pivot(
        index="developmental_group",
        columns="cell_type",
        values="n_eligible_donors",
    )
    .reindex(GROUP_ORDER)
    .fillna(0)
    .astype(int)
)

fig, ax = plt.subplots(figsize=(11, 7))

image = ax.imshow(
    heatmap_data.to_numpy(),
    cmap="Blues",
    aspect="auto",
)

ax.set_title(
    "Eligible Donors by Developmental Period and Cell Type\n"
    "(Minimum 50 Cells per Donor-Tissue Stratum)"
)

ax.set_xticks(
    np.arange(len(heatmap_data.columns))
)
ax.set_xticklabels(
    heatmap_data.columns,
    rotation=35,
    ha="right",
)

ax.set_yticks(
    np.arange(len(heatmap_data.index))
)
ax.set_yticklabels(
    heatmap_data.index,
)

for row in range(heatmap_data.shape[0]):
    for column in range(heatmap_data.shape[1]):
        value = heatmap_data.iloc[row, column]

        ax.text(
            column,
            row,
            str(value),
            ha="center",
            va="center",
            color=(
                "white"
                if value
                > heatmap_data.to_numpy().max() / 2
                else "black"
            ),
        )

fig.colorbar(
    image,
    ax=ax,
    label="Eligible donors",
)

fig.tight_layout()

fig.savefig(
    FIGURE_DIRECTORY
    / "cellxgene_pseudobulk_eligible_donors.png",
    dpi=300,
    bbox_inches="tight",
)

fig.savefig(
    FIGURE_DIRECTORY
    / "cellxgene_pseudobulk_eligible_donors.pdf",
    bbox_inches="tight",
)

plt.close(fig)


# ---------------------------------------------------------------------
# Completion report
# ---------------------------------------------------------------------

print("\nDevelopmental-group summary:")
print(group_summary.to_string(index=False))

print(
    "\nPrimary-analysis candidate observations:",
    f"{observations['primary_analysis_candidate'].sum():,}",
)

print("\nEligibility at 50 cells per donor-tissue stratum:")
print(
    eligibility_50[
        [
            "developmental_group",
            "cell_type",
            "n_eligible_donors",
        ]
    ].to_string(index=False)
)

print("\nDesign assessment completed successfully.")
print("Tables saved in results/tables.")
print("Figures saved in results/figures.")
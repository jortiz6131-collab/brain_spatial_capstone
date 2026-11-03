"""
Perform sample-level QC on the CELLxGENE pseudobulk dataset.

This script:
1. Verifies alignment between the pseudobulk H5AD and metadata.
2. Applies the locked minimum of 20 cells per donor-cell-type sample.
3. Preserves 50-cell and 100-cell sensitivity-analysis flags.
4. Creates analysis-ready sample and summary tables.
5. Generates report-ready pseudobulk QC figures.

The raw-count H5AD is not modified.
"""

from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[1]

PSEUDOBULK_H5AD = (
    PROJECT_DIR
    / "data/processed"
    / "cellxgene_fine_pseudobulk_raw_counts.h5ad"
)

METADATA_INPUT = (
    PROJECT_DIR
    / "results/tables"
    / "cellxgene_fine_pseudobulk_sample_metadata.csv"
)

QC_MANIFEST_OUTPUT = (
    PROJECT_DIR
    / "results/tables"
    / "cellxgene_pseudobulk_qc_manifest.csv"
)

STAGE_TIER_SUMMARY_OUTPUT = (
    PROJECT_DIR
    / "results/tables"
    / "cellxgene_pseudobulk_qc_stage_tier_summary.csv"
)

CELLTYPE_SUMMARY_OUTPUT = (
    PROJECT_DIR
    / "results/tables"
    / "cellxgene_pseudobulk_qc_celltype_summary.csv"
)

QC_FIGURE_PNG = (
    PROJECT_DIR
    / "results/figures"
    / "cellxgene_pseudobulk_qc_overview.png"
)

QC_FIGURE_PDF = (
    PROJECT_DIR
    / "results/figures"
    / "cellxgene_pseudobulk_qc_overview.pdf"
)

VALIDATION_OUTPUT = (
    PROJECT_DIR
    / "data/metadata"
    / "cellxgene_pseudobulk_qc_validation.txt"
)


EXPECTED_TOTAL_SAMPLES = 2220
EXPECTED_MIN20_SAMPLES = 1440
EXPECTED_GENES = 17631

DEVELOPMENTAL_GROUP_ORDER = [
    "Prenatal",
    "Neonatal and infancy",
    "Early childhood",
    "Middle childhood",
    "Adolescence",
    "Young adulthood",
    "Adult",
]

TIER_ORDER = [
    "Tier 1: Primary cell-type analysis",
    "Tier 2: Broad-label sensitivity analysis",
    "Tier 3: Exploratory temporal analysis",
    "Tier 4: Descriptive developmental population",
]

TIER_SHORT_LABELS = {
    "Tier 1: Primary cell-type analysis": "Tier 1: Primary",
    "Tier 2: Broad-label sensitivity analysis": (
        "Tier 2: Broad sensitivity"
    ),
    "Tier 3: Exploratory temporal analysis": (
        "Tier 3: Exploratory"
    ),
    "Tier 4: Descriptive developmental population": (
        "Tier 4: Descriptive"
    ),
}

TIER_COLORS = {
    "Tier 1: Primary cell-type analysis": "#2474B5",
    "Tier 2: Broad-label sensitivity analysis": "#7B2CBF",
    "Tier 3: Exploratory temporal analysis": "#F4A261",
    "Tier 4: Descriptive developmental population": "#6B7280",
}

FORMAL_USE_ORDER = [
    "Primary marker discovery",
    "Broad-label sensitivity",
    "Exploratory temporal analysis",
    "Descriptive only",
]

FORMAL_USE_COLORS = {
    "Primary marker discovery": "#2474B5",
    "Broad-label sensitivity": "#7B2CBF",
    "Exploratory temporal analysis": "#F4A261",
    "Descriptive only": "#6B7280",
}


# ---------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------

def require_columns(dataframe, columns, table_name):
    """Confirm that required columns are present."""

    missing = [
        column
        for column in columns
        if column not in dataframe.columns
    ]

    if missing:
        raise KeyError(
            f"{table_name} is missing columns: {missing}"
        )


def ensure_boolean(series):
    """Convert common Boolean representations to bool."""

    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)

    normalized = (
        series.astype("string")
        .str.strip()
        .str.lower()
    )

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
            normalized[
                converted.isna()
            ].dropna().unique()
        )

        raise ValueError(
            f"Unrecognized Boolean values: {unknown}"
        )

    return converted.astype(bool)


def assign_formal_use(row):
    """Assign each pseudobulk sample to its intended analysis use."""

    if not row["qc_pass_min20_cells"]:
        return "Excluded: fewer than 20 cells"

    if row["analysis_tier"] == TIER_ORDER[0]:
        return "Primary marker discovery"

    if row["analysis_tier"] == TIER_ORDER[1]:
        return "Broad-label sensitivity"

    if row["analysis_tier"] == TIER_ORDER[2]:
        return "Exploratory temporal analysis"

    return "Descriptive only"


def comma_formatter(value, position):
    """Format plot axes using commas."""

    return f"{int(value):,}"


# ---------------------------------------------------------------------
# Validate inputs and output directories
# ---------------------------------------------------------------------

for required_path in [
    PSEUDOBULK_H5AD,
    METADATA_INPUT,
]:
    if not required_path.exists():
        raise FileNotFoundError(
            f"Required file was not found:\n{required_path}"
        )

for output_directory in [
    QC_MANIFEST_OUTPUT.parent,
    QC_FIGURE_PNG.parent,
    VALIDATION_OUTPUT.parent,
]:
    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )


# ---------------------------------------------------------------------
# Load and validate sample metadata
# ---------------------------------------------------------------------

print("Loading pseudobulk sample metadata...")

metadata = pd.read_csv(
    METADATA_INPUT,
    low_memory=False,
)

required_columns = [
    "pseudobulk_id",
    "donor_key",
    "developmental_group",
    "analysis_lineage",
    "analysis_cell_type",
    "n_cells",
    "eligible_min_20_cells",
    "eligible_min_50_cells",
    "eligible_min_100_cells",
    "analysis_tier",
    "include_primary_marker_discovery",
    "include_broad_sensitivity_analysis",
    "include_exploratory_analysis",
    "descriptive_only",
    "total_raw_counts",
    "detected_genes",
    "mean_counts_per_cell",
]

require_columns(
    metadata,
    required_columns,
    "Pseudobulk metadata",
)

boolean_columns = [
    "eligible_min_20_cells",
    "eligible_min_50_cells",
    "eligible_min_100_cells",
    "include_primary_marker_discovery",
    "include_broad_sensitivity_analysis",
    "include_exploratory_analysis",
    "descriptive_only",
]

for column in boolean_columns:
    metadata[column] = ensure_boolean(
        metadata[column]
    )

if metadata["pseudobulk_id"].duplicated().any():
    raise ValueError(
        "Duplicate pseudobulk identifiers were found."
    )

if metadata.isna().any().any():
    missing_columns = (
        metadata.isna()
        .sum()
    )

    missing_columns = missing_columns[
        missing_columns > 0
    ].to_dict()

    raise ValueError(
        "Missing metadata values were found: "
        f"{missing_columns}"
    )

if len(metadata) != EXPECTED_TOTAL_SAMPLES:
    raise ValueError(
        f"Expected {EXPECTED_TOTAL_SAMPLES:,} samples "
        f"but found {len(metadata):,}."
    )

if (
    metadata["analysis_tier"]
    .isin(TIER_ORDER)
    .all()
    is False
):
    unexpected = sorted(
        metadata.loc[
            ~metadata["analysis_tier"].isin(TIER_ORDER),
            "analysis_tier",
        ].unique()
    )

    raise ValueError(
        f"Unexpected analysis tiers: {unexpected}"
    )


# ---------------------------------------------------------------------
# Verify alignment with the pseudobulk H5AD
# ---------------------------------------------------------------------

print("Verifying H5AD and metadata alignment...")

adata = ad.read_h5ad(
    PSEUDOBULK_H5AD,
    backed="r",
)

if adata.n_obs != EXPECTED_TOTAL_SAMPLES:
    raise ValueError(
        "The H5AD contains an unexpected number "
        "of pseudobulk samples."
    )

if adata.n_vars != EXPECTED_GENES:
    raise ValueError(
        "The H5AD contains an unexpected number of genes."
    )

h5ad_ids = adata.obs_names.astype(str).tolist()
metadata_ids = (
    metadata["pseudobulk_id"]
    .astype(str)
    .tolist()
)

if h5ad_ids != metadata_ids:
    raise ValueError(
        "Pseudobulk identifiers or their row order differ "
        "between the H5AD and metadata table."
    )

for column in [
    "n_cells",
    "total_raw_counts",
    "detected_genes",
]:
    if column not in adata.obs.columns:
        raise KeyError(
            f"The H5AD observation table lacks '{column}'."
        )

    h5ad_values = (
        adata.obs[column]
        .to_numpy()
        .astype(np.int64)
    )

    metadata_values = (
        metadata[column]
        .to_numpy()
        .astype(np.int64)
    )

    if not np.array_equal(
        h5ad_values,
        metadata_values,
    ):
        raise ValueError(
            f"H5AD and CSV values differ for '{column}'."
        )

h5ad_shape = adata.shape
h5ad_dtype = str(adata.X.dtype)

adata.file.close()


# ---------------------------------------------------------------------
# Apply the locked QC design
# ---------------------------------------------------------------------

print("Applying locked pseudobulk QC rules...")

manifest = metadata.copy()

manifest["qc_pass_min20_cells"] = (
    manifest["n_cells"] >= 20
)

manifest["qc_pass_min50_cells"] = (
    manifest["n_cells"] >= 50
)

manifest["qc_pass_min100_cells"] = (
    manifest["n_cells"] >= 100
)

# Confirm that recalculated flags match the original design.
flag_comparisons = [
    (
        "qc_pass_min20_cells",
        "eligible_min_20_cells",
    ),
    (
        "qc_pass_min50_cells",
        "eligible_min_50_cells",
    ),
    (
        "qc_pass_min100_cells",
        "eligible_min_100_cells",
    ),
]

for calculated_column, original_column in flag_comparisons:
    if not np.array_equal(
        manifest[calculated_column].to_numpy(),
        manifest[original_column].to_numpy(),
    ):
        raise ValueError(
            f"Recalculated QC flag '{calculated_column}' "
            f"does not match '{original_column}'."
        )

manifest["formal_analysis_use"] = manifest.apply(
    assign_formal_use,
    axis=1,
)

manifest["eligible_for_primary_marker_discovery"] = (
    manifest["qc_pass_min20_cells"]
    & manifest["include_primary_marker_discovery"]
)

manifest["eligible_for_formal_temporal_model"] = (
    manifest["qc_pass_min20_cells"]
    & ~manifest["descriptive_only"]
)

manifest["eligible_for_descriptive_analysis"] = (
    manifest["qc_pass_min20_cells"]
)

manifest["qc_status"] = np.where(
    manifest["qc_pass_min20_cells"],
    "Retain for assigned analysis tier",
    "Exclude from modeling: fewer than 20 cells",
)

manifest["log10_n_cells"] = np.log10(
    manifest["n_cells"]
)

manifest["log10_total_raw_counts"] = np.log10(
    manifest["total_raw_counts"]
)

manifest["log10_detected_genes"] = np.log10(
    manifest["detected_genes"]
)

number_min20 = int(
    manifest["qc_pass_min20_cells"].sum()
)

if number_min20 != EXPECTED_MIN20_SAMPLES:
    raise ValueError(
        f"Expected {EXPECTED_MIN20_SAMPLES:,} samples "
        f"at the 20-cell threshold but found "
        f"{number_min20:,}."
    )

manifest.to_csv(
    QC_MANIFEST_OUTPUT,
    index=False,
)


# ---------------------------------------------------------------------
# Create stage-by-tier summary
# ---------------------------------------------------------------------

print("Creating stage and tier summaries...")

stage_tier_rows = []

for developmental_group in DEVELOPMENTAL_GROUP_ORDER:
    for analysis_tier in TIER_ORDER:
        subset = manifest.loc[
            (
                manifest["developmental_group"]
                == developmental_group
            )
            & (
                manifest["analysis_tier"]
                == analysis_tier
            )
        ].copy()

        retained = subset.loc[
            subset["qc_pass_min20_cells"]
        ].copy()

        row = {
            "developmental_group": developmental_group,
            "analysis_tier": analysis_tier,
            "total_pseudobulk_samples": len(subset),
            "unique_donors_total": (
                subset["donor_key"].nunique()
            ),
            "pseudobulk_samples_min20": int(
                subset["qc_pass_min20_cells"].sum()
            ),
            "pseudobulk_samples_min50": int(
                subset["qc_pass_min50_cells"].sum()
            ),
            "pseudobulk_samples_min100": int(
                subset["qc_pass_min100_cells"].sum()
            ),
            "median_cells_min20": (
                float(retained["n_cells"].median())
                if not retained.empty
                else np.nan
            ),
            "median_raw_counts_min20": (
                float(
                    retained[
                        "total_raw_counts"
                    ].median()
                )
                if not retained.empty
                else np.nan
            ),
            "median_detected_genes_min20": (
                float(
                    retained[
                        "detected_genes"
                    ].median()
                )
                if not retained.empty
                else np.nan
            ),
        }

        stage_tier_rows.append(row)

stage_tier_summary = pd.DataFrame(
    stage_tier_rows
)

stage_tier_summary.to_csv(
    STAGE_TIER_SUMMARY_OUTPUT,
    index=False,
)


# ---------------------------------------------------------------------
# Create cell-type-level QC summary
# ---------------------------------------------------------------------

celltype_rows = []

for (
    analysis_lineage,
    analysis_cell_type,
    analysis_tier,
), subset in manifest.groupby(
    [
        "analysis_lineage",
        "analysis_cell_type",
        "analysis_tier",
    ],
    observed=True,
    sort=False,
):
    retained = subset.loc[
        subset["qc_pass_min20_cells"]
    ].copy()

    stage_donor_counts = (
        retained
        .groupby(
            "developmental_group",
            observed=True,
        )["donor_key"]
        .nunique()
    )

    row = {
        "analysis_lineage": analysis_lineage,
        "analysis_cell_type": analysis_cell_type,
        "analysis_tier": analysis_tier,
        "total_pseudobulk_samples": len(subset),
        "pseudobulk_samples_min20": int(
            subset["qc_pass_min20_cells"].sum()
        ),
        "pseudobulk_samples_min50": int(
            subset["qc_pass_min50_cells"].sum()
        ),
        "pseudobulk_samples_min100": int(
            subset["qc_pass_min100_cells"].sum()
        ),
        "developmental_groups_with_min3_donors": int(
            (stage_donor_counts >= 3).sum()
        ),
        "developmental_groups_with_min5_donors": int(
            (stage_donor_counts >= 5).sum()
        ),
        "median_cells_min20": (
            float(retained["n_cells"].median())
            if not retained.empty
            else np.nan
        ),
        "minimum_raw_counts_min20": (
            int(retained["total_raw_counts"].min())
            if not retained.empty
            else np.nan
        ),
        "median_raw_counts_min20": (
            float(retained["total_raw_counts"].median())
            if not retained.empty
            else np.nan
        ),
        "minimum_detected_genes_min20": (
            int(retained["detected_genes"].min())
            if not retained.empty
            else np.nan
        ),
        "median_detected_genes_min20": (
            float(retained["detected_genes"].median())
            if not retained.empty
            else np.nan
        ),
    }

    celltype_rows.append(row)

celltype_summary = pd.DataFrame(
    celltype_rows
)

celltype_summary.to_csv(
    CELLTYPE_SUMMARY_OUTPUT,
    index=False,
)


# ---------------------------------------------------------------------
# Create report-ready QC overview figure
# ---------------------------------------------------------------------

print("Creating pseudobulk QC figure...")

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "figure.titlesize": 16,
        "font.family": "DejaVu Sans",
    }
)

fig, axes = plt.subplots(
    2,
    2,
    figsize=(16, 12),
)

ax_counts = axes[0, 0]
ax_genes = axes[0, 1]
ax_stage = axes[1, 0]
ax_box = axes[1, 1]

# Panel A: cells versus total counts
for tier in TIER_ORDER:
    tier_subset = manifest.loc[
        manifest["analysis_tier"] == tier
    ]

    ax_counts.scatter(
        tier_subset["n_cells"],
        tier_subset["total_raw_counts"],
        s=20,
        alpha=0.55,
        color=TIER_COLORS[tier],
        edgecolor="none",
    )

ax_counts.axvline(
    20,
    color="#B91C1C",
    linestyle="--",
    linewidth=1.8,
)

ax_counts.set_xscale("log")
ax_counts.set_yscale("log")
ax_counts.set_xlabel("Cells in donor-level pseudobulk")
ax_counts.set_ylabel("Total raw RNA counts")
ax_counts.set_title(
    "A. Library size increases with contributing cells"
)
ax_counts.grid(
    alpha=0.2,
    which="both",
)

# Panel B: cells versus detected genes
for tier in TIER_ORDER:
    tier_subset = manifest.loc[
        manifest["analysis_tier"] == tier
    ]

    ax_genes.scatter(
        tier_subset["n_cells"],
        tier_subset["detected_genes"],
        s=20,
        alpha=0.55,
        color=TIER_COLORS[tier],
        edgecolor="none",
    )

ax_genes.axvline(
    20,
    color="#B91C1C",
    linestyle="--",
    linewidth=1.8,
)

ax_genes.set_xscale("log")
ax_genes.set_xlabel("Cells in donor-level pseudobulk")
ax_genes.set_ylabel("Detected genes")
ax_genes.set_title(
    "B. Gene detection increases with contributing cells"
)
ax_genes.grid(
    alpha=0.2,
    which="both",
)

# Shared tier legend for the scatterplots
tier_legend_handles = [
    Line2D(
        [0],
        [0],
        marker="o",
        linestyle="none",
        markersize=8,
        markerfacecolor=TIER_COLORS[tier],
        markeredgecolor="none",
        label=TIER_SHORT_LABELS[tier],
    )
    for tier in TIER_ORDER
]

ax_counts.legend(
    handles=tier_legend_handles,
    loc="lower right",
    frameon=False,
    fontsize=8,
)

# Panel C: retained samples by developmental group
retained_manifest = manifest.loc[
    manifest["qc_pass_min20_cells"]
].copy()

stage_use_counts = (
    retained_manifest
    .groupby(
        [
            "developmental_group",
            "formal_analysis_use",
        ],
        observed=True,
    )
    .size()
    .unstack(fill_value=0)
    .reindex(
        DEVELOPMENTAL_GROUP_ORDER,
        fill_value=0,
    )
)

for category in FORMAL_USE_ORDER:
    if category not in stage_use_counts.columns:
        stage_use_counts[category] = 0

stage_use_counts = stage_use_counts[
    FORMAL_USE_ORDER
]

bottom_values = np.zeros(
    len(DEVELOPMENTAL_GROUP_ORDER),
    dtype=float,
)

x_positions = np.arange(
    len(DEVELOPMENTAL_GROUP_ORDER)
)

for category in FORMAL_USE_ORDER:
    values = (
        stage_use_counts[category]
        .to_numpy()
    )

    ax_stage.bar(
        x_positions,
        values,
        bottom=bottom_values,
        color=FORMAL_USE_COLORS[category],
        label=category,
        width=0.72,
    )

    bottom_values += values

ax_stage.set_xticks(x_positions)
ax_stage.set_xticklabels(
    DEVELOPMENTAL_GROUP_ORDER,
    rotation=30,
    ha="right",
)

ax_stage.set_ylabel(
    "Retained pseudobulk samples"
)

ax_stage.set_title(
    "C. Samples retained at the 20-cell threshold"
)

ax_stage.yaxis.set_major_formatter(
    FuncFormatter(comma_formatter)
)

ax_stage.grid(
    axis="y",
    alpha=0.2,
)

ax_stage.legend(
    loc="upper right",
    frameon=False,
    fontsize=8,
)

# Panel D: retained library-size distributions by tier
boxplot_values = []
boxplot_labels = []
boxplot_colors = []

for tier in TIER_ORDER:
    tier_values = manifest.loc[
        (
            manifest["analysis_tier"] == tier
        )
        & manifest["qc_pass_min20_cells"],
        "log10_total_raw_counts",
    ].to_numpy()

    boxplot_values.append(tier_values)
    boxplot_labels.append(
        TIER_SHORT_LABELS[tier]
        .replace(": ", ":\n")
    )
    boxplot_colors.append(
        TIER_COLORS[tier]
    )

boxplot = ax_box.boxplot(
    boxplot_values,
    tick_labels=boxplot_labels,
    patch_artist=True,
    showfliers=False,
    medianprops={
        "color": "black",
        "linewidth": 1.5,
    },
)

for patch, color in zip(
    boxplot["boxes"],
    boxplot_colors,
):
    patch.set_facecolor(color)
    patch.set_alpha(0.75)

ax_box.set_ylabel(
    "log10(total raw counts)"
)

ax_box.set_title(
    "D. Library sizes after the 20-cell filter"
)

ax_box.grid(
    axis="y",
    alpha=0.2,
)

fig.suptitle(
    "CELLxGENE donor-level pseudobulk quality control",
    fontweight="bold",
    y=0.985,
)

fig.text(
    0.5,
    0.955,
    (
        "Dashed red lines mark the minimum of 20 cells "
        "per donor and cell type"
    ),
    ha="center",
    fontsize=10,
)

fig.tight_layout(
    rect=[0.02, 0.02, 0.98, 0.94]
)

fig.savefig(
    QC_FIGURE_PNG,
    dpi=300,
    bbox_inches="tight",
    facecolor="white",
)

fig.savefig(
    QC_FIGURE_PDF,
    bbox_inches="tight",
    facecolor="white",
)

plt.close(fig)


# ---------------------------------------------------------------------
# Write validation record
# ---------------------------------------------------------------------

retained = manifest.loc[
    manifest["qc_pass_min20_cells"]
].copy()

tier_counts_min20 = (
    retained["analysis_tier"]
    .value_counts()
    .reindex(TIER_ORDER, fill_value=0)
)

stage_counts_min20 = (
    retained["developmental_group"]
    .value_counts()
    .reindex(
        DEVELOPMENTAL_GROUP_ORDER,
        fill_value=0,
    )
)

minimum_counts_min20 = int(
    retained["total_raw_counts"].min()
)

median_counts_min20 = int(
    retained["total_raw_counts"].median()
)

minimum_genes_min20 = int(
    retained["detected_genes"].min()
)

median_genes_min20 = int(
    retained["detected_genes"].median()
)

primary_sample_count = int(
    manifest[
        "eligible_for_primary_marker_discovery"
    ].sum()
)

formal_temporal_count = int(
    manifest[
        "eligible_for_formal_temporal_model"
    ].sum()
)

validation_lines = [
    "CELLxGENE PSEUDOBULK SAMPLE QC VALIDATION",
    "=========================================",
    "",
    "INPUT ALIGNMENT",
    f"H5AD shape: {h5ad_shape}",
    f"H5AD dtype: {h5ad_dtype}",
    (
        "H5AD and metadata pseudobulk IDs aligned: "
        "True"
    ),
    (
        "H5AD and metadata QC metrics aligned: "
        "True"
    ),
    "",
    "LOCKED QC RULES",
    (
        "Primary threshold: at least 20 cells per "
        "donor and analysis cell type"
    ),
    "Sensitivity threshold 1: at least 50 cells",
    "Sensitivity threshold 2: at least 100 cells",
    (
        "Additional global library-size threshold: "
        "None"
    ),
    (
        "Additional global detected-gene threshold: "
        "None"
    ),
    "",
    "QC RESULTS",
    f"Total pseudobulk samples: {len(manifest):,}",
    f"Samples retained at >=20 cells: {len(retained):,}",
    (
        "Samples excluded below 20 cells: "
        f"{len(manifest) - len(retained):,}"
    ),
    (
        "Samples eligible for primary marker discovery: "
        f"{primary_sample_count:,}"
    ),
    (
        "Samples eligible for formal temporal modeling "
        f"across Tiers 1–3: {formal_temporal_count:,}"
    ),
    (
        "Minimum retained library size: "
        f"{minimum_counts_min20:,}"
    ),
    (
        "Median retained library size: "
        f"{median_counts_min20:,}"
    ),
    (
        "Minimum retained detected genes: "
        f"{minimum_genes_min20:,}"
    ),
    (
        "Median retained detected genes: "
        f"{median_genes_min20:,}"
    ),
    "",
    "RETAINED SAMPLES BY ANALYSIS TIER",
]

for tier, count in tier_counts_min20.items():
    validation_lines.append(
        f"{tier}: {int(count):,}"
    )

validation_lines.extend(
    [
        "",
        "RETAINED SAMPLES BY DEVELOPMENTAL GROUP",
    ]
)

for stage, count in stage_counts_min20.items():
    validation_lines.append(
        f"{stage}: {int(count):,}"
    )

validation_lines.extend(
    [
        "",
        "INTERPRETATION",
        (
            "Samples below 20 cells are retained in the "
            "raw H5AD but excluded from formal modeling."
        ),
        (
            "No additional global expression threshold "
            "was applied because library size and gene "
            "detection depend strongly on contributing "
            "cell number and biological cell type."
        ),
        (
            "Normalized-expression PCA and within-cell-type "
            "diagnostics will be used for later outlier review."
        ),
        "",
        "OUTPUT FILES",
        str(QC_MANIFEST_OUTPUT),
        str(STAGE_TIER_SUMMARY_OUTPUT),
        str(CELLTYPE_SUMMARY_OUTPUT),
        str(QC_FIGURE_PNG),
        str(QC_FIGURE_PDF),
    ]
)

VALIDATION_OUTPUT.write_text(
    "\n".join(validation_lines) + "\n",
    encoding="utf-8",
)


# ---------------------------------------------------------------------
# Terminal summary
# ---------------------------------------------------------------------

print()
print("Pseudobulk sample QC completed.")
print(f"Total samples: {len(manifest):,}")
print(f"Retained at >=20 cells: {len(retained):,}")
print(
    "Eligible for primary marker discovery: "
    f"{primary_sample_count:,}"
)
print(
    "Eligible for formal temporal modeling: "
    f"{formal_temporal_count:,}"
)
print()
print("QC figure:")
print(QC_FIGURE_PNG)
print()
print("Validation report:")
print(VALIDATION_OUTPUT)
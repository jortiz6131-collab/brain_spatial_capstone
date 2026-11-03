#!/usr/bin/env python3
"""Audit the CELLxGENE developmental differential-expression design.

This script uses the finalized pseudobulk manifest produced in Major Step 5.
It does not test genes. Instead, it determines whether developmental stage,
sex, assay version, and tissue composition can be represented together in a
full-rank model for each Tier 1 cell type.

Inputs
------
results/tables/cellxgene_final_analysis_manifest.csv

Outputs
-------
results/tables/cellxgene_de_design_*.csv
results/figures/cellxgene_de_design_*.png/.pdf
data/metadata/cellxgene_de_design_audit.txt
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MANIFEST_PATH = (
    PROJECT_ROOT
    / "results"
    / "tables"
    / "cellxgene_final_analysis_manifest.csv"
)

TABLE_DIR = PROJECT_ROOT / "results" / "tables"
FIGURE_DIR = PROJECT_ROOT / "results" / "figures"
METADATA_DIR = PROJECT_ROOT / "data" / "metadata"

TIER1_LABEL = "Tier 1: Primary cell-type analysis"

STAGE_ORDER = [
    "Prenatal",
    "Neonatal and infancy",
    "Early childhood",
    "Middle childhood",
    "Adolescence",
    "Young adulthood",
    "Adult",
]

REGION_LABELS = [
    "frontal cortex",
    "cingulate cortex",
    "temporal cortex",
    "primary motor cortex",
    "insular cortex",
    "cerebral cortex",
]


def require_columns(
    frame: pd.DataFrame,
    columns: list[str],
) -> None:
    """Stop if a required manifest field is absent."""
    missing = [
        column
        for column in columns
        if column not in frame.columns
    ]

    if missing:
        raise ValueError(
            f"Manifest is missing required columns: {missing}"
        )


def add_tissue_indicators(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """Convert tissue labels into regional membership fields."""
    result = frame.copy()

    tissue_text = (
        result["tissues"]
        .fillna("")
        .astype(str)
        .str.lower()
    )

    for region in REGION_LABELS:
        column = "region_" + region.replace(" ", "_")

        result[column] = (
            tissue_text
            .str.contains(region, regex=False)
            .astype(int)
        )

    result["n_tissues_numeric"] = pd.to_numeric(
        result["n_tissues"],
        errors="coerce",
    ).fillna(0)

    return result


def cramers_v(
    left: pd.Series,
    right: pd.Series,
) -> float:
    """Calculate bias-corrected Cramer's V."""
    table = pd.crosstab(left, right)

    if table.shape[0] < 2 or table.shape[1] < 2:
        return np.nan

    observed = table.to_numpy(dtype=float)
    total = observed.sum()

    if total == 0:
        return np.nan

    expected = (
        np.outer(
            observed.sum(axis=1),
            observed.sum(axis=0),
        )
        / total
    )

    valid = expected > 0

    chi_square = np.sum(
        ((observed - expected) ** 2)[valid]
        / expected[valid]
    )

    phi_squared = chi_square / total
    rows, columns = observed.shape

    if total <= 1:
        return np.nan

    corrected_phi = max(
        0.0,
        phi_squared
        - ((columns - 1) * (rows - 1))
        / (total - 1),
    )

    corrected_rows = (
        rows
        - ((rows - 1) ** 2)
        / (total - 1)
    )

    corrected_columns = (
        columns
        - ((columns - 1) ** 2)
        / (total - 1)
    )

    denominator = min(
        corrected_columns - 1,
        corrected_rows - 1,
    )

    if denominator <= 0:
        return np.nan

    return float(
        np.sqrt(corrected_phi / denominator)
    )


def design_diagnostics(
    frame: pd.DataFrame,
    categorical: list[str],
    numeric: list[str] | None = None,
) -> dict[str, int | bool]:
    """Calculate model rank and residual degrees of freedom."""
    numeric = numeric or []

    pieces = [
        pd.Series(
            1.0,
            index=frame.index,
            name="intercept",
        )
    ]

    if categorical:
        categories = (
            frame[categorical]
            .astype(object)
            .fillna("missing")
            .astype(str)
        )

        dummy = pd.get_dummies(
            categories,
            drop_first=True,
            dtype=float,
        )

        if dummy.shape[1] > 0:
            pieces.append(dummy)

    for column in numeric:
        values = pd.to_numeric(
            frame[column],
            errors="coerce",
        )

        if values.notna().any():
            replacement = values.median()
        else:
            replacement = 0

        values = (
            values
            .fillna(replacement)
            .astype(float)
        )

        if values.nunique(dropna=False) > 1:
            pieces.append(
                values.rename(column)
            )

    matrix = pd.concat(
        pieces,
        axis=1,
    ).to_numpy(dtype=float)

    rank = int(
        np.linalg.matrix_rank(matrix)
    )

    n_parameters = int(matrix.shape[1])
    n_samples = int(matrix.shape[0])

    return {
        "n_parameters": n_parameters,
        "rank": rank,
        "full_rank": rank == n_parameters,
        "residual_df": n_samples - rank,
    }


def save_figure(
    figure: plt.Figure,
    filename_stem: str,
) -> None:
    """Save a figure in PNG and PDF formats."""
    figure.savefig(
        FIGURE_DIR / f"{filename_stem}.png",
        dpi=300,
        bbox_inches="tight",
    )

    figure.savefig(
        FIGURE_DIR / f"{filename_stem}.pdf",
        bbox_inches="tight",
    )

    plt.close(figure)


def main() -> None:
    """Run the developmental design audit."""
    TABLE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    METADATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Manifest not found: {MANIFEST_PATH}"
        )

    manifest = pd.read_csv(MANIFEST_PATH)

    required_columns = [
        "donor_key",
        "donor_id",
        "developmental_group",
        "sex",
        "analysis_lineage",
        "analysis_cell_type",
        "n_cells",
        "n_tissues",
        "tissues",
        "assays",
        "analysis_tier",
        "core_analysis_include",
    ]

    require_columns(
        manifest,
        required_columns,
    )

    core = manifest.loc[
        manifest["core_analysis_include"].eq(True)
    ].copy()

    tier1 = core.loc[
        core["analysis_tier"].eq(TIER1_LABEL)
    ].copy()

    tier1 = add_tissue_indicators(tier1)

    original_groups = (
        tier1["developmental_group"]
        .dropna()
        .astype(str)
        .unique()
    )

    unknown_groups = sorted(
        set(original_groups)
        - set(STAGE_ORDER)
    )

    if unknown_groups:
        raise ValueError(
            "Unexpected developmental groups: "
            f"{unknown_groups}"
        )

    tier1["developmental_group"] = pd.Categorical(
        tier1["developmental_group"],
        categories=STAGE_ORDER,
        ordered=True,
    )

    if tier1.empty:
        raise ValueError(
            "No core Tier 1 samples were found."
        )

    if tier1["developmental_group"].isna().any():
        raise ValueError(
            "At least one Tier 1 sample has a missing "
            "developmental group."
        )

    # Count pseudobulk samples and donors for each
    # cell-type and developmental-stage combination.
    stage_counts = (
        tier1.groupby(
            [
                "analysis_lineage",
                "analysis_cell_type",
                "developmental_group",
            ],
            observed=True,
        )
        .agg(
            n_samples=("donor_key", "size"),
            n_donors=("donor_id", "nunique"),
            median_cells=("n_cells", "median"),
        )
        .reset_index()
    )

    stage_counts.to_csv(
        TABLE_DIR
        / "cellxgene_de_design_stage_celltype_counts.csv",
        index=False,
    )

    # Developmental-stage by assay and sex tables.
    assay_counts = pd.crosstab(
        tier1["developmental_group"],
        tier1["assays"],
        dropna=False,
    ).reindex(
        STAGE_ORDER,
        fill_value=0,
    )

    sex_counts = pd.crosstab(
        tier1["developmental_group"],
        tier1["sex"],
        dropna=False,
    ).reindex(
        STAGE_ORDER,
        fill_value=0,
    )

    assay_counts.to_csv(
        TABLE_DIR
        / "cellxgene_de_design_stage_assay_counts.csv"
    )

    sex_counts.to_csv(
        TABLE_DIR
        / "cellxgene_de_design_stage_sex_counts.csv"
    )

    region_columns = [
        "region_" + label.replace(" ", "_")
        for label in REGION_LABELS
    ]

    region_counts = (
        tier1.groupby(
            "developmental_group",
            observed=True,
        )[region_columns]
        .sum()
        .reindex(
            STAGE_ORDER,
            fill_value=0,
        )
    )

    region_counts.to_csv(
        TABLE_DIR
        / "cellxgene_de_design_stage_region_membership_counts.csv"
    )

    # Candidate differential-expression models.
    model_definitions = {
        "stage_only": (
            ["developmental_group"],
            [],
        ),
        "stage_plus_sex": (
            [
                "developmental_group",
                "sex",
            ],
            [],
        ),
        "stage_plus_sex_assay": (
            [
                "developmental_group",
                "sex",
                "assays",
            ],
            [],
        ),
        "stage_plus_sex_assay_region": (
            [
                "developmental_group",
                "sex",
                "assays",
            ],
            region_columns
            + ["n_tissues_numeric"],
        ),
    }

    audit_rows = []

    for cell_type, subset in tier1.groupby(
        "analysis_cell_type",
        sort=True,
    ):
        subset = subset.copy()

        observed_stage_counts = (
            subset["developmental_group"]
            .value_counts()
        )

        observed_stage_counts = (
            observed_stage_counts[
                observed_stage_counts > 0
            ]
        )

        row = {
            "analysis_cell_type": cell_type,
            "analysis_lineage": "; ".join(
                sorted(
                    subset["analysis_lineage"]
                    .dropna()
                    .astype(str)
                    .unique()
                )
            ),
            "n_samples": len(subset),
            "n_donors": (
                subset["donor_id"].nunique()
            ),
            "n_stages": int(
                len(observed_stage_counts)
            ),
            "all_7_stages_present": (
                len(observed_stage_counts)
                == len(STAGE_ORDER)
            ),
            "minimum_samples_per_observed_stage": int(
                observed_stage_counts.min()
            ),
            "n_assays": (
                subset["assays"].nunique(
                    dropna=True
                )
            ),
            "n_sexes": (
                subset["sex"].nunique(
                    dropna=True
                )
            ),
            "n_tissue_patterns": (
                subset["tissues"].nunique(
                    dropna=True
                )
            ),
            "stage_assay_cramers_v": cramers_v(
                subset["developmental_group"],
                subset["assays"],
            ),
            "stage_sex_cramers_v": cramers_v(
                subset["developmental_group"],
                subset["sex"],
            ),
        }

        region_associations = [
            cramers_v(
                subset["developmental_group"],
                subset[column],
            )
            for column in region_columns
            if subset[column].nunique() > 1
        ]

        valid_region_associations = [
            value
            for value in region_associations
            if not np.isnan(value)
        ]

        if valid_region_associations:
            maximum_region_association = max(
                valid_region_associations
            )
        else:
            maximum_region_association = np.nan

        row[
            "maximum_stage_region_cramers_v"
        ] = maximum_region_association

        for model_name, model_fields in (
            model_definitions.items()
        ):
            categorical, numeric = model_fields

            diagnostics = design_diagnostics(
                subset,
                categorical,
                numeric,
            )

            for key, value in diagnostics.items():
                row[
                    f"{model_name}_{key}"
                ] = value

        audit_rows.append(row)

    audit = (
        pd.DataFrame(audit_rows)
        .sort_values("analysis_cell_type")
    )

    audit.to_csv(
        TABLE_DIR
        / "cellxgene_de_design_estimability_by_cell_type.csv",
        index=False,
    )

    # Donor-coverage heatmap.
    heatmap = stage_counts.pivot_table(
        index=[
            "analysis_lineage",
            "analysis_cell_type",
        ],
        columns="developmental_group",
        values="n_donors",
        aggfunc="sum",
        fill_value=0,
        observed=True,
    ).reindex(
        columns=STAGE_ORDER,
        fill_value=0,
    )

    heatmap.index = [
        f"{cell_type} — {lineage}"
        for lineage, cell_type in heatmap.index
    ]

    heatmap = heatmap.loc[
        heatmap.sum(axis=1)
        .sort_values(ascending=False)
        .index
    ]

    sns.set_theme(
        style="whitegrid",
        context="notebook",
    )

    figure, axis = plt.subplots(
        figsize=(
            12,
            max(8, 0.42 * len(heatmap)),
        )
    )

    sns.heatmap(
        heatmap,
        annot=True,
        fmt=".0f",
        cmap="Blues",
        linewidths=0.4,
        cbar_kws={
            "label": "Donors"
        },
        ax=axis,
    )

    axis.set_title(
        "Tier 1 core pseudobulk donor coverage "
        "by developmental stage"
    )

    axis.set_xlabel(
        "Developmental group"
    )

    axis.set_ylabel(
        "Cell type"
    )

    axis.tick_params(
        axis="x",
        rotation=35,
    )

    figure.tight_layout()

    save_figure(
        figure,
        "cellxgene_de_design_stage_celltype_heatmap",
    )

    # Assay-composition chart.
    assay_proportions = assay_counts.div(
        assay_counts.sum(axis=1),
        axis=0,
    )

    figure, axis = plt.subplots(
        figsize=(10, 6)
    )

    assay_colors = [
        "#4C78A8",
        "#F58518",
    ]

    assay_proportions.plot(
        kind="bar",
        stacked=True,
        color=assay_colors[
            : len(assay_proportions.columns)
        ],
        ax=axis,
    )

    axis.set_title(
        "Assay composition of Tier 1 "
        "core pseudobulk samples"
    )

    axis.set_xlabel(
        "Developmental group"
    )

    axis.set_ylabel(
        "Proportion of samples"
    )

    axis.set_ylim(0, 1)

    axis.tick_params(
        axis="x",
        rotation=35,
    )

    axis.legend(
        title="Assay",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
    )

    figure.tight_layout()

    save_figure(
        figure,
        "cellxgene_de_design_assay_composition",
    )

    # Human-readable validation record.
    all_stage_cell_types = int(
        audit["all_7_stages_present"].sum()
    )

    full_rank_counts = {
        model_name: int(
            audit[
                f"{model_name}_full_rank"
            ].sum()
        )
        for model_name in model_definitions
    }

    validation_lines = [
        "CELLxGENE DEVELOPMENTAL DE DESIGN AUDIT",
        "========================================",
        f"Input manifest: {MANIFEST_PATH}",
        f"Manifest rows: {len(manifest):,}",
        f"Core rows: {len(core):,}",
        f"Core Tier 1 rows: {len(tier1):,}",
        (
            "Tier 1 cell types: "
            f"{tier1['analysis_cell_type'].nunique():,}"
        ),
        (
            "Tier 1 donors: "
            f"{tier1['donor_id'].nunique():,}"
        ),
        (
            "Cell types with all seven stages: "
            f"{all_stage_cell_types:,}"
        ),
        "",
        (
            "Full-rank candidate models "
            "(number of Tier 1 cell types):"
        ),
    ]

    validation_lines.extend(
        (
            f"- {model_name}: "
            f"{count}/{len(audit)}"
        )
        for model_name, count
        in full_rank_counts.items()
    )

    validation_lines.extend(
        [
            "",
            "Interpretation:",
            (
                "- Full rank means all included "
                "coefficients are mathematically estimable."
            ),
            (
                "- Cramer's V describes association strength; "
                "it is not an exclusion rule."
            ),
            (
                "- This audit does not select the final "
                "edgeR formula or remove samples."
            ),
        ]
    )

    validation_path = (
        METADATA_DIR
        / "cellxgene_de_design_audit.txt"
    )

    validation_path.write_text(
        "\n".join(validation_lines) + "\n",
        encoding="utf-8",
    )

    print(
        "Developmental design audit "
        "completed successfully."
    )

    print(
        f"Core Tier 1 samples: {len(tier1):,}"
    )

    print(
        f"Tier 1 cell types: {len(audit):,}"
    )

    print(
        "Cell types with all seven stages: "
        f"{all_stage_cell_types:,}"
    )

    for model_name, count in (
        full_rank_counts.items()
    ):
        print(
            f"Full-rank {model_name}: "
            f"{count}/{len(audit)}"
        )

    print(
        f"Validation record: {validation_path}"
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(
            f"ERROR: {error}",
            file=sys.stderr,
        )
        raise
"""
Retrieve and summarize observation metadata for the selected
human cortical-development dataset in CELLxGENE Census.

This script does not download the gene-expression matrix.
"""

from pathlib import Path

import cellxgene_census
import pandas as pd


# ---------------------------------------------------------------------
# Project settings
# ---------------------------------------------------------------------

DATASET_ID = "1a38e762-2465-418f-b81c-6a4bce261c34"

VERSION_FILE = Path(
    "data/metadata/cellxgene_census_version.txt"
)

CACHE_DIRECTORY = Path("data/interim")
OUTPUT_DIRECTORY = Path("results/tables")

CACHE_DIRECTORY.mkdir(parents=True, exist_ok=True)
OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)

CENSUS_VERSION = VERSION_FILE.read_text(
    encoding="utf-8"
).strip()

OBSERVATION_COLUMNS = [
    "soma_joinid",
    "dataset_id",
    "donor_id",
    "development_stage",
    "development_stage_ontology_term_id",
    "cell_type",
    "cell_type_ontology_term_id",
    "tissue",
    "tissue_general",
    "tissue_type",
    "sex",
    "self_reported_ethnicity",
    "assay",
    "suspension_type",
    "disease",
    "is_primary_data",
]

SUMMARY_COLUMNS = [
    "development_stage",
    "cell_type",
    "tissue",
    "tissue_general",
    "tissue_type",
    "sex",
    "self_reported_ethnicity",
    "assay",
    "suspension_type",
    "disease",
    "is_primary_data",
]


# ---------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------

def summarize_column(data, column):
    """Count cells and unique donors for one metadata variable."""

    summary = (
        data.groupby(
            column,
            dropna=False,
            observed=True,
        )
        .agg(
            n_cells=("soma_joinid", "size"),
            n_donors=("donor_id", "nunique"),
        )
        .reset_index()
        .rename(columns={column: "category"})
    )

    summary.insert(0, "variable", column)

    summary["percent_cells"] = (
        100 * summary["n_cells"] / len(data)
    ).round(3)

    return summary.sort_values(
        "n_cells",
        ascending=False,
    )


def collapse_unique(values):
    """Combine unique metadata labels into one readable value."""

    unique_values = sorted(
        {
            str(value)
            for value in values.dropna()
        }
    )

    return " | ".join(unique_values)


# ---------------------------------------------------------------------
# Retrieve observation metadata
# ---------------------------------------------------------------------

print(f"CELLxGENE Census release: {CENSUS_VERSION}")
print("Retrieving observation metadata...")

with cellxgene_census.open_soma(
    census_version=CENSUS_VERSION
) as census:

    observations = cellxgene_census.get_obs(
        census,
        organism="homo_sapiens",
        value_filter=f"dataset_id == '{DATASET_ID}'",
        column_names=OBSERVATION_COLUMNS,
    )


if observations.empty:
    raise RuntimeError(
        "No observations were returned for the selected dataset."
    )

if not observations["dataset_id"].eq(DATASET_ID).all():
    raise RuntimeError(
        "Unexpected dataset identifiers were returned."
    )

print(
    f"Retrieved {len(observations):,} observations."
)


# Save a compressed local copy to avoid repeated downloads.
# This file is ignored by Git because it may be relatively large.
observations.to_parquet(
    CACHE_DIRECTORY / "cellxgene_developmental_obs.parquet",
    index=False,
)


# ---------------------------------------------------------------------
# Create overall dataset summary
# ---------------------------------------------------------------------

overview = pd.DataFrame(
    {
        "metric": [
            "total_observations",
            "primary_observations",
            "unique_donors",
            "unique_developmental_stages",
            "unique_cell_types",
            "unique_tissues",
            "unique_assays",
        ],
        "value": [
            len(observations),
            observations["is_primary_data"].fillna(False).sum(),
            observations["donor_id"].nunique(),
            observations["development_stage"].nunique(),
            observations["cell_type"].nunique(),
            observations["tissue"].nunique(),
            observations["assay"].nunique(),
        ],
    }
)

overview.to_csv(
    OUTPUT_DIRECTORY / "cellxgene_dataset_overview.csv",
    index=False,
)


# ---------------------------------------------------------------------
# Summarize individual metadata variables
# ---------------------------------------------------------------------

metadata_summaries = pd.concat(
    [
        summarize_column(observations, column)
        for column in SUMMARY_COLUMNS
    ],
    ignore_index=True,
)

metadata_summaries.to_csv(
    OUTPUT_DIRECTORY / "cellxgene_metadata_category_counts.csv",
    index=False,
)


# ---------------------------------------------------------------------
# Create donor-level overview
# ---------------------------------------------------------------------

donor_overview = (
    observations.groupby(
        "donor_id",
        dropna=False,
        observed=True,
    )
    .agg(
        n_cells=("soma_joinid", "size"),
        developmental_stage=(
            "development_stage",
            collapse_unique,
        ),
        sex=("sex", collapse_unique),
        tissue=("tissue", collapse_unique),
        assay=("assay", collapse_unique),
        n_cell_types=("cell_type", "nunique"),
    )
    .reset_index()
    .sort_values("n_cells", ascending=False)
)

donor_overview.to_csv(
    OUTPUT_DIRECTORY / "cellxgene_donor_overview.csv",
    index=False,
)


# ---------------------------------------------------------------------
# Cross-tabulate developmental stage and cell type
# ---------------------------------------------------------------------

stage_cell_type = (
    observations.groupby(
        ["development_stage", "cell_type"],
        dropna=False,
        observed=True,
    )
    .agg(
        n_cells=("soma_joinid", "size"),
        n_donors=("donor_id", "nunique"),
    )
    .reset_index()
)

stage_totals = stage_cell_type.groupby(
    "development_stage",
    dropna=False,
    observed=True,
)["n_cells"].transform("sum")

stage_cell_type["percent_within_stage"] = (
    100 * stage_cell_type["n_cells"] / stage_totals
).round(3)

stage_cell_type = stage_cell_type.sort_values(
    ["development_stage", "n_cells"],
    ascending=[True, False],
)

stage_cell_type.to_csv(
    OUTPUT_DIRECTORY
    / "cellxgene_developmental_stage_by_cell_type.csv",
    index=False,
)


# ---------------------------------------------------------------------
# Report completion
# ---------------------------------------------------------------------

print("\nDataset overview:")
print(overview.to_string(index=False))

print("\nFiles created:")
print(
    "  results/tables/cellxgene_dataset_overview.csv"
)
print(
    "  results/tables/cellxgene_metadata_category_counts.csv"
)
print(
    "  results/tables/cellxgene_donor_overview.csv"
)
print(
    "  results/tables/"
    "cellxgene_developmental_stage_by_cell_type.csv"
)
print(
    "  data/interim/cellxgene_developmental_obs.parquet"
)

print("\nMetadata characterization completed successfully.")
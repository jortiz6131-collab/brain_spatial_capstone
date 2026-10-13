"""
Create an inventory of the CELLxGENE datasets belonging to the
human cortical-development collection.

This script retrieves dataset metadata only. It does not download
the complete gene-expression matrix.
"""

from pathlib import Path

import cellxgene_census


# CELLxGENE collection for prenatal and postnatal
# human cortical development
COLLECTION_ID = "bacccb91-066d-4453-b70e-59de0b4598cd"

# Create the output directory if it does not already exist
OUTPUT_DIRECTORY = Path("data/metadata")
OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)


# Record the exact CELLxGENE Census release used
release_information = (
    cellxgene_census.get_census_version_description("stable")
)
census_version = release_information["release_build"]

print(f"cellxgene-census package: {cellxgene_census.__version__}")
print(f"Stable Census release: {census_version}")


# Read the CELLxGENE dataset catalog
with cellxgene_census.open_soma(
    census_version=census_version
) as census:
    datasets = (
        census["census_info"]["datasets"]
        .read()
        .concat()
        .to_pandas()
    )


# Retain datasets from the target developmental collection
target_datasets = datasets.loc[
    datasets["collection_id"] == COLLECTION_ID
].copy()

if target_datasets.empty:
    raise RuntimeError(
        "The target collection was not found in this Census release."
    )


# Keep the most relevant metadata columns
columns_to_keep = [
    "collection_id",
    "collection_name",
    "collection_doi",
    "dataset_id",
    "dataset_title",
    "dataset_total_cell_count",
    "citation",
]

columns_to_keep = [
    column
    for column in columns_to_keep
    if column in target_datasets.columns
]

target_datasets = target_datasets[columns_to_keep]


# Save the inventory and Census version
target_datasets.to_csv(
    OUTPUT_DIRECTORY / "cellxgene_developmental_datasets.csv",
    index=False,
)

with open(
    OUTPUT_DIRECTORY / "cellxgene_census_version.txt",
    "w",
    encoding="utf-8",
) as version_file:
    version_file.write(f"{census_version}\n")


print("\nTarget datasets:")
print(
    target_datasets[
        [
            "dataset_id",
            "dataset_title",
            "dataset_total_cell_count",
        ]
    ].to_string(index=False)
)

print("\nMetadata inventory completed successfully.")
from pathlib import Path

import anndata as ad
import pandas as pd


H5AD_PATH = Path(
    "data/raw/cellxgene/1a38e762-2465-418f-b81c-6a4bce261c34.h5ad"
)

UCSC_ROOT = Path(
    "data/raw/cellxgene/author_annotations/ucsc"
)

TABLE_DIR = Path("results/tables")
METADATA_DIR = Path("data/metadata")

TABLE_DIR.mkdir(parents=True, exist_ok=True)
METADATA_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    "all_rna": "all/rna/meta.tsv",
    "excitatory_neurons": "ex-neu/rna/meta.tsv",
    "glia": "glia/rna/meta.tsv",
    "interneurons": "in/rna/meta.tsv",
    "microglia": "mg/meta.tsv",
    "pericytes": "per/meta.tsv",
    "endothelial": "end/meta.tsv",
}

ANNOTATION_COLUMNS = {
    "Lineage",
    "Cell_Type",
    "Seurat_clusters",
    "Seurat_Clusters",
}


print("Opening CELLxGENE H5AD in backed mode...")
adata = ad.read_h5ad(H5AD_PATH, backed="r")
h5ad_ids = pd.Index(adata.obs_names.astype(str))

print(f"CELLxGENE cells: {len(h5ad_ids):,}")

file_inventory = []
column_inventory = []
value_counts_rows = []
detailed_annotation_union = set()
report_lines = [
    "CELLxGENE–UCSC author annotation overlap assessment",
    f"H5AD cells: {len(h5ad_ids):,}",
    "",
]

for dataset_name, relative_path in FILES.items():
    metadata_path = UCSC_ROOT / relative_path

    print(f"\nReading {dataset_name}: {metadata_path}")
    metadata = pd.read_csv(
        metadata_path,
        sep="\t",
        low_memory=False,
    )

    # The identifier is the first column, whether named Cell_ID or cellId.
    identifier_column = metadata.columns[0]
    metadata_ids = pd.Index(metadata[identifier_column].astype(str))

    metadata_matches = metadata_ids.isin(h5ad_ids)
    h5ad_matches = h5ad_ids.isin(metadata_ids)

    matched_metadata_rows = int(metadata_matches.sum())
    matched_h5ad_cells = int(h5ad_matches.sum())

    file_inventory.append(
        {
            "dataset": dataset_name,
            "relative_path": relative_path,
            "identifier_column": identifier_column,
            "metadata_rows": len(metadata),
            "unique_metadata_ids": metadata_ids.nunique(),
            "duplicate_metadata_ids": int(metadata_ids.duplicated().sum()),
            "matched_metadata_rows": matched_metadata_rows,
            "matched_h5ad_cells": matched_h5ad_cells,
            "metadata_match_percent": (
                100 * matched_metadata_rows / len(metadata)
            ),
            "h5ad_coverage_percent": (
                100 * matched_h5ad_cells / len(h5ad_ids)
            ),
        }
    )

    if dataset_name != "all_rna":
        detailed_annotation_union.update(
            metadata_ids[metadata_matches].tolist()
        )

    for column in metadata.columns:
        column_inventory.append(
            {
                "dataset": dataset_name,
                "column": column,
                "dtype": str(metadata[column].dtype),
                "non_missing": int(metadata[column].notna().sum()),
                "missing": int(metadata[column].isna().sum()),
                "unique_non_missing": int(
                    metadata[column].nunique(dropna=True)
                ),
                "annotation_candidate": column in ANNOTATION_COLUMNS,
            }
        )

    for annotation_column in ANNOTATION_COLUMNS:
        if annotation_column not in metadata.columns:
            continue

        counts = (
            metadata[annotation_column]
            .astype("string")
            .fillna("<missing>")
            .value_counts(dropna=False)
        )

        for annotation_value, count in counts.items():
            value_counts_rows.append(
                {
                    "dataset": dataset_name,
                    "annotation_column": annotation_column,
                    "annotation_value": annotation_value,
                    "cell_count": int(count),
                }
            )

    result_message = (
        f"{dataset_name}: {matched_metadata_rows:,} of "
        f"{len(metadata):,} metadata rows matched; "
        f"{matched_h5ad_cells:,} H5AD cells covered."
    )

    print(result_message)
    report_lines.append(result_message)

    del metadata


union_count = len(detailed_annotation_union)
union_percent = 100 * union_count / len(h5ad_ids)

report_lines.extend(
    [
        "",
        f"Union of detailed lineage files: {union_count:,} H5AD cells",
        f"Detailed annotation coverage: {union_percent:.2f}%",
    ]
)

pd.DataFrame(file_inventory).to_csv(
    TABLE_DIR / "cellxgene_author_annotation_file_inventory.csv",
    index=False,
)

pd.DataFrame(column_inventory).to_csv(
    TABLE_DIR / "cellxgene_author_annotation_column_inventory.csv",
    index=False,
)

pd.DataFrame(value_counts_rows).to_csv(
    TABLE_DIR / "cellxgene_author_annotation_value_counts.csv",
    index=False,
)

(METADATA_DIR / "cellxgene_author_annotation_overlap.txt").write_text(
    "\n".join(report_lines) + "\n",
    encoding="utf-8",
)

adata.file.close()

print("\nAssessment complete.")
print(
    "Detailed annotation union coverage: "
    f"{union_count:,} cells ({union_percent:.2f}%)"
)
print("Outputs saved under results/tables and data/metadata.")
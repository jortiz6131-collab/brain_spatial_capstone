from pathlib import Path

import pandas as pd


UCSC_ROOT = Path(
    "data/raw/cellxgene/author_annotations/ucsc"
)

OUTPUT_DIR = Path("results/tables")
METADATA_DIR = Path("data/metadata")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
METADATA_DIR.mkdir(parents=True, exist_ok=True)

DETAIL_FILES = {
    "excitatory_neurons": "ex-neu/rna/meta.tsv",
    "glia": "glia/rna/meta.tsv",
    "interneurons": "in/rna/meta.tsv",
    "microglia": "mg/meta.tsv",
    "pericytes": "per/meta.tsv",
    "endothelial": "end/meta.tsv",
}


def find_id_column(columns):
    """Return the cell-identifier column regardless of capitalization."""
    for candidate in ("Cell_ID", "cellId"):
        if candidate in columns:
            return candidate

    raise ValueError(
        f"No recognized cell-ID column found. Columns: {list(columns)}"
    )


print("Reading complete RNA metadata...")

all_path = UCSC_ROOT / "all/rna/meta.tsv"
all_header = pd.read_csv(all_path, sep="\t", nrows=0).columns
all_id_column = find_id_column(all_header)

all_metadata = pd.read_csv(
    all_path,
    sep="\t",
    usecols=[all_id_column, "Lineage"],
    dtype="string",
    low_memory=False,
)

all_metadata = all_metadata.rename(
    columns={
        all_id_column: "cell_id",
        "Lineage": "broad_lineage",
    }
)

print(f"Complete metadata cells: {len(all_metadata):,}")

detail_frames = []

for detail_group, relative_path in DETAIL_FILES.items():
    metadata_path = UCSC_ROOT / relative_path
    header = pd.read_csv(metadata_path, sep="\t", nrows=0).columns
    id_column = find_id_column(header)

    selected_columns = [id_column]

    if "Cell_Type" in header:
        selected_columns.append("Cell_Type")

    if "Seurat_Clusters" in header:
        selected_columns.append("Seurat_Clusters")
    elif "Seurat_clusters" in header:
        selected_columns.append("Seurat_clusters")

    metadata = pd.read_csv(
        metadata_path,
        sep="\t",
        usecols=selected_columns,
        dtype="string",
        low_memory=False,
    )

    metadata = metadata.rename(columns={id_column: "cell_id"})
    metadata["detail_group"] = detail_group

    if "Cell_Type" in metadata.columns:
        metadata = metadata.rename(
            columns={"Cell_Type": "author_cell_type"}
        )
    else:
        metadata["author_cell_type"] = pd.NA

    if "Seurat_Clusters" in metadata.columns:
        metadata = metadata.rename(
            columns={"Seurat_Clusters": "author_subcluster"}
        )
    elif "Seurat_clusters" in metadata.columns:
        metadata = metadata.rename(
            columns={"Seurat_clusters": "author_subcluster"}
        )
    else:
        metadata["author_subcluster"] = pd.NA

    metadata = metadata[
        [
            "cell_id",
            "detail_group",
            "author_cell_type",
            "author_subcluster",
        ]
    ]

    detail_frames.append(metadata)
    print(f"{detail_group}: {len(metadata):,} cells")


detail_metadata = pd.concat(
    detail_frames,
    ignore_index=True,
)

duplicate_mask = detail_metadata["cell_id"].duplicated(keep=False)
duplicate_count = int(duplicate_mask.sum())

if duplicate_count > 0:
    duplicate_output = (
        OUTPUT_DIR
        / "cellxgene_author_annotation_duplicate_memberships.csv"
    )

    detail_metadata.loc[duplicate_mask].sort_values("cell_id").to_csv(
        duplicate_output,
        index=False,
    )

    raise ValueError(
        f"{duplicate_count:,} duplicated detailed memberships found. "
        f"Review {duplicate_output}"
    )


known_id_mask = detail_metadata["cell_id"].isin(
    all_metadata["cell_id"]
)

unknown_detail_ids = int((~known_id_mask).sum())

audit = all_metadata.merge(
    detail_metadata,
    on="cell_id",
    how="left",
    validate="one_to_one",
)

audit["detail_group_display"] = (
    audit["detail_group"].fillna("unmatched")
)

audit["cell_type_display"] = (
    audit["author_cell_type"].fillna("<not provided>")
)


# Broad lineage versus detailed annotation-file membership
lineage_by_group = pd.crosstab(
    audit["broad_lineage"],
    audit["detail_group_display"],
)

lineage_by_group["Total"] = lineage_by_group.sum(axis=1)
lineage_by_group.loc["Total"] = lineage_by_group.sum(axis=0)

lineage_by_group.to_csv(
    OUTPUT_DIR
    / "cellxgene_author_annotation_lineage_by_detail_group.csv"
)


# Identify the cells lacking a detailed lineage-specific file
unmatched = audit.loc[
    audit["detail_group"].isna()
]

unmatched_summary = (
    unmatched.groupby(
        "broad_lineage",
        dropna=False,
    )
    .size()
    .reset_index(name="cell_count")
    .sort_values("cell_count", ascending=False)
)

unmatched_summary.to_csv(
    OUTPUT_DIR
    / "cellxgene_author_annotation_unmatched_lineages.csv",
    index=False,
)


# Cross-check broad lineages against supplied Cell_Type values
cell_type_audit = (
    audit.groupby(
        [
            "detail_group_display",
            "broad_lineage",
            "cell_type_display",
        ],
        dropna=False,
    )
    .size()
    .reset_index(name="cell_count")
    .sort_values(
        [
            "detail_group_display",
            "cell_count",
        ],
        ascending=[True, False],
    )
)

cell_type_audit.to_csv(
    OUTPUT_DIR
    / "cellxgene_author_annotation_cell_type_audit.csv",
    index=False,
)


detailed_count = int(audit["detail_group"].notna().sum())
unmatched_count = int(audit["detail_group"].isna().sum())
coverage_percent = 100 * detailed_count / len(audit)

report_lines = [
    "Author annotation membership audit",
    f"Complete metadata cells: {len(audit):,}",
    f"Detailed annotation cells: {detailed_count:,}",
    f"Unmatched cells: {unmatched_count:,}",
    f"Detailed annotation coverage: {coverage_percent:.2f}%",
    f"Duplicate detailed memberships: {duplicate_count:,}",
    f"Detailed IDs absent from complete metadata: {unknown_detail_ids:,}",
]

report_path = (
    METADATA_DIR
    / "cellxgene_author_annotation_membership_audit.txt"
)

report_path.write_text(
    "\n".join(report_lines) + "\n",
    encoding="utf-8",
)


print("\nBroad lineage by detailed annotation file:")
print(lineage_by_group.to_string())

print("\nUnmatched cells by broad lineage:")
print(unmatched_summary.to_string(index=False))

print("\nAudit complete.")
print(
    f"Detailed coverage: {detailed_count:,} of "
    f"{len(audit):,} cells ({coverage_percent:.2f}%)"
)
print(f"Duplicate detailed memberships: {duplicate_count:,}")
print(f"Unknown detailed IDs: {unknown_detail_ids:,}")
print("Outputs saved under results/tables and data/metadata.")
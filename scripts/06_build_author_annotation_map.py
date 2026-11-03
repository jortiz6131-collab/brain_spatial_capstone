from pathlib import Path

import pandas as pd


UCSC_ROOT = Path(
    "data/raw/cellxgene/author_annotations/ucsc"
)

PROCESSED_DIR = Path("data/processed")
TABLE_DIR = Path("results/tables")
METADATA_DIR = Path("data/metadata")

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)
METADATA_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_CELLS = 709_372

DETAIL_FILES = {
    "excitatory_neurons": "ex-neu/rna/meta.tsv",
    "glia": "glia/rna/meta.tsv",
    "interneurons": "in/rna/meta.tsv",
    "microglia": "mg/meta.tsv",
    "pericytes": "per/meta.tsv",
    "endothelial": "end/meta.tsv",
}


def find_id_column(columns):
    """Locate the cell-ID column despite inconsistent capitalization."""
    for candidate in ("Cell_ID", "cellId"):
        if candidate in columns:
            return candidate

    raise ValueError(
        f"No recognized cell-ID column found: {list(columns)}"
    )


print("Reading complete author metadata...")

all_path = UCSC_ROOT / "all/rna/meta.tsv"
all_header = pd.read_csv(all_path, sep="\t", nrows=0).columns
all_id_column = find_id_column(all_header)

all_metadata = pd.read_csv(
    all_path,
    sep="\t",
    usecols=[
        all_id_column,
        "Lineage",
        "Seurat_clusters",
    ],
    dtype="string",
    low_memory=False,
)

all_metadata = all_metadata.rename(
    columns={
        all_id_column: "cell_id",
        "Lineage": "author_broad_lineage",
        "Seurat_clusters": "author_global_cluster",
    }
)


print("Reading lineage-specific metadata...")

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

    rename_columns = {id_column: "cell_id"}

    if "Cell_Type" in metadata.columns:
        rename_columns["Cell_Type"] = "author_cell_type_raw"

    if "Seurat_Clusters" in metadata.columns:
        rename_columns["Seurat_Clusters"] = "author_subcluster_raw"
    elif "Seurat_clusters" in metadata.columns:
        rename_columns["Seurat_clusters"] = "author_subcluster_raw"

    metadata = metadata.rename(columns=rename_columns)
    metadata["author_detail_group"] = detail_group

    detail_frames.append(metadata)

    print(f"{detail_group}: {len(metadata):,} cells")


# Frames without Cell_Type omit that column instead of creating
# an all-empty column. This avoids the earlier pandas FutureWarning.
detail_metadata = pd.concat(
    detail_frames,
    ignore_index=True,
    sort=False,
)

for column in (
    "author_cell_type_raw",
    "author_subcluster_raw",
):
    if column not in detail_metadata.columns:
        detail_metadata[column] = pd.Series(
            pd.NA,
            index=detail_metadata.index,
            dtype="string",
        )

    detail_metadata[column] = detail_metadata[column].astype("string")


if detail_metadata["cell_id"].duplicated().any():
    raise ValueError(
        "A cell appears in more than one detailed annotation file."
    )


annotation_map = all_metadata.merge(
    detail_metadata,
    on="cell_id",
    how="left",
    validate="one_to_one",
)


# ----------------------------------------------------------
# Define conservative, analysis-ready cell-type terminology.
# ----------------------------------------------------------

excitatory_map = {
    # This original label conflicts with the ExNeu lineage.
    "Interneurons": "Excitatory_neuron_unspecified",
    "Progenitors": "Excitatory_neuron_progenitor",
    "L2-3": "Excitatory_neuron_L2_3",
    "L4": "Excitatory_neuron_L4",
    "L5": "Excitatory_neuron_L5",
    "L6": "Excitatory_neuron_L6",
    "SP": "Excitatory_neuron_subplate",
    "L5-6-IT": "Excitatory_neuron_L5_6_IT",
}

glia_map = {
    "Protoplasmic_astrocytes": "Astrocyte_protoplasmic",
    "Fibrous_astrocytes": "Astrocyte_fibrous",
    "Oligos": "Oligodendrocyte",
    "OPC": "Oligodendrocyte_progenitor",
    "Glial_progenitors": "Glial_progenitor",
}

interneuron_map = {
    "INT": "Interneuron_unspecified",
    "Progenitors": "Interneuron_progenitor",
    "SST": "Interneuron_SST",
    "PV": "Interneuron_PV",
    "CALB2": "Interneuron_CALB2",
    "SST_RELN": "Interneuron_SST_RELN",
    "VIP": "Interneuron_VIP",
    "CCK": "Interneuron_CCK",
    "SV2C": "Interneuron_SV2C",
    "RELN": "Interneuron_RELN",
    "NOS": "Interneuron_NOS",
    "PV_MP": "Interneuron_PV_MP",
}

broad_fallback_map = {
    "AST": "Astrocyte_unspecified",
    "ExNeu": "Excitatory_neuron_unspecified",
    "GLIALPROG": "Glial_progenitor",
    "IN": "Interneuron_unspecified",
    "MG": "Microglia",
    "OL": "Oligodendrocyte",
    "OPC": "Oligodendrocyte_progenitor",
    "VASC": "Vascular_unspecified",
    "OUT": "Outlier_unassigned",
}


annotation_map["analysis_cell_type"] = pd.Series(
    pd.NA,
    index=annotation_map.index,
    dtype="string",
)

for detail_group, label_map in (
    ("excitatory_neurons", excitatory_map),
    ("glia", glia_map),
    ("interneurons", interneuron_map),
):
    mask = annotation_map["author_detail_group"].eq(detail_group)

    mapped_labels = annotation_map.loc[
        mask,
        "author_cell_type_raw",
    ].map(label_map)

    if mapped_labels.isna().any():
        unexpected = (
            annotation_map.loc[
                mask & annotation_map["analysis_cell_type"].isna(),
                "author_cell_type_raw",
            ]
            .dropna()
            .unique()
        )

        raise ValueError(
            f"Unexpected labels in {detail_group}: {unexpected}"
        )

    annotation_map.loc[
        mask,
        "analysis_cell_type",
    ] = mapped_labels


fixed_detail_labels = {
    "microglia": "Microglia",
    "pericytes": "Pericyte",
    "endothelial": "Endothelial",
}

for detail_group, analysis_label in fixed_detail_labels.items():
    mask = annotation_map["author_detail_group"].eq(detail_group)

    annotation_map.loc[
        mask,
        "analysis_cell_type",
    ] = analysis_label


unmatched_mask = annotation_map["author_detail_group"].isna()

annotation_map.loc[
    unmatched_mask,
    "analysis_cell_type",
] = annotation_map.loc[
    unmatched_mask,
    "author_broad_lineage",
].map(broad_fallback_map)


# ----------------------------------------------------------
# Create an analysis lineage above the cell-type level.
# ----------------------------------------------------------

annotation_map["analysis_lineage"] = pd.Series(
    pd.NA,
    index=annotation_map.index,
    dtype="string",
)

detail_lineage_map = {
    "excitatory_neurons": "Excitatory_neuron",
    "interneurons": "Interneuron",
    "glia": "Glia",
    "microglia": "Microglia",
    "pericytes": "Vascular",
    "endothelial": "Vascular",
}

for detail_group, analysis_lineage in detail_lineage_map.items():
    mask = annotation_map["author_detail_group"].eq(detail_group)

    annotation_map.loc[
        mask,
        "analysis_lineage",
    ] = analysis_lineage


broad_lineage_map = {
    "AST": "Glia",
    "ExNeu": "Excitatory_neuron",
    "GLIALPROG": "Glia",
    "IN": "Interneuron",
    "MG": "Microglia",
    "OL": "Glia",
    "OPC": "Glia",
    "VASC": "Vascular",
    "OUT": "Outlier",
}

annotation_map.loc[
    unmatched_mask,
    "analysis_lineage",
] = annotation_map.loc[
    unmatched_mask,
    "author_broad_lineage",
].map(broad_lineage_map)


# ----------------------------------------------------------
# Preserve cluster provenance.
# ----------------------------------------------------------

annotation_map["analysis_cluster"] = (
    "all_rna_cluster_"
    + annotation_map["author_global_cluster"].fillna("unknown")
)

detailed_mask = annotation_map["author_detail_group"].notna()

annotation_map.loc[
    detailed_mask,
    "analysis_cluster",
] = (
    annotation_map.loc[
        detailed_mask,
        "author_detail_group",
    ]
    + "_cluster_"
    + annotation_map.loc[
        detailed_mask,
        "author_subcluster_raw",
    ].fillna("not_provided")
)


# ----------------------------------------------------------
# Record annotation status, conflicts, and exclusions.
# ----------------------------------------------------------

annotation_map["annotation_status"] = "detailed"
annotation_map.loc[
    unmatched_mask,
    "annotation_status",
] = "broad_only"

outlier_mask = annotation_map["author_broad_lineage"].eq("OUT")
annotation_map.loc[
    outlier_mask,
    "annotation_status",
] = "outlier"

annotation_map["primary_analysis_eligible"] = ~outlier_mask
annotation_map["annotation_conflict_flag"] = False
annotation_map["annotation_note"] = ""


ambiguous_excitatory_mask = (
    annotation_map["author_detail_group"].eq(
        "excitatory_neurons"
    )
    & annotation_map["author_cell_type_raw"].eq("Interneurons")
)

annotation_map.loc[
    ambiguous_excitatory_mask,
    "annotation_conflict_flag",
] = True

annotation_map.loc[
    ambiguous_excitatory_mask,
    "annotation_note",
] = (
    "Original Cell_Type was 'Interneurons' within the "
    "ExNeu subset; a conservative excitatory-neuron label "
    "was assigned."
)


glial_reclassification_mask = (
    annotation_map["author_detail_group"].eq("glia")
    & annotation_map["author_broad_lineage"].eq("IN")
)

annotation_map.loc[
    glial_reclassification_mask,
    "annotation_conflict_flag",
] = True

annotation_map.loc[
    glial_reclassification_mask,
    "annotation_note",
] = (
    "Broad lineage was IN, but the cell was included in "
    "the author's glial reclustering; the detailed glial "
    "label was retained."
)


broad_only_mask = (
    annotation_map["annotation_status"].eq("broad_only")
)

annotation_map.loc[
    broad_only_mask,
    "annotation_note",
] = (
    "No lineage-specific annotation was available; the "
    "analysis label was derived from broad lineage."
)

annotation_map.loc[
    outlier_mask,
    "annotation_note",
] = (
    "Author-designated OUT cell; excluded from primary "
    "cell-type-specific analysis."
)


# ----------------------------------------------------------
# Validate the finished mapping.
# ----------------------------------------------------------

if len(annotation_map) != EXPECTED_CELLS:
    raise ValueError(
        f"Expected {EXPECTED_CELLS:,} cells but found "
        f"{len(annotation_map):,}."
    )

if annotation_map["cell_id"].duplicated().any():
    raise ValueError("Final annotation map contains duplicate IDs.")

if annotation_map["analysis_cell_type"].isna().any():
    raise ValueError("Some cells lack an analysis cell type.")

if annotation_map["analysis_lineage"].isna().any():
    raise ValueError("Some cells lack an analysis lineage.")


output_columns = [
    "cell_id",
    "author_broad_lineage",
    "author_global_cluster",
    "author_detail_group",
    "author_cell_type_raw",
    "author_subcluster_raw",
    "analysis_lineage",
    "analysis_cell_type",
    "analysis_cluster",
    "annotation_status",
    "annotation_conflict_flag",
    "primary_analysis_eligible",
    "annotation_note",
]

annotation_map = annotation_map[output_columns]


map_path = (
    PROCESSED_DIR
    / "cellxgene_author_annotation_map.csv.gz"
)

annotation_map.to_csv(
    map_path,
    index=False,
    compression="gzip",
)


summary = (
    annotation_map.groupby(
        [
            "analysis_lineage",
            "analysis_cell_type",
            "annotation_status",
            "primary_analysis_eligible",
        ],
        dropna=False,
    )
    .size()
    .reset_index(name="cell_count")
    .sort_values(
        ["analysis_lineage", "cell_count"],
        ascending=[True, False],
    )
)

summary_path = (
    TABLE_DIR
    / "cellxgene_analysis_cell_type_summary.csv"
)

summary.to_csv(summary_path, index=False)


conflict_summary = (
    annotation_map.loc[
        annotation_map["annotation_conflict_flag"]
    ]
    .groupby(
        [
            "author_broad_lineage",
            "author_detail_group",
            "author_cell_type_raw",
            "analysis_cell_type",
            "annotation_note",
        ],
        dropna=False,
    )
    .size()
    .reset_index(name="cell_count")
)

conflict_path = (
    TABLE_DIR
    / "cellxgene_annotation_conflict_summary.csv"
)

conflict_summary.to_csv(conflict_path, index=False)


validation_lines = [
    "CELLxGENE author annotation-map validation",
    f"Total cells: {len(annotation_map):,}",
    (
        "Unique cell identifiers: "
        f"{annotation_map['cell_id'].nunique():,}"
    ),
    (
        "Detailed annotations: "
        f"{annotation_map['author_detail_group'].notna().sum():,}"
    ),
    (
        "Broad-only annotations: "
        f"{broad_only_mask.sum():,}"
    ),
    (
        "Outlier cells excluded from primary analysis: "
        f"{outlier_mask.sum():,}"
    ),
    (
        "Flagged source-label conflicts: "
        f"{annotation_map['annotation_conflict_flag'].sum():,}"
    ),
    (
        "Missing analysis cell types: "
        f"{annotation_map['analysis_cell_type'].isna().sum():,}"
    ),
    (
        "Missing analysis lineages: "
        f"{annotation_map['analysis_lineage'].isna().sum():,}"
    ),
]

validation_path = (
    METADATA_DIR
    / "cellxgene_annotation_map_validation.txt"
)

validation_path.write_text(
    "\n".join(validation_lines) + "\n",
    encoding="utf-8",
)


print("\nAnalysis-ready cell-type summary:")
print(summary.to_string(index=False))

print("\nValidation complete.")
print("\n".join(validation_lines))
print(f"\nAnnotation map saved to: {map_path}")
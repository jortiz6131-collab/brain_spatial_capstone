"""
Build donor-level CELLxGENE pseudobulk raw-count matrices.

Raw RNA counts are read from adata.raw.X in manageable chunks.
Counts are summed for each donor and fine cell type. The resulting
matrix retains one row per donor-cell-type pseudobulk sample and one
column per gene.

Input matrix:
    adata.raw.X

Primary output:
    data/processed/cellxgene_fine_pseudobulk_raw_counts.h5ad
"""

from pathlib import Path
import hashlib

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


# ---------------------------------------------------------------------
# Paths and analysis constants
# ---------------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[1]

H5AD_INPUT = (
    PROJECT_DIR
    / "data/raw/cellxgene"
    / "1a38e762-2465-418f-b81c-6a4bce261c34.h5ad"
)

ANNOTATION_INPUT = (
    PROJECT_DIR
    / "data/processed"
    / "cellxgene_author_annotation_map.csv.gz"
)

PREVIOUS_DESIGN_INPUT = (
    PROJECT_DIR
    / "results/tables"
    / "cellxgene_pseudobulk_design.csv"
)

DONOR_DESIGN_INPUT = (
    PROJECT_DIR
    / "results/tables"
    / "cellxgene_fine_pseudobulk_donor_design.csv"
)

ANALYSIS_SCOPE_INPUT = (
    PROJECT_DIR
    / "results/tables"
    / "cellxgene_final_analysis_scope.csv"
)

PSEUDOBULK_OUTPUT = (
    PROJECT_DIR
    / "data/processed"
    / "cellxgene_fine_pseudobulk_raw_counts.h5ad"
)

PARTIAL_OUTPUT = (
    PROJECT_DIR
    / "data/processed"
    / "cellxgene_fine_pseudobulk_raw_counts.partial.h5ad"
)

METADATA_OUTPUT = (
    PROJECT_DIR
    / "results/tables"
    / "cellxgene_fine_pseudobulk_sample_metadata.csv"
)

VALIDATION_OUTPUT = (
    PROJECT_DIR
    / "data/metadata"
    / "cellxgene_pseudobulk_build_validation.txt"
)

DATASET_ID = "1a38e762-2465-418f-b81c-6a4bce261c34"

ELIGIBLE_ASSAYS = {
    "10x 3' v2",
    "10x 3' v3",
}

ELIGIBLE_REGION_CLASS = "Cortical region"

CHUNK_SIZE = 5000

EXPECTED_INCLUDED_CELLS = 676_416
EXPECTED_DONORS = 102
EXPECTED_CELL_TYPES = 29
EXPECTED_PSEUDOBULK_ROWS = 2220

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

def find_column(dataframe, possible_names, description):
    """Find a column using several possible names."""

    lowercase_lookup = {
        str(column).lower(): column
        for column in dataframe.columns
    }

    for name in possible_names:
        if name in dataframe.columns:
            return name

        if name.lower() in lowercase_lookup:
            return lowercase_lookup[name.lower()]

    raise KeyError(
        f"Could not find the {description} column.\n"
        f"Names checked: {possible_names}\n"
        f"Available columns: {list(dataframe.columns)}"
    )


def clean_string(series):
    """Convert values to clean nullable strings."""

    cleaned = series.astype("string").str.strip()

    missing_values = {
        "",
        "nan",
        "None",
        "none",
        "NA",
        "N/A",
        "na",
        "<NA>",
    }

    return cleaned.mask(
        cleaned.isin(missing_values),
        pd.NA,
    )


def convert_to_boolean(series):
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
        "eligible": True,
        "ineligible": False,
    }

    converted = normalized.map(mapping)

    if converted.isna().any():
        unknown_values = sorted(
            normalized[
                converted.isna()
            ].dropna().unique()
        )

        raise ValueError(
            "Unrecognized Boolean values: "
            f"{unknown_values}"
        )

    return converted.astype(bool)


def build_unique_lookup(
    dataframe,
    key_column,
    value_column,
):
    """Create and validate a one-to-one lookup."""

    lookup = (
        dataframe[
            [key_column, value_column]
        ]
        .dropna()
        .drop_duplicates()
    )

    conflicts = (
        lookup
        .groupby(key_column, observed=True)[
            value_column
        ]
        .nunique()
    )

    conflicts = conflicts[conflicts > 1]

    if not conflicts.empty:
        raise ValueError(
            f"{key_column} contains values mapping to "
            f"multiple {value_column} values."
        )

    return lookup.drop_duplicates(
        subset=key_column
    )


def sha256_file(path, block_size=1024 * 1024):
    """Calculate a SHA-256 checksum."""

    digest = hashlib.sha256()

    with path.open("rb") as input_file:
        while True:
            block = input_file.read(block_size)

            if not block:
                break

            digest.update(block)

    return digest.hexdigest()


# ---------------------------------------------------------------------
# Validate required inputs
# ---------------------------------------------------------------------

required_inputs = [
    H5AD_INPUT,
    ANNOTATION_INPUT,
    PREVIOUS_DESIGN_INPUT,
    DONOR_DESIGN_INPUT,
    ANALYSIS_SCOPE_INPUT,
]

for required_path in required_inputs:
    if not required_path.exists():
        raise FileNotFoundError(
            f"Required file was not found:\n"
            f"{required_path}"
        )

PSEUDOBULK_OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True,
)

METADATA_OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True,
)

VALIDATION_OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True,
)

print("All required input files were found.")


# ---------------------------------------------------------------------
# Load developmental-stage and tissue mappings
# ---------------------------------------------------------------------

print("Loading established metadata mappings...")

previous_design = pd.read_csv(
    PREVIOUS_DESIGN_INPUT,
    low_memory=False,
)

required_mapping_columns = [
    "development_stage",
    "developmental_group",
    "tissue",
    "region_class",
]

missing_mapping_columns = [
    column
    for column in required_mapping_columns
    if column not in previous_design.columns
]

if missing_mapping_columns:
    raise KeyError(
        "Previous design is missing columns: "
        f"{missing_mapping_columns}"
    )

stage_lookup = build_unique_lookup(
    previous_design,
    "development_stage",
    "developmental_group",
)

region_lookup = build_unique_lookup(
    previous_design,
    "tissue",
    "region_class",
)


# ---------------------------------------------------------------------
# Load donor-level pseudobulk design
# ---------------------------------------------------------------------

print("Loading donor-level pseudobulk design...")

donor_design = pd.read_csv(
    DONOR_DESIGN_INPUT,
    low_memory=False,
)

group_key_columns = [
    "donor_key",
    "developmental_group",
    "sex",
    "analysis_lineage",
    "analysis_cell_type",
]

required_donor_columns = (
    group_key_columns
    + [
        "donor_id",
        "n_cells",
        "eligible_min_20_cells",
        "eligible_min_50_cells",
        "eligible_min_100_cells",
    ]
)

missing_donor_columns = [
    column
    for column in required_donor_columns
    if column not in donor_design.columns
]

if missing_donor_columns:
    raise KeyError(
        "Donor design is missing columns: "
        f"{missing_donor_columns}"
    )

for column in group_key_columns + ["donor_id"]:
    donor_design[column] = clean_string(
        donor_design[column]
    )

for column in [
    "eligible_min_20_cells",
    "eligible_min_50_cells",
    "eligible_min_100_cells",
]:
    donor_design[column] = convert_to_boolean(
        donor_design[column]
    )

donor_design["n_cells"] = (
    donor_design["n_cells"].astype(int)
)

if donor_design.duplicated(
    subset=group_key_columns
).any():
    raise ValueError(
        "The donor design contains duplicate "
        "pseudobulk group keys."
    )

if len(donor_design) != EXPECTED_PSEUDOBULK_ROWS:
    raise ValueError(
        f"Expected {EXPECTED_PSEUDOBULK_ROWS:,} "
        f"pseudobulk groups but found "
        f"{len(donor_design):,}."
    )


# ---------------------------------------------------------------------
# Add finalized analysis tiers
# ---------------------------------------------------------------------

print("Adding finalized analysis tiers...")

analysis_scope = pd.read_csv(
    ANALYSIS_SCOPE_INPUT,
    low_memory=False,
)

scope_columns = [
    "analysis_cell_type",
    "analysis_tier",
    "recommended_analysis",
    "include_primary_marker_discovery",
    "include_broad_sensitivity_analysis",
    "include_exploratory_analysis",
    "descriptive_only",
]

missing_scope_columns = [
    column
    for column in scope_columns
    if column not in analysis_scope.columns
]

if missing_scope_columns:
    raise KeyError(
        "Analysis-scope table is missing columns: "
        f"{missing_scope_columns}"
    )

if analysis_scope[
    "analysis_cell_type"
].duplicated().any():
    raise ValueError(
        "Analysis-scope table contains duplicate "
        "cell types."
    )

donor_design = donor_design.merge(
    analysis_scope[scope_columns],
    on="analysis_cell_type",
    how="left",
    validate="many_to_one",
)

if donor_design["analysis_tier"].isna().any():
    raise ValueError(
        "Some donor-level pseudobulk groups did not "
        "match the finalized analysis scope."
    )


# ---------------------------------------------------------------------
# Establish deterministic pseudobulk row order
# ---------------------------------------------------------------------

stage_order_lookup = {
    group: index
    for index, group
    in enumerate(DEVELOPMENTAL_GROUP_ORDER)
}

lineage_order_lookup = {
    lineage: index
    for index, lineage
    in enumerate(LINEAGE_ORDER)
}

donor_design["_stage_order"] = (
    donor_design["developmental_group"].map(
        stage_order_lookup
    )
)

donor_design["_lineage_order"] = (
    donor_design["analysis_lineage"].map(
        lineage_order_lookup
    )
)

if donor_design["_stage_order"].isna().any():
    raise ValueError(
        "An unrecognized developmental group was found."
    )

if donor_design["_lineage_order"].isna().any():
    raise ValueError(
        "An unrecognized analysis lineage was found."
    )

donor_design = (
    donor_design
    .sort_values(
        [
            "_lineage_order",
            "analysis_cell_type",
            "_stage_order",
            "donor_key",
        ]
    )
    .reset_index(drop=True)
)

donor_design["group_index"] = np.arange(
    len(donor_design),
    dtype=np.int32,
)

donor_design["pseudobulk_id"] = [
    f"PB{index:06d}"
    for index in range(1, len(donor_design) + 1)
]

donor_design = donor_design.drop(
    columns=[
        "_stage_order",
        "_lineage_order",
    ]
)


# ---------------------------------------------------------------------
# Open source H5AD and prepare cell metadata
# ---------------------------------------------------------------------

print("Opening source H5AD in backed mode...")

adata = ad.read_h5ad(
    H5AD_INPUT,
    backed="r",
)

if adata.raw is None:
    raise ValueError(
        "adata.raw is missing. Raw-count aggregation "
        "cannot proceed."
    )

if adata.raw.X.shape != (
    adata.n_obs,
    adata.n_vars,
):
    raise ValueError(
        "adata.raw.X does not match the expected "
        "cell-by-gene dimensions."
    )

number_cells = adata.n_obs
number_genes = adata.n_vars

obs = adata.obs.copy()
obs.insert(
    0,
    "cell_id",
    obs.index.astype(str),
)
obs = obs.reset_index(drop=True)

obs["_row_index"] = np.arange(
    len(obs),
    dtype=np.int64,
)

donor_column = find_column(
    obs,
    ["donor_id", "donor"],
    "donor identifier",
)

stage_column = find_column(
    obs,
    ["development_stage", "stage"],
    "developmental stage",
)

sex_column = find_column(
    obs,
    ["sex", "reported_sex"],
    "sex",
)

assay_column = find_column(
    obs,
    ["assay", "assay_name"],
    "assay",
)

tissue_column = find_column(
    obs,
    ["tissue", "tissue_general"],
    "tissue",
)

obs = obs[
    [
        "cell_id",
        "_row_index",
        donor_column,
        stage_column,
        sex_column,
        assay_column,
        tissue_column,
    ]
].copy()

obs = obs.rename(
    columns={
        donor_column: "donor_id",
        stage_column: "development_stage",
        sex_column: "sex",
        assay_column: "assay",
        tissue_column: "tissue",
    }
)

for column in [
    "cell_id",
    "donor_id",
    "development_stage",
    "sex",
    "assay",
    "tissue",
]:
    obs[column] = clean_string(obs[column])

if obs["cell_id"].duplicated().any():
    raise ValueError(
        "Source H5AD cell identifiers are not unique."
    )

obs = obs.merge(
    stage_lookup,
    on="development_stage",
    how="left",
    validate="many_to_one",
)

obs = obs.merge(
    region_lookup,
    on="tissue",
    how="left",
    validate="many_to_one",
)

if obs["developmental_group"].isna().any():
    raise ValueError(
        "Some cells have an unmapped developmental stage."
    )

if obs["region_class"].isna().any():
    raise ValueError(
        "Some cells have an unmapped tissue."
    )


# ---------------------------------------------------------------------
# Add detailed author cell-type annotations
# ---------------------------------------------------------------------

print("Adding detailed author cell-type annotations...")

annotation = pd.read_csv(
    ANNOTATION_INPUT,
    compression="gzip",
    low_memory=False,
)

annotation_cell_id = find_column(
    annotation,
    ["cell_id", "obs_id", "barcode"],
    "annotation cell identifier",
)

annotation_cell_type = find_column(
    annotation,
    [
        "analysis_cell_type",
        "author_analysis_cell_type",
        "fine_cell_type",
    ],
    "analysis cell type",
)

annotation_lineage = find_column(
    annotation,
    [
        "analysis_lineage",
        "cell_lineage",
        "lineage",
    ],
    "analysis lineage",
)

annotation_eligibility = find_column(
    annotation,
    [
        "primary_analysis_eligible",
        "primary_analysis_candidate",
        "analysis_eligible",
    ],
    "annotation eligibility",
)

annotation = annotation.rename(
    columns={
        annotation_cell_id: "cell_id",
        annotation_cell_type: "analysis_cell_type",
        annotation_lineage: "analysis_lineage",
        annotation_eligibility: (
            "primary_analysis_eligible"
        ),
    }
)

annotation = annotation[
    [
        "cell_id",
        "analysis_cell_type",
        "analysis_lineage",
        "primary_analysis_eligible",
    ]
].copy()

for column in [
    "cell_id",
    "analysis_cell_type",
    "analysis_lineage",
]:
    annotation[column] = clean_string(
        annotation[column]
    )

annotation[
    "primary_analysis_eligible"
] = convert_to_boolean(
    annotation["primary_analysis_eligible"]
)

if annotation["cell_id"].duplicated().any():
    raise ValueError(
        "Annotation map contains duplicate cell IDs."
    )

obs = obs.merge(
    annotation,
    on="cell_id",
    how="left",
    validate="one_to_one",
)

if obs[
    "primary_analysis_eligible"
].isna().any():
    raise ValueError(
        "Some H5AD cells did not match the "
        "annotation map."
    )


# ---------------------------------------------------------------------
# Reapply the locked primary-analysis filters
# ---------------------------------------------------------------------

obs["valid_donor"] = (
    obs["donor_id"].notna()
    & ~obs["donor_id"].str.lower().isin(
        {
            "unknown",
            "not applicable",
            "pooled",
        }
    )
)

obs["included_in_pseudobulk"] = (
    obs["primary_analysis_eligible"]
    & obs["assay"].isin(ELIGIBLE_ASSAYS)
    & (
        obs["region_class"]
        == ELIGIBLE_REGION_CLASS
    )
    & obs["valid_donor"]
    & obs["analysis_cell_type"].notna()
    & obs["analysis_lineage"].notna()
)

eligible_obs = obs.loc[
    obs["included_in_pseudobulk"]
].copy()

eligible_obs["donor_key"] = (
    DATASET_ID
    + "::"
    + eligible_obs["donor_id"].astype(str)
)

if len(eligible_obs) != EXPECTED_INCLUDED_CELLS:
    raise ValueError(
        f"Expected {EXPECTED_INCLUDED_CELLS:,} included "
        f"cells but found {len(eligible_obs):,}."
    )

if (
    eligible_obs["donor_key"].nunique()
    != EXPECTED_DONORS
):
    raise ValueError(
        f"Expected {EXPECTED_DONORS} donors but found "
        f"{eligible_obs['donor_key'].nunique()}."
    )

if (
    eligible_obs["analysis_cell_type"].nunique()
    != EXPECTED_CELL_TYPES
):
    raise ValueError(
        f"Expected {EXPECTED_CELL_TYPES} cell types but "
        f"found "
        f"{eligible_obs['analysis_cell_type'].nunique()}."
    )


# ---------------------------------------------------------------------
# Assign every included cell to a pseudobulk group
# ---------------------------------------------------------------------

print("Assigning cells to donor-level pseudobulk groups...")

group_lookup = donor_design[
    group_key_columns
    + [
        "group_index",
        "pseudobulk_id",
    ]
].copy()

eligible_obs = eligible_obs.merge(
    group_lookup,
    on=group_key_columns,
    how="left",
    validate="many_to_one",
)

if eligible_obs["group_index"].isna().any():
    unmatched_count = int(
        eligible_obs["group_index"].isna().sum()
    )

    raise ValueError(
        f"{unmatched_count:,} included cells did not "
        "match a donor-level pseudobulk group."
    )

eligible_obs["group_index"] = (
    eligible_obs["group_index"].astype(np.int32)
)

cell_group_codes = np.full(
    number_cells,
    -1,
    dtype=np.int32,
)

cell_group_codes[
    eligible_obs["_row_index"].to_numpy(
        dtype=np.int64
    )
] = eligible_obs["group_index"].to_numpy(
    dtype=np.int32
)

observed_group_cell_counts = np.bincount(
    cell_group_codes[
        cell_group_codes >= 0
    ],
    minlength=len(donor_design),
)

expected_group_cell_counts = (
    donor_design["n_cells"].to_numpy(
        dtype=np.int64
    )
)

if not np.array_equal(
    observed_group_cell_counts,
    expected_group_cell_counts,
):
    mismatch_count = int(
        np.sum(
            observed_group_cell_counts
            != expected_group_cell_counts
        )
    )

    raise ValueError(
        f"{mismatch_count:,} pseudobulk groups have "
        "cell counts that disagree with the locked "
        "donor design."
    )

print(
    f"Assigned {len(eligible_obs):,} cells to "
    f"{len(donor_design):,} pseudobulk groups."
)


# ---------------------------------------------------------------------
# Aggregate raw counts in memory-safe chunks
# ---------------------------------------------------------------------

print()
print("Beginning raw-count aggregation.")
print(f"Chunk size: {CHUNK_SIZE:,} cells")
print(
    "This is the longest part of the script and may "
    "take several minutes."
)

raw_matrix = adata.raw.X

pseudobulk_counts = sparse.csr_matrix(
    (
        len(donor_design),
        number_genes,
    ),
    dtype=np.int64,
)

input_raw_count_total = 0
included_cells_processed = 0

number_chunks = int(
    np.ceil(number_cells / CHUNK_SIZE)
)

for chunk_number, start in enumerate(
    range(0, number_cells, CHUNK_SIZE),
    start=1,
):
    end = min(
        start + CHUNK_SIZE,
        number_cells,
    )

    chunk_group_codes = cell_group_codes[
        start:end
    ]

    included_positions = np.flatnonzero(
        chunk_group_codes >= 0
    )

    if included_positions.size > 0:
        expression_chunk = raw_matrix[
            start:end,
            :,
        ]

        if hasattr(expression_chunk, "to_memory"):
            expression_chunk = (
                expression_chunk.to_memory()
            )

        if not sparse.issparse(expression_chunk):
            expression_chunk = sparse.csr_matrix(
                expression_chunk
            )
        else:
            expression_chunk = (
                expression_chunk.tocsr()
            )

        expression_chunk = expression_chunk[
            included_positions,
            :,
        ]

        if expression_chunk.data.size > 0:
            if not np.isfinite(
                expression_chunk.data
            ).all():
                raise ValueError(
                    "Nonfinite raw counts were detected."
                )

            if (
                expression_chunk.data < 0
            ).any():
                raise ValueError(
                    "Negative raw counts were detected."
                )

            integer_difference = np.abs(
                expression_chunk.data
                - np.round(expression_chunk.data)
            )

            if (
                integer_difference > 1e-8
            ).any():
                raise ValueError(
                    "Fractional values were detected "
                    "in adata.raw.X."
                )

        expression_chunk = (
            expression_chunk.astype(
                np.int64
            )
        )

        group_codes_for_chunk = (
            chunk_group_codes[
                included_positions
            ]
        )

        membership_matrix = sparse.csr_matrix(
            (
                np.ones(
                    included_positions.size,
                    dtype=np.int8,
                ),
                (
                    group_codes_for_chunk,
                    np.arange(
                        included_positions.size,
                        dtype=np.int64,
                    ),
                ),
            ),
            shape=(
                len(donor_design),
                included_positions.size,
            ),
        )

        aggregated_chunk = (
            membership_matrix
            @ expression_chunk
        )

        pseudobulk_counts = (
            pseudobulk_counts
            + aggregated_chunk
        )

        input_raw_count_total += int(
            expression_chunk.sum()
        )

        included_cells_processed += int(
            included_positions.size
        )

    if (
        chunk_number == 1
        or chunk_number % 10 == 0
        or chunk_number == number_chunks
    ):
        print(
            f"Processed chunk {chunk_number:,} "
            f"of {number_chunks:,} "
            f"(cells {start:,}–{end - 1:,})."
        )

pseudobulk_counts.sum_duplicates()
pseudobulk_counts.eliminate_zeros()
pseudobulk_counts.sort_indices()

if included_cells_processed != EXPECTED_INCLUDED_CELLS:
    raise ValueError(
        "The number of processed cells does not match "
        "the expected included-cell count."
    )

aggregated_count_total = int(
    pseudobulk_counts.sum()
)

if aggregated_count_total != input_raw_count_total:
    raise ValueError(
        "Raw counts were not conserved during "
        "pseudobulk aggregation."
    )


# ---------------------------------------------------------------------
# Add expression-level QC metrics
# ---------------------------------------------------------------------

print("Calculating pseudobulk quality-control metrics...")

pseudobulk_total_counts = np.asarray(
    pseudobulk_counts.sum(axis=1)
).ravel().astype(np.int64)

pseudobulk_detected_genes = np.asarray(
    pseudobulk_counts.getnnz(axis=1)
).ravel().astype(np.int64)

donor_design["total_raw_counts"] = (
    pseudobulk_total_counts
)

donor_design["detected_genes"] = (
    pseudobulk_detected_genes
)

donor_design["mean_counts_per_cell"] = (
    donor_design["total_raw_counts"]
    / donor_design["n_cells"]
)

if (
    donor_design["total_raw_counts"] <= 0
).any():
    raise ValueError(
        "At least one pseudobulk sample has no counts."
    )

if (
    donor_design["detected_genes"] <= 0
).any():
    raise ValueError(
        "At least one pseudobulk sample has no "
        "detected genes."
    )


# ---------------------------------------------------------------------
# Construct and write the pseudobulk AnnData object
# ---------------------------------------------------------------------

print("Constructing pseudobulk AnnData object...")

raw_var = adata.raw.var.copy()
raw_var.index = raw_var.index.astype(str)

if raw_var.index.duplicated().any():
    raise ValueError(
        "Raw gene identifiers are not unique."
    )

adata.file.close()

metadata_for_csv = donor_design.copy()
metadata_for_csv.to_csv(
    METADATA_OUTPUT,
    index=False,
)

pseudobulk_obs = donor_design.copy()

pseudobulk_obs = pseudobulk_obs.drop(
    columns=["group_index"]
)

pseudobulk_obs.index = (
    pseudobulk_obs["pseudobulk_id"]
    .astype(str)
)

pseudobulk_obs.index.name = "pseudobulk_id"

pseudobulk_obs = pseudobulk_obs.drop(
    columns=["pseudobulk_id"]
)

# Convert nullable-string columns to ordinary strings for H5AD writing.
for column in pseudobulk_obs.columns:
    if isinstance(
        pseudobulk_obs[column].dtype,
        pd.StringDtype,
    ):
        pseudobulk_obs[column] = (
            pseudobulk_obs[column]
            .fillna("not_available")
            .astype(str)
        )

pseudobulk_adata = ad.AnnData(
    X=pseudobulk_counts,
    obs=pseudobulk_obs,
    var=raw_var,
)

pseudobulk_adata.uns[
    "source_dataset_id"
] = DATASET_ID

pseudobulk_adata.uns[
    "source_expression_matrix"
] = "adata.raw.X"

pseudobulk_adata.uns[
    "aggregation_unit"
] = "donor_by_analysis_cell_type"

pseudobulk_adata.uns[
    "chunk_size_cells"
] = CHUNK_SIZE

pseudobulk_adata.uns[
    "eligible_assays"
] = sorted(ELIGIBLE_ASSAYS)

pseudobulk_adata.uns[
    "eligible_region_class"
] = ELIGIBLE_REGION_CLASS

pseudobulk_adata.uns[
    "minimum_cells_primary_threshold"
] = 20

pseudobulk_adata.uns[
    "counts_are_raw_integers"
] = True

if PARTIAL_OUTPUT.exists():
    PARTIAL_OUTPUT.unlink()

print("Writing compressed pseudobulk H5AD...")
print("Do not close VS Code while this file is being written.")

pseudobulk_adata.write_h5ad(
    PARTIAL_OUTPUT,
    compression="gzip",
)

PARTIAL_OUTPUT.replace(
    PSEUDOBULK_OUTPUT
)


# ---------------------------------------------------------------------
# Reopen and verify the saved file
# ---------------------------------------------------------------------

print("Verifying the saved pseudobulk H5AD...")

saved = ad.read_h5ad(
    PSEUDOBULK_OUTPUT,
    backed="r",
)

saved_shape = saved.shape
saved_dtype = str(saved.X.dtype)

if saved_shape != (
    len(donor_design),
    number_genes,
):
    raise ValueError(
        "Saved pseudobulk H5AD has an unexpected shape."
    )

saved.file.close()

output_size_bytes = (
    PSEUDOBULK_OUTPUT.stat().st_size
)

output_sha256 = sha256_file(
    PSEUDOBULK_OUTPUT
)


# ---------------------------------------------------------------------
# Write validation record
# ---------------------------------------------------------------------

tier_counts = (
    donor_design["analysis_tier"]
    .value_counts()
    .sort_index()
)

validation_lines = [
    "CELLxGENE PSEUDOBULK COUNT BUILD VALIDATION",
    "===========================================",
    "",
    f"Source dataset ID: {DATASET_ID}",
    f"Source H5AD: {H5AD_INPUT}",
    "Source expression matrix: adata.raw.X",
    f"Source cells: {number_cells:,}",
    f"Source genes: {number_genes:,}",
    "",
    "LOCKED FILTERS",
    f"Eligible assays: {sorted(ELIGIBLE_ASSAYS)}",
    f"Eligible region: {ELIGIBLE_REGION_CLASS}",
    "Primary author-annotation eligibility required: Yes",
    "Valid donor identifier required: Yes",
    "",
    "AGGREGATION",
    f"Chunk size: {CHUNK_SIZE:,}",
    f"Included cells processed: {included_cells_processed:,}",
    f"Donors: {eligible_obs['donor_key'].nunique():,}",
    (
        "Analysis cell types: "
        f"{eligible_obs['analysis_cell_type'].nunique():,}"
    ),
    f"Pseudobulk samples: {len(donor_design):,}",
    f"Genes: {number_genes:,}",
    "",
    "COUNT VALIDATION",
    f"Input raw-count total: {input_raw_count_total:,}",
    f"Aggregated raw-count total: {aggregated_count_total:,}",
    (
        "Counts conserved: "
        f"{input_raw_count_total == aggregated_count_total}"
    ),
    f"Output matrix dtype: {saved_dtype}",
    (
        "Minimum pseudobulk library size: "
        f"{pseudobulk_total_counts.min():,}"
    ),
    (
        "Median pseudobulk library size: "
        f"{int(np.median(pseudobulk_total_counts)):,}"
    ),
    (
        "Maximum pseudobulk library size: "
        f"{pseudobulk_total_counts.max():,}"
    ),
    (
        "Minimum detected genes: "
        f"{pseudobulk_detected_genes.min():,}"
    ),
    (
        "Median detected genes: "
        f"{int(np.median(pseudobulk_detected_genes)):,}"
    ),
    (
        "Maximum detected genes: "
        f"{pseudobulk_detected_genes.max():,}"
    ),
    "",
    "ANALYSIS-TIER PSEUDOBULK ROWS",
]

for tier_name, tier_count in tier_counts.items():
    validation_lines.append(
        f"{tier_name}: {tier_count:,}"
    )

validation_lines.extend(
    [
        "",
        "OUTPUT",
        f"H5AD path: {PSEUDOBULK_OUTPUT}",
        f"H5AD shape: {saved_shape}",
        f"H5AD size in bytes: {output_size_bytes:,}",
        f"H5AD SHA-256: {output_sha256}",
        f"Metadata table: {METADATA_OUTPUT}",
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
print("Pseudobulk raw-count aggregation completed.")
print(f"Included cells: {included_cells_processed:,}")
print(f"Pseudobulk samples: {len(donor_design):,}")
print(f"Genes: {number_genes:,}")
print(f"Counts conserved: True")
print(f"Output size: {output_size_bytes:,} bytes")
print()
print("Pseudobulk H5AD:")
print(PSEUDOBULK_OUTPUT)
print()
print("Validation report:")
print(VALIDATION_OUTPUT)
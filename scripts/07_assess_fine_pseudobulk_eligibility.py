"""
Assess fine-cell-type pseudobulk eligibility for the CELLxGENE
developmental brain reference dataset.

This script:
1. Loads CELLxGENE cell metadata.
2. Adds the detailed author-provided cell-type annotations.
3. Applies the previously established assay and brain-region filters.
4. Counts cells for each donor and cell type.
5. Determines which cell types have enough biological replicates for
   exploratory and preferred pseudobulk comparisons.

Major Step 4: Fine-cell-type pseudobulk study design
"""

from pathlib import Path

import anndata as ad
import pandas as pd


# ---------------------------------------------------------------------
# Project paths and constants
# ---------------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[1]

H5AD_PATH = (
    PROJECT_DIR
    / "data/raw/cellxgene/"
    / "1a38e762-2465-418f-b81c-6a4bce261c34.h5ad"
)

ANNOTATION_PATH = (
    PROJECT_DIR
    / "data/processed/cellxgene_author_annotation_map.csv.gz"
)

PREVIOUS_DESIGN_PATH = (
    PROJECT_DIR
    / "results/tables/cellxgene_pseudobulk_design.csv"
)

TABLE_DIR = PROJECT_DIR / "results/tables"
METADATA_DIR = PROJECT_DIR / "data/metadata"

DATASET_ID = "1a38e762-2465-418f-b81c-6a4bce261c34"

ELIGIBLE_ASSAYS = {"10x 3' v2", "10x 3' v3"}
ELIGIBLE_REGION_CLASS = "Cortical region"

DEVELOPMENTAL_GROUP_ORDER = [
    "Prenatal",
    "Neonatal and infancy",
    "Early childhood",
    "Middle childhood",
    "Adolescence",
    "Young adulthood",
    "Adult",
]


# ---------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------

def find_column(dataframe, possible_names, description):
    """Find a column using a list of possible names."""

    lower_to_original = {
        str(column).lower(): column for column in dataframe.columns
    }

    for name in possible_names:
        if name in dataframe.columns:
            return name

        if name.lower() in lower_to_original:
            return lower_to_original[name.lower()]

    raise KeyError(
        f"Could not find the {description} column.\n"
        f"Names checked: {possible_names}\n"
        f"Available columns: {list(dataframe.columns)}"
    )


def clean_string(series):
    """Convert a pandas Series to clean nullable strings."""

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

    return cleaned.mask(cleaned.isin(missing_values), pd.NA)


def convert_to_boolean(series):
    """Convert common text and numeric representations to Boolean."""

    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)

    normalized = series.astype("string").str.strip().str.lower()

    true_values = {"true", "1", "yes", "y", "eligible"}
    false_values = {"false", "0", "no", "n", "ineligible"}

    converted = normalized.map(
        lambda value: (
            True
            if value in true_values
            else False
            if value in false_values
            else pd.NA
        )
    )

    if converted.isna().any():
        unknown = sorted(normalized[converted.isna()].dropna().unique())
        raise ValueError(
            "The eligibility column contains unrecognized values: "
            f"{unknown}"
        )

    return converted.astype(bool)


def build_unique_lookup(dataframe, key_column, value_column):
    """Build and validate a one-to-one metadata lookup table."""

    lookup = (
        dataframe[[key_column, value_column]]
        .dropna()
        .drop_duplicates()
    )

    conflicts = (
        lookup.groupby(key_column, observed=True)[value_column]
        .nunique()
    )

    conflicts = conflicts[conflicts > 1]

    if not conflicts.empty:
        raise ValueError(
            f"{len(conflicts):,} values in '{key_column}' map to more "
            f"than one '{value_column}'."
        )

    return lookup.drop_duplicates(subset=[key_column])


def create_stage_eligibility(
    donor_design,
    grouping_columns,
):
    """Summarize donor eligibility by developmental group."""

    summary = (
        donor_design
        .groupby(
            grouping_columns + ["developmental_group"],
            observed=True,
            dropna=False,
        )
        .agg(
            total_cells=("n_cells", "sum"),
            total_donors=("donor_key", "nunique"),
            median_cells_per_donor=("n_cells", "median"),
            minimum_cells_per_donor=("n_cells", "min"),
            maximum_cells_per_donor=("n_cells", "max"),
            donors_with_20_cells=(
                "eligible_min_20_cells",
                "sum",
            ),
            donors_with_50_cells=(
                "eligible_min_50_cells",
                "sum",
            ),
            donors_with_100_cells=(
                "eligible_min_100_cells",
                "sum",
            ),
        )
        .reset_index()
    )

    integer_columns = [
        "total_cells",
        "total_donors",
        "minimum_cells_per_donor",
        "maximum_cells_per_donor",
        "donors_with_20_cells",
        "donors_with_50_cells",
        "donors_with_100_cells",
    ]

    for column in integer_columns:
        summary[column] = summary[column].astype(int)

    summary["eligible_exploratory_min3_donors_20_cells"] = (
        summary["donors_with_20_cells"] >= 3
    )

    summary["eligible_preferred_min5_donors_20_cells"] = (
        summary["donors_with_20_cells"] >= 5
    )

    summary["eligible_sensitivity_min3_donors_50_cells"] = (
        summary["donors_with_50_cells"] >= 3
    )

    summary["eligible_sensitivity_min3_donors_100_cells"] = (
        summary["donors_with_100_cells"] >= 3
    )

    return summary


# ---------------------------------------------------------------------
# Validate inputs and create output folders
# ---------------------------------------------------------------------

for required_path in [
    H5AD_PATH,
    ANNOTATION_PATH,
    PREVIOUS_DESIGN_PATH,
]:
    if not required_path.exists():
        raise FileNotFoundError(
            f"Required input file was not found:\n{required_path}"
        )

TABLE_DIR.mkdir(parents=True, exist_ok=True)
METADATA_DIR.mkdir(parents=True, exist_ok=True)

print("All required input files were found.")


# ---------------------------------------------------------------------
# Load the existing broad-cell-type design
# ---------------------------------------------------------------------

print("Loading the previous pseudobulk design...")

previous_design = pd.read_csv(
    PREVIOUS_DESIGN_PATH,
    low_memory=False,
)

required_previous_columns = [
    "development_stage",
    "developmental_group",
    "tissue",
    "region_class",
]

missing_previous_columns = [
    column
    for column in required_previous_columns
    if column not in previous_design.columns
]

if missing_previous_columns:
    raise KeyError(
        "The previous design table is missing these columns: "
        f"{missing_previous_columns}"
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
# Load CELLxGENE observation metadata
# ---------------------------------------------------------------------

print("Loading CELLxGENE observation metadata...")

adata = ad.read_h5ad(H5AD_PATH, backed="r")

obs = adata.obs.copy()
obs.insert(0, "cell_id", obs.index.astype(str))
obs = obs.reset_index(drop=True)

number_h5ad_cells = adata.n_obs
number_h5ad_genes = adata.n_vars

adata.file.close()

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

for column in obs.columns:
    obs[column] = clean_string(obs[column])

if obs["cell_id"].duplicated().any():
    raise ValueError("CELLxGENE cell identifiers are not unique.")


# ---------------------------------------------------------------------
# Add developmental-group and brain-region classifications
# ---------------------------------------------------------------------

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

unmapped_stages = sorted(
    obs.loc[
        obs["developmental_group"].isna(),
        "development_stage",
    ]
    .dropna()
    .unique()
)

unmapped_tissues = sorted(
    obs.loc[
        obs["region_class"].isna(),
        "tissue",
    ]
    .dropna()
    .unique()
)

if unmapped_stages:
    raise ValueError(
        "Some developmental stages could not be classified: "
        f"{unmapped_stages}"
    )

if unmapped_tissues:
    raise ValueError(
        "Some tissues could not be classified: "
        f"{unmapped_tissues}"
    )


# ---------------------------------------------------------------------
# Load and merge the detailed author annotation map
# ---------------------------------------------------------------------

print("Loading the detailed author cell-type annotations...")

annotation = pd.read_csv(
    ANNOTATION_PATH,
    compression="gzip",
    low_memory=False,
)

annotation_cell_id_column = find_column(
    annotation,
    ["cell_id", "obs_id", "barcode"],
    "annotation cell identifier",
)

analysis_cell_type_column = find_column(
    annotation,
    [
        "analysis_cell_type",
        "author_analysis_cell_type",
        "fine_cell_type",
    ],
    "analysis cell type",
)

analysis_lineage_column = find_column(
    annotation,
    [
        "analysis_lineage",
        "cell_lineage",
        "lineage",
    ],
    "analysis lineage",
)

primary_eligibility_column = find_column(
    annotation,
    [
        "primary_analysis_eligible",
        "primary_analysis_candidate",
        "analysis_eligible",
    ],
    "primary-analysis eligibility",
)

annotation = annotation.rename(
    columns={
        annotation_cell_id_column: "cell_id",
        analysis_cell_type_column: "analysis_cell_type",
        analysis_lineage_column: "analysis_lineage",
        primary_eligibility_column: "primary_analysis_eligible",
    }
)

annotation["cell_id"] = clean_string(annotation["cell_id"])
annotation["analysis_cell_type"] = clean_string(
    annotation["analysis_cell_type"]
)
annotation["analysis_lineage"] = clean_string(
    annotation["analysis_lineage"]
)
annotation["primary_analysis_eligible"] = convert_to_boolean(
    annotation["primary_analysis_eligible"]
)

annotation_columns = [
    "cell_id",
    "analysis_cell_type",
    "analysis_lineage",
    "primary_analysis_eligible",
]

if "annotation_level" in annotation.columns:
    annotation_columns.append("annotation_level")

if "annotation_review_flag" in annotation.columns:
    annotation_columns.append("annotation_review_flag")

annotation = annotation[annotation_columns].copy()

if annotation["cell_id"].duplicated().any():
    duplicate_count = int(annotation["cell_id"].duplicated().sum())
    raise ValueError(
        f"The annotation map contains {duplicate_count:,} duplicate "
        "cell identifiers."
    )

obs = obs.merge(
    annotation,
    on="cell_id",
    how="left",
    validate="one_to_one",
)

matched_annotations = int(
    obs["primary_analysis_eligible"].notna().sum()
)

if matched_annotations != len(obs):
    raise ValueError(
        f"Only {matched_annotations:,} of {len(obs):,} CELLxGENE cells "
        "matched the annotation map."
    )


# ---------------------------------------------------------------------
# Apply primary-analysis filters
# ---------------------------------------------------------------------

obs["eligible_assay"] = obs["assay"].isin(ELIGIBLE_ASSAYS)

obs["eligible_region"] = (
    obs["region_class"] == ELIGIBLE_REGION_CLASS
)

obs["valid_donor"] = (
    obs["donor_id"].notna()
    & ~obs["donor_id"].str.lower().isin(
        {"unknown", "not applicable", "pooled"}
    )
)

obs["included_in_fine_pseudobulk"] = (
    obs["primary_analysis_eligible"]
    & obs["eligible_assay"]
    & obs["eligible_region"]
    & obs["valid_donor"]
    & obs["analysis_cell_type"].notna()
    & obs["analysis_lineage"].notna()
    & obs["developmental_group"].notna()
)

eligible_obs = obs.loc[
    obs["included_in_fine_pseudobulk"]
].copy()

eligible_obs["donor_key"] = (
    DATASET_ID + "::" + eligible_obs["donor_id"].astype(str)
)

eligible_obs["developmental_group"] = pd.Categorical(
    eligible_obs["developmental_group"],
    categories=DEVELOPMENTAL_GROUP_ORDER,
    ordered=True,
)


# ---------------------------------------------------------------------
# Check whether donor-level metadata are internally consistent
# ---------------------------------------------------------------------

donor_consistency = (
    eligible_obs
    .groupby("donor_key", observed=True)
    .agg(
        developmental_groups=(
            "developmental_group",
            lambda values: values.nunique(dropna=True),
        ),
        development_stages=(
            "development_stage",
            lambda values: values.nunique(dropna=True),
        ),
        sexes=(
            "sex",
            lambda values: values.nunique(dropna=True),
        ),
    )
)

inconsistent_group_donors = int(
    (donor_consistency["developmental_groups"] > 1).sum()
)

inconsistent_stage_donors = int(
    (donor_consistency["development_stages"] > 1).sum()
)

inconsistent_sex_donors = int(
    (donor_consistency["sexes"] > 1).sum()
)

if inconsistent_group_donors > 0:
    raise ValueError(
        f"{inconsistent_group_donors} donors were assigned to multiple "
        "developmental groups."
    )

if inconsistent_sex_donors > 0:
    raise ValueError(
        f"{inconsistent_sex_donors} donors had multiple sex values."
    )


# ---------------------------------------------------------------------
# Create sample/tissue-level cell counts
# ---------------------------------------------------------------------

print("Creating sample/tissue-level cell counts...")

sample_grouping_columns = [
    "donor_key",
    "donor_id",
    "developmental_group",
    "development_stage",
    "sex",
    "assay",
    "tissue",
    "region_class",
    "analysis_lineage",
    "analysis_cell_type",
]

sample_design = (
    eligible_obs
    .groupby(
        sample_grouping_columns,
        observed=True,
        dropna=False,
    )
    .size()
    .reset_index(name="n_cells")
)

sample_design["n_cells"] = sample_design["n_cells"].astype(int)

sample_design["eligible_min_20_cells"] = (
    sample_design["n_cells"] >= 20
)

sample_design["eligible_min_50_cells"] = (
    sample_design["n_cells"] >= 50
)

sample_design["eligible_min_100_cells"] = (
    sample_design["n_cells"] >= 100
)


# ---------------------------------------------------------------------
# Aggregate tissues to create independent donor-level pseudobulks
# ---------------------------------------------------------------------

print("Creating donor-level pseudobulk counts...")

donor_grouping_columns = [
    "donor_key",
    "donor_id",
    "developmental_group",
    "sex",
    "analysis_lineage",
    "analysis_cell_type",
]

donor_design = (
    sample_design
    .groupby(
        donor_grouping_columns,
        observed=True,
        dropna=False,
    )
    .agg(
        n_cells=("n_cells", "sum"),
        n_sample_units=("tissue", "size"),
        n_tissues=("tissue", "nunique"),
        tissues=(
            "tissue",
            lambda values: "; ".join(
                sorted(set(values.dropna().astype(str)))
            ),
        ),
        assays=(
            "assay",
            lambda values: "; ".join(
                sorted(set(values.dropna().astype(str)))
            ),
        ),
        development_stages=(
            "development_stage",
            lambda values: "; ".join(
                sorted(set(values.dropna().astype(str)))
            ),
        ),
    )
    .reset_index()
)

donor_design["n_cells"] = donor_design["n_cells"].astype(int)
donor_design["n_sample_units"] = donor_design[
    "n_sample_units"
].astype(int)
donor_design["n_tissues"] = donor_design["n_tissues"].astype(int)

donor_design["eligible_min_20_cells"] = (
    donor_design["n_cells"] >= 20
)

donor_design["eligible_min_50_cells"] = (
    donor_design["n_cells"] >= 50
)

donor_design["eligible_min_100_cells"] = (
    donor_design["n_cells"] >= 100
)


# ---------------------------------------------------------------------
# Assess developmental-stage eligibility
# ---------------------------------------------------------------------

print("Assessing cell-type and lineage eligibility...")

celltype_stage_eligibility = create_stage_eligibility(
    donor_design,
    ["analysis_lineage", "analysis_cell_type"],
)

lineage_donor_design = (
    donor_design
    .groupby(
        [
            "donor_key",
            "donor_id",
            "developmental_group",
            "sex",
            "analysis_lineage",
        ],
        observed=True,
        dropna=False,
    )
    .agg(
        n_cells=("n_cells", "sum"),
    )
    .reset_index()
)

lineage_donor_design["eligible_min_20_cells"] = (
    lineage_donor_design["n_cells"] >= 20
)

lineage_donor_design["eligible_min_50_cells"] = (
    lineage_donor_design["n_cells"] >= 50
)

lineage_donor_design["eligible_min_100_cells"] = (
    lineage_donor_design["n_cells"] >= 100
)

lineage_stage_eligibility = create_stage_eligibility(
    lineage_donor_design,
    ["analysis_lineage"],
)


# ---------------------------------------------------------------------
# Determine eligibility for temporal comparisons
# ---------------------------------------------------------------------

temporal_eligibility = (
    celltype_stage_eligibility
    .groupby(
        ["analysis_lineage", "analysis_cell_type"],
        observed=True,
        dropna=False,
    )
    .agg(
        developmental_groups_observed=(
            "developmental_group",
            "nunique",
        ),
        groups_with_min3_donors_20_cells=(
            "eligible_exploratory_min3_donors_20_cells",
            "sum",
        ),
        groups_with_min5_donors_20_cells=(
            "eligible_preferred_min5_donors_20_cells",
            "sum",
        ),
        groups_with_min3_donors_50_cells=(
            "eligible_sensitivity_min3_donors_50_cells",
            "sum",
        ),
        groups_with_min3_donors_100_cells=(
            "eligible_sensitivity_min3_donors_100_cells",
            "sum",
        ),
        total_cells=("total_cells", "sum"),
    )
    .reset_index()
)

temporal_integer_columns = [
    "developmental_groups_observed",
    "groups_with_min3_donors_20_cells",
    "groups_with_min5_donors_20_cells",
    "groups_with_min3_donors_50_cells",
    "groups_with_min3_donors_100_cells",
    "total_cells",
]

for column in temporal_integer_columns:
    temporal_eligibility[column] = (
        temporal_eligibility[column].astype(int)
    )

temporal_eligibility["pairwise_temporal_eligible"] = (
    temporal_eligibility["groups_with_min3_donors_20_cells"] >= 2
)

temporal_eligibility["multistage_temporal_eligible"] = (
    temporal_eligibility["groups_with_min3_donors_20_cells"] >= 3
)

temporal_eligibility["preferred_pairwise_eligible"] = (
    temporal_eligibility["groups_with_min5_donors_20_cells"] >= 2
)


# ---------------------------------------------------------------------
# Sort and save output tables
# ---------------------------------------------------------------------

sample_design = sample_design.sort_values(
    [
        "developmental_group",
        "analysis_lineage",
        "analysis_cell_type",
        "donor_key",
    ]
)

donor_design = donor_design.sort_values(
    [
        "developmental_group",
        "analysis_lineage",
        "analysis_cell_type",
        "donor_key",
    ]
)

celltype_stage_eligibility = celltype_stage_eligibility.sort_values(
    [
        "developmental_group",
        "analysis_lineage",
        "analysis_cell_type",
    ]
)

lineage_stage_eligibility = lineage_stage_eligibility.sort_values(
    [
        "developmental_group",
        "analysis_lineage",
    ]
)

temporal_eligibility = temporal_eligibility.sort_values(
    [
        "pairwise_temporal_eligible",
        "multistage_temporal_eligible",
        "total_cells",
    ],
    ascending=[False, False, False],
)

sample_output = (
    TABLE_DIR
    / "cellxgene_fine_pseudobulk_sample_design.csv"
)

donor_output = (
    TABLE_DIR
    / "cellxgene_fine_pseudobulk_donor_design.csv"
)

celltype_stage_output = (
    TABLE_DIR
    / "cellxgene_fine_celltype_stage_eligibility.csv"
)

lineage_stage_output = (
    TABLE_DIR
    / "cellxgene_lineage_stage_eligibility.csv"
)

temporal_output = (
    TABLE_DIR
    / "cellxgene_fine_celltype_temporal_eligibility.csv"
)

sample_design.to_csv(sample_output, index=False)
donor_design.to_csv(donor_output, index=False)
celltype_stage_eligibility.to_csv(
    celltype_stage_output,
    index=False,
)
lineage_stage_eligibility.to_csv(
    lineage_stage_output,
    index=False,
)
temporal_eligibility.to_csv(
    temporal_output,
    index=False,
)


# ---------------------------------------------------------------------
# Write a reproducible validation record
# ---------------------------------------------------------------------

number_included_cells = len(eligible_obs)
number_included_donors = eligible_obs["donor_key"].nunique()
number_cell_types = eligible_obs["analysis_cell_type"].nunique()
number_lineages = eligible_obs["analysis_lineage"].nunique()

pairwise_eligible_count = int(
    temporal_eligibility["pairwise_temporal_eligible"].sum()
)

multistage_eligible_count = int(
    temporal_eligibility["multistage_temporal_eligible"].sum()
)

preferred_pairwise_count = int(
    temporal_eligibility["preferred_pairwise_eligible"].sum()
)

validation_lines = [
    "CELLxGENE FINE-CELL-TYPE PSEUDOBULK VALIDATION",
    "================================================",
    "",
    f"Dataset ID: {DATASET_ID}",
    f"H5AD cells: {number_h5ad_cells:,}",
    f"H5AD genes: {number_h5ad_genes:,}",
    f"Annotation matches: {matched_annotations:,}",
    "",
    "PRIMARY ANALYSIS FILTERS",
    f"Eligible assays: {sorted(ELIGIBLE_ASSAYS)}",
    f"Eligible region class: {ELIGIBLE_REGION_CLASS}",
    "Detailed or approved broad annotation required: Yes",
    "Valid donor identifier required: Yes",
    "",
    "FINE PSEUDOBULK DESIGN",
    f"Included cells: {number_included_cells:,}",
    f"Included donors: {number_included_donors:,}",
    f"Analysis lineages: {number_lineages:,}",
    f"Analysis cell types: {number_cell_types:,}",
    f"Sample/tissue-level rows: {len(sample_design):,}",
    f"Donor-level rows: {len(donor_design):,}",
    "",
    "ELIGIBILITY RULES",
    "Exploratory stage analysis: >=3 donors with >=20 cells",
    "Preferred stage analysis: >=5 donors with >=20 cells",
    "Sensitivity threshold 1: >=3 donors with >=50 cells",
    "Sensitivity threshold 2: >=3 donors with >=100 cells",
    "Pairwise temporal analysis: >=2 eligible developmental groups",
    "Multistage temporal analysis: >=3 eligible developmental groups",
    "",
    "TEMPORAL ELIGIBILITY RESULTS",
    f"Pairwise-eligible cell types: {pairwise_eligible_count:,}",
    f"Multistage-eligible cell types: {multistage_eligible_count:,}",
    f"Preferred pairwise-eligible cell types: {preferred_pairwise_count:,}",
    "",
    "DONOR METADATA VALIDATION",
    (
        "Donors assigned to multiple developmental groups: "
        f"{inconsistent_group_donors:,}"
    ),
    (
        "Donors assigned to multiple development stages: "
        f"{inconsistent_stage_donors:,}"
    ),
    f"Donors assigned multiple sex values: {inconsistent_sex_donors:,}",
    "",
    "UNMAPPED METADATA",
    f"Unmapped developmental stages: {unmapped_stages}",
    f"Unmapped tissues: {unmapped_tissues}",
    "",
    "OUTPUT FILES",
    str(sample_output),
    str(donor_output),
    str(celltype_stage_output),
    str(lineage_stage_output),
    str(temporal_output),
]

validation_output = (
    METADATA_DIR
    / "cellxgene_fine_pseudobulk_validation.txt"
)

validation_output.write_text(
    "\n".join(validation_lines) + "\n",
    encoding="utf-8",
)


# ---------------------------------------------------------------------
# Terminal summary
# ---------------------------------------------------------------------

print()
print("Fine-cell-type pseudobulk eligibility assessment completed.")
print(f"Included cells: {number_included_cells:,}")
print(f"Included donors: {number_included_donors:,}")
print(f"Analysis cell types: {number_cell_types:,}")
print(f"Pairwise-eligible cell types: {pairwise_eligible_count:,}")
print(f"Multistage-eligible cell types: {multistage_eligible_count:,}")
print()
print("Validation report:")
print(validation_output)
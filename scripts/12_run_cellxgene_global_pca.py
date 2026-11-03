#!/usr/bin/env python3

"""
Run global PCA on retained CELLxGENE donor-level pseudobulk samples.

This script:
1. Retains pseudobulk samples containing at least 20 cells.
2. Converts raw counts to log2 counts per million (log2-CPM).
3. Selects the 2,000 most variable sufficiently detected genes.
4. Performs principal component analysis (PCA).
5. Examines relationships between PCs and technical QC variables.
6. Creates report-ready PCA and diagnostic figures.

No samples are automatically removed by this script.
"""

from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse, stats
from sklearn.decomposition import PCA


# ---------------------------------------------------------------------
# 1. Project paths
# ---------------------------------------------------------------------

PROJECT_DIR = Path.home() / "projects" / "brain_spatial_capstone"

H5AD_PATH = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "cellxgene_fine_pseudobulk_raw_counts.h5ad"
)

MANIFEST_PATH = (
    PROJECT_DIR
    / "results"
    / "tables"
    / "cellxgene_pseudobulk_qc_manifest.csv"
)

TABLE_DIR = PROJECT_DIR / "results" / "tables"
FIGURE_DIR = PROJECT_DIR / "results" / "figures"
METADATA_DIR = PROJECT_DIR / "data" / "metadata"

TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
METADATA_DIR.mkdir(parents=True, exist_ok=True)

PCA_SCORES_PATH = (
    TABLE_DIR / "cellxgene_pseudobulk_global_pca_scores.csv"
)

PCA_LOADINGS_PATH = (
    TABLE_DIR / "cellxgene_pseudobulk_global_pca_gene_loadings.csv"
)

CORRELATION_PATH = (
    TABLE_DIR / "cellxgene_pseudobulk_global_pca_technical_correlations.csv"
)

FIGURE_PNG_PATH = (
    FIGURE_DIR / "cellxgene_pseudobulk_global_pca.png"
)

FIGURE_PDF_PATH = (
    FIGURE_DIR / "cellxgene_pseudobulk_global_pca.pdf"
)

VALIDATION_PATH = (
    METADATA_DIR / "cellxgene_pseudobulk_global_pca_validation.txt"
)


# ---------------------------------------------------------------------
# 2. Analysis settings
# ---------------------------------------------------------------------

MIN_CELL_THRESHOLD = 20
MIN_GENE_SAMPLE_FRACTION = 0.01
MIN_GENE_SAMPLE_COUNT = 10
N_HIGHLY_VARIABLE_GENES = 2000
N_COMPONENTS = 10
RANDOM_SEED = 42

DEVELOPMENTAL_ORDER = [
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

LINEAGE_COLORS = {
    "Excitatory_neuron": "#1f77b4",
    "Interneuron": "#d62728",
    "Glia": "#2ca02c",
    "Microglia": "#9467bd",
    "Vascular": "#ff7f0e",
}

STAGE_COLORS = {
    "Prenatal": "#440154",
    "Neonatal and infancy": "#414487",
    "Early childhood": "#2a788e",
    "Middle childhood": "#22a884",
    "Adolescence": "#7ad151",
    "Young adulthood": "#bddf26",
    "Adult": "#fde725",
}


# ---------------------------------------------------------------------
# 3. Helper functions
# ---------------------------------------------------------------------

def parse_boolean_column(series):
    """Convert a Boolean or text Boolean column to True/False values."""

    if pd.api.types.is_bool_dtype(series):
        return series.astype(bool)

    converted = (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map(
            {
                "true": True,
                "false": False,
                "1": True,
                "0": False,
                "yes": True,
                "no": False,
            }
        )
    )

    if converted.isna().any():
        invalid_values = series.loc[converted.isna()].unique()
        raise ValueError(
            "Could not interpret Boolean values: "
            + ", ".join(map(str, invalid_values))
        )

    return converted.astype(bool)


def display_label(value):
    """Convert underscore-separated labels into readable figure labels."""

    return str(value).replace("_", " ")


# ---------------------------------------------------------------------
# 4. Load raw pseudobulk counts and QC manifest
# ---------------------------------------------------------------------

print("Loading pseudobulk raw-count H5AD...")
adata = ad.read_h5ad(H5AD_PATH)

print("Loading pseudobulk QC manifest...")
metadata = pd.read_csv(MANIFEST_PATH, low_memory=False)

required_columns = [
    "pseudobulk_id",
    "developmental_group",
    "analysis_lineage",
    "analysis_cell_type",
    "analysis_tier",
    "n_cells",
    "total_raw_counts",
    "detected_genes",
    "mean_counts_per_cell",
    "eligible_min_20_cells",
]

missing_columns = [
    column for column in required_columns if column not in metadata.columns
]

if missing_columns:
    raise ValueError(
        "The QC manifest is missing required columns: "
        + ", ".join(missing_columns)
    )

if adata.n_obs != len(metadata):
    raise ValueError(
        f"H5AD contains {adata.n_obs:,} samples, but the manifest "
        f"contains {len(metadata):,} rows."
    )


# ---------------------------------------------------------------------
# 5. Confirm H5AD and manifest alignment
# ---------------------------------------------------------------------

adata_ids = adata.obs_names.astype(str).to_numpy()
metadata_ids = metadata["pseudobulk_id"].astype(str).to_numpy()

if not np.array_equal(adata_ids, metadata_ids):

    if set(adata_ids) != set(metadata_ids):
        raise ValueError(
            "The pseudobulk IDs in the H5AD and QC manifest do not match."
        )

    print("Reordering metadata to match the H5AD sample order...")

    metadata = (
        metadata.set_index("pseudobulk_id")
        .loc[adata_ids]
        .reset_index()
    )

metadata["eligible_min_20_cells"] = parse_boolean_column(
    metadata["eligible_min_20_cells"]
)

print("H5AD and QC manifest are aligned.")


# ---------------------------------------------------------------------
# 6. Retain samples with at least 20 contributing cells
# ---------------------------------------------------------------------

retained_mask = metadata["eligible_min_20_cells"].to_numpy()

metadata_retained = (
    metadata.loc[retained_mask]
    .copy()
    .reset_index(drop=True)
)

counts = adata.X[retained_mask, :]

if sparse.issparse(counts):
    counts = counts.tocsr()
else:
    counts = sparse.csr_matrix(counts)

number_retained = counts.shape[0]
number_genes = counts.shape[1]

if number_retained != 1440:
    raise ValueError(
        f"Expected 1,440 retained samples, but found {number_retained:,}."
    )

if counts.data.size == 0:
    raise ValueError("The retained raw-count matrix is empty.")

if np.min(counts.data) < 0:
    raise ValueError("Negative values were found in the raw-count matrix.")

if not np.allclose(counts.data, np.round(counts.data)):
    raise ValueError("Non-integer values were found in the raw-count matrix.")

print(f"Retained samples: {number_retained:,}")
print(f"Genes in raw matrix: {number_genes:,}")


# ---------------------------------------------------------------------
# 7. Verify library sizes against the metadata
# ---------------------------------------------------------------------

calculated_library_sizes = np.asarray(
    counts.sum(axis=1)
).ravel()

recorded_library_sizes = (
    metadata_retained["total_raw_counts"]
    .astype(float)
    .to_numpy()
)

if not np.allclose(
    calculated_library_sizes,
    recorded_library_sizes,
    rtol=0,
    atol=0,
):
    raise ValueError(
        "Calculated library sizes do not match the QC manifest."
    )

if np.any(calculated_library_sizes <= 0):
    raise ValueError(
        "At least one retained pseudobulk sample has zero total counts."
    )

print("Raw-count library sizes match the QC manifest.")


# ---------------------------------------------------------------------
# 8. Identify sufficiently detected genes
# ---------------------------------------------------------------------

detected_sample_counts = np.asarray(
    (counts > 0).sum(axis=0)
).ravel()

minimum_detected_samples = max(
    MIN_GENE_SAMPLE_COUNT,
    int(np.ceil(number_retained * MIN_GENE_SAMPLE_FRACTION)),
)

gene_detection_mask = (
    detected_sample_counts >= minimum_detected_samples
)

number_detected_genes = int(gene_detection_mask.sum())

if number_detected_genes < 2:
    raise ValueError(
        "Too few genes passed the detection requirement for PCA."
    )

print(
    "Genes detected in at least "
    f"{minimum_detected_samples:,} retained samples: "
    f"{number_detected_genes:,}"
)


# ---------------------------------------------------------------------
# 9. Normalize raw counts to log2 counts per million
# ---------------------------------------------------------------------

print("Calculating log2 counts per million...")

sample_scaling_factors = (
    1_000_000.0 / calculated_library_sizes
)

log2_cpm = counts.multiply(
    sample_scaling_factors[:, np.newaxis]
).tocsr()

log2_cpm.data = np.log2(
    log2_cpm.data + 1.0
).astype(np.float32)

log2_cpm.eliminate_zeros()


# ---------------------------------------------------------------------
# 10. Select highly variable genes
# ---------------------------------------------------------------------

print("Calculating gene variances...")

gene_means = np.asarray(
    log2_cpm.mean(axis=0)
).ravel()

gene_squared_means = np.asarray(
    log2_cpm.power(2).mean(axis=0)
).ravel()

gene_variances = np.maximum(
    gene_squared_means - np.square(gene_means),
    0,
)

eligible_gene_indices = np.flatnonzero(gene_detection_mask)

number_hvgs = min(
    N_HIGHLY_VARIABLE_GENES,
    len(eligible_gene_indices),
)

variance_order = np.argsort(
    gene_variances[eligible_gene_indices]
)[::-1]

hvg_indices = eligible_gene_indices[
    variance_order[:number_hvgs]
]

print(
    f"Highly variable genes selected for PCA: {number_hvgs:,}"
)


# ---------------------------------------------------------------------
# 11. Run PCA
# ---------------------------------------------------------------------

print("Preparing PCA matrix...")

pca_matrix = (
    log2_cpm[:, hvg_indices]
    .toarray()
    .astype(np.float32)
)

number_components = min(
    N_COMPONENTS,
    pca_matrix.shape[0] - 1,
    pca_matrix.shape[1],
)

print(f"Running PCA with {number_components} components...")

pca_model = PCA(
    n_components=number_components,
    svd_solver="randomized",
    random_state=RANDOM_SEED,
)

pca_scores = pca_model.fit_transform(pca_matrix)
variance_explained = pca_model.explained_variance_ratio_

if not np.isfinite(pca_scores).all():
    raise ValueError("The PCA scores contain non-finite values.")

print(
    "PCA completed. Variance explained by PC1 and PC2: "
    f"{variance_explained[0] * 100:.2f}% and "
    f"{variance_explained[1] * 100:.2f}%"
)


# ---------------------------------------------------------------------
# 12. Save PCA sample scores
# ---------------------------------------------------------------------

score_table = metadata_retained.copy()

for component_index in range(number_components):
    column_name = f"PC{component_index + 1}"
    score_table[column_name] = pca_scores[:, component_index]

score_table.to_csv(PCA_SCORES_PATH, index=False)


# ---------------------------------------------------------------------
# 13. Save gene loadings
# ---------------------------------------------------------------------

gene_ids = adata.var_names.astype(str).to_numpy()

if "feature_name" in adata.var.columns:
    gene_symbols = (
        adata.var["feature_name"]
        .astype(str)
        .to_numpy()
    )
else:
    gene_symbols = gene_ids.copy()

loading_table = pd.DataFrame(
    {
        "gene_id": gene_ids[hvg_indices],
        "gene_symbol": gene_symbols[hvg_indices],
        "detected_pseudobulk_samples": (
            detected_sample_counts[hvg_indices]
        ),
        "variance_log2_cpm": gene_variances[hvg_indices],
    }
)

for component_index in range(number_components):
    column_name = f"PC{component_index + 1}_loading"
    loading_table[column_name] = (
        pca_model.components_[component_index, :]
    )

loading_table.to_csv(PCA_LOADINGS_PATH, index=False)


# ---------------------------------------------------------------------
# 14. Test associations with technical QC variables
# ---------------------------------------------------------------------

technical_variables = pd.DataFrame(
    {
        "log10 contributing cells": np.log10(
            metadata_retained["n_cells"].astype(float)
        ),
        "log10 total raw counts": np.log10(
            metadata_retained["total_raw_counts"].astype(float)
        ),
        "Detected genes": (
            metadata_retained["detected_genes"].astype(float)
        ),
        "Mean counts per cell": (
            metadata_retained["mean_counts_per_cell"].astype(float)
        ),
    }
)

correlation_records = []

for variable_name in technical_variables.columns:

    variable_values = technical_variables[
        variable_name
    ].to_numpy()

    for component_index in range(number_components):

        rho, p_value = stats.spearmanr(
            variable_values,
            pca_scores[:, component_index],
            nan_policy="omit",
        )

        correlation_records.append(
            {
                "technical_variable": variable_name,
                "principal_component": (
                    f"PC{component_index + 1}"
                ),
                "spearman_rho": rho,
                "p_value": p_value,
            }
        )

correlation_table = pd.DataFrame(correlation_records)
correlation_table.to_csv(CORRELATION_PATH, index=False)


# ---------------------------------------------------------------------
# 15. Create report-ready PCA figure
# ---------------------------------------------------------------------

print("Creating global PCA figure...")

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "legend.fontsize": 8,
    }
)

figure, axes = plt.subplots(
    2,
    2,
    figsize=(18, 12),
    constrained_layout=True,
)

axis_lineage = axes[0, 0]
axis_stage = axes[0, 1]
axis_variance = axes[1, 0]
axis_correlation = axes[1, 1]

pc1_label = (
    f"PC1 ({variance_explained[0] * 100:.1f}% variance)"
)
pc2_label = (
    f"PC2 ({variance_explained[1] * 100:.1f}% variance)"
)


# Panel A: PCA by cell lineage
for lineage in LINEAGE_ORDER:

    lineage_mask = (
        metadata_retained["analysis_lineage"] == lineage
    ).to_numpy()

    if not lineage_mask.any():
        continue

    axis_lineage.scatter(
        pca_scores[lineage_mask, 0],
        pca_scores[lineage_mask, 1],
        s=18,
        alpha=0.60,
        color=LINEAGE_COLORS[lineage],
        edgecolors="none",
        label=display_label(lineage),
    )

axis_lineage.set_title(
    "A. Global PCA colored by cell lineage"
)
axis_lineage.set_xlabel(pc1_label)
axis_lineage.set_ylabel(pc2_label)
axis_lineage.grid(alpha=0.20)

axis_lineage.legend(
    title="Cell lineage",
    loc="best",
    frameon=True,
)


# Panel B: PCA by developmental group
for developmental_group in DEVELOPMENTAL_ORDER:

    group_mask = (
        metadata_retained["developmental_group"]
        == developmental_group
    ).to_numpy()

    if not group_mask.any():
        continue

    axis_stage.scatter(
        pca_scores[group_mask, 0],
        pca_scores[group_mask, 1],
        s=18,
        alpha=0.60,
        color=STAGE_COLORS[developmental_group],
        edgecolors="none",
        label=developmental_group,
    )

axis_stage.set_title(
    "B. Global PCA colored by developmental group"
)
axis_stage.set_xlabel(pc1_label)
axis_stage.set_ylabel(pc2_label)
axis_stage.grid(alpha=0.20)

axis_stage.legend(
    title="Developmental group",
    loc="best",
    frameon=True,
)


# Panel C: Variance explained
component_labels = [
    f"PC{component_index + 1}"
    for component_index in range(number_components)
]

axis_variance.bar(
    component_labels,
    variance_explained * 100,
    color="#4c78a8",
)

axis_variance.set_title(
    "C. Variance explained by each principal component"
)
axis_variance.set_xlabel("Principal component")
axis_variance.set_ylabel("Variance explained (%)")
axis_variance.grid(axis="y", alpha=0.25)


# Panel D: Correlations with technical variables
correlation_matrix = (
    correlation_table.pivot(
        index="technical_variable",
        columns="principal_component",
        values="spearman_rho",
    )
    .reindex(
        index=technical_variables.columns,
        columns=component_labels,
    )
)

heatmap = axis_correlation.imshow(
    correlation_matrix.to_numpy(),
    aspect="auto",
    cmap="coolwarm",
    vmin=-1,
    vmax=1,
)

axis_correlation.set_title(
    "D. Spearman correlations between PCs and QC variables"
)

axis_correlation.set_xticks(
    np.arange(number_components)
)

axis_correlation.set_xticklabels(
    component_labels,
    rotation=45,
    ha="right",
)

axis_correlation.set_yticks(
    np.arange(len(correlation_matrix.index))
)

axis_correlation.set_yticklabels(
    correlation_matrix.index
)

for row_index in range(correlation_matrix.shape[0]):
    for column_index in range(correlation_matrix.shape[1]):

        correlation_value = correlation_matrix.iloc[
            row_index,
            column_index,
        ]

        if np.isfinite(correlation_value):

            text_color = (
                "white"
                if abs(correlation_value) >= 0.55
                else "black"
            )

            axis_correlation.text(
                column_index,
                row_index,
                f"{correlation_value:.2f}",
                ha="center",
                va="center",
                fontsize=7,
                color=text_color,
            )

color_bar = figure.colorbar(
    heatmap,
    ax=axis_correlation,
    shrink=0.80,
)

color_bar.set_label("Spearman rho")

figure.suptitle(
    "CELLxGENE retained pseudobulk global PCA",
    fontsize=20,
    fontweight="bold",
)


figure.savefig(
    FIGURE_PNG_PATH,
    dpi=300,
    bbox_inches="tight",
)

figure.savefig(
    FIGURE_PDF_PATH,
    bbox_inches="tight",
)

plt.close(figure)


# ---------------------------------------------------------------------
# 16. Write validation report
# ---------------------------------------------------------------------

valid_correlations = correlation_table.dropna(
    subset=["spearman_rho"]
).copy()

strongest_correlation = valid_correlations.loc[
    valid_correlations["spearman_rho"].abs().idxmax()
]

cumulative_variance = np.cumsum(
    variance_explained
)

with open(VALIDATION_PATH, "w", encoding="utf-8") as report:

    report.write(
        "CELLxGENE PSEUDOBULK GLOBAL PCA VALIDATION\n"
    )
    report.write(
        "==========================================\n\n"
    )

    report.write("INPUT DATA\n")
    report.write(
        f"Original pseudobulk samples: {adata.n_obs:,}\n"
    )
    report.write(
        f"Original genes: {adata.n_vars:,}\n"
    )
    report.write(
        f"Samples retained at >=20 cells: "
        f"{number_retained:,}\n"
    )
    report.write(
        "H5AD and QC manifest aligned: True\n"
    )
    report.write(
        "Raw-count library sizes matched manifest: True\n\n"
    )

    report.write("NORMALIZATION AND FEATURE SELECTION\n")
    report.write(
        "Normalization: log2(counts per million + 1)\n"
    )
    report.write(
        "Gene scaling to unit variance: No\n"
    )
    report.write(
        "Minimum gene detection requirement: "
        f"{minimum_detected_samples:,} retained samples\n"
    )
    report.write(
        f"Genes passing detection requirement: "
        f"{number_detected_genes:,}\n"
    )
    report.write(
        f"Highly variable genes used for PCA: "
        f"{number_hvgs:,}\n\n"
    )

    report.write("PCA RESULTS\n")

    for component_index in range(number_components):
        report.write(
            f"PC{component_index + 1} variance explained: "
            f"{variance_explained[component_index] * 100:.4f}%\n"
        )

    report.write(
        f"Cumulative variance explained by first "
        f"{number_components} PCs: "
        f"{cumulative_variance[-1] * 100:.4f}%\n\n"
    )

    report.write("TECHNICAL ASSOCIATION REVIEW\n")
    report.write(
        "Strongest absolute Spearman correlation: "
        f"{strongest_correlation['technical_variable']} with "
        f"{strongest_correlation['principal_component']}, "
        f"rho={strongest_correlation['spearman_rho']:.4f}, "
        f"p={strongest_correlation['p_value']:.6g}\n\n"
    )

    report.write("INTERPRETATION\n")
    report.write(
        "This is a global exploratory PCA across all retained "
        "cell types and developmental groups.\n"
    )
    report.write(
        "Separation may reflect true cell-lineage, cell-type, "
        "developmental, and technical differences.\n"
    )
    report.write(
        "No pseudobulk samples were automatically excluded "
        "based on the global PCA.\n"
    )
    report.write(
        "Within-cell-type PCA will be used next to identify "
        "candidate samples requiring closer review.\n\n"
    )

    report.write("OUTPUT FILES\n")
    report.write(f"{PCA_SCORES_PATH}\n")
    report.write(f"{PCA_LOADINGS_PATH}\n")
    report.write(f"{CORRELATION_PATH}\n")
    report.write(f"{FIGURE_PNG_PATH}\n")
    report.write(f"{FIGURE_PDF_PATH}\n")


# ---------------------------------------------------------------------
# 17. Completion message
# ---------------------------------------------------------------------

print()
print("Global pseudobulk PCA completed.")
print(f"Samples analyzed: {number_retained:,}")
print(f"Highly variable genes: {number_hvgs:,}")
print(
    "PC1 variance explained: "
    f"{variance_explained[0] * 100:.2f}%"
)
print(
    "PC2 variance explained: "
    f"{variance_explained[1] * 100:.2f}%"
)
print()
print("PCA figure:")
print(FIGURE_PNG_PATH)
print()
print("Validation report:")
print(VALIDATION_PATH)
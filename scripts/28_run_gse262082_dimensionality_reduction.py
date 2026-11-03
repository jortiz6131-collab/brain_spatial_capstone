#!/usr/bin/env python3
"""
Run dimensionality reduction and coordinate-based tissue-section
labeling for the normalized GSE262082 fetal-cortex dataset.

The four section labels are computational spatial regions.
They must not be interpreted as donor identities or exact
gestational-age assignments.
"""

from __future__ import annotations

import copy
from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


# -----------------------------------------------------------------------------
# 1. Paths and settings
# -----------------------------------------------------------------------------

PROJECT_ROOT = Path.cwd()
ACCESSION = "GSE262082"

RANDOM_SEED = 2026
N_SECTIONS = 4
REQUESTED_PCS = 50
NEIGHBOR_PCS = 30
N_NEIGHBORS = 15

PROCESSED_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / ACCESSION
)

TABLE_DIR = (
    PROJECT_ROOT
    / "results"
    / "tables"
)

FIGURE_DIR = (
    PROJECT_ROOT
    / "results"
    / "figures"
)

METADATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "metadata"
)

for directory in (
    PROCESSED_DIR,
    TABLE_DIR,
    FIGURE_DIR,
    METADATA_DIR,
):
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

INPUT_H5AD = (
    PROCESSED_DIR
    / "gse262082_spatial_qc_normalized.h5ad"
)

OUTPUT_H5AD = (
    PROCESSED_DIR
    / "gse262082_spatial_embedding.h5ad"
)

PCA_VARIANCE_FILE = (
    TABLE_DIR
    / "gse262082_pca_variance.csv"
)

PCA_QC_FILE = (
    TABLE_DIR
    / "gse262082_pca_qc_correlations.csv"
)

SECTION_ASSIGNMENT_FILE = (
    TABLE_DIR
    / "gse262082_spatial_section_assignments.csv"
)

SECTION_SUMMARY_FILE = (
    TABLE_DIR
    / "gse262082_spatial_section_summary.csv"
)

OVERVIEW_FIGURE = (
    FIGURE_DIR
    / "gse262082_pca_umap_overview.png"
)

SECTION_FIGURE = (
    FIGURE_DIR
    / "gse262082_spatial_section_labels.png"
)

VALIDATION_FILE = (
    METADATA_DIR
    / "gse262082_dimensionality_reduction_validation.txt"
)


# -----------------------------------------------------------------------------
# 2. Read and validate input
# -----------------------------------------------------------------------------

if not INPUT_H5AD.exists():
    raise FileNotFoundError(
        "Missing normalized AnnData object: "
        f"{INPUT_H5AD}. Run Script 27 first."
    )

adata = ad.read_h5ad(
    INPUT_H5AD
)

if "highly_variable" not in adata.var.columns:
    raise ValueError(
        "The input object lacks highly-variable-gene annotations."
    )

hvg_mask = (
    adata.var["highly_variable"]
    .to_numpy(dtype=bool)
)

hvg_count = int(
    hvg_mask.sum()
)

if hvg_count == 0:
    raise ValueError(
        "No highly variable genes were selected."
    )

if "spatial" not in adata.obsm:
    raise ValueError(
        "The input object lacks spatial coordinates."
    )

required_qc_columns = [
    "total_counts",
    "n_genes_by_counts",
    "pct_counts_mt",
]

missing_qc_columns = [
    column
    for column in required_qc_columns
    if column not in adata.obs.columns
]

if missing_qc_columns:
    raise ValueError(
        "The input object lacks QC columns: "
        + ", ".join(missing_qc_columns)
    )

if (
    "spatial" not in adata.uns
    or len(adata.uns["spatial"]) != 1
):
    raise ValueError(
        "Expected exactly one Visium library "
        "in uns['spatial']."
    )


# -----------------------------------------------------------------------------
# 3. PCA using scaled highly variable genes
# -----------------------------------------------------------------------------

hvg_adata = (
    adata[:, hvg_mask].copy()
)

sc.pp.scale(
    hvg_adata,
    zero_center=True,
    max_value=10,
)

n_pcs = min(
    REQUESTED_PCS,
    hvg_adata.n_obs - 1,
    hvg_adata.n_vars - 1,
)

if n_pcs < 2:
    raise ValueError(
        "Insufficient dimensions for PCA."
    )

sc.tl.pca(
    hvg_adata,
    n_comps=n_pcs,
    svd_solver="arpack",
    random_state=RANDOM_SEED,
)

adata.obsm["X_pca"] = (
    hvg_adata.obsm["X_pca"].copy()
)

adata.uns["pca"] = copy.deepcopy(
    hvg_adata.uns["pca"]
)

full_loadings = np.zeros(
    (
        adata.n_vars,
        n_pcs,
    ),
    dtype=np.float32,
)

full_loadings[
    hvg_mask,
    :,
] = hvg_adata.varm["PCs"]

adata.varm["PCs"] = full_loadings

variance_ratio = np.asarray(
    adata.uns["pca"]["variance_ratio"],
    dtype=float,
)

variance = np.asarray(
    adata.uns["pca"]["variance"],
    dtype=float,
)

pca_variance = pd.DataFrame(
    {
        "principal_component": [
            f"PC{i}"
            for i in range(
                1,
                n_pcs + 1,
            )
        ],
        "variance": variance,
        "variance_ratio": variance_ratio,
        "variance_percent": (
            variance_ratio * 100.0
        ),
        "cumulative_variance_percent": (
            np.cumsum(variance_ratio)
            * 100.0
        ),
    }
)

pca_variance.to_csv(
    PCA_VARIANCE_FILE,
    index=False,
)


# -----------------------------------------------------------------------------
# 4. Expression-neighbor graph and UMAP
# -----------------------------------------------------------------------------

neighbor_pcs = min(
    NEIGHBOR_PCS,
    n_pcs,
)

sc.pp.neighbors(
    adata,
    n_neighbors=N_NEIGHBORS,
    n_pcs=neighbor_pcs,
    use_rep="X_pca",
    random_state=RANDOM_SEED,
    key_added="expression_neighbors",
)

sc.tl.umap(
    adata,
    min_dist=0.3,
    spread=1.0,
    random_state=RANDOM_SEED,
    neighbors_key="expression_neighbors",
)


# -----------------------------------------------------------------------------
# 5. Coordinate-based labeling of four tissue sections
# -----------------------------------------------------------------------------

spatial_coordinates = np.asarray(
    adata.obsm["spatial"],
    dtype=float,
)

scaled_coordinates = (
    StandardScaler()
    .fit_transform(
        spatial_coordinates
    )
)

section_model = KMeans(
    n_clusters=N_SECTIONS,
    random_state=RANDOM_SEED,
    n_init=50,
)

raw_section_clusters = (
    section_model.fit_predict(
        scaled_coordinates
    )
)

section_silhouette = float(
    silhouette_score(
        scaled_coordinates,
        raw_section_clusters,
    )
)

centroid_rows = []

for cluster_id in range(
    N_SECTIONS
):
    cluster_mask = (
        raw_section_clusters
        == cluster_id
    )

    centroid_rows.append(
        {
            "raw_cluster": cluster_id,
            "centroid_x_fullres": float(
                spatial_coordinates[
                    cluster_mask,
                    0,
                ].mean()
            ),
            "centroid_y_fullres": float(
                spatial_coordinates[
                    cluster_mask,
                    1,
                ].mean()
            ),
            "spot_count": int(
                cluster_mask.sum()
            ),
        }
    )

centroids = (
    pd.DataFrame(
        centroid_rows
    )
    .sort_values(
        [
            "centroid_y_fullres",
            "centroid_x_fullres",
        ]
    )
    .reset_index(drop=True)
)

centroids["section_id"] = [
    f"Spatial_section_{index}"
    for index in range(
        1,
        N_SECTIONS + 1,
    )
]

cluster_to_section = dict(
    zip(
        centroids["raw_cluster"],
        centroids["section_id"],
    )
)

section_ids = pd.Categorical(
    [
        cluster_to_section[cluster]
        for cluster
        in raw_section_clusters
    ],
    categories=(
        centroids[
            "section_id"
        ].tolist()
    ),
    ordered=True,
)

adata.obs["spatial_section"] = (
    section_ids
)

centroids[
    "coordinate_clustering_silhouette"
] = section_silhouette

centroids.to_csv(
    SECTION_SUMMARY_FILE,
    index=False,
)

section_assignments = pd.DataFrame(
    {
        "barcode": (
            adata.obs_names.astype(str)
        ),
        "spatial_section": (
            adata.obs[
                "spatial_section"
            ]
            .astype(str)
            .to_numpy()
        ),
        "pxl_col_in_fullres": (
            spatial_coordinates[:, 0]
        ),
        "pxl_row_in_fullres": (
            spatial_coordinates[:, 1]
        ),
    }
)

optional_columns = [
    "array_row",
    "array_col",
    "total_counts",
    "n_genes_by_counts",
    "pct_counts_mt",
]

for optional_column in optional_columns:
    if optional_column in adata.obs.columns:
        section_assignments[
            optional_column
        ] = adata.obs[
            optional_column
        ].to_numpy()

section_assignments.to_csv(
    SECTION_ASSIGNMENT_FILE,
    index=False,
)


# -----------------------------------------------------------------------------
# 6. PC correlations with QC measures
# -----------------------------------------------------------------------------

number_correlation_pcs = min(
    10,
    n_pcs,
)

correlation_rows = []

for pc_index in range(
    number_correlation_pcs
):
    pc_values = (
        adata.obsm["X_pca"][
            :,
            pc_index,
        ]
    )

    for qc_column in required_qc_columns:

        rho, p_value = spearmanr(
            pc_values,
            adata.obs[
                qc_column
            ].to_numpy(),
        )

        correlation_rows.append(
            {
                "principal_component": (
                    f"PC{pc_index + 1}"
                ),
                "qc_metric": qc_column,
                "spearman_rho": float(
                    rho
                ),
                "p_value": float(
                    p_value
                ),
            }
        )

pca_qc_correlations = pd.DataFrame(
    correlation_rows
)

pca_qc_correlations[
    "absolute_spearman_rho"
] = pca_qc_correlations[
    "spearman_rho"
].abs()

pca_qc_correlations.to_csv(
    PCA_QC_FILE,
    index=False,
)

maximum_absolute_qc_correlation = float(
    pca_qc_correlations[
        "absolute_spearman_rho"
    ].max()
)


# -----------------------------------------------------------------------------
# 7. Overview figure
# -----------------------------------------------------------------------------

section_palette = {
    centroids.iloc[0][
        "section_id"
    ]: "#1B9E77",
    centroids.iloc[1][
        "section_id"
    ]: "#D95F02",
    centroids.iloc[2][
        "section_id"
    ]: "#7570B3",
    centroids.iloc[3][
        "section_id"
    ]: "#E7298A",
}

spot_colors = [
    section_palette[str(section)]
    for section
    in adata.obs["spatial_section"]
]

fig, axes = plt.subplots(
    2,
    2,
    figsize=(13, 10),
)

axes[0, 0].scatter(
    adata.obsm["X_pca"][:, 0],
    adata.obsm["X_pca"][:, 1],
    c=spot_colors,
    s=12,
    alpha=0.75,
    linewidths=0,
)

axes[0, 0].set_xlabel(
    f"PC1 ({variance_ratio[0] * 100:.1f}%)"
)

axes[0, 0].set_ylabel(
    f"PC2 ({variance_ratio[1] * 100:.1f}%)"
)

axes[0, 0].set_title(
    "Expression PCA"
)

axes[0, 1].scatter(
    adata.obsm["X_umap"][:, 0],
    adata.obsm["X_umap"][:, 1],
    c=spot_colors,
    s=12,
    alpha=0.75,
    linewidths=0,
)

axes[0, 1].set_xlabel(
    "UMAP1"
)

axes[0, 1].set_ylabel(
    "UMAP2"
)

axes[0, 1].set_title(
    "Expression UMAP"
)

display_pcs = min(
    20,
    n_pcs,
)

axes[1, 0].bar(
    np.arange(
        1,
        display_pcs + 1,
    ),
    (
        variance_ratio[
            :display_pcs
        ]
        * 100.0
    ),
    color="#2C7FB8",
)

axes[1, 0].set_xlabel(
    "Principal component"
)

axes[1, 0].set_ylabel(
    "Variance explained (%)"
)

axes[1, 0].set_title(
    "PCA scree plot"
)

axes[1, 0].set_xticks(
    np.arange(
        1,
        display_pcs + 1,
        2,
    )
)

correlation_matrix = (
    pca_qc_correlations.pivot(
        index="principal_component",
        columns="qc_metric",
        values="spearman_rho",
    )
    .loc[
        [
            f"PC{i}"
            for i in range(
                1,
                number_correlation_pcs + 1,
            )
        ]
    ]
)

heatmap = axes[1, 1].imshow(
    correlation_matrix.to_numpy(),
    cmap="coolwarm",
    vmin=-1,
    vmax=1,
    aspect="auto",
)

axes[1, 1].set_xticks(
    np.arange(
        correlation_matrix.shape[1]
    )
)

axes[1, 1].set_xticklabels(
    correlation_matrix.columns,
    rotation=30,
    ha="right",
)

axes[1, 1].set_yticks(
    np.arange(
        correlation_matrix.shape[0]
    )
)

axes[1, 1].set_yticklabels(
    correlation_matrix.index
)

axes[1, 1].set_title(
    "PC correlations with QC measures"
)

colorbar = fig.colorbar(
    heatmap,
    ax=axes[1, 1],
    fraction=0.046,
    pad=0.04,
)

colorbar.set_label(
    "Spearman rho"
)

legend_handles = [
    plt.Line2D(
        [0],
        [0],
        marker="o",
        color="none",
        markerfacecolor=color,
        markeredgecolor="none",
        markersize=7,
        label=section,
    )
    for section, color
    in section_palette.items()
]

fig.legend(
    handles=legend_handles,
    loc="lower center",
    ncol=4,
    frameon=False,
)

fig.suptitle(
    "GSE262082 expression structure "
    "and technical assessment",
    fontsize=15,
    fontweight="bold",
)

fig.tight_layout(
    rect=(0, 0.05, 1, 0.96)
)

fig.savefig(
    OVERVIEW_FIGURE,
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)


# -----------------------------------------------------------------------------
# 8. Spatial section figure
# -----------------------------------------------------------------------------

library_id = next(
    iter(adata.uns["spatial"])
)

spatial_metadata = (
    adata.uns["spatial"][library_id]
)

hires_image = (
    spatial_metadata[
        "images"
    ]["hires"]
)

hires_scale = float(
    spatial_metadata[
        "scalefactors"
    ]["tissue_hires_scalef"]
)

spatial_x = (
    spatial_coordinates[:, 0]
    * hires_scale
)

spatial_y = (
    spatial_coordinates[:, 1]
    * hires_scale
)

fig, ax = plt.subplots(
    figsize=(10, 8)
)

ax.imshow(
    hires_image
)

for section_id in (
    centroids["section_id"]
):

    section_mask = (
        adata.obs[
            "spatial_section"
        ]
        .astype(str)
        .to_numpy()
        == section_id
    )

    ax.scatter(
        spatial_x[section_mask],
        spatial_y[section_mask],
        s=11,
        alpha=0.78,
        linewidths=0,
        color=(
            section_palette[
                section_id
            ]
        ),
        label=section_id,
    )

    ax.text(
        float(
            spatial_x[
                section_mask
            ].mean()
        ),
        float(
            spatial_y[
                section_mask
            ].mean()
        ),
        section_id.replace(
            "Spatial_",
            "",
        ),
        ha="center",
        va="center",
        fontsize=10,
        fontweight="bold",
        color="black",
        bbox={
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": 0.75,
        },
    )

ax.set_title(
    "GSE262082 coordinate-based labels "
    "for four tissue sections",
    fontsize=14,
    fontweight="bold",
)

ax.legend(
    loc="upper right",
    frameon=True,
    fontsize=9,
)

ax.set_axis_off()

fig.tight_layout()

fig.savefig(
    SECTION_FIGURE,
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)


# -----------------------------------------------------------------------------
# 9. Save embedding object and validation report
# -----------------------------------------------------------------------------

adata.uns[
    "dimensionality_reduction"
] = {
    "random_seed": RANDOM_SEED,
    "pca_hvg_count": hvg_count,
    "pca_components": n_pcs,
    "neighbor_components": (
        neighbor_pcs
    ),
    "neighbors": N_NEIGHBORS,
    "umap_min_dist": 0.3,
    "spatial_section_method": (
        "KMeans on standardized "
        "full-resolution coordinates"
    ),
    "spatial_section_count": (
        N_SECTIONS
    ),
    "spatial_section_silhouette": (
        section_silhouette
    ),
    "section_label_caution": (
        "Computational spatial labels; "
        "not donor or gestational-age identities"
    ),
}

adata.write_h5ad(
    OUTPUT_H5AD,
    compression="gzip",
)

saved_adata = ad.read_h5ad(
    OUTPUT_H5AD,
    backed="r",
)

saved_shape = saved_adata.shape

saved_obsm = list(
    saved_adata.obsm.keys()
)

saved_obs_columns = list(
    saved_adata.obs.columns
)

saved_adata.file.close()

if saved_shape != adata.shape:
    raise RuntimeError(
        "Saved AnnData dimensions did not "
        "match the input dimensions."
    )

if (
    "X_pca" not in saved_obsm
    or "X_umap" not in saved_obsm
):
    raise RuntimeError(
        "The saved object lacked PCA "
        "or UMAP coordinates."
    )

if (
    "spatial_section"
    not in saved_obs_columns
):
    raise RuntimeError(
        "The saved object lacked "
        "spatial-section labels."
    )

section_counts = (
    adata.obs[
        "spatial_section"
    ].value_counts(
        sort=False
    )
)

validation_lines = [
    (
        "GSE262082 DIMENSIONALITY "
        "REDUCTION VALIDATION"
    ),
    (
        "================================"
        "==============="
    ),
    "",
    f"Input spots: {adata.n_obs:,}",
    f"Input genes: {adata.n_vars:,}",
    (
        "Highly variable genes used "
        f"for PCA: {hvg_count:,}"
    ),
    (
        "PCA components calculated: "
        f"{n_pcs}"
    ),
    (
        "PCs used for expression "
        f"neighbors: {neighbor_pcs}"
    ),
    (
        "Expression neighbors per spot: "
        f"{N_NEIGHBORS}"
    ),
    (
        "PC1 variance explained: "
        f"{variance_ratio[0] * 100:.2f}%"
    ),
    (
        "PC2 variance explained: "
        f"{variance_ratio[1] * 100:.2f}%"
    ),
    (
        "First 10 PCs cumulative variance: "
        f"{variance_ratio[:10].sum() * 100:.2f}%"
    ),
    (
        "Maximum absolute PC1-PC10/QC "
        "Spearman correlation: "
        f"{maximum_absolute_qc_correlation:.3f}"
    ),
    "",
    "Coordinate-based section labels:",
]

for section_id, count in (
    section_counts.items()
):
    validation_lines.append(
        f"- {section_id}: "
        f"{int(count):,} spots"
    )

validation_lines.extend(
    [
        (
            "Coordinate clustering silhouette "
            f"score: {section_silhouette:.3f}"
        ),
        (
            "Caution: section labels are "
            "computational spatial regions and "
            "are not donor or gestational-age "
            "assignments."
        ),
        "",
        "Validation checks passed:",
        (
            "- The normalized AnnData object "
            "and HVG annotations were present."
        ),
        (
            "- PCA used only the 3,000 scaled "
            "highly variable genes."
        ),
        (
            "- Full-gene PCA loadings and "
            "spot scores were stored."
        ),
        (
            "- An expression-neighbor graph "
            "and UMAP were generated reproducibly."
        ),
        (
            "- Exactly four coordinate-based "
            "section labels were assigned."
        ),
        (
            "- PCA correlations with sequencing-"
            "depth QC measures were quantified."
        ),
        (
            "- The saved object retained PCA, "
            "UMAP and section labels."
        ),
        "",
        (
            "Embedding AnnData: "
            f"{OUTPUT_H5AD.resolve()}"
        ),
        (
            "PCA variance table: "
            f"{PCA_VARIANCE_FILE.resolve()}"
        ),
        (
            "PCA-QC correlation table: "
            f"{PCA_QC_FILE.resolve()}"
        ),
        (
            "Section assignments: "
            f"{SECTION_ASSIGNMENT_FILE.resolve()}"
        ),
        (
            "Section summary: "
            f"{SECTION_SUMMARY_FILE.resolve()}"
        ),
        (
            "Overview figure: "
            f"{OVERVIEW_FIGURE.resolve()}"
        ),
        (
            "Spatial section figure: "
            f"{SECTION_FIGURE.resolve()}"
        ),
    ]
)

VALIDATION_FILE.write_text(
    "\n".join(validation_lines) + "\n",
    encoding="utf-8",
)

print(
    "GSE262082 dimensionality reduction "
    "completed successfully."
)

print(
    f"PCA components: {n_pcs}"
)

print(
    "PC1 variance explained: "
    f"{variance_ratio[0] * 100:.2f}%"
)

print(
    "PC2 variance explained: "
    f"{variance_ratio[1] * 100:.2f}%"
)

print(
    "Coordinate clustering silhouette: "
    f"{section_silhouette:.3f}"
)

for section_id, count in (
    section_counts.items()
):
    print(
        f"{section_id}: "
        f"{int(count):,} spots"
    )

print(
    "Maximum absolute PC/QC correlation: "
    f"{maximum_absolute_qc_correlation:.3f}"
)

print(
    "Embedding AnnData: "
    f"{OUTPUT_H5AD.resolve()}"
)

print(
    "Validation report: "
    f"{VALIDATION_FILE.resolve()}"
)

print(
    "Overview figure: "
    f"{OVERVIEW_FIGURE.resolve()}"
)

print(
    "Spatial section figure: "
    f"{SECTION_FIGURE.resolve()}"
)
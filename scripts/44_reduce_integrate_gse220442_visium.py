#!/usr/bin/env python3

"""
Dimensionality reduction and donor-effect assessment for GSE220442.

This script:
1. Reopens the QC-filtered, log-normalized AnnData from Script 43.
2. Performs PCA using the previously selected highly variable genes.
3. Quantifies associations between PCs and donor, disease, and cortical layer.
4. Builds an uncorrected PCA neighborhood graph and UMAP.
5. Applies Harmony using donor identity only.
6. Handles different harmonypy output orientations safely.
7. Builds a Harmony neighborhood graph and UMAP.
8. Quantifies donor mixing and anatomical neighborhood preservation.
9. Saves both uncorrected and Harmony coordinates.

Important:
- Disease status is not supplied to Harmony.
- Expression values are not altered.
- Harmony coordinates are intended for visualization and exploratory
  neighborhood analysis, not disease inference.
"""

from __future__ import annotations

import platform
from importlib.metadata import version
from pathlib import Path

import anndata as ad
import harmonypy as hm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.neighbors import NearestNeighbors


# ---------------------------------------------------------------------
# Paths and configuration
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_H5AD = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "GSE220442"
    / "gse220442_qc_normalized.h5ad"
)

OUTPUT_H5AD = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "GSE220442"
    / "gse220442_dimensionality.h5ad"
)

TABLE_DIR = PROJECT_ROOT / "results" / "tables"
FIGURE_DIR = PROJECT_ROOT / "results" / "figures"
METADATA_DIR = PROJECT_ROOT / "data" / "metadata"

TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
METADATA_DIR.mkdir(parents=True, exist_ok=True)

VARIANCE_TABLE = (
    TABLE_DIR
    / "gse220442_pca_variance.csv"
)

PC_ASSOCIATION_TABLE = (
    TABLE_DIR
    / "gse220442_pca_annotation_associations.csv"
)

LOADING_TABLE = (
    TABLE_DIR
    / "gse220442_pca_hvg_loadings.csv"
)

NEIGHBOR_AUDIT_TABLE = (
    TABLE_DIR
    / "gse220442_embedding_neighbor_audit.csv"
)

EMBEDDING_FIGURE = (
    FIGURE_DIR
    / "gse220442_raw_harmony_embedding_comparison.png"
)

PCA_DIAGNOSTIC_FIGURE = (
    FIGURE_DIR
    / "gse220442_pca_diagnostics.png"
)

VALIDATION_REPORT = (
    METADATA_DIR
    / "gse220442_dimensionality_validation.txt"
)

N_PCS = 50
N_PCS_NEIGHBORS = 30
N_NEIGHBORS = 15
RANDOM_SEED = 42


# ---------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------

def first_existing_column(
    frame: pd.DataFrame,
    candidates: list[str],
    description: str,
) -> str:
    """Return the first available column from a candidate list."""

    for column in candidates:
        if column in frame.columns:
            return column

    raise KeyError(
        f"Could not identify the {description} column. "
        f"Tried: {', '.join(candidates)}"
    )


def package_version(package_name: str) -> str:
    """Return the installed package version."""

    try:
        return version(package_name)
    except Exception:
        return "unknown"


def eta_squared(
    values: np.ndarray,
    labels: np.ndarray,
) -> float:
    """
    Calculate the proportion of variance associated with a categorical label.

    This is a descriptive association and not a disease hypothesis test.
    """

    values = np.asarray(values, dtype=float)
    labels = np.asarray(labels).astype(str)

    finite_mask = np.isfinite(values)

    values = values[finite_mask]
    labels = labels[finite_mask]

    if values.size == 0:
        return float("nan")

    overall_mean = float(np.mean(values))

    total_sum_squares = float(
        np.sum(
            (values - overall_mean) ** 2
        )
    )

    if total_sum_squares <= 0:
        return 0.0

    between_sum_squares = 0.0

    for label in pd.unique(labels):
        group_values = values[
            labels == label
        ]

        if group_values.size == 0:
            continue

        group_mean = float(
            np.mean(group_values)
        )

        between_sum_squares += (
            group_values.size
            * (group_mean - overall_mean) ** 2
        )

    return float(
        between_sum_squares
        / total_sum_squares
    )


def normalized_entropy(
    neighbor_labels: np.ndarray,
    possible_labels: np.ndarray,
) -> float:
    """Calculate mean normalized categorical entropy."""

    possible_labels = np.asarray(
        possible_labels
    ).astype(str)

    label_to_index = {
        label: index
        for index, label in enumerate(
            possible_labels
        )
    }

    denominator = np.log(
        max(len(possible_labels), 2)
    )

    entropy_values = []

    for row in neighbor_labels:
        counts = np.zeros(
            len(possible_labels),
            dtype=float,
        )

        for label in row:
            counts[
                label_to_index[str(label)]
            ] += 1.0

        probabilities = (
            counts[counts > 0]
            / counts.sum()
        )

        entropy = -np.sum(
            probabilities
            * np.log(probabilities)
        )

        entropy_values.append(
            entropy / denominator
        )

    return float(
        np.mean(entropy_values)
    )


def audit_neighbors(
    representation_name: str,
    coordinates: np.ndarray,
    sample_labels: np.ndarray,
    disease_labels: np.ndarray,
    layer_labels: np.ndarray,
) -> dict:
    """Calculate descriptive neighborhood mixing statistics."""

    number_neighbors = min(
        N_NEIGHBORS + 1,
        coordinates.shape[0],
    )

    model = NearestNeighbors(
        n_neighbors=number_neighbors,
        metric="euclidean",
        n_jobs=-1,
    )

    model.fit(coordinates)

    neighbor_indices = model.kneighbors(
        coordinates,
        return_distance=False,
    )

    # Remove the observation itself.
    neighbor_indices = (
        neighbor_indices[:, 1:]
    )

    sample_neighbors = sample_labels[
        neighbor_indices
    ]

    disease_neighbors = disease_labels[
        neighbor_indices
    ]

    layer_neighbors = layer_labels[
        neighbor_indices
    ]

    same_sample_fraction = float(
        np.mean(
            sample_neighbors
            == sample_labels[:, None]
        )
    )

    same_disease_fraction = float(
        np.mean(
            disease_neighbors
            == disease_labels[:, None]
        )
    )

    same_layer_fraction = float(
        np.mean(
            layer_neighbors
            == layer_labels[:, None]
        )
    )

    donor_entropy = normalized_entropy(
        sample_neighbors,
        np.sort(
            pd.unique(sample_labels)
        ),
    )

    return {
        "representation": (
            representation_name
        ),
        "neighbors_evaluated_per_spot": (
            neighbor_indices.shape[1]
        ),
        "mean_same_donor_neighbor_fraction": (
            same_sample_fraction
        ),
        "mean_same_disease_neighbor_fraction": (
            same_disease_fraction
        ),
        "mean_same_layer_neighbor_fraction": (
            same_layer_fraction
        ),
        "mean_normalized_donor_entropy": (
            donor_entropy
        ),
    }


def categorical_scatter(
    axis,
    coordinates: np.ndarray,
    labels: np.ndarray,
    title: str,
):
    """Plot an embedding using categorical colors."""

    labels = np.asarray(
        labels
    ).astype(str)

    categories = sorted(
        pd.unique(labels)
    )

    color_map = plt.get_cmap(
        "tab20",
        max(len(categories), 1),
    )

    for category_index, category in enumerate(
        categories
    ):
        category_mask = (
            labels == category
        )

        axis.scatter(
            coordinates[
                category_mask,
                0,
            ],
            coordinates[
                category_mask,
                1,
            ],
            s=4,
            alpha=0.55,
            linewidths=0,
            rasterized=True,
            color=color_map(
                category_index
            ),
            label=category,
        )

    axis.set_title(title)
    axis.set_xticks([])
    axis.set_yticks([])

    axis.legend(
        frameon=False,
        fontsize=7,
        markerscale=3,
        loc="best",
    )


# ---------------------------------------------------------------------
# Load and validate input
# ---------------------------------------------------------------------

if not INPUT_H5AD.exists():
    raise FileNotFoundError(
        "Script 43 normalized AnnData "
        f"not found: {INPUT_H5AD}"
    )

print(
    "Performing PCA, donor assessment, "
    "Harmony, and UMAP for GSE220442."
)

adata = sc.read_h5ad(
    INPUT_H5AD
)

if adata.n_obs == 0 or adata.n_vars == 0:
    raise RuntimeError(
        "The normalized AnnData object is empty."
    )

if "counts" not in adata.layers:
    raise RuntimeError(
        "The preserved raw-count layer is missing."
    )

if "highly_variable" not in adata.var:
    raise RuntimeError(
        "The highly-variable-gene annotation is missing."
    )

hvg_mask = (
    adata.var["highly_variable"]
    .fillna(False)
    .to_numpy(dtype=bool)
)

number_hvg = int(
    hvg_mask.sum()
)

if number_hvg < N_PCS + 1:
    raise RuntimeError(
        f"Only {number_hvg} highly variable genes were found."
    )

sample_column = first_existing_column(
    adata.obs,
    [
        "sample_id",
        "sample",
        "donor_id",
        "patientID",
        "patient_id",
    ],
    "sample",
)

disease_column = first_existing_column(
    adata.obs,
    [
        "disease_group",
        "category",
        "diagnosis",
        "condition",
    ],
    "disease",
)

layer_column = first_existing_column(
    adata.obs,
    [
        "cortical_layer",
        "Layer",
        "layer",
    ],
    "cortical-layer",
)

sample_labels = (
    adata.obs[sample_column]
    .astype(str)
    .to_numpy()
)

disease_labels = (
    adata.obs[disease_column]
    .astype(str)
    .to_numpy()
)

layer_labels = (
    adata.obs[layer_column]
    .astype(str)
    .to_numpy()
)

if len(pd.unique(sample_labels)) != 6:
    raise RuntimeError(
        "Expected six donors in the normalized object."
    )

if len(pd.unique(disease_labels)) != 2:
    raise RuntimeError(
        "Expected two disease groups."
    )

spots_before = int(
    adata.n_obs
)

genes_before = int(
    adata.n_vars
)


# ---------------------------------------------------------------------
# PCA on highly variable genes
# ---------------------------------------------------------------------

print(
    f"Running PCA with {number_hvg:,} "
    "highly variable genes."
)

pca_input = adata[
    :,
    hvg_mask,
].copy()

# Scaling is restricted to the temporary HVG copy.
# The full normalized expression matrix is not changed.
sc.pp.scale(
    pca_input,
    zero_center=True,
    max_value=10,
)

sc.tl.pca(
    pca_input,
    n_comps=N_PCS,
    svd_solver="arpack",
    random_state=RANDOM_SEED,
)

pca_coordinates = np.asarray(
    pca_input.obsm["X_pca"],
    dtype=np.float32,
)

expected_pca_shape = (
    adata.n_obs,
    N_PCS,
)

if (
    pca_coordinates.shape
    != expected_pca_shape
):
    raise RuntimeError(
        "Unexpected PCA coordinate dimensions: "
        f"{pca_coordinates.shape}; expected "
        f"{expected_pca_shape}."
    )

if not np.isfinite(
    pca_coordinates
).all():
    raise RuntimeError(
        "PCA coordinates contain nonfinite values."
    )

adata.obsm["X_pca"] = (
    pca_coordinates
)

variance = np.asarray(
    pca_input.uns["pca"][
        "variance"
    ],
    dtype=float,
)

variance_ratio = np.asarray(
    pca_input.uns["pca"][
        "variance_ratio"
    ],
    dtype=float,
)

pca_loadings_hvg = np.asarray(
    pca_input.varm["PCs"],
    dtype=np.float32,
)

complete_loadings = np.zeros(
    (
        adata.n_vars,
        N_PCS,
    ),
    dtype=np.float32,
)

complete_loadings[
    hvg_mask,
    :,
] = pca_loadings_hvg

adata.varm["PCs"] = (
    complete_loadings
)

adata.uns["pca"] = {
    "variance": variance,
    "variance_ratio": variance_ratio,
    "params": {
        "zero_center": True,
        "use_highly_variable": True,
        "n_comps": N_PCS,
        "svd_solver": "arpack",
    },
}

variance_table = pd.DataFrame(
    {
        "principal_component": [
            f"PC{index + 1}"
            for index in range(N_PCS)
        ],
        "variance": variance,
        "variance_ratio": variance_ratio,
        "cumulative_variance_ratio": (
            np.cumsum(
                variance_ratio
            )
        ),
    }
)

variance_table.to_csv(
    VARIANCE_TABLE,
    index=False,
)

loading_table = pd.DataFrame(
    pca_loadings_hvg,
    index=pca_input.var_names.astype(str),
    columns=[
        f"PC{index + 1}"
        for index in range(N_PCS)
    ],
)

loading_table.index.name = "gene"

loading_table.reset_index().to_csv(
    LOADING_TABLE,
    index=False,
)


# ---------------------------------------------------------------------
# Quantify descriptive PC associations
# ---------------------------------------------------------------------

annotation_labels = {
    "donor": sample_labels,
    "disease_group": disease_labels,
    "cortical_layer": layer_labels,
}

if "qc_compartment" in adata.obs:
    annotation_labels[
        "qc_compartment"
    ] = (
        adata.obs["qc_compartment"]
        .astype(str)
        .to_numpy()
    )

association_records = []

for pc_index in range(N_PCS):
    pc_values = pca_coordinates[
        :,
        pc_index,
    ]

    for annotation, labels in annotation_labels.items():
        association_records.append(
            {
                "principal_component": (
                    f"PC{pc_index + 1}"
                ),
                "pc_number": (
                    pc_index + 1
                ),
                "annotation": annotation,
                "eta_squared": eta_squared(
                    pc_values,
                    labels,
                ),
                "variance_ratio": (
                    variance_ratio[
                        pc_index
                    ]
                ),
            }
        )

pc_associations = pd.DataFrame(
    association_records
)

pc_associations.to_csv(
    PC_ASSOCIATION_TABLE,
    index=False,
)


# ---------------------------------------------------------------------
# Uncorrected PCA neighborhood graph and UMAP
# ---------------------------------------------------------------------

print(
    "Building uncorrected PCA "
    "neighborhood graph and UMAP."
)

sc.pp.neighbors(
    adata,
    n_neighbors=N_NEIGHBORS,
    n_pcs=N_PCS_NEIGHBORS,
    use_rep="X_pca",
    key_added="raw_neighbors",
    random_state=RANDOM_SEED,
)

sc.tl.umap(
    adata,
    neighbors_key="raw_neighbors",
    random_state=RANDOM_SEED,
)

adata.obsm["X_umap_raw"] = (
    np.asarray(
        adata.obsm["X_umap"],
        dtype=np.float32,
    ).copy()
)


# ---------------------------------------------------------------------
# Harmony correction using donor only
# ---------------------------------------------------------------------

print(
    "Running Harmony using donor identity only."
)

try:
    harmony_result = hm.run_harmony(
        np.asarray(
            adata.obsm["X_pca"],
            dtype=np.float64,
        ),
        adata.obs,
        [sample_column],
        max_iter_harmony=30,
        random_state=RANDOM_SEED,
    )

except ImportError as error:
    raise ImportError(
        "Harmony is not installed. Run:\n"
        "python -m pip install harmonypy\n"
        "Then rerun Script 44."
    ) from error

harmony_result_array = np.asarray(
    harmony_result.Z_corr,
    dtype=np.float32,
)

# Different harmonypy versions return different orientations.
if (
    harmony_result_array.shape
    == pca_coordinates.shape
):
    corrected_coordinates = (
        harmony_result_array
    )

elif (
    harmony_result_array.T.shape
    == pca_coordinates.shape
):
    corrected_coordinates = (
        harmony_result_array.T
    )

else:
    raise RuntimeError(
        "Unexpected Harmony output dimensions: "
        f"{harmony_result_array.shape}; expected "
        f"{pca_coordinates.shape} or "
        f"{pca_coordinates.T.shape}."
    )

adata.obsm["X_pca_harmony"] = (
    corrected_coordinates
)

harmony_coordinates = np.asarray(
    adata.obsm["X_pca_harmony"],
    dtype=np.float32,
)

if (
    harmony_coordinates.shape
    != pca_coordinates.shape
):
    raise RuntimeError(
        "Harmony coordinate dimensions "
        "do not match PCA."
    )

if not np.isfinite(
    harmony_coordinates
).all():
    raise RuntimeError(
        "Harmony coordinates contain nonfinite values."
    )


# ---------------------------------------------------------------------
# Harmony neighborhood graph and UMAP
# ---------------------------------------------------------------------

print(
    "Building Harmony neighborhood "
    "graph and UMAP."
)

sc.pp.neighbors(
    adata,
    n_neighbors=N_NEIGHBORS,
    use_rep="X_pca_harmony",
    key_added="harmony_neighbors",
    random_state=RANDOM_SEED,
)

sc.tl.umap(
    adata,
    neighbors_key="harmony_neighbors",
    random_state=RANDOM_SEED,
)

adata.obsm["X_umap_harmony"] = (
    np.asarray(
        adata.obsm["X_umap"],
        dtype=np.float32,
    ).copy()
)

# Keep Harmony UMAP as the standard exploratory UMAP.
# The uncorrected UMAP remains saved as X_umap_raw.
adata.obsm["X_umap"] = (
    adata.obsm[
        "X_umap_harmony"
    ].copy()
)


# ---------------------------------------------------------------------
# Neighborhood mixing audit
# ---------------------------------------------------------------------

print(
    "Quantifying donor mixing and "
    "anatomical preservation."
)

neighbor_audit = pd.DataFrame(
    [
        audit_neighbors(
            representation_name=(
                "uncorrected_pca"
            ),
            coordinates=pca_coordinates[
                :,
                :N_PCS_NEIGHBORS,
            ],
            sample_labels=sample_labels,
            disease_labels=disease_labels,
            layer_labels=layer_labels,
        ),
        audit_neighbors(
            representation_name=(
                "harmony_pca"
            ),
            coordinates=harmony_coordinates[
                :,
                :N_PCS_NEIGHBORS,
            ],
            sample_labels=sample_labels,
            disease_labels=disease_labels,
            layer_labels=layer_labels,
        ),
    ]
)

neighbor_audit.to_csv(
    NEIGHBOR_AUDIT_TABLE,
    index=False,
)


# ---------------------------------------------------------------------
# Store analysis metadata
# ---------------------------------------------------------------------

adata.uns[
    "gse220442_dimensionality"
] = {
    "pca_genes": number_hvg,
    "pca_components": N_PCS,
    "neighbor_pcs": N_PCS_NEIGHBORS,
    "neighbors": N_NEIGHBORS,
    "random_seed": RANDOM_SEED,
    "harmony_key": sample_column,
    "disease_used_for_integration": False,
    "raw_umap_key": "X_umap_raw",
    "harmony_umap_key": (
        "X_umap_harmony"
    ),
    "inference_coordinate_policy": (
        "Harmony coordinates are not used "
        "for donor-level disease inference"
    ),
}

if adata.n_obs != spots_before:
    raise RuntimeError(
        "Dimensionality reduction unexpectedly "
        "changed the spot count."
    )

if adata.n_vars != genes_before:
    raise RuntimeError(
        "Dimensionality reduction unexpectedly "
        "changed the gene count."
    )


# ---------------------------------------------------------------------
# Create raw-versus-Harmony embedding figure
# ---------------------------------------------------------------------

raw_umap = np.asarray(
    adata.obsm["X_umap_raw"]
)

harmony_umap = np.asarray(
    adata.obsm["X_umap_harmony"]
)

fig, axes = plt.subplots(
    2,
    3,
    figsize=(18, 11),
)

fig.suptitle(
    "GSE220442 uncorrected and donor-Harmony embeddings",
    fontsize=17,
    fontweight="bold",
)

categorical_scatter(
    axes[0, 0],
    raw_umap,
    sample_labels,
    "Uncorrected UMAP: donor",
)

categorical_scatter(
    axes[0, 1],
    raw_umap,
    disease_labels,
    "Uncorrected UMAP: disease group",
)

categorical_scatter(
    axes[0, 2],
    raw_umap,
    layer_labels,
    "Uncorrected UMAP: author layer",
)

categorical_scatter(
    axes[1, 0],
    harmony_umap,
    sample_labels,
    "Harmony UMAP: donor",
)

categorical_scatter(
    axes[1, 1],
    harmony_umap,
    disease_labels,
    "Harmony UMAP: disease group",
)

categorical_scatter(
    axes[1, 2],
    harmony_umap,
    layer_labels,
    "Harmony UMAP: author layer",
)

fig.tight_layout(
    rect=(0, 0, 1, 0.96)
)

fig.savefig(
    EMBEDDING_FIGURE,
    dpi=200,
    bbox_inches="tight",
)

plt.close(fig)


# ---------------------------------------------------------------------
# Create PCA diagnostic figure
# ---------------------------------------------------------------------

association_annotations = list(
    annotation_labels.keys()
)

association_matrix = np.zeros(
    (
        len(association_annotations),
        20,
    ),
    dtype=float,
)

for annotation_index, annotation in enumerate(
    association_annotations
):
    rows = (
        pc_associations.loc[
            pc_associations["annotation"]
            == annotation
        ]
        .sort_values("pc_number")
        .head(20)
    )

    association_matrix[
        annotation_index,
        :,
    ] = rows[
        "eta_squared"
    ].to_numpy()

fig, axes = plt.subplots(
    1,
    2,
    figsize=(15, 5.5),
)

axes[0].bar(
    np.arange(1, 21),
    100.0 * variance_ratio[:20],
    color="#4C78A8",
    label="Individual",
)

axes[0].plot(
    np.arange(1, 21),
    100.0
    * np.cumsum(
        variance_ratio[:20]
    ),
    color="#D95F02",
    marker="o",
    markersize=3,
    label="Cumulative",
)

axes[0].set_xlabel(
    "Principal component"
)

axes[0].set_ylabel(
    "Variance explained (%)"
)

axes[0].set_title(
    "PCA variance explained"
)

axes[0].set_xticks(
    np.arange(1, 21)
)

axes[0].grid(
    axis="y",
    alpha=0.25,
)

axes[0].legend(
    frameon=False,
)

image = axes[1].imshow(
    association_matrix,
    aspect="auto",
    interpolation="nearest",
    cmap="viridis",
    vmin=0.0,
)

axes[1].set_yticks(
    np.arange(
        len(
            association_annotations
        )
    )
)

axes[1].set_yticklabels(
    association_annotations
)

axes[1].set_xticks(
    np.arange(20)
)

axes[1].set_xticklabels(
    [
        f"PC{index}"
        for index in range(1, 21)
    ],
    rotation=45,
    ha="right",
)

axes[1].set_title(
    "Categorical association with PCs (eta-squared)"
)

colorbar = fig.colorbar(
    image,
    ax=axes[1],
    fraction=0.046,
    pad=0.04,
)

colorbar.set_label(
    "Descriptive eta-squared"
)

fig.tight_layout()

fig.savefig(
    PCA_DIAGNOSTIC_FIGURE,
    dpi=200,
    bbox_inches="tight",
)

plt.close(fig)


# ---------------------------------------------------------------------
# Save completed AnnData
# ---------------------------------------------------------------------

adata.write_h5ad(
    OUTPUT_H5AD,
    compression="gzip",
)


# ---------------------------------------------------------------------
# Summarize results
# ---------------------------------------------------------------------

raw_audit = neighbor_audit.loc[
    neighbor_audit["representation"]
    == "uncorrected_pca"
].iloc[0]

harmony_audit = neighbor_audit.loc[
    neighbor_audit["representation"]
    == "harmony_pca"
].iloc[0]

top_pc_donor = (
    pc_associations.loc[
        pc_associations["annotation"]
        == "donor"
    ]
    .sort_values(
        "eta_squared",
        ascending=False,
    )
    .iloc[0]
)

top_pc_disease = (
    pc_associations.loc[
        pc_associations["annotation"]
        == "disease_group"
    ]
    .sort_values(
        "eta_squared",
        ascending=False,
    )
    .iloc[0]
)

top_pc_layer = (
    pc_associations.loc[
        pc_associations["annotation"]
        == "cortical_layer"
    ]
    .sort_values(
        "eta_squared",
        ascending=False,
    )
    .iloc[0]
)


# ---------------------------------------------------------------------
# Write validation report
# ---------------------------------------------------------------------

report_lines = [
    "GSE220442 PCA, HARMONY, AND UMAP VALIDATION",
    "============================================",
    "",
    f"Input normalized AnnData: {INPUT_H5AD}",
    f"Output dimensionality AnnData: {OUTPUT_H5AD}",
    "",
    f"Spots represented: {adata.n_obs:,}",
    f"Genes retained: {adata.n_vars:,}",
    f"Highly variable genes used for PCA: {number_hvg:,}",
    f"Principal components calculated: {N_PCS}",
    f"PCs used for neighborhoods: {N_PCS_NEIGHBORS}",
    f"Neighbors requested: {N_NEIGHBORS}",
    f"Random seed: {RANDOM_SEED}",
    "",
    "Integration design:",
    f"- Harmony batch key: {sample_column}",
    "- Disease status was not supplied to Harmony.",
    "- Cortical-layer labels were not supplied to Harmony.",
    "- Normalized expression values were not altered.",
    "- Both uncorrected and Harmony coordinates were retained.",
    "- Harmony is restricted to visualization and exploratory neighborhoods.",
    "- Donor-level disease inference will use uncorrected expression-derived summaries.",
    "",
    "Uncorrected neighborhood audit:",
    (
        "- Mean same-donor neighbor fraction: "
        f"{raw_audit['mean_same_donor_neighbor_fraction']:.3f}"
    ),
    (
        "- Mean normalized donor entropy: "
        f"{raw_audit['mean_normalized_donor_entropy']:.3f}"
    ),
    (
        "- Mean same-disease neighbor fraction: "
        f"{raw_audit['mean_same_disease_neighbor_fraction']:.3f}"
    ),
    (
        "- Mean same-layer neighbor fraction: "
        f"{raw_audit['mean_same_layer_neighbor_fraction']:.3f}"
    ),
    "",
    "Harmony neighborhood audit:",
    (
        "- Mean same-donor neighbor fraction: "
        f"{harmony_audit['mean_same_donor_neighbor_fraction']:.3f}"
    ),
    (
        "- Mean normalized donor entropy: "
        f"{harmony_audit['mean_normalized_donor_entropy']:.3f}"
    ),
    (
        "- Mean same-disease neighbor fraction: "
        f"{harmony_audit['mean_same_disease_neighbor_fraction']:.3f}"
    ),
    (
        "- Mean same-layer neighbor fraction: "
        f"{harmony_audit['mean_same_layer_neighbor_fraction']:.3f}"
    ),
    "",
    "Strongest descriptive PC associations:",
    (
        f"- Donor: {top_pc_donor['principal_component']} "
        f"(eta-squared = {top_pc_donor['eta_squared']:.3f})"
    ),
    (
        f"- Disease group: {top_pc_disease['principal_component']} "
        f"(eta-squared = {top_pc_disease['eta_squared']:.3f})"
    ),
    (
        f"- Cortical layer: {top_pc_layer['principal_component']} "
        f"(eta-squared = {top_pc_layer['eta_squared']:.3f})"
    ),
    "",
    "Validation checks passed:",
    "- The Script 43 normalized AnnData object was present and reopened.",
    "- The preserved raw-count layer was present.",
    "- All six donors and both disease groups were represented.",
    "- PCA was calculated using only the marked highly variable genes.",
    "- Scaling was performed on a temporary HVG copy.",
    "- The full normalized expression matrix was not modified.",
    "- PCA and Harmony coordinates were finite.",
    "- Harmony output orientation was checked explicitly.",
    "- Uncorrected and Harmony neighborhood graphs were saved separately.",
    "- Uncorrected and Harmony UMAP coordinates were saved separately.",
    "- Donor mixing and anatomical neighborhood preservation were quantified.",
    "- No spots or genes were removed during dimensionality reduction.",
    "",
    "Interpretive scope:",
    "- PCA associations are descriptive and are not disease hypothesis tests.",
    "- Harmony may attenuate true disease structure because donor and disease are partially related.",
    "- Harmony coordinates must not be used as expression values for disease comparisons.",
    "- Program scoring and disease testing will use normalized expression and donor-level summaries.",
    "- Author cortical-layer labels provide anatomical context but were not re-inferred.",
    "",
    f"Python version: {platform.python_version()}",
    f"Scanpy version: {package_version('scanpy')}",
    f"AnnData version: {package_version('anndata')}",
    f"pandas version: {package_version('pandas')}",
    f"NumPy version: {package_version('numpy')}",
    f"scikit-learn version: {package_version('scikit-learn')}",
    f"harmonypy version: {package_version('harmonypy')}",
    f"matplotlib version: {package_version('matplotlib')}",
    "",
    f"Dimensionality AnnData: {OUTPUT_H5AD}",
    f"PCA variance table: {VARIANCE_TABLE}",
    f"PC association table: {PC_ASSOCIATION_TABLE}",
    f"PCA loading table: {LOADING_TABLE}",
    f"Neighbor audit table: {NEIGHBOR_AUDIT_TABLE}",
    f"Embedding figure: {EMBEDDING_FIGURE}",
    f"PCA diagnostic figure: {PCA_DIAGNOSTIC_FIGURE}",
]

VALIDATION_REPORT.write_text(
    "\n".join(report_lines) + "\n",
    encoding="utf-8",
)


# ---------------------------------------------------------------------
# Terminal summary
# ---------------------------------------------------------------------

print(
    "GSE220442 PCA, Harmony, and UMAP completed successfully."
)

print(
    f"Spots represented: {adata.n_obs:,}"
)

print(
    f"Genes retained: {adata.n_vars:,}"
)

print(
    "Same-donor neighbor fraction: "
    f"{raw_audit['mean_same_donor_neighbor_fraction']:.3f} "
    "before Harmony; "
    f"{harmony_audit['mean_same_donor_neighbor_fraction']:.3f} "
    "after Harmony"
)

print(
    "Donor entropy: "
    f"{raw_audit['mean_normalized_donor_entropy']:.3f} "
    "before Harmony; "
    f"{harmony_audit['mean_normalized_donor_entropy']:.3f} "
    "after Harmony"
)

print(
    "Same-layer neighbor fraction: "
    f"{raw_audit['mean_same_layer_neighbor_fraction']:.3f} "
    "before Harmony; "
    f"{harmony_audit['mean_same_layer_neighbor_fraction']:.3f} "
    "after Harmony"
)

print(
    f"Output AnnData: {OUTPUT_H5AD}"
)

print(
    f"Validation report: {VALIDATION_REPORT}"
)

print(
    f"Embedding figure: {EMBEDDING_FIGURE}"
)

print(
    f"PCA diagnostics: {PCA_DIAGNOSTIC_FIGURE}"
)
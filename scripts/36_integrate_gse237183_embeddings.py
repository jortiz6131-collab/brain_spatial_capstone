#!/usr/bin/env python3

from __future__ import annotations

import gc
import platform
from importlib.metadata import version
from pathlib import Path

import anndata as ad
import harmonypy
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.metrics import silhouette_score


INPUT_DIR = Path("data/processed/GSE237183/qc_normalized_samples")
OUTPUT_PATH = Path(
    "data/processed/GSE237183/gse237183_integrated_embedding.h5ad"
)
METADATA_DIR = Path("data/metadata")
TABLE_DIR = Path("results/tables")
FIGURE_DIR = Path("results/figures")

SAMPLE_DESIGN_PATH = METADATA_DIR / "gse237183_sample_design.csv"
FILTER_SUMMARY_PATH = TABLE_DIR / "gse237183_filter_normalization_summary.csv"
HVG_TABLE_PATH = TABLE_DIR / "gse237183_hvg_selection.csv"
PCA_VARIANCE_PATH = TABLE_DIR / "gse237183_pca_variance.csv"
PC_ASSOCIATION_PATH = TABLE_DIR / "gse237183_embedding_pc_associations.csv"
EMBEDDING_SUMMARY_PATH = TABLE_DIR / "gse237183_embedding_assessment_summary.csv"
NEIGHBOR_SUMMARY_PATH = TABLE_DIR / "gse237183_sample_neighbor_mixing.csv"
FIGURE_PATH = FIGURE_DIR / "gse237183_embedding_harmonization_summary.png"
VALIDATION_PATH = METADATA_DIR / "gse237183_embedding_validation.txt"

EXPECTED_SAMPLES = 19
EXPECTED_PATIENTS = 11
EXPECTED_SPOTS = 36_808
EXPECTED_GENES = 21_942
N_HVG = 3_000
N_PCS = 50
N_PCS_NEIGHBORS = 30
N_NEIGHBORS = 15
SILHOUETTE_SAMPLE_SIZE = 5_000
RANDOM_SEED = 0

HARMONY_BATCH_KEY = "gsm"
HARMONY_MAX_ITERATIONS = 20
HARMONY_NCORES = 1

QC_COLUMNS = [
    "total_counts",
    "n_genes_by_counts",
    "pct_counts_mt",
]

DISEASE_COLORS = {
    "IDH-WT glioblastoma": "#d95f02",
    "IDH-mutant glioma": "#1b9e77",
}


def matrix_values(matrix) -> np.ndarray:
    if sparse.issparse(matrix):
        return matrix.data
    return np.asarray(matrix).ravel()


def categorical_eta_squared(
    values: np.ndarray,
    labels: np.ndarray,
) -> float:
    values = np.asarray(values, dtype=float)
    labels = np.asarray(labels, dtype=str)

    finite = np.isfinite(values)
    values = values[finite]
    labels = labels[finite]

    if values.size == 0:
        return np.nan

    overall_mean = float(values.mean())
    total_sum_squares = float(
        np.square(values - overall_mean).sum()
    )

    if total_sum_squares <= 0:
        return 0.0

    between_sum_squares = 0.0

    for label in np.unique(labels):
        group_values = values[labels == label]
        between_sum_squares += group_values.size * (
            float(group_values.mean()) - overall_mean
        ) ** 2

    return float(
        between_sum_squares / total_sum_squares
    )


def safe_spearman(
    values: np.ndarray,
    scores: np.ndarray,
) -> float:
    result = spearmanr(
        values,
        scores,
        nan_policy="omit",
    )

    correlation = float(result.statistic)

    if np.isfinite(correlation):
        return correlation

    return 0.0


def safe_silhouette(
    coordinates: np.ndarray,
    labels: np.ndarray,
) -> float:
    labels = np.asarray(labels, dtype=str)

    if np.unique(labels).size < 2:
        return np.nan

    sample_size = min(
        SILHOUETTE_SAMPLE_SIZE,
        coordinates.shape[0],
    )

    return float(
        silhouette_score(
            coordinates,
            labels,
            metric="euclidean",
            sample_size=sample_size,
            random_state=RANDOM_SEED,
        )
    )


def harmonized_coordinates(
    pca_coordinates: np.ndarray,
    metadata: pd.DataFrame,
) -> np.ndarray:
    harmony_result = harmonypy.run_harmony(
        pca_coordinates,
        metadata,
        HARMONY_BATCH_KEY,
        max_iter_harmony=HARMONY_MAX_ITERATIONS,
        random_state=RANDOM_SEED,
        ncores=HARMONY_NCORES,
        verbose=True,
    )

    corrected = np.asarray(
        harmony_result.Z_corr
    )

    if corrected.shape == pca_coordinates.shape:
        oriented = corrected
    elif corrected.T.shape == pca_coordinates.shape:
        oriented = corrected.T
    else:
        raise RuntimeError(
            "Harmony returned unexpected dimensions: "
            f"input={pca_coordinates.shape}, "
            f"output={corrected.shape}."
        )

    if not np.isfinite(oriented).all():
        raise RuntimeError(
            "Harmony returned nonfinite corrected coordinates."
        )

    return oriented.astype(
        np.float32,
        copy=False,
    )


def nearest_neighbor_fractions(
    distance_matrix,
    labels: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    if not sparse.issparse(distance_matrix):
        raise RuntimeError(
            "The Scanpy neighbor-distance matrix is not sparse."
        )

    distances = distance_matrix.tocsr()

    if distances.shape[0] != distances.shape[1]:
        raise RuntimeError(
            "The neighbor-distance matrix is not square."
        )

    fractions: dict[str, np.ndarray] = {}

    for label_name, label_values in labels.items():
        label_values = np.asarray(
            label_values,
            dtype=str,
        )

        if label_values.size != distances.shape[0]:
            raise RuntimeError(
                "Label count does not match neighbor graph "
                f"for {label_name}."
            )

        values = np.zeros(
            distances.shape[0],
            dtype=float,
        )

        for row_number in range(distances.shape[0]):
            start = distances.indptr[row_number]
            stop = distances.indptr[row_number + 1]
            neighbors = distances.indices[start:stop]
            neighbors = neighbors[
                neighbors != row_number
            ]

            if neighbors.size == 0:
                raise RuntimeError(
                    f"Spot {row_number} has no nonself "
                    "neighbors in the graph."
                )

            values[row_number] = np.mean(
                label_values[neighbors]
                == label_values[row_number]
            )

        fractions[label_name] = values

    return fractions


def embedding_assessment(
    adata: ad.AnnData,
    embedding_name: str,
    coordinates: np.ndarray,
    distance_matrix,
) -> tuple[
    pd.DataFrame,
    dict[str, float],
    dict[str, np.ndarray],
]:
    labels = {
        "sample": (
            adata.obs["gsm"]
            .astype(str)
            .to_numpy()
        ),
        "patient": (
            adata.obs["patient_id"]
            .astype(str)
            .to_numpy()
        ),
        "disease": (
            adata.obs["disease_group"]
            .astype(str)
            .to_numpy()
        ),
    }

    pc_rows: list[dict[str, object]] = []

    assessed_pcs = min(
        N_PCS_NEIGHBORS,
        coordinates.shape[1],
    )

    for pc_index in range(assessed_pcs):
        pc_scores = coordinates[:, pc_index]

        row: dict[str, object] = {
            "embedding": embedding_name,
            "principal_component": pc_index + 1,
            "sample_eta_squared": (
                categorical_eta_squared(
                    pc_scores,
                    labels["sample"],
                )
            ),
            "patient_eta_squared": (
                categorical_eta_squared(
                    pc_scores,
                    labels["patient"],
                )
            ),
            "disease_eta_squared": (
                categorical_eta_squared(
                    pc_scores,
                    labels["disease"],
                )
            ),
        }

        for qc_column in QC_COLUMNS:
            row[
                f"spearman_{qc_column}"
            ] = safe_spearman(
                adata.obs[
                    qc_column
                ].to_numpy(dtype=float),
                pc_scores,
            )

        pc_rows.append(row)

    pc_table = pd.DataFrame(pc_rows)

    neighbor_fractions = nearest_neighbor_fractions(
        distance_matrix,
        labels,
    )

    summary = {
        "sample_silhouette": safe_silhouette(
            coordinates[:, :assessed_pcs],
            labels["sample"],
        ),
        "patient_silhouette": safe_silhouette(
            coordinates[:, :assessed_pcs],
            labels["patient"],
        ),
        "disease_silhouette": safe_silhouette(
            coordinates[:, :assessed_pcs],
            labels["disease"],
        ),
        "mean_same_sample_neighbor_fraction": float(
            neighbor_fractions["sample"].mean()
        ),
        "mean_same_patient_neighbor_fraction": float(
            neighbor_fractions["patient"].mean()
        ),
        "mean_same_disease_neighbor_fraction": float(
            neighbor_fractions["disease"].mean()
        ),
        "mean_sample_eta_squared": float(
            pc_table[
                "sample_eta_squared"
            ].mean()
        ),
        "maximum_sample_eta_squared": float(
            pc_table[
                "sample_eta_squared"
            ].max()
        ),
        "mean_patient_eta_squared": float(
            pc_table[
                "patient_eta_squared"
            ].mean()
        ),
        "maximum_patient_eta_squared": float(
            pc_table[
                "patient_eta_squared"
            ].max()
        ),
        "mean_disease_eta_squared": float(
            pc_table[
                "disease_eta_squared"
            ].mean()
        ),
        "maximum_disease_eta_squared": float(
            pc_table[
                "disease_eta_squared"
            ].max()
        ),
    }

    for qc_column in QC_COLUMNS:
        summary[
            f"maximum_absolute_spearman_{qc_column}"
        ] = float(
            pc_table[
                f"spearman_{qc_column}"
            ].abs().max()
        )

    return (
        pc_table,
        summary,
        neighbor_fractions,
    )


def scatter_by_categories(
    axis,
    coordinates: np.ndarray,
    categories: pd.Series,
    palette: dict[str, object],
    title: str,
    x_label: str,
    y_label: str,
    show_legend: bool,
) -> None:
    category_values = (
        categories.astype(str).to_numpy()
    )

    category_order = (
        categories
        .astype(str)
        .drop_duplicates()
    )

    for category in category_order:
        mask = category_values == category

        axis.scatter(
            coordinates[mask, 0],
            coordinates[mask, 1],
            s=4,
            alpha=0.65,
            linewidths=0,
            rasterized=True,
            color=palette[category],
            label=category,
        )

    axis.set_title(title)
    axis.set_xlabel(x_label)
    axis.set_ylabel(y_label)

    if show_legend:
        axis.legend(
            frameon=False,
            fontsize=7,
            markerscale=2.5,
            ncol=2,
            loc="upper left",
            bbox_to_anchor=(1.01, 1.0),
        )


def main() -> None:
    required_paths = [
        SAMPLE_DESIGN_PATH,
        FILTER_SUMMARY_PATH,
    ]

    for path in required_paths:
        if not path.is_file():
            raise FileNotFoundError(
                f"Required input not found: {path}"
            )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    METADATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )
    TABLE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )
    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    design = pd.read_csv(
        SAMPLE_DESIGN_PATH,
        dtype=str,
    )

    filtering_summary = pd.read_csv(
        FILTER_SUMMARY_PATH
    )

    if design.shape[0] != EXPECTED_SAMPLES:
        raise RuntimeError(
            f"Expected {EXPECTED_SAMPLES} samples; "
            f"found {design.shape[0]}."
        )

    if design["gsm"].duplicated().any():
        raise RuntimeError(
            "The sample design contains "
            "duplicated accessions."
        )

    if (
        design["patient_id"].nunique()
        != EXPECTED_PATIENTS
    ):
        raise RuntimeError(
            f"Expected {EXPECTED_PATIENTS} patients; "
            f"found "
            f"{design['patient_id'].nunique()}."
        )

    if set(design["gsm"]) != set(
        filtering_summary["gsm"]
    ):
        raise RuntimeError(
            "The filtering summary and "
            "sample design differ."
        )

    sample_order = (
        design["gsm"]
        .astype(str)
        .tolist()
    )

    adata_by_sample: dict[
        str,
        ad.AnnData,
    ] = {}

    spatial_metadata: dict[
        str,
        object,
    ] = {}

    reference_var_names: (
        pd.Index | None
    ) = None

    reference_gene_ids: (
        np.ndarray | None
    ) = None

    reference_gene_symbols: (
        np.ndarray | None
    ) = None

    print(
        "Loading normalized samples "
        "for joint embedding."
    )

    for sample_number, gsm in enumerate(
        sample_order,
        start=1,
    ):
        input_path = (
            INPUT_DIR
            / f"{gsm}_spatial_qc_normalized.h5ad"
        )

        if not input_path.is_file():
            raise FileNotFoundError(
                "Normalized AnnData not found: "
                f"{input_path}"
            )

        sample_adata = ad.read_h5ad(
            input_path
        )

        if sample_adata.n_vars != EXPECTED_GENES:
            raise RuntimeError(
                f"Expected {EXPECTED_GENES:,} "
                f"genes for {gsm}; found "
                f"{sample_adata.n_vars:,}."
            )

        if "counts" not in sample_adata.layers:
            raise RuntimeError(
                f"Raw counts layer is missing "
                f"for {gsm}."
            )

        if "spatial" not in sample_adata.obsm:
            raise RuntimeError(
                f"Spatial coordinates are "
                f"missing for {gsm}."
            )

        if gsm not in sample_adata.uns.get(
            "spatial",
            {},
        ):
            raise RuntimeError(
                "Spatial image metadata are "
                f"missing for {gsm}."
            )

        if reference_var_names is None:
            reference_var_names = (
                sample_adata.var_names.copy()
            )

            reference_gene_ids = (
                sample_adata.var["gene_id"]
                .astype(str)
                .to_numpy()
            )

            reference_gene_symbols = (
                sample_adata.var["gene_symbol"]
                .astype(str)
                .to_numpy()
            )

        else:
            if not sample_adata.var_names.equals(
                reference_var_names
            ):
                raise RuntimeError(
                    f"Gene order differs for {gsm}."
                )

            current_gene_ids = (
                sample_adata.var["gene_id"]
                .astype(str)
                .to_numpy()
            )

            if not np.array_equal(
                current_gene_ids,
                reference_gene_ids,
            ):
                raise RuntimeError(
                    "Gene identifiers differ "
                    f"for {gsm}."
                )

            current_gene_symbols = (
                sample_adata.var["gene_symbol"]
                .astype(str)
                .to_numpy()
            )

            if not np.array_equal(
                current_gene_symbols,
                reference_gene_symbols,
            ):
                raise RuntimeError(
                    "Gene symbols differ "
                    f"for {gsm}."
                )

        observed_gsms = (
            sample_adata.obs["gsm"]
            .astype(str)
            .unique()
            .tolist()
        )

        if observed_gsms != [gsm]:
            raise RuntimeError(
                "Unexpected sample labels "
                f"were found in {gsm}."
            )

        spatial_metadata[gsm] = (
            sample_adata.uns[
                "spatial"
            ][gsm]
        )

        adata_by_sample[gsm] = sample_adata

        print(
            f"[{sample_number:02d}/"
            f"{EXPECTED_SAMPLES}] {gsm}: "
            f"{sample_adata.n_obs:,} spots x "
            f"{sample_adata.n_vars:,} genes"
        )

    combined = ad.concat(
        adata_by_sample,
        axis=0,
        join="inner",
        merge="same",
        uns_merge=None,
        label="concatenated_sample",
        index_unique="-",
        pairwise=False,
    )

    combined.uns["spatial"] = (
        spatial_metadata
    )

    combined.obs_names_make_unique()

    del adata_by_sample
    gc.collect()

    if combined.shape != (
        EXPECTED_SPOTS,
        EXPECTED_GENES,
    ):
        raise RuntimeError(
            "Unexpected combined dimensions: "
            f"expected "
            f"{(EXPECTED_SPOTS, EXPECTED_GENES)}, "
            f"found {combined.shape}."
        )

    if not combined.obs_names.is_unique:
        raise RuntimeError(
            "The combined spot identifiers "
            "are not unique."
        )

    if combined.obs["gsm"].isna().any():
        raise RuntimeError(
            "The combined object contains "
            "missing sample labels."
        )

    if combined.obs[
        "patient_id"
    ].isna().any():
        raise RuntimeError(
            "The combined object contains "
            "missing patient labels."
        )

    if combined.obs[
        "disease_group"
    ].isna().any():
        raise RuntimeError(
            "The combined object contains "
            "missing disease labels."
        )

    if (
        combined.obs["gsm"]
        .astype(str)
        .nunique()
        != EXPECTED_SAMPLES
    ):
        raise RuntimeError(
            "The combined object does not "
            "contain all samples."
        )

    if (
        combined.obs["patient_id"]
        .astype(str)
        .nunique()
        != EXPECTED_PATIENTS
    ):
        raise RuntimeError(
            "The combined object does not "
            "contain all patients."
        )

    raw_values = matrix_values(
        combined.layers["counts"]
    )

    if not np.isfinite(raw_values).all():
        raise RuntimeError(
            "The combined raw counts layer "
            "contains nonfinite values."
        )

    if (raw_values < 0).any():
        raise RuntimeError(
            "The combined raw counts layer "
            "contains negative values."
        )

    if not np.allclose(
        raw_values,
        np.rint(raw_values),
        rtol=0.0,
        atol=1e-8,
    ):
        raise RuntimeError(
            "The combined raw counts layer "
            "is not integer-valued."
        )

    normalized_values = matrix_values(
        combined.X
    )

    if not np.isfinite(
        normalized_values
    ).all():
        raise RuntimeError(
            "The combined normalized matrix "
            "contains nonfinite values."
        )

    if (normalized_values < 0).any():
        raise RuntimeError(
            "The combined normalized matrix "
            "contains negative values."
        )

    print(
        "Selecting batch-aware highly "
        "variable genes."
    )

    sc.pp.highly_variable_genes(
        combined,
        n_top_genes=N_HVG,
        flavor="seurat",
        batch_key=HARMONY_BATCH_KEY,
        subset=False,
        inplace=True,
    )

    hvg_count = int(
        combined.var[
            "highly_variable"
        ].sum()
    )

    if hvg_count != N_HVG:
        raise RuntimeError(
            f"Expected {N_HVG:,} HVGs; "
            f"selected {hvg_count:,}."
        )

    hvg_columns = [
        "gene_id",
        "gene_symbol",
        "highly_variable",
        "highly_variable_rank",
        "highly_variable_nbatches",
        "means",
        "dispersions",
        "dispersions_norm",
    ]

    available_hvg_columns = [
        column
        for column in hvg_columns
        if column in combined.var.columns
    ]

    hvg_table = combined.var[
        available_hvg_columns
    ].copy()

    hvg_table.insert(
        0,
        "analysis_gene_name",
        combined.var_names.astype(str),
    )

    hvg_sort_columns = [
        "highly_variable"
    ]

    hvg_sort_ascending = [
        False
    ]

    if (
        "highly_variable_rank"
        in hvg_table.columns
    ):
        hvg_sort_columns.append(
            "highly_variable_rank"
        )
        hvg_sort_ascending.append(
            True
        )

    hvg_table.sort_values(
        hvg_sort_columns,
        ascending=hvg_sort_ascending,
        na_position="last",
        inplace=True,
    )

    hvg_table.to_csv(
        HVG_TABLE_PATH,
        index=False,
    )

    print(
        "Calculating scaled PCA from "
        "the selected genes."
    )

    hvg_mask = combined.var[
        "highly_variable"
    ].to_numpy(dtype=bool)

    pca_input = combined[
        :,
        hvg_mask,
    ].copy()

    sc.pp.scale(
        pca_input,
        zero_center=True,
        max_value=10,
    )

    sc.tl.pca(
        pca_input,
        n_comps=N_PCS,
        zero_center=True,
        svd_solver="arpack",
        random_state=RANDOM_SEED,
    )

    combined.obsm["X_pca"] = (
        pca_input.obsm["X_pca"].astype(
            np.float32,
            copy=False,
        )
    )

    combined.uns["pca"] = (
        pca_input.uns["pca"].copy()
    )

    full_loadings = np.zeros(
        (
            combined.n_vars,
            N_PCS,
        ),
        dtype=np.float32,
    )

    full_loadings[
        hvg_mask,
        :,
    ] = pca_input.varm[
        "PCs"
    ].astype(
        np.float32,
        copy=False,
    )

    combined.varm["PCs"] = (
        full_loadings
    )

    pca_variance = pd.DataFrame(
        {
            "principal_component": (
                np.arange(
                    1,
                    N_PCS + 1,
                )
            ),
            "variance": (
                combined.uns[
                    "pca"
                ]["variance"]
            ),
            "variance_ratio": (
                combined.uns[
                    "pca"
                ]["variance_ratio"]
            ),
            "cumulative_variance_ratio": (
                np.cumsum(
                    combined.uns[
                        "pca"
                    ]["variance_ratio"]
                )
            ),
        }
    )

    pca_variance.to_csv(
        PCA_VARIANCE_PATH,
        index=False,
    )

    del pca_input
    del full_loadings
    gc.collect()

    print(
        "Running Harmony directly on the "
        "uncorrected PCA coordinates."
    )

    combined.obsm[
        "X_pca_harmony"
    ] = harmonized_coordinates(
        combined.obsm["X_pca"],
        combined.obs,
    )

    correction_rms = float(
        np.sqrt(
            np.mean(
                np.square(
                    combined.obsm[
                        "X_pca_harmony"
                    ]
                    - combined.obsm[
                        "X_pca"
                    ]
                )
            )
        )
    )

    if correction_rms <= 0:
        raise RuntimeError(
            "Harmony did not modify "
            "the PCA coordinates."
        )

    print(
        "Constructing uncorrected and "
        "Harmony-corrected neighbor "
        "graphs and UMAPs."
    )

    sc.pp.neighbors(
        combined,
        n_neighbors=N_NEIGHBORS,
        n_pcs=N_PCS_NEIGHBORS,
        use_rep="X_pca",
        random_state=RANDOM_SEED,
        key_added="neighbors_uncorrected",
    )

    sc.tl.umap(
        combined,
        neighbors_key=(
            "neighbors_uncorrected"
        ),
        random_state=RANDOM_SEED,
    )

    combined.obsm[
        "X_umap_uncorrected"
    ] = combined.obsm[
        "X_umap"
    ].copy()

    sc.pp.neighbors(
        combined,
        n_neighbors=N_NEIGHBORS,
        n_pcs=N_PCS_NEIGHBORS,
        use_rep="X_pca_harmony",
        random_state=RANDOM_SEED,
        key_added="neighbors_harmony",
    )

    sc.tl.umap(
        combined,
        neighbors_key="neighbors_harmony",
        random_state=RANDOM_SEED,
    )

    combined.obsm[
        "X_umap_harmony"
    ] = combined.obsm[
        "X_umap"
    ].copy()

    print(
        "Quantifying sample, patient, "
        "disease, and QC associations."
    )

    uncorrected_results = (
        embedding_assessment(
            combined,
            "Uncorrected PCA",
            combined.obsm["X_pca"],
            combined.obsp[
                combined.uns[
                    "neighbors_uncorrected"
                ]["distances_key"]
            ],
        )
    )

    (
        uncorrected_pc_table,
        uncorrected_summary,
        uncorrected_neighbors,
    ) = uncorrected_results

    harmony_results = embedding_assessment(
        combined,
        "Harmony PCA",
        combined.obsm[
            "X_pca_harmony"
        ],
        combined.obsp[
            combined.uns[
                "neighbors_harmony"
            ]["distances_key"]
        ],
    )

    (
        harmony_pc_table,
        harmony_summary,
        harmony_neighbors,
    ) = harmony_results

    pc_associations = pd.concat(
        [
            uncorrected_pc_table,
            harmony_pc_table,
        ],
        ignore_index=True,
    )

    pc_associations.to_csv(
        PC_ASSOCIATION_PATH,
        index=False,
    )

    embedding_summary = pd.DataFrame(
        [
            {
                "embedding": (
                    "Uncorrected PCA"
                ),
                **uncorrected_summary,
            },
            {
                "embedding": (
                    "Harmony PCA"
                ),
                **harmony_summary,
            },
        ]
    )

    embedding_summary[
        "harmony_rms_coordinate_change"
    ] = [
        np.nan,
        correction_rms,
    ]

    embedding_summary.to_csv(
        EMBEDDING_SUMMARY_PATH,
        index=False,
    )

    neighbor_table = combined.obs[
        [
            "gsm",
            "patient_id",
            "disease_group",
        ]
    ].copy()

    neighbor_table[
        "uncorrected_same_sample_fraction"
    ] = uncorrected_neighbors[
        "sample"
    ]

    neighbor_table[
        "harmony_same_sample_fraction"
    ] = harmony_neighbors[
        "sample"
    ]

    neighbor_table[
        "uncorrected_same_patient_fraction"
    ] = uncorrected_neighbors[
        "patient"
    ]

    neighbor_table[
        "harmony_same_patient_fraction"
    ] = harmony_neighbors[
        "patient"
    ]

    neighbor_table[
        "uncorrected_same_disease_fraction"
    ] = uncorrected_neighbors[
        "disease"
    ]

    neighbor_table[
        "harmony_same_disease_fraction"
    ] = harmony_neighbors[
        "disease"
    ]

    sample_neighbor_summary = (
        neighbor_table.groupby(
            [
                "gsm",
                "patient_id",
                "disease_group",
            ],
            observed=True,
        )
        .mean(numeric_only=True)
        .reset_index()
    )

    sample_neighbor_summary.to_csv(
        NEIGHBOR_SUMMARY_PATH,
        index=False,
    )

    combined.uns[
        "embedding_analysis"
    ] = {
        "highly_variable_gene_method": (
            "Scanpy seurat dispersion "
            "with GSM batch key"
        ),
        "highly_variable_genes": N_HVG,
        "pca_components": N_PCS,
        "neighbor_pcs": (
            N_PCS_NEIGHBORS
        ),
        "neighbors_per_spot": (
            N_NEIGHBORS
        ),
        "harmony_batch_key": (
            HARMONY_BATCH_KEY
        ),
        "harmony_max_iterations": (
            HARMONY_MAX_ITERATIONS
        ),
        "harmony_random_seed": (
            RANDOM_SEED
        ),
        "harmony_ncores": (
            HARMONY_NCORES
        ),
        "harmony_rms_coordinate_change": (
            correction_rms
        ),
        "scope": (
            "Harmony-corrected coordinates "
            "are for exploratory embedding "
            "and neighbor analyses; "
            "patient-aware inference must "
            "use appropriate unintegrated "
            "expression models."
        ),
    }

    sample_palette_values = (
        plt.get_cmap("tab20")(
            np.linspace(
                0,
                1,
                EXPECTED_SAMPLES,
            )
        )
    )

    sample_palette = {
        gsm: sample_palette_values[index]
        for index, gsm in enumerate(
            sample_order
        )
    }

    figure, axes = plt.subplots(
        2,
        3,
        figsize=(19, 12),
        constrained_layout=True,
    )

    scatter_by_categories(
        axes[0, 0],
        combined.obsm["X_pca"],
        combined.obs["gsm"],
        sample_palette,
        "Uncorrected PCA by sample",
        "PC1",
        "PC2",
        False,
    )

    scatter_by_categories(
        axes[0, 1],
        combined.obsm[
            "X_pca_harmony"
        ],
        combined.obs["gsm"],
        sample_palette,
        "Harmony-corrected PCA by sample",
        "Harmony PC1",
        "Harmony PC2",
        True,
    )

    axes[0, 2].bar(
        pca_variance[
            "principal_component"
        ].iloc[:20],
        100.0
        * pca_variance[
            "variance_ratio"
        ].iloc[:20],
        color="#3182bd",
    )

    axes[0, 2].set_title(
        "PCA scree plot"
    )
    axes[0, 2].set_xlabel(
        "Principal component"
    )
    axes[0, 2].set_ylabel(
        "Variance explained (%)"
    )

    scatter_by_categories(
        axes[1, 0],
        combined.obsm[
            "X_umap_uncorrected"
        ],
        combined.obs[
            "disease_group"
        ],
        DISEASE_COLORS,
        "Uncorrected UMAP by disease group",
        "UMAP1",
        "UMAP2",
        False,
    )

    scatter_by_categories(
        axes[1, 1],
        combined.obsm[
            "X_umap_harmony"
        ],
        combined.obs[
            "disease_group"
        ],
        DISEASE_COLORS,
        "Harmony-corrected UMAP "
        "by disease group",
        "UMAP1",
        "UMAP2",
        True,
    )

    metric_names = [
        "Sample silhouette",
        "Same-sample neighbors",
        "Mean sample eta-squared",
        "Disease silhouette",
    ]

    uncorrected_metrics = [
        uncorrected_summary[
            "sample_silhouette"
        ],
        uncorrected_summary[
            "mean_same_sample_neighbor_fraction"
        ],
        uncorrected_summary[
            "mean_sample_eta_squared"
        ],
        uncorrected_summary[
            "disease_silhouette"
        ],
    ]

    harmony_metrics = [
        harmony_summary[
            "sample_silhouette"
        ],
        harmony_summary[
            "mean_same_sample_neighbor_fraction"
        ],
        harmony_summary[
            "mean_sample_eta_squared"
        ],
        harmony_summary[
            "disease_silhouette"
        ],
    ]

    metric_positions = np.arange(
        len(metric_names)
    )

    axes[1, 2].bar(
        metric_positions - 0.18,
        uncorrected_metrics,
        width=0.36,
        color="#969696",
        label="Uncorrected PCA",
    )

    axes[1, 2].bar(
        metric_positions + 0.18,
        harmony_metrics,
        width=0.36,
        color="#756bb1",
        label="Harmony PCA",
    )

    axes[1, 2].axhline(
        0,
        color="black",
        linewidth=0.7,
    )

    axes[1, 2].set_xticks(
        metric_positions
    )

    axes[1, 2].set_xticklabels(
        metric_names,
        rotation=25,
        ha="right",
    )

    axes[1, 2].set_title(
        "Embedding association metrics"
    )

    axes[1, 2].set_ylabel(
        "Metric value"
    )

    axes[1, 2].legend(
        frameon=False
    )

    figure.suptitle(
        "GSE237183 expression structure "
        "before and after sample harmonization",
        fontsize=18,
        fontweight="bold",
    )

    figure.savefig(
        FIGURE_PATH,
        dpi=220,
        bbox_inches="tight",
    )

    plt.close(figure)

    combined.write_h5ad(
        OUTPUT_PATH,
        compression="gzip",
    )

    saved = ad.read_h5ad(
        OUTPUT_PATH,
        backed="r",
    )

    try:
        if saved.shape != combined.shape:
            raise RuntimeError(
                "Saved integrated dimensions "
                "changed."
            )

        if "counts" not in saved.layers:
            raise RuntimeError(
                "The saved integrated object "
                "lacks raw counts."
            )

        for key in [
            "X_pca",
            "X_pca_harmony",
            "X_umap_uncorrected",
            "X_umap_harmony",
            "spatial",
        ]:
            if key not in saved.obsm:
                raise RuntimeError(
                    "The saved integrated object "
                    f"lacks obsm['{key}']."
                )

        if (
            "highly_variable"
            not in saved.var.columns
        ):
            raise RuntimeError(
                "The saved integrated object "
                "lacks HVG annotations."
            )

        if (
            "embedding_analysis"
            not in saved.uns
        ):
            raise RuntimeError(
                "The saved integrated object "
                "lacks method metadata."
            )

    finally:
        saved.file.close()

    maximum_uncorrected_qc = max(
        uncorrected_summary[key]
        for key in uncorrected_summary
        if key.startswith(
            "maximum_absolute_spearman_"
        )
    )

    maximum_harmony_qc = max(
        harmony_summary[key]
        for key in harmony_summary
        if key.startswith(
            "maximum_absolute_spearman_"
        )
    )

    validation_lines = [
        (
            "GSE237183 JOINT EMBEDDING "
            "AND HARMONY VALIDATION"
        ),
        (
            "=============================="
            "=================="
        ),
        "",
        (
            "Input samples: "
            f"{combined.obs['gsm'].astype(str).nunique()}"
        ),
        (
            "Input patients: "
            f"{combined.obs['patient_id'].astype(str).nunique()}"
        ),
        f"Input spots: {combined.n_obs:,}",
        f"Input genes: {combined.n_vars:,}",
        (
            "Batch-aware highly variable genes: "
            f"{hvg_count:,}"
        ),
        (
            "PCA components calculated: "
            f"{N_PCS}"
        ),
        (
            "PCs used for neighbors and assessment: "
            f"{N_PCS_NEIGHBORS}"
        ),
        (
            "Neighbors per spot: "
            f"{N_NEIGHBORS}"
        ),
        (
            "Harmony batch variable: "
            f"{HARMONY_BATCH_KEY}"
        ),
        (
            "Harmony RMS coordinate change: "
            f"{correction_rms:.6f}"
        ),
        (
            "PC1 variance explained: "
            f"{100.0 * pca_variance.loc[0, 'variance_ratio']:.2f}%"
        ),
        (
            "PC2 variance explained: "
            f"{100.0 * pca_variance.loc[1, 'variance_ratio']:.2f}%"
        ),
        (
            "First 10 PCs cumulative variance: "
            f"{100.0 * pca_variance.loc[9, 'cumulative_variance_ratio']:.2f}%"
        ),
        "",
        "Uncorrected PCA assessment:",
        (
            "- Sample silhouette: "
            f"{uncorrected_summary['sample_silhouette']:.4f}"
        ),
        (
            "- Patient silhouette: "
            f"{uncorrected_summary['patient_silhouette']:.4f}"
        ),
        (
            "- Disease-group silhouette: "
            f"{uncorrected_summary['disease_silhouette']:.4f}"
        ),
        (
            "- Mean same-sample neighbor fraction: "
            f"{uncorrected_summary['mean_same_sample_neighbor_fraction']:.4f}"
        ),
        (
            "- Mean same-patient neighbor fraction: "
            f"{uncorrected_summary['mean_same_patient_neighbor_fraction']:.4f}"
        ),
        (
            "- Mean same-disease neighbor fraction: "
            f"{uncorrected_summary['mean_same_disease_neighbor_fraction']:.4f}"
        ),
        (
            "- Maximum absolute PC/QC "
            "Spearman correlation: "
            f"{maximum_uncorrected_qc:.4f}"
        ),
        "",
        "Harmony PCA assessment:",
        (
            "- Sample silhouette: "
            f"{harmony_summary['sample_silhouette']:.4f}"
        ),
        (
            "- Patient silhouette: "
            f"{harmony_summary['patient_silhouette']:.4f}"
        ),
        (
            "- Disease-group silhouette: "
            f"{harmony_summary['disease_silhouette']:.4f}"
        ),
        (
            "- Mean same-sample neighbor fraction: "
            f"{harmony_summary['mean_same_sample_neighbor_fraction']:.4f}"
        ),
        (
            "- Mean same-patient neighbor fraction: "
            f"{harmony_summary['mean_same_patient_neighbor_fraction']:.4f}"
        ),
        (
            "- Mean same-disease neighbor fraction: "
            f"{harmony_summary['mean_same_disease_neighbor_fraction']:.4f}"
        ),
        (
            "- Maximum absolute PC/QC "
            "Spearman correlation: "
            f"{maximum_harmony_qc:.4f}"
        ),
        "",
        "Validation checks passed:",
        (
            "- All 19 normalized sample objects "
            "were present and readable."
        ),
        (
            "- Gene identifiers, symbols, and "
            "ordering agreed across all samples."
        ),
        (
            "- Exactly 36,808 retained spots and "
            "21,942 filtered genes were combined."
        ),
        (
            "- Raw counts remained finite, "
            "nonnegative, integer-valued, and preserved."
        ),
        (
            "- Normalized log1p expression remained "
            "finite and nonnegative."
        ),
        (
            "- Exactly 3,000 HVGs were selected "
            "with sample-aware ranking."
        ),
        (
            "- PCA used only the scaled highly "
            "variable genes."
        ),
        (
            "- Harmony was called directly and "
            "returned one corrected row per spot."
        ),
        (
            "- Both uncorrected and corrected "
            "neighbor graphs and UMAPs were retained."
        ),
        (
            "- Sample, patient, disease-group, and "
            "QC associations were quantified."
        ),
        (
            "- Disease group and patient identity "
            "were not Harmony correction covariates."
        ),
        (
            "- Spatial coordinates and per-sample "
            "image metadata were retained."
        ),
        (
            "- The saved integrated object was "
            "reopened and structurally verified."
        ),
        "",
        "Interpretive scope:",
        (
            "- Harmony-corrected coordinates are "
            "intended for exploratory visualization "
            "and neighbor analyses."
        ),
        (
            "- Patient-aware downstream inference "
            "must not treat individual spots as "
            "independent biological replicates."
        ),
        (
            "- Corrected and uncorrected results "
            "should be compared before biological "
            "interpretation."
        ),
        "",
        (
            "Python version: "
            f"{platform.python_version()}"
        ),
        (
            "Scanpy version: "
            f"{sc.__version__}"
        ),
        (
            "AnnData version: "
            f"{ad.__version__}"
        ),
        (
            "HarmonyPy version: "
            f"{version('harmonypy')}"
        ),
        (
            "pandas version: "
            f"{pd.__version__}"
        ),
        (
            "NumPy version: "
            f"{np.__version__}"
        ),
        "",
        (
            "Integrated AnnData: "
            f"{OUTPUT_PATH.resolve()}"
        ),
        (
            "HVG table: "
            f"{HVG_TABLE_PATH.resolve()}"
        ),
        (
            "PCA variance table: "
            f"{PCA_VARIANCE_PATH.resolve()}"
        ),
        (
            "PC association table: "
            f"{PC_ASSOCIATION_PATH.resolve()}"
        ),
        (
            "Embedding summary table: "
            f"{EMBEDDING_SUMMARY_PATH.resolve()}"
        ),
        (
            "Sample neighbor table: "
            f"{NEIGHBOR_SUMMARY_PATH.resolve()}"
        ),
        (
            "Summary figure: "
            f"{FIGURE_PATH.resolve()}"
        ),
    ]

    VALIDATION_PATH.write_text(
        "\n".join(validation_lines) + "\n",
        encoding="utf-8",
    )

    print(
        "GSE237183 joint embedding and "
        "Harmony assessment completed successfully."
    )

    print(
        "Combined dimensions: "
        f"{combined.n_obs:,} spots x "
        f"{combined.n_vars:,} genes"
    )

    print(
        f"Highly variable genes: "
        f"{hvg_count:,}"
    )

    print(
        "Harmony RMS coordinate change: "
        f"{correction_rms:.6f}"
    )

    print(
        "Mean same-sample neighbor fraction: "
        f"{uncorrected_summary['mean_same_sample_neighbor_fraction']:.3f} "
        "before, "
        f"{harmony_summary['mean_same_sample_neighbor_fraction']:.3f} "
        "after Harmony"
    )

    print(
        "Disease-group silhouette: "
        f"{uncorrected_summary['disease_silhouette']:.3f} "
        "before, "
        f"{harmony_summary['disease_silhouette']:.3f} "
        "after Harmony"
    )

    print(
        "Integrated AnnData: "
        f"{OUTPUT_PATH.resolve()}"
    )

    print(
        "Validation report: "
        f"{VALIDATION_PATH.resolve()}"
    )

    print(
        "Summary figure: "
        f"{FIGURE_PATH.resolve()}"
    )


if __name__ == "__main__":
    main()
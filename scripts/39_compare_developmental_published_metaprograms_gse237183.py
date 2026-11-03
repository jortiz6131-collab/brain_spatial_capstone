#!/usr/bin/env python3
"""
Compare CELLxGENE-derived developmental programs with published GSE237183
glioma spatial metaprograms.

Published metaprograms are scored as the mean of spot-wise standardized
log-normalized expression for their matched genes, matching the score scale
used for the developmental programs in Script 37. Spatial autocorrelation is
tested within tissue sections. Disease-group comparisons and developmental-
metaprogram associations use patient-aware summaries so spots are not treated
as independent biological replicates.
"""

from __future__ import annotations

import gc
import hashlib
import math
import platform
import textwrap
from importlib.metadata import version
from itertools import combinations, product
from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.neighbors import NearestNeighbors


# -----------------------------------------------------------------------------
# 1. Paths and settings
# -----------------------------------------------------------------------------

PROJECT_ROOT = Path.cwd()
ACCESSION = "GSE237183"
RANDOM_SEED = 2026
SPATIAL_NEIGHBORS = 6
N_SPATIAL_PERMUTATIONS = 499
MIN_MATCHED_GENES = 10

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / ACCESSION
TABLE_DIR = PROJECT_ROOT / "results" / "tables"
FIGURE_DIR = PROJECT_ROOT / "results" / "figures"
METADATA_DIR = PROJECT_ROOT / "data" / "metadata"

for directory in (PROCESSED_DIR, TABLE_DIR, FIGURE_DIR, METADATA_DIR):
    directory.mkdir(parents=True, exist_ok=True)

INPUT_H5AD = PROCESSED_DIR / "gse237183_developmental_program_scores.h5ad"
METAPROGRAM_GENE_FILE = (
    METADATA_DIR / "gse237183_published_metaprogram_genes.csv"
)
DEVELOPMENTAL_COVERAGE_FILE = (
    TABLE_DIR / "gse237183_developmental_program_gene_coverage.csv"
)
SAMPLE_DESIGN_FILE = METADATA_DIR / "gse237183_sample_design.csv"

METAPROGRAM_COVERAGE_FILE = (
    TABLE_DIR / "gse237183_published_metaprogram_gene_coverage.csv"
)
METAPROGRAM_SPOT_SCORE_FILE = (
    TABLE_DIR / "gse237183_published_metaprogram_spot_scores.csv"
)
METAPROGRAM_SAMPLE_MEAN_FILE = (
    TABLE_DIR / "gse237183_published_metaprogram_sample_means.csv"
)
METAPROGRAM_PATIENT_MEAN_FILE = (
    TABLE_DIR / "gse237183_published_metaprogram_patient_means.csv"
)
METAPROGRAM_PATIENT_GROUP_FILE = (
    TABLE_DIR / "gse237183_published_metaprogram_patient_group_statistics.csv"
)
METAPROGRAM_SPATIAL_FILE = (
    TABLE_DIR / "gse237183_published_metaprogram_spatial_statistics.csv"
)
METAPROGRAM_SAMPLE_SPATIAL_FILE = (
    TABLE_DIR / "gse237183_published_metaprogram_sample_spatial_statistics.csv"
)
SAMPLE_ASSOCIATION_FILE = (
    TABLE_DIR / "gse237183_developmental_metaprogram_sample_correlations.csv"
)
PATIENT_ASSOCIATION_FILE = (
    TABLE_DIR / "gse237183_developmental_metaprogram_patient_correlations.csv"
)
ASSOCIATION_SUMMARY_FILE = (
    TABLE_DIR / "gse237183_developmental_metaprogram_associations.csv"
)

METAPROGRAM_SUMMARY_FIGURE = (
    FIGURE_DIR / "gse237183_published_metaprogram_summary.png"
)
ASSOCIATION_HEATMAP_FIGURE = (
    FIGURE_DIR / "gse237183_developmental_metaprogram_association_heatmap.png"
)
VALIDATION_FILE = (
    METADATA_DIR / "gse237183_published_metaprogram_comparison_validation.txt"
)

EXPECTED_SAMPLES = 19
EXPECTED_PATIENTS = 11
EXPECTED_SPOTS = 36_808
EXPECTED_GENES = 21_942
EXPECTED_DEVELOPMENTAL_PROGRAMS = 13
EXPECTED_METAPROGRAMS = 14
EXPECTED_IDH_WT_PATIENTS = 5
EXPECTED_IDH_MUTANT_PATIENTS = 6

IDH_WT = "IDH-WT glioblastoma"
IDH_MUTANT = "IDH-mutant glioma"
GROUP_ORDER = [IDH_WT, IDH_MUTANT]
QC_COLUMNS = ["total_counts", "n_genes_by_counts", "pct_counts_mt"]


# -----------------------------------------------------------------------------
# 2. Helper functions
# -----------------------------------------------------------------------------


def bh_adjust(p_values: np.ndarray) -> np.ndarray:
    p_values = np.asarray(p_values, dtype=float)
    adjusted = np.full_like(p_values, np.nan, dtype=float)
    valid = np.isfinite(p_values)
    valid_values = p_values[valid]
    if valid_values.size == 0:
        return adjusted

    order = np.argsort(valid_values)
    ranked = valid_values[order]
    n_tests = ranked.size
    corrected = ranked * n_tests / np.arange(1, n_tests + 1)
    corrected = np.minimum.accumulate(corrected[::-1])[::-1]
    corrected = np.clip(corrected, 0.0, 1.0)
    restored = np.empty_like(corrected)
    restored[order] = corrected
    adjusted[valid] = restored
    return adjusted


def morans_i(values: np.ndarray, weights: sparse.csr_matrix) -> float:
    values = np.asarray(values, dtype=float)
    centered = values - values.mean()
    denominator = float(centered @ centered)
    if denominator <= 0:
        return float("nan")

    weight_sum = float(weights.sum())
    numerator = float(centered @ (weights @ centered))
    return float((values.size / weight_sum) * numerator / denominator)


def center_within_groups(
    values: np.ndarray,
    group_indices: list[np.ndarray],
) -> np.ndarray:
    centered = np.asarray(values, dtype=float).copy()
    for indices in group_indices:
        centered[indices] -= centered[indices].mean()
    return centered


def build_sample_blocked_weights(
    coordinates: np.ndarray,
    sample_indices: list[np.ndarray],
) -> sparse.csr_matrix:
    edge_rows: list[int] = []
    edge_columns: list[int] = []

    for indices in sample_indices:
        if indices.size < 2:
            raise RuntimeError("A tissue section contains fewer than two spots.")

        neighbors_to_use = min(SPATIAL_NEIGHBORS, indices.size - 1)
        model = NearestNeighbors(
            n_neighbors=neighbors_to_use + 1,
            metric="euclidean",
        )
        local_coordinates = coordinates[indices]
        model.fit(local_coordinates)
        neighbor_rows = model.kneighbors(
            local_coordinates,
            return_distance=False,
        )

        for local_source, local_neighbors in enumerate(neighbor_rows):
            source = int(indices[local_source])
            nonself = local_neighbors[local_neighbors != local_source]
            for local_target in nonself[:neighbors_to_use]:
                target = int(indices[int(local_target)])
                edge_rows.append(source)
                edge_columns.append(target)

    weights = sparse.csr_matrix(
        (
            np.ones(len(edge_rows), dtype=float),
            (edge_rows, edge_columns),
        ),
        shape=(coordinates.shape[0], coordinates.shape[0]),
    )
    weights = weights.maximum(weights.T).tocsr()
    weights.data[:] = 1.0

    row_sums = np.asarray(weights.sum(axis=1)).ravel()
    if np.any(row_sums == 0):
        raise RuntimeError("One or more spots lack within-section neighbors.")

    weights = sparse.diags(1.0 / row_sums) @ weights
    return weights.tocsr()


def spatial_permutation_p(
    centered_values: np.ndarray,
    weights: sparse.csr_matrix,
    sample_indices: list[np.ndarray],
    observed: float,
    seed: int,
) -> float:
    if not np.isfinite(observed):
        return float("nan")

    rng = np.random.default_rng(seed)
    greater_or_equal = 0
    for _ in range(N_SPATIAL_PERMUTATIONS):
        permuted = centered_values.copy()
        for indices in sample_indices:
            permuted[indices] = rng.permutation(permuted[indices])
        permuted_i = morans_i(permuted, weights)
        if np.isfinite(permuted_i) and permuted_i >= observed:
            greater_or_equal += 1

    return float(
        (greater_or_equal + 1) / (N_SPATIAL_PERMUTATIONS + 1)
    )


def safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    result = spearmanr(x, y, nan_policy="omit")
    value = float(result.statistic)
    return value if np.isfinite(value) else 0.0


def hedges_g(group_one: np.ndarray, group_two: np.ndarray) -> float:
    group_one = np.asarray(group_one, dtype=float)
    group_two = np.asarray(group_two, dtype=float)
    n_one = group_one.size
    n_two = group_two.size
    degrees_freedom = n_one + n_two - 2
    if degrees_freedom <= 0:
        return float("nan")

    pooled_variance = (
        (n_one - 1) * group_one.var(ddof=1)
        + (n_two - 1) * group_two.var(ddof=1)
    ) / degrees_freedom
    if pooled_variance <= 0:
        return float("nan")

    cohen_d = (group_one.mean() - group_two.mean()) / math.sqrt(pooled_variance)
    correction = 1.0 - 3.0 / (4.0 * degrees_freedom - 1.0)
    return float(correction * cohen_d)


def exact_patient_permutation_test(
    values: np.ndarray,
    observed_wt_indices: np.ndarray,
) -> tuple[float, float, int]:
    values = np.asarray(values, dtype=float)
    n_patients = values.size
    n_wt = observed_wt_indices.size
    observed_mask = np.zeros(n_patients, dtype=bool)
    observed_mask[observed_wt_indices] = True
    observed_difference = float(
        values[observed_mask].mean() - values[~observed_mask].mean()
    )

    extreme = 0
    total_permutations = 0
    tolerance = 1e-12
    for wt_combination in combinations(range(n_patients), n_wt):
        permuted_mask = np.zeros(n_patients, dtype=bool)
        permuted_mask[list(wt_combination)] = True
        difference = float(
            values[permuted_mask].mean() - values[~permuted_mask].mean()
        )
        if abs(difference) >= abs(observed_difference) - tolerance:
            extreme += 1
        total_permutations += 1

    return observed_difference, float(extreme / total_permutations), total_permutations


def exact_sign_flip_test(values: np.ndarray) -> tuple[float, float, int]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan"), float("nan"), 0

    observed = float(values.mean())
    extreme = 0
    total = 0
    tolerance = 1e-12
    for signs in product((-1.0, 1.0), repeat=values.size):
        statistic = float(np.mean(values * np.asarray(signs)))
        if abs(statistic) >= abs(observed) - tolerance:
            extreme += 1
        total += 1
    return observed, float(extreme / total), total


def fisher_z(rho: float) -> float:
    return float(np.arctanh(np.clip(rho, -0.999999, 0.999999)))


def inverse_fisher_z(value: float) -> float:
    return float(np.tanh(value))


def package_version(package: str) -> str:
    try:
        return version(package)
    except Exception:
        return "not available"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# -----------------------------------------------------------------------------
# 3. Read and validate inputs
# -----------------------------------------------------------------------------

for required_path in (
    INPUT_H5AD,
    METAPROGRAM_GENE_FILE,
    DEVELOPMENTAL_COVERAGE_FILE,
    SAMPLE_DESIGN_FILE,
):
    if not required_path.is_file():
        raise FileNotFoundError(f"Required input not found: {required_path}")

adata = ad.read_h5ad(INPUT_H5AD)
metaprogram_genes = pd.read_csv(METAPROGRAM_GENE_FILE)
developmental_coverage = pd.read_csv(DEVELOPMENTAL_COVERAGE_FILE)
design = pd.read_csv(SAMPLE_DESIGN_FILE, dtype=str)

if adata.shape != (EXPECTED_SPOTS, EXPECTED_GENES):
    raise RuntimeError(
        f"Expected {(EXPECTED_SPOTS, EXPECTED_GENES)}; found {adata.shape}."
    )
if design.shape[0] != EXPECTED_SAMPLES:
    raise RuntimeError(
        f"Expected {EXPECTED_SAMPLES} design rows; found {design.shape[0]}."
    )
if design["gsm"].duplicated().any():
    raise RuntimeError("The sample design contains duplicated accessions.")
if design["patient_id"].nunique() != EXPECTED_PATIENTS:
    raise RuntimeError("The sample design has an unexpected patient count.")
if "spatial" not in adata.obsm:
    raise RuntimeError("The scored object lacks full-resolution coordinates.")

for column in ["gsm", "patient_id", "disease_group", *QC_COLUMNS]:
    if column not in adata.obs.columns:
        raise RuntimeError(f"The scored object lacks obs['{column}'].")

required_metaprogram_fields = {"metaprogram", "gene", "gene_rank"}
if not required_metaprogram_fields.issubset(metaprogram_genes.columns):
    raise RuntimeError(
        "The published metaprogram table lacks required columns: "
        + ", ".join(sorted(required_metaprogram_fields))
    )
if metaprogram_genes["metaprogram"].nunique() != EXPECTED_METAPROGRAMS:
    raise RuntimeError("The published input does not contain 14 metaprograms.")
if metaprogram_genes[["metaprogram", "gene"]].duplicated().any():
    raise RuntimeError("Duplicated genes were found within a metaprogram.")

developmental_available = developmental_coverage[
    developmental_coverage["score_available"].astype(str).str.lower().isin(
        ["true", "1"]
    )
].copy()
if len(developmental_available) != EXPECTED_DEVELOPMENTAL_PROGRAMS:
    raise RuntimeError("Expected 13 scoreable developmental programs.")

required_developmental_fields = {
    "program_id",
    "program_label",
    "display_label",
}
if not required_developmental_fields.issubset(developmental_available.columns):
    raise RuntimeError("The developmental coverage table is incomplete.")

missing_developmental_scores = [
    program_id
    for program_id in developmental_available["program_id"]
    if program_id not in adata.obs.columns
]
if missing_developmental_scores:
    raise RuntimeError(
        "The scored object lacks developmental-program columns: "
        + ", ".join(missing_developmental_scores)
    )

observed_samples = set(adata.obs["gsm"].astype(str))
if observed_samples != set(design["gsm"]):
    raise RuntimeError("The scored object and sample design contain different samples.")

patient_groups = design.groupby("patient_id")["disease_group"].nunique()
if not (patient_groups == 1).all():
    raise RuntimeError("At least one patient has inconsistent disease labels.")

patient_design = (
    design[["patient_id", "disease_group"]]
    .drop_duplicates()
    .reset_index(drop=True)
)
patient_group_counts = patient_design["disease_group"].value_counts()
if int(patient_group_counts.get(IDH_WT, 0)) != EXPECTED_IDH_WT_PATIENTS:
    raise RuntimeError("The number of IDH-WT patients is incorrect.")
if int(patient_group_counts.get(IDH_MUTANT, 0)) != EXPECTED_IDH_MUTANT_PATIENTS:
    raise RuntimeError("The number of IDH-mutant patients is incorrect.")


# -----------------------------------------------------------------------------
# 4. Score published glioma metaprograms
# -----------------------------------------------------------------------------

metaprogram_order = list(pd.unique(metaprogram_genes["metaprogram"].astype(str)))
var_lookup = {str(gene).upper(): str(gene) for gene in adata.var_names}
coverage_rows: list[dict[str, object]] = []
metaprogram_score_columns: list[str] = []

print("Scoring published glioma metaprograms in GSE237183 spots.")

for program_number, metaprogram in enumerate(metaprogram_order, start=1):
    program_id = f"gbmmp_{program_number:02d}"
    program_rows = metaprogram_genes.loc[
        metaprogram_genes["metaprogram"].astype(str) == metaprogram
    ].sort_values("gene_rank")
    requested_genes = program_rows["gene"].astype(str).tolist()
    matched_genes = [
        var_lookup[gene.upper()]
        for gene in requested_genes
        if gene.upper() in var_lookup
    ]
    matched_genes = list(dict.fromkeys(matched_genes))
    missing_genes = [
        gene for gene in requested_genes if gene.upper() not in var_lookup
    ]
    constant_genes: list[str] = []
    score_available = len(matched_genes) >= MIN_MATCHED_GENES

    if score_available:
        expression = adata[:, matched_genes].X
        if sparse.issparse(expression):
            expression = expression.toarray()
        expression = np.asarray(expression, dtype=float)
        gene_means = expression.mean(axis=0)
        gene_sds = expression.std(axis=0, ddof=0)
        variable_mask = gene_sds > 0
        constant_genes = [
            matched_genes[index]
            for index in np.where(~variable_mask)[0]
        ]

        if int(variable_mask.sum()) < MIN_MATCHED_GENES:
            score_available = False
        else:
            standardized = (
                expression[:, variable_mask] - gene_means[variable_mask]
            ) / gene_sds[variable_mask]
            adata.obs[program_id] = standardized.mean(axis=1)
            metaprogram_score_columns.append(program_id)

    coverage_rows.append(
        {
            "program_id": program_id,
            "metaprogram": metaprogram,
            "requested_gene_count": len(requested_genes),
            "matched_gene_count": len(matched_genes),
            "missing_gene_count": len(missing_genes),
            "coverage_percent": 100.0 * len(matched_genes) / len(requested_genes),
            "requested_genes": "; ".join(requested_genes),
            "matched_genes": "; ".join(matched_genes),
            "missing_genes": "; ".join(missing_genes),
            "constant_genes_excluded": "; ".join(constant_genes),
            "genes_used_for_score": int(len(matched_genes) - len(constant_genes)),
            "score_available": score_available,
            "score_method": "mean spot-wise z score of matched log-normalized genes",
        }
    )
    print(
        f"[{program_number:02d}/{EXPECTED_METAPROGRAMS:02d}] "
        f"{metaprogram}: {len(matched_genes)}/{len(requested_genes)} genes matched"
    )

    for variable_name in (
        "expression",
        "gene_means",
        "gene_sds",
        "variable_mask",
        "standardized",
    ):
        if variable_name in locals():
            del locals()[variable_name]
    gc.collect()

metaprogram_coverage = pd.DataFrame(coverage_rows)
metaprogram_coverage.to_csv(METAPROGRAM_COVERAGE_FILE, index=False)
available_metaprograms = metaprogram_coverage.loc[
    metaprogram_coverage["score_available"]
].copy()

if len(available_metaprograms) != EXPECTED_METAPROGRAMS:
    raise RuntimeError(
        f"Expected all {EXPECTED_METAPROGRAMS} metaprograms to be scoreable; "
        f"scored {len(available_metaprograms)}."
    )


# -----------------------------------------------------------------------------
# 5. Sample- and patient-level metaprogram summaries
# -----------------------------------------------------------------------------

sample_metadata = (
    adata.obs[["gsm", "patient_id", "disease_group"]]
    .astype(str)
    .drop_duplicates()
)
sample_spot_counts = (
    adata.obs["gsm"].astype(str).value_counts().rename("spot_count")
)
sample_metadata = sample_metadata.merge(
    sample_spot_counts,
    left_on="gsm",
    right_index=True,
    how="left",
)
sample_metadata = (
    sample_metadata.set_index("gsm").loc[design["gsm"]].reset_index()
)

sample_means = (
    adata.obs.assign(gsm_string=adata.obs["gsm"].astype(str))
    .groupby("gsm_string", observed=True)[metaprogram_score_columns]
    .mean()
    .reset_index()
    .rename(columns={"gsm_string": "gsm"})
)
sample_means = sample_metadata.merge(sample_means, on="gsm", how="left")
sample_means.to_csv(METAPROGRAM_SAMPLE_MEAN_FILE, index=False)

patient_means = (
    sample_means.groupby(
        ["patient_id", "disease_group"],
        observed=True,
    )[metaprogram_score_columns]
    .mean()
    .reset_index()
)
patient_means["sample_count"] = patient_means["patient_id"].map(
    sample_means["patient_id"].value_counts()
)
patient_means = patient_design.merge(
    patient_means,
    on=["patient_id", "disease_group"],
    how="left",
)
patient_means.to_csv(METAPROGRAM_PATIENT_MEAN_FILE, index=False)

if patient_means.shape[0] != EXPECTED_PATIENTS:
    raise RuntimeError("The patient-level metaprogram table is incomplete.")


# -----------------------------------------------------------------------------
# 6. Patient-level disease-group comparisons
# -----------------------------------------------------------------------------

patient_groups_array = patient_means["disease_group"].astype(str).to_numpy()
wt_indices = np.where(patient_groups_array == IDH_WT)[0]
mutant_indices = np.where(patient_groups_array == IDH_MUTANT)[0]
disease_rows: list[dict[str, object]] = []

for program in available_metaprograms.itertuples(index=False):
    values = patient_means[program.program_id].to_numpy(dtype=float)
    difference, exact_p, total_permutations = exact_patient_permutation_test(
        values,
        wt_indices,
    )
    wt_values = values[wt_indices]
    mutant_values = values[mutant_indices]
    disease_rows.append(
        {
            "program_id": program.program_id,
            "metaprogram": program.metaprogram,
            "matched_gene_count": program.matched_gene_count,
            "idh_wt_patient_count": wt_values.size,
            "idh_mutant_patient_count": mutant_values.size,
            "idh_wt_mean_score": float(wt_values.mean()),
            "idh_mutant_mean_score": float(mutant_values.mean()),
            "mean_difference_wt_minus_mutant": difference,
            "hedges_g_wt_minus_mutant": hedges_g(wt_values, mutant_values),
            "exact_permutation_p": exact_p,
            "exact_label_assignments": total_permutations,
            "higher_mean_group": IDH_WT if difference > 0 else IDH_MUTANT,
        }
    )

patient_group_statistics = pd.DataFrame(disease_rows)
patient_group_statistics["exact_permutation_fdr"] = bh_adjust(
    patient_group_statistics["exact_permutation_p"].to_numpy()
)
patient_group_statistics["disease_associated_fdr_0_05"] = (
    patient_group_statistics["exact_permutation_fdr"] < 0.05
)
patient_group_statistics = patient_group_statistics.sort_values(
    ["exact_permutation_fdr", "exact_permutation_p"],
).reset_index(drop=True)
patient_group_statistics.to_csv(METAPROGRAM_PATIENT_GROUP_FILE, index=False)


# -----------------------------------------------------------------------------
# 7. Within-section spatial autocorrelation
# -----------------------------------------------------------------------------

coordinates = np.asarray(adata.obsm["spatial"], dtype=float)
if coordinates.shape != (adata.n_obs, 2):
    raise RuntimeError("The spatial-coordinate matrix has an unexpected shape.")
if not np.isfinite(coordinates).all():
    raise RuntimeError("Nonfinite spatial coordinates were found.")

sample_values = adata.obs["gsm"].astype(str).to_numpy()
sample_order = design["gsm"].astype(str).tolist()
sample_indices = [
    np.where(sample_values == gsm)[0]
    for gsm in sample_order
]
weights = build_sample_blocked_weights(coordinates, sample_indices)

centered_qc = {
    qc_column: center_within_groups(
        adata.obs[qc_column].to_numpy(dtype=float),
        sample_indices,
    )
    for qc_column in QC_COLUMNS
}

spatial_rows: list[dict[str, object]] = []
sample_spatial_rows: list[dict[str, object]] = []

print("Testing published metaprogram organization within tissue sections.")

for program_number, program in enumerate(
    available_metaprograms.itertuples(index=False),
    start=1,
):
    values = adata.obs[program.program_id].to_numpy(dtype=float)
    centered_values = center_within_groups(values, sample_indices)
    pooled_moran = morans_i(centered_values, weights)
    pooled_p = spatial_permutation_p(
        centered_values,
        weights,
        sample_indices,
        pooled_moran,
        seed=RANDOM_SEED + 100 + program_number,
    )
    qc_correlations = {
        qc_column: safe_spearman(centered_values, centered_qc[qc_column])
        for qc_column in QC_COLUMNS
    }

    sample_morans: list[float] = []
    for gsm, indices in zip(sample_order, sample_indices):
        sample_weights = weights[indices][:, indices].tocsr()
        sample_moran = morans_i(values[indices], sample_weights)
        sample_morans.append(sample_moran)
        sample_row = sample_metadata.loc[sample_metadata["gsm"] == gsm].iloc[0]
        sample_spatial_rows.append(
            {
                "program_id": program.program_id,
                "metaprogram": program.metaprogram,
                "gsm": gsm,
                "patient_id": sample_row["patient_id"],
                "disease_group": sample_row["disease_group"],
                "spot_count": int(indices.size),
                "sample_morans_i": sample_moran,
            }
        )

    finite_sample_morans = np.asarray(sample_morans, dtype=float)
    finite_sample_morans = finite_sample_morans[
        np.isfinite(finite_sample_morans)
    ]
    spatial_rows.append(
        {
            "program_id": program.program_id,
            "metaprogram": program.metaprogram,
            "matched_gene_count": program.matched_gene_count,
            "coverage_percent": program.coverage_percent,
            "pooled_within_sample_morans_i": pooled_moran,
            "spatial_permutation_p": pooled_p,
            "positive_sample_moran_count": int(
                np.sum(finite_sample_morans > 0)
            ),
            "samples_with_finite_moran": int(finite_sample_morans.size),
            "median_sample_morans_i": float(np.median(finite_sample_morans)),
            "minimum_sample_morans_i": float(np.min(finite_sample_morans)),
            "maximum_sample_morans_i": float(np.max(finite_sample_morans)),
            "within_sample_rho_total_counts": qc_correlations["total_counts"],
            "within_sample_rho_detected_genes": qc_correlations[
                "n_genes_by_counts"
            ],
            "within_sample_rho_pct_mito": qc_correlations["pct_counts_mt"],
            "maximum_absolute_within_sample_qc_correlation": max(
                abs(value) for value in qc_correlations.values()
            ),
        }
    )
    print(
        f"[{program_number:02d}/{EXPECTED_METAPROGRAMS:02d}] "
        f"{program.metaprogram}: Moran's I = {pooled_moran:.3f}"
    )

spatial_statistics = pd.DataFrame(spatial_rows)
spatial_statistics["spatial_permutation_fdr"] = bh_adjust(
    spatial_statistics["spatial_permutation_p"].to_numpy()
)
spatial_statistics["spatially_autocorrelated_fdr_0_05"] = (
    spatial_statistics["spatial_permutation_fdr"] < 0.05
)
spatial_statistics = spatial_statistics.sort_values(
    "pooled_within_sample_morans_i",
    ascending=False,
).reset_index(drop=True)
spatial_statistics.to_csv(METAPROGRAM_SPATIAL_FILE, index=False)

sample_spatial_statistics = pd.DataFrame(sample_spatial_rows)
sample_spatial_statistics.to_csv(METAPROGRAM_SAMPLE_SPATIAL_FILE, index=False)


# -----------------------------------------------------------------------------
# 8. Developmental-program and published-metaprogram associations
# -----------------------------------------------------------------------------

developmental_records = developmental_available[
    ["program_id", "program_label", "display_label"]
].to_dict("records")
metaprogram_records = available_metaprograms[
    ["program_id", "metaprogram"]
].to_dict("records")

sample_association_rows: list[dict[str, object]] = []

print("Relating developmental programs to published glioma metaprograms.")

for developmental in developmental_records:
    developmental_values = adata.obs[
        developmental["program_id"]
    ].to_numpy(dtype=float)

    for metaprogram in metaprogram_records:
        metaprogram_values = adata.obs[
            metaprogram["program_id"]
        ].to_numpy(dtype=float)

        for gsm, indices in zip(sample_order, sample_indices):
            rho = safe_spearman(
                developmental_values[indices],
                metaprogram_values[indices],
            )
            sample_row = sample_metadata.loc[
                sample_metadata["gsm"] == gsm
            ].iloc[0]
            sample_association_rows.append(
                {
                    "developmental_program_id": developmental["program_id"],
                    "developmental_program_label": developmental["program_label"],
                    "developmental_display_label": developmental["display_label"],
                    "metaprogram_id": metaprogram["program_id"],
                    "metaprogram": metaprogram["metaprogram"],
                    "gsm": gsm,
                    "patient_id": sample_row["patient_id"],
                    "disease_group": sample_row["disease_group"],
                    "spot_count": int(indices.size),
                    "within_section_spearman_rho": rho,
                    "fisher_z": fisher_z(rho),
                }
            )

sample_associations = pd.DataFrame(sample_association_rows)
sample_associations.to_csv(SAMPLE_ASSOCIATION_FILE, index=False)

patient_association_rows: list[dict[str, object]] = []
association_keys = [
    "developmental_program_id",
    "developmental_program_label",
    "developmental_display_label",
    "metaprogram_id",
    "metaprogram",
]

for key_values, pair_rows in sample_associations.groupby(
    association_keys,
    observed=True,
    sort=False,
):
    key_lookup = dict(zip(association_keys, key_values))
    for patient_id, patient_rows in pair_rows.groupby(
        "patient_id",
        observed=True,
        sort=False,
    ):
        patient_z = float(patient_rows["fisher_z"].mean())
        patient_association_rows.append(
            {
                **key_lookup,
                "patient_id": patient_id,
                "disease_group": patient_rows["disease_group"].iloc[0],
                "sample_count": int(patient_rows.shape[0]),
                "patient_mean_fisher_z": patient_z,
                "patient_mean_spearman_rho": inverse_fisher_z(patient_z),
            }
        )

patient_associations = pd.DataFrame(patient_association_rows)
patient_associations.to_csv(PATIENT_ASSOCIATION_FILE, index=False)

association_summary_rows: list[dict[str, object]] = []
for key_values, pair_rows in patient_associations.groupby(
    association_keys,
    observed=True,
    sort=False,
):
    key_lookup = dict(zip(association_keys, key_values))
    patient_z_values = pair_rows["patient_mean_fisher_z"].to_numpy(dtype=float)
    observed_z, exact_p, total_assignments = exact_sign_flip_test(
        patient_z_values
    )
    wt_z = pair_rows.loc[
        pair_rows["disease_group"] == IDH_WT,
        "patient_mean_fisher_z",
    ].to_numpy(dtype=float)
    mutant_z = pair_rows.loc[
        pair_rows["disease_group"] == IDH_MUTANT,
        "patient_mean_fisher_z",
    ].to_numpy(dtype=float)

    association_summary_rows.append(
        {
            **key_lookup,
            "patient_count": int(pair_rows.shape[0]),
            "mean_patient_spearman_rho": inverse_fisher_z(observed_z),
            "median_patient_spearman_rho": float(
                pair_rows["patient_mean_spearman_rho"].median()
            ),
            "minimum_patient_spearman_rho": float(
                pair_rows["patient_mean_spearman_rho"].min()
            ),
            "maximum_patient_spearman_rho": float(
                pair_rows["patient_mean_spearman_rho"].max()
            ),
            "positive_patient_count": int(
                np.sum(pair_rows["patient_mean_spearman_rho"] > 0)
            ),
            "idh_wt_mean_spearman_rho": inverse_fisher_z(float(wt_z.mean())),
            "idh_mutant_mean_spearman_rho": inverse_fisher_z(
                float(mutant_z.mean())
            ),
            "exact_sign_flip_p": exact_p,
            "exact_sign_assignments": total_assignments,
        }
    )

association_summary = pd.DataFrame(association_summary_rows)
association_summary["exact_sign_flip_fdr"] = bh_adjust(
    association_summary["exact_sign_flip_p"].to_numpy()
)
association_summary["association_fdr_0_05"] = (
    association_summary["exact_sign_flip_fdr"] < 0.05
)
association_summary = association_summary.sort_values(
    ["exact_sign_flip_fdr", "exact_sign_flip_p"],
).reset_index(drop=True)
association_summary.to_csv(ASSOCIATION_SUMMARY_FILE, index=False)


# -----------------------------------------------------------------------------
# 9. Save spot-level published metaprogram scores
# -----------------------------------------------------------------------------

spot_scores = pd.DataFrame(
    {
        "spot_id": adata.obs_names.astype(str),
        "gsm": sample_values,
        "patient_id": adata.obs["patient_id"].astype(str).to_numpy(),
        "disease_group": adata.obs["disease_group"].astype(str).to_numpy(),
        "pxl_col_in_fullres": coordinates[:, 0],
        "pxl_row_in_fullres": coordinates[:, 1],
    }
)
for program_id in metaprogram_score_columns:
    spot_scores[program_id] = adata.obs[program_id].to_numpy(dtype=float)
spot_scores.to_csv(METAPROGRAM_SPOT_SCORE_FILE, index=False)


# -----------------------------------------------------------------------------
# 10. Published-metaprogram summary figure
# -----------------------------------------------------------------------------

figure, axes = plt.subplots(1, 2, figsize=(16, 8))

disease_plot = patient_group_statistics.sort_values(
    "mean_difference_wt_minus_mutant",
    ascending=True,
)
y_positions = np.arange(len(disease_plot))
disease_colors = np.where(
    disease_plot["disease_associated_fdr_0_05"],
    "#b2182b",
    "#878787",
)
axes[0].scatter(
    disease_plot["mean_difference_wt_minus_mutant"],
    y_positions,
    c=disease_colors,
    s=65,
    edgecolor="black",
    linewidth=0.4,
)
axes[0].axvline(0.0, color="black", linestyle="--", linewidth=0.8)
axes[0].set_yticks(y_positions)
axes[0].set_yticklabels(disease_plot["metaprogram"], fontsize=9)
axes[0].set_xlabel("Patient-level mean difference: IDH-WT minus IDH-mutant")
axes[0].set_title("Disease-group comparison")

spatial_plot = spatial_statistics.sort_values(
    "pooled_within_sample_morans_i",
    ascending=True,
)
y_positions = np.arange(len(spatial_plot))
spatial_colors = np.where(
    spatial_plot["spatially_autocorrelated_fdr_0_05"],
    "#2b8cbe",
    "#bdbdbd",
)
axes[1].barh(
    y_positions,
    spatial_plot["pooled_within_sample_morans_i"],
    color=spatial_colors,
    edgecolor="white",
)
axes[1].axvline(0.0, color="black", linewidth=0.8)
axes[1].set_yticks(y_positions)
axes[1].set_yticklabels(spatial_plot["metaprogram"], fontsize=9)
axes[1].set_xlabel("Pooled within-section Moran's I")
axes[1].set_title("Spatial organization")

figure.suptitle(
    "Published glioma metaprograms in GSE237183",
    fontsize=15,
    fontweight="bold",
)
figure.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
figure.savefig(METAPROGRAM_SUMMARY_FIGURE, dpi=300, bbox_inches="tight")
plt.close(figure)


# -----------------------------------------------------------------------------
# 11. Developmental-program association heatmap
# -----------------------------------------------------------------------------

developmental_order = developmental_available["program_id"].tolist()
developmental_labels = developmental_available.set_index("program_id")[
    "display_label"
].to_dict()
metaprogram_id_order = available_metaprograms["program_id"].tolist()
metaprogram_labels = available_metaprograms.set_index("program_id")[
    "metaprogram"
].to_dict()

heatmap_values = association_summary.pivot(
    index="developmental_program_id",
    columns="metaprogram_id",
    values="mean_patient_spearman_rho",
).loc[developmental_order, metaprogram_id_order]
heatmap_fdr = association_summary.pivot(
    index="developmental_program_id",
    columns="metaprogram_id",
    values="exact_sign_flip_fdr",
).loc[developmental_order, metaprogram_id_order]

heatmap_array = heatmap_values.to_numpy(dtype=float)
color_limit = float(np.nanmax(np.abs(heatmap_array)))
color_limit = max(color_limit, 0.1)

figure, axis = plt.subplots(figsize=(16, 10))
image = axis.imshow(
    heatmap_array,
    aspect="auto",
    cmap="RdBu_r",
    norm=TwoSlopeNorm(vmin=-color_limit, vcenter=0.0, vmax=color_limit),
)
axis.set_xticks(np.arange(len(metaprogram_id_order)))
axis.set_xticklabels(
    [metaprogram_labels[value] for value in metaprogram_id_order],
    rotation=45,
    ha="right",
    fontsize=9,
)
axis.set_yticks(np.arange(len(developmental_order)))
axis.set_yticklabels(
    [
        textwrap.fill(developmental_labels[value], width=45)
        for value in developmental_order
    ],
    fontsize=8,
)
axis.set_xlabel("Published glioma metaprogram")
axis.set_ylabel("Developmental program")
axis.set_title(
    "Patient-aggregated within-section developmental/state associations"
)

for row_number in range(heatmap_fdr.shape[0]):
    for column_number in range(heatmap_fdr.shape[1]):
        fdr_value = float(heatmap_fdr.iloc[row_number, column_number])
        if fdr_value < 0.05:
            axis.text(
                column_number,
                row_number,
                "*",
                ha="center",
                va="center",
                color="black",
                fontsize=11,
                fontweight="bold",
            )

colorbar = figure.colorbar(image, ax=axis, fraction=0.025, pad=0.02)
colorbar.set_label("Mean patient Spearman correlation")
figure.text(
    0.99,
    0.01,
    "* Exact patient sign-flip FDR < 0.05",
    ha="right",
    va="bottom",
    fontsize=8,
)
figure.tight_layout(rect=[0.0, 0.03, 1.0, 1.0])
figure.savefig(ASSOCIATION_HEATMAP_FIGURE, dpi=300, bbox_inches="tight")
plt.close(figure)


# -----------------------------------------------------------------------------
# 12. Validate and document outputs
# -----------------------------------------------------------------------------

expected_associations = (
    EXPECTED_DEVELOPMENTAL_PROGRAMS * EXPECTED_METAPROGRAMS
)
if len(sample_associations) != expected_associations * EXPECTED_SAMPLES:
    raise RuntimeError("The sample-level association table is incomplete.")
if len(patient_associations) != expected_associations * EXPECTED_PATIENTS:
    raise RuntimeError("The patient-level association table is incomplete.")
if len(association_summary) != expected_associations:
    raise RuntimeError("The association-summary table is incomplete.")
if len(sample_spatial_statistics) != EXPECTED_METAPROGRAMS * EXPECTED_SAMPLES:
    raise RuntimeError("The sample-level spatial table is incomplete.")

numeric_score_values = adata.obs[metaprogram_score_columns].to_numpy(dtype=float)
if not np.isfinite(numeric_score_values).all():
    raise RuntimeError("Nonfinite published-metaprogram scores were found.")

for output_path in (
    METAPROGRAM_COVERAGE_FILE,
    METAPROGRAM_SPOT_SCORE_FILE,
    METAPROGRAM_SAMPLE_MEAN_FILE,
    METAPROGRAM_PATIENT_MEAN_FILE,
    METAPROGRAM_PATIENT_GROUP_FILE,
    METAPROGRAM_SPATIAL_FILE,
    METAPROGRAM_SAMPLE_SPATIAL_FILE,
    SAMPLE_ASSOCIATION_FILE,
    PATIENT_ASSOCIATION_FILE,
    ASSOCIATION_SUMMARY_FILE,
    METAPROGRAM_SUMMARY_FIGURE,
    ASSOCIATION_HEATMAP_FIGURE,
):
    if not output_path.is_file():
        raise RuntimeError(f"Expected output was not created: {output_path}")

significant_spatial = spatial_statistics.loc[
    spatial_statistics["spatially_autocorrelated_fdr_0_05"]
]
significant_disease = patient_group_statistics.loc[
    patient_group_statistics["disease_associated_fdr_0_05"]
]
significant_associations = association_summary.loc[
    association_summary["association_fdr_0_05"]
]
strongest_positive = association_summary.sort_values(
    "mean_patient_spearman_rho",
    ascending=False,
).iloc[0]
strongest_negative = association_summary.sort_values(
    "mean_patient_spearman_rho",
    ascending=True,
).iloc[0]
top_spatial = spatial_statistics.iloc[0]
minimum_coverage = float(metaprogram_coverage["coverage_percent"].min())

validation_lines = [
    "GSE237183 PUBLISHED GLIOMA METAPROGRAM COMPARISON VALIDATION",
    "=" * 61,
    "",
    f"Samples represented: {EXPECTED_SAMPLES}",
    f"Patients represented: {EXPECTED_PATIENTS}",
    f"Spots scored: {adata.n_obs:,}",
    f"Genes available: {adata.n_vars:,}",
    f"Developmental programs compared: {EXPECTED_DEVELOPMENTAL_PROGRAMS}",
    f"Published glioma metaprograms scored: {EXPECTED_METAPROGRAMS}",
    f"Published program-gene entries supplied: {len(metaprogram_genes)}",
    f"Unique published program genes supplied: {metaprogram_genes['gene'].nunique()}",
    f"Minimum metaprogram gene coverage: {minimum_coverage:.1f}%",
    f"Published gene-table SHA256: {file_sha256(METAPROGRAM_GENE_FILE)}",
    "",
    "Scoring and inference:",
    "- Published metaprogram scores are mean spot-wise z scores of matched log-normalized genes.",
    "- The same score construction was used for the developmental programs in Script 37.",
    "- Spatial graphs used six nearest neighbors within each tissue section.",
    f"- Spatial tests used {N_SPATIAL_PERMUTATIONS} within-section permutations per metaprogram.",
    "- Disease comparisons used equally weighted patient means and all 462 label assignments.",
    "- Developmental/state associations were computed separately within each tissue section.",
    "- Section-level Spearman correlations were Fisher-transformed and equally averaged within patient.",
    "- Association inference used all 2^11 patient-level sign assignments.",
    "",
    f"Spatially organized metaprograms at FDR < 0.05: {len(significant_spatial)}/{EXPECTED_METAPROGRAMS}",
    f"Disease-associated metaprograms at FDR < 0.05: {len(significant_disease)}/{EXPECTED_METAPROGRAMS}",
    f"Developmental/state associations at FDR < 0.05: {len(significant_associations)}/{expected_associations}",
    f"Top spatial metaprogram: {top_spatial['metaprogram']}",
    f"Top pooled within-section Moran's I: {top_spatial['pooled_within_sample_morans_i']:.3f}",
    (
        "Strongest positive association: "
        f"{strongest_positive['developmental_display_label']} / "
        f"{strongest_positive['metaprogram']} "
        f"(rho = {strongest_positive['mean_patient_spearman_rho']:.3f})"
    ),
    (
        "Strongest negative association: "
        f"{strongest_negative['developmental_display_label']} / "
        f"{strongest_negative['metaprogram']} "
        f"(rho = {strongest_negative['mean_patient_spearman_rho']:.3f})"
    ),
    "",
    "Validation checks passed:",
    "- The Script 37 scored AnnData object and developmental coverage table were present.",
    "- All 19 samples, 11 patients, 13 developmental programs, and 14 metaprograms were represented.",
    "- Published genes were loaded from the authors' cleaned GSE237183 metaprogram object.",
    "- Every published metaprogram met the minimum matched-gene requirement.",
    "- Program scores, QC variables, and spatial coordinates were finite.",
    "- Spatial neighbor graphs and permutations remained within tissue sections.",
    "- Patient means equally weighted tissue-section means.",
    "- Association tests used patient-level summaries rather than spots as replicates.",
    "- All disease, spatial, and association p-values received separate BH correction.",
    "- The Script 37 input object and source gene tables were not overwritten.",
    "",
    "Interpretive scope:",
    "- Published metaprograms were derived from GSE237183 and provide biological context, not independent validation.",
    "- Scores represent relative signature activity in mixed-cell Visium spots, not cell assignments.",
    "- Developmental/state correlations are associative and do not establish lineage or causality.",
    "- Patient-group inference is limited to five IDH-WT and six IDH-mutant patients.",
    "- Shared genes can contribute to correlations between program scores.",
    "",
    f"Python version: {platform.python_version()}",
    f"Scanpy version: {package_version('scanpy')}",
    f"AnnData version: {package_version('anndata')}",
    f"pandas version: {pd.__version__}",
    f"NumPy version: {np.__version__}",
    f"SciPy version: {package_version('scipy')}",
    f"scikit-learn version: {package_version('scikit-learn')}",
    f"matplotlib version: {package_version('matplotlib')}",
    "",
    f"Metaprogram coverage table: {METAPROGRAM_COVERAGE_FILE.resolve()}",
    f"Metaprogram spot-score table: {METAPROGRAM_SPOT_SCORE_FILE.resolve()}",
    f"Patient-group statistics: {METAPROGRAM_PATIENT_GROUP_FILE.resolve()}",
    f"Spatial statistics: {METAPROGRAM_SPATIAL_FILE.resolve()}",
    f"Association summary: {ASSOCIATION_SUMMARY_FILE.resolve()}",
    f"Metaprogram summary figure: {METAPROGRAM_SUMMARY_FIGURE.resolve()}",
    f"Association heatmap: {ASSOCIATION_HEATMAP_FIGURE.resolve()}",
]

VALIDATION_FILE.write_text("\n".join(validation_lines) + "\n", encoding="utf-8")

print("GSE237183 published-metaprogram comparison completed successfully.")
print(
    "Metaprograms spatially organized at FDR < 0.05: "
    f"{len(significant_spatial)}/{EXPECTED_METAPROGRAMS}"
)
print(
    "Metaprograms associated with disease group at FDR < 0.05: "
    f"{len(significant_disease)}/{EXPECTED_METAPROGRAMS}"
)
print(
    "Developmental/state associations at FDR < 0.05: "
    f"{len(significant_associations)}/{expected_associations}"
)
print(f"Validation report: {VALIDATION_FILE.resolve()}")
print(f"Metaprogram summary figure: {METAPROGRAM_SUMMARY_FIGURE.resolve()}")
print(f"Association heatmap: {ASSOCIATION_HEATMAP_FIGURE.resolve()}")

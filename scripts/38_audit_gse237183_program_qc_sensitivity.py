#!/usr/bin/env python3
"""
Audit the sensitivity of GSE237183 developmental-program spatial patterns to QC.

Each developmental-program score is adjusted separately within every tissue
section for log library size, log detected-gene count, and mitochondrial
percentage. Spatial autocorrelation is then recalculated with the same
six-nearest-neighbor, within-section framework used in Script 37.
"""

from __future__ import annotations

import platform
import textwrap
from importlib.metadata import version
from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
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

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / ACCESSION
TABLE_DIR = PROJECT_ROOT / "results" / "tables"
FIGURE_DIR = PROJECT_ROOT / "results" / "figures"
METADATA_DIR = PROJECT_ROOT / "data" / "metadata"

for directory in (TABLE_DIR, FIGURE_DIR, METADATA_DIR):
    directory.mkdir(parents=True, exist_ok=True)

INPUT_H5AD = (
    PROCESSED_DIR / "gse237183_developmental_program_scores.h5ad"
)
COVERAGE_FILE = (
    TABLE_DIR / "gse237183_developmental_program_gene_coverage.csv"
)
RAW_SPATIAL_FILE = (
    TABLE_DIR / "gse237183_developmental_program_spatial_statistics.csv"
)

SENSITIVITY_FILE = (
    TABLE_DIR / "gse237183_developmental_program_qc_sensitivity.csv"
)
SAMPLE_SENSITIVITY_FILE = (
    TABLE_DIR
    / "gse237183_developmental_program_qc_adjusted_sample_spatial_statistics.csv"
)
SENSITIVITY_FIGURE = (
    FIGURE_DIR / "gse237183_developmental_program_qc_sensitivity.png"
)
VALIDATION_FILE = (
    METADATA_DIR
    / "gse237183_developmental_program_qc_sensitivity_validation.txt"
)

EXPECTED_SAMPLES = 19
EXPECTED_SPOTS = 36_808
EXPECTED_PROGRAMS = 13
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


def standardize_within_groups(
    values: np.ndarray,
    group_indices: list[np.ndarray],
) -> np.ndarray:
    standardized = np.zeros_like(np.asarray(values, dtype=float))
    for indices in group_indices:
        local = np.asarray(values[indices], dtype=float)
        local_sd = float(local.std(ddof=0))
        if local_sd > 0:
            standardized[indices] = (local - local.mean()) / local_sd
        else:
            standardized[indices] = 0.0
    return standardized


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
    values: np.ndarray,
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
        permuted = values.copy()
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


def residualize_within_samples(
    values: np.ndarray,
    qc_design: np.ndarray,
    sample_indices: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=float)
    residuals = np.empty_like(values)
    sample_r_squared = np.empty(len(sample_indices), dtype=float)

    for sample_number, indices in enumerate(sample_indices):
        local_values = values[indices]
        local_design = np.column_stack(
            [
                np.ones(indices.size, dtype=float),
                qc_design[indices],
            ]
        )
        coefficients, _, _, _ = np.linalg.lstsq(
            local_design,
            local_values,
            rcond=None,
        )
        local_fitted = local_design @ coefficients
        local_residuals = local_values - local_fitted
        local_residuals -= local_residuals.mean()
        residuals[indices] = local_residuals

        total_sum_squares = float(
            np.sum((local_values - local_values.mean()) ** 2)
        )
        residual_sum_squares = float(np.sum(local_residuals**2))
        if total_sum_squares > 0:
            local_r_squared = 1.0 - (
                residual_sum_squares / total_sum_squares
            )
            sample_r_squared[sample_number] = float(
                np.clip(local_r_squared, 0.0, 1.0)
            )
        else:
            sample_r_squared[sample_number] = 0.0

    return residuals, sample_r_squared


def package_version(package: str) -> str:
    try:
        return version(package)
    except Exception:
        return "not available"


# -----------------------------------------------------------------------------
# 3. Read and validate inputs
# -----------------------------------------------------------------------------

for required_path in (INPUT_H5AD, COVERAGE_FILE, RAW_SPATIAL_FILE):
    if not required_path.is_file():
        raise FileNotFoundError(f"Required input not found: {required_path}")

adata = ad.read_h5ad(INPUT_H5AD)
coverage = pd.read_csv(COVERAGE_FILE)
raw_spatial = pd.read_csv(RAW_SPATIAL_FILE)

if adata.n_obs != EXPECTED_SPOTS:
    raise RuntimeError(
        f"Expected {EXPECTED_SPOTS:,} spots; found {adata.n_obs:,}."
    )
if "spatial" not in adata.obsm:
    raise RuntimeError("The scored object lacks full-resolution coordinates.")

for column in ["gsm", *QC_COLUMNS]:
    if column not in adata.obs.columns:
        raise RuntimeError(f"The scored object lacks obs['{column}'].")

sample_values = adata.obs["gsm"].astype(str).to_numpy()
sample_order = list(pd.unique(sample_values))
if len(sample_order) != EXPECTED_SAMPLES:
    raise RuntimeError(
        f"Expected {EXPECTED_SAMPLES} samples; found {len(sample_order)}."
    )

score_available = coverage["score_available"].astype(str).str.lower().isin(
    ["true", "1"]
)
programs = coverage.loc[score_available].copy().reset_index(drop=True)
if len(programs) != EXPECTED_PROGRAMS:
    raise RuntimeError(
        f"Expected {EXPECTED_PROGRAMS} scored programs; found {len(programs)}."
    )

required_program_fields = [
    "program_id",
    "query_label",
    "program_label",
    "display_label",
]
missing_program_fields = [
    field for field in required_program_fields if field not in programs.columns
]
if missing_program_fields:
    raise RuntimeError(
        "The coverage table lacks required fields: "
        + ", ".join(missing_program_fields)
    )

missing_score_columns = [
    program_id
    for program_id in programs["program_id"]
    if program_id not in adata.obs.columns
]
if missing_score_columns:
    raise RuntimeError(
        "The scored object lacks program columns: "
        + ", ".join(missing_score_columns)
    )

if set(programs["program_id"]) != set(raw_spatial["program_id"]):
    raise RuntimeError(
        "The coverage and original spatial-statistics tables disagree."
    )

numeric_columns = [
    *QC_COLUMNS,
    *programs["program_id"].tolist(),
]
numeric_values = adata.obs[numeric_columns].to_numpy(dtype=float)
if not np.isfinite(numeric_values).all():
    raise RuntimeError("Nonfinite program-score or QC values were found.")

    # -----------------------------------------------------------------------------
# 4. Construct within-section spatial and QC designs
# -----------------------------------------------------------------------------

coordinates = np.asarray(adata.obsm["spatial"], dtype=float)
if coordinates.shape != (adata.n_obs, 2):
    raise RuntimeError(
        f"Expected an {adata.n_obs:,} x 2 spatial matrix; "
        f"found {coordinates.shape}."
    )
if not np.isfinite(coordinates).all():
    raise RuntimeError("Nonfinite spatial coordinates were found.")

sample_indices = [
    np.where(sample_values == gsm)[0]
    for gsm in sample_order
]
weights = build_sample_blocked_weights(coordinates, sample_indices)

log_total_counts = np.log1p(
    adata.obs["total_counts"].to_numpy(dtype=float)
)
log_detected_genes = np.log1p(
    adata.obs["n_genes_by_counts"].to_numpy(dtype=float)
)
pct_mito = adata.obs["pct_counts_mt"].to_numpy(dtype=float)

qc_design = np.column_stack(
    [
        standardize_within_groups(log_total_counts, sample_indices),
        standardize_within_groups(log_detected_genes, sample_indices),
        standardize_within_groups(pct_mito, sample_indices),
    ]
)

if not np.isfinite(qc_design).all():
    raise RuntimeError("The within-section QC design contains nonfinite values.")


# -----------------------------------------------------------------------------
# 5. Recalculate raw and QC-adjusted spatial statistics
# -----------------------------------------------------------------------------

raw_lookup = raw_spatial.set_index("program_id")
sensitivity_rows: list[dict[str, object]] = []
sample_rows: list[dict[str, object]] = []
maximum_raw_recalculation_difference = 0.0

print("Auditing developmental-program spatial patterns after QC adjustment.")

for program_number, program in enumerate(
    programs.itertuples(index=False),
    start=1,
):
    values = adata.obs[program.program_id].to_numpy(dtype=float)
    centered_values = center_within_groups(values, sample_indices)
    recalculated_raw_moran = morans_i(centered_values, weights)
    recorded_raw_moran = float(
        raw_lookup.loc[
            program.program_id,
            "pooled_within_sample_morans_i",
        ]
    )
    raw_difference = abs(recalculated_raw_moran - recorded_raw_moran)
    maximum_raw_recalculation_difference = max(
        maximum_raw_recalculation_difference,
        raw_difference,
    )

    residuals, sample_r_squared = residualize_within_samples(
        values,
        qc_design,
        sample_indices,
    )
    adjusted_moran = morans_i(residuals, weights)
    adjusted_p = spatial_permutation_p(
        residuals,
        weights,
        sample_indices,
        adjusted_moran,
        seed=RANDOM_SEED + program_number,
    )

    raw_sum_squares = float(np.sum(centered_values**2))
    residual_sum_squares = float(np.sum(residuals**2))
    variance_explained = (
        1.0 - residual_sum_squares / raw_sum_squares
        if raw_sum_squares > 0
        else 0.0
    )
    variance_explained = float(np.clip(variance_explained, 0.0, 1.0))

    residual_qc_correlations = [
        safe_spearman(residuals, qc_design[:, column_number])
        for column_number in range(qc_design.shape[1])
    ]

    adjusted_sample_morans: list[float] = []
    for gsm, indices, local_r_squared in zip(
        sample_order,
        sample_indices,
        sample_r_squared,
    ):
        sample_weights = weights[indices][:, indices].tocsr()
        raw_sample_moran = morans_i(values[indices], sample_weights)
        adjusted_sample_moran = morans_i(
            residuals[indices],
            sample_weights,
        )
        adjusted_sample_morans.append(adjusted_sample_moran)
        sample_rows.append(
            {
                "program_id": program.program_id,
                "query_label": program.query_label,
                "program_label": program.program_label,
                "display_label": program.display_label,
                "gsm": gsm,
                "spot_count": int(indices.size),
                "raw_sample_morans_i": raw_sample_moran,
                "qc_adjusted_sample_morans_i": adjusted_sample_moran,
                "within_sample_qc_variance_explained": local_r_squared,
            }
        )

    finite_adjusted_sample_morans = np.asarray(
        adjusted_sample_morans,
        dtype=float,
    )
    finite_adjusted_sample_morans = finite_adjusted_sample_morans[
        np.isfinite(finite_adjusted_sample_morans)
    ]

    sensitivity_rows.append(
        {
            "program_id": program.program_id,
            "query_label": program.query_label,
            "program_label": program.program_label,
            "display_label": program.display_label,
            "raw_pooled_within_sample_morans_i": recorded_raw_moran,
            "recalculated_raw_morans_i": recalculated_raw_moran,
            "qc_adjusted_pooled_within_sample_morans_i": adjusted_moran,
            "adjusted_to_raw_moran_ratio": (
                adjusted_moran / recorded_raw_moran
                if recorded_raw_moran != 0
                else float("nan")
            ),
            "moran_change_after_qc_adjustment": (
                adjusted_moran - recorded_raw_moran
            ),
            "variance_explained_by_within_sample_qc": variance_explained,
            "qc_adjusted_spatial_permutation_p": adjusted_p,
            "positive_adjusted_sample_moran_count": int(
                np.sum(finite_adjusted_sample_morans > 0)
            ),
            "samples_with_finite_adjusted_moran": int(
                finite_adjusted_sample_morans.size
            ),
            "median_adjusted_sample_morans_i": float(
                np.median(finite_adjusted_sample_morans)
            ),
            "minimum_adjusted_sample_morans_i": float(
                np.min(finite_adjusted_sample_morans)
            ),
            "maximum_adjusted_sample_morans_i": float(
                np.max(finite_adjusted_sample_morans)
            ),
            "residual_rho_log_total_counts": residual_qc_correlations[0],
            "residual_rho_log_detected_genes": residual_qc_correlations[1],
            "residual_rho_pct_mito": residual_qc_correlations[2],
            "maximum_absolute_residual_qc_correlation": max(
                abs(value) for value in residual_qc_correlations
            ),
            "original_maximum_absolute_qc_correlation": float(
                raw_lookup.loc[
                    program.program_id,
                    "maximum_absolute_within_sample_qc_correlation",
                ]
            ),
        }
    )
    print(
        f"[{program_number:02d}/{len(programs):02d}] "
        f"{program.program_label}: raw I = {recorded_raw_moran:.3f}; "
        f"adjusted I = {adjusted_moran:.3f}"
    )

sensitivity = pd.DataFrame(sensitivity_rows)
sensitivity["qc_adjusted_spatial_permutation_fdr"] = bh_adjust(
    sensitivity["qc_adjusted_spatial_permutation_p"].to_numpy()
)
sensitivity["qc_adjusted_spatial_fdr_0_05"] = (
    sensitivity["qc_adjusted_spatial_permutation_fdr"] < 0.05
)
sensitivity = sensitivity.sort_values(
    "qc_adjusted_pooled_within_sample_morans_i",
    ascending=False,
).reset_index(drop=True)
sensitivity.to_csv(SENSITIVITY_FILE, index=False)

sample_sensitivity = pd.DataFrame(sample_rows)
sample_sensitivity.to_csv(SAMPLE_SENSITIVITY_FILE, index=False)

# -----------------------------------------------------------------------------
# 6. Create sensitivity figure
# -----------------------------------------------------------------------------

figure, axes = plt.subplots(
    1,
    2,
    figsize=(18, 8),
    gridspec_kw={"width_ratios": [1.0, 1.25]},
)

scatter = axes[0].scatter(
    sensitivity["raw_pooled_within_sample_morans_i"],
    sensitivity["qc_adjusted_pooled_within_sample_morans_i"],
    c=100.0 * sensitivity["variance_explained_by_within_sample_qc"],
    cmap="plasma",
    s=80,
    edgecolor="black",
    linewidth=0.5,
)

axis_min = float(
    min(
        sensitivity["raw_pooled_within_sample_morans_i"].min(),
        sensitivity["qc_adjusted_pooled_within_sample_morans_i"].min(),
        0.0,
    )
)
axis_max = float(
    max(
        sensitivity["raw_pooled_within_sample_morans_i"].max(),
        sensitivity["qc_adjusted_pooled_within_sample_morans_i"].max(),
    )
)
axis_padding = 0.04 * max(axis_max - axis_min, 0.1)
plot_limits = [axis_min - axis_padding, axis_max + axis_padding]
axes[0].plot(
    plot_limits,
    plot_limits,
    linestyle="--",
    color="gray",
    linewidth=1.0,
)
axes[0].set_xlim(plot_limits)
axes[0].set_ylim(plot_limits)
axes[0].set_xlabel("Original within-section Moran's I")
axes[0].set_ylabel("QC-adjusted within-section Moran's I")
axes[0].set_title("Original versus QC-adjusted spatial signal")
colorbar = figure.colorbar(scatter, ax=axes[0], fraction=0.046, pad=0.04)
colorbar.set_label("Variance explained by within-section QC (%)")

ordered = sensitivity.sort_values(
    "qc_adjusted_pooled_within_sample_morans_i",
    ascending=True,
)
y_positions = np.arange(len(ordered))
bar_colors = np.where(
    ordered["qc_adjusted_spatial_fdr_0_05"],
    "#2b8cbe",
    "#bdbdbd",
)
axes[1].barh(
    y_positions,
    ordered["qc_adjusted_pooled_within_sample_morans_i"],
    color=bar_colors,
    edgecolor="white",
)
axes[1].axvline(0.0, color="black", linewidth=0.8)
axes[1].set_yticks(y_positions)
axes[1].set_yticklabels(
    [textwrap.fill(label, width=38) for label in ordered["display_label"]],
    fontsize=8,
)
axes[1].set_xlabel("QC-adjusted within-section Moran's I")
axes[1].set_title("Residual spatial autocorrelation")

figure.suptitle(
    "Sensitivity of glioma developmental-program spatial patterns "
    "to within-section QC adjustment",
    fontsize=15,
    fontweight="bold",
)
figure.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
figure.savefig(SENSITIVITY_FIGURE, dpi=300, bbox_inches="tight")
plt.close(figure)


# -----------------------------------------------------------------------------
# 7. Validate and document outputs
# -----------------------------------------------------------------------------

if maximum_raw_recalculation_difference > 1e-10:
    raise RuntimeError(
        "Recalculated raw Moran's I values did not reproduce Script 37. "
        f"Maximum difference: {maximum_raw_recalculation_difference:.3e}"
    )

if len(sensitivity) != EXPECTED_PROGRAMS:
    raise RuntimeError("The sensitivity table does not contain 13 programs.")
if len(sample_sensitivity) != EXPECTED_PROGRAMS * EXPECTED_SAMPLES:
    raise RuntimeError(
        "The per-sample sensitivity table has an unexpected row count."
    )
if not SENSITIVITY_FIGURE.is_file():
    raise RuntimeError("The QC-sensitivity figure was not created.")

significant_adjusted = sensitivity.loc[
    sensitivity["qc_adjusted_spatial_fdr_0_05"]
]
positive_adjusted = sensitivity.loc[
    sensitivity["qc_adjusted_pooled_within_sample_morans_i"] > 0
]
top_adjusted = sensitivity.iloc[0]
median_moran_ratio = float(
    sensitivity["adjusted_to_raw_moran_ratio"].median()
)
maximum_variance_explained = float(
    sensitivity["variance_explained_by_within_sample_qc"].max()
)
maximum_residual_qc_correlation = float(
    sensitivity["maximum_absolute_residual_qc_correlation"].max()
)

validation_lines = [
    "GSE237183 DEVELOPMENTAL PROGRAM QC SENSITIVITY VALIDATION",
    "=" * 57,
    "",
    f"Samples represented: {len(sample_order)}",
    f"Spots evaluated: {adata.n_obs:,}",
    f"Programs evaluated: {len(sensitivity)}",
    f"Within-section spatial neighbors requested: {SPATIAL_NEIGHBORS}",
    f"Within-section permutations per program: {N_SPATIAL_PERMUTATIONS}",
    "QC covariates: log1p total counts, log1p detected genes, and mitochondrial percentage",
    "QC adjustment: separate ordinary least-squares model within each tissue section",
    "",
    f"Programs with positive adjusted Moran's I: {len(positive_adjusted)}",
    (
        "Programs with adjusted spatial FDR < 0.05: "
        f"{len(significant_adjusted)}"
    ),
    f"Median adjusted-to-original Moran's I ratio: {median_moran_ratio:.3f}",
    (
        "Maximum variance explained by within-section QC: "
        f"{100.0 * maximum_variance_explained:.1f}%"
    ),
    (
        "Maximum absolute residual score/QC Spearman correlation: "
        f"{maximum_residual_qc_correlation:.3f}"
    ),
    f"Top adjusted spatial program: {top_adjusted['display_label']}",
    (
        "Top adjusted pooled Moran's I: "
        f"{top_adjusted['qc_adjusted_pooled_within_sample_morans_i']:.3f}"
    ),
    "",
    "Validation checks passed:",
    "- The scored AnnData object and both Script 37 audit tables were present.",
    "- All 19 samples and all 13 developmental programs were represented.",
    "- Program-score, QC, and spatial-coordinate values were finite.",
    "- Spatial neighbor graphs were restricted within individual tissue sections.",
    "- Original pooled Moran's I values reproduced the Script 37 results.",
    "- QC models were fitted separately within each tissue section.",
    "- QC-adjusted permutations shuffled residuals only within tissue sections.",
    "- Adjusted spatial p-values received BH multiple-testing correction.",
    "- Original Script 37 tables and scored AnnData were not overwritten.",
    "- Complete program-level and sample-level sensitivity tables were saved.",
    "",
    "Interpretive scope:",
    "- Persistence after adjustment supports spatial organization beyond measured spot-level QC.",
    "- Reduced adjusted Moran's I indicates partial sensitivity, not necessarily biological absence.",
    "- Residual spatial patterns remain associative and require biological validation.",
    "- Developmental-program scores do not establish fetal cell identity.",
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
    f"Program-level sensitivity table: {SENSITIVITY_FILE.resolve()}",
    f"Per-sample sensitivity table: {SAMPLE_SENSITIVITY_FILE.resolve()}",
    f"Sensitivity figure: {SENSITIVITY_FIGURE.resolve()}",
]

VALIDATION_FILE.write_text(
    "\n".join(validation_lines) + "\n",
    encoding="utf-8",
)

print(
    "GSE237183 developmental-program QC sensitivity audit "
    "completed successfully."
)
print(
    "Programs retaining adjusted spatial FDR < 0.05: "
    f"{len(significant_adjusted)}/{len(sensitivity)}"
)
print(
    f"Median adjusted-to-original Moran's I ratio: "
    f"{median_moran_ratio:.3f}"
)
print(
    "Maximum variance explained by within-section QC: "
    f"{100.0 * maximum_variance_explained:.1f}%"
)
print(
    "Top adjusted spatial program: "
    f"{top_adjusted['display_label']} "
    f"(Moran's I = "
    f"{top_adjusted['qc_adjusted_pooled_within_sample_morans_i']:.3f})"
)
print(f"Validation report: {VALIDATION_FILE.resolve()}")
print(f"Sensitivity figure: {SENSITIVITY_FIGURE.resolve()}")
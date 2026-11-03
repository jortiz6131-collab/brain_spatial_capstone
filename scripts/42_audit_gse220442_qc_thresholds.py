#!/usr/bin/env python3

"""
Audit sample-specific quality-control thresholds for GSE220442.

This script:
1. Reopens the unfiltered combined AnnData from Script 41.
2. Verifies or recalculates spot-level QC metrics.
3. Compares permissive, balanced, and stringent QC policies.
4. Uses robust within-sample thresholds so donors with different sequencing
   depths are not judged using one universal cutoff.
5. Selects the balanced policy without removing any spots.
6. Saves spot-level pass/fail decisions, thresholds, retention summaries,
   figures, and a validation report.

No AnnData object is filtered or overwritten by this script.
"""

from __future__ import annotations

import platform
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import anndata as ad
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from matplotlib.patches import Patch
from scipy import sparse
from scipy.stats import median_abs_deviation


# ---------------------------------------------------------------------
# Paths and configuration
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_H5AD = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "GSE220442"
    / "gse220442_raw_combined.h5ad"
)

TABLE_DIR = PROJECT_ROOT / "results" / "tables"
FIGURE_DIR = PROJECT_ROOT / "results" / "figures"
METADATA_DIR = PROJECT_ROOT / "data" / "metadata"

TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
METADATA_DIR.mkdir(parents=True, exist_ok=True)

THRESHOLD_TABLE = (
    TABLE_DIR / "gse220442_qc_sample_thresholds.csv"
)

SAMPLE_RETENTION_TABLE = (
    TABLE_DIR / "gse220442_qc_candidate_sample_retention.csv"
)

CONDITION_RETENTION_TABLE = (
    TABLE_DIR / "gse220442_qc_candidate_condition_retention.csv"
)

LAYER_RETENTION_TABLE = (
    TABLE_DIR / "gse220442_qc_selected_layer_retention.csv"
)

SPOT_AUDIT_TABLE = (
    TABLE_DIR / "gse220442_qc_spot_audit.csv"
)

AUDIT_FIGURE = (
    FIGURE_DIR / "gse220442_qc_threshold_audit.png"
)

SPATIAL_MASK_FIGURE = (
    FIGURE_DIR / "gse220442_qc_selected_spatial_mask.png"
)

VALIDATION_REPORT = (
    METADATA_DIR / "gse220442_qc_threshold_validation.txt"
)

SELECTED_POLICY = "balanced"


@dataclass(frozen=True)
class QCPolicy:
    name: str
    description: str
    mad_multiplier: float
    absolute_min_counts: float
    absolute_min_genes: float
    absolute_max_mito: float


POLICIES = [
    QCPolicy(
        name="permissive",
        description="4.5 MAD; minimum 300 counts and 200 genes; maximum 65% mitochondrial",
        mad_multiplier=4.5,
        absolute_min_counts=300.0,
        absolute_min_genes=200.0,
        absolute_max_mito=65.0,
    ),
    QCPolicy(
        name="balanced",
        description="3.5 MAD; minimum 500 counts and 300 genes; maximum 55% mitochondrial",
        mad_multiplier=3.5,
        absolute_min_counts=500.0,
        absolute_min_genes=300.0,
        absolute_max_mito=55.0,
    ),
    QCPolicy(
        name="stringent",
        description="3.0 MAD; minimum 750 counts and 500 genes; maximum 45% mitochondrial",
        mad_multiplier=3.0,
        absolute_min_counts=750.0,
        absolute_min_genes=500.0,
        absolute_max_mito=45.0,
    ),
]


# ---------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------

def first_existing_column(
    frame: pd.DataFrame,
    candidates: list[str],
    label: str,
) -> str:
    """Return the first available column from a list of alternatives."""

    for column in candidates:
        if column in frame.columns:
            return column

    raise KeyError(
        f"Could not identify the {label} column. "
        f"Tried: {', '.join(candidates)}"
    )


def normalized_mad(values: np.ndarray) -> float:
    """Return the normal-consistent median absolute deviation."""

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if values.size == 0:
        return 0.0

    value = float(
        median_abs_deviation(
            values,
            scale="normal",
            nan_policy="omit",
        )
    )

    return value if np.isfinite(value) else 0.0


def robust_lower_threshold(
    values: np.ndarray,
    mad_multiplier: float,
    absolute_floor: float,
) -> tuple[float, float, float]:
    """
    Calculate a lower threshold on the log1p scale.

    Returns:
        threshold on original scale,
        log1p median,
        log1p normalized MAD.
    """

    values = np.asarray(values, dtype=float)
    logged = np.log1p(np.clip(values, a_min=0.0, a_max=None))

    median_value = float(np.nanmedian(logged))
    mad_value = normalized_mad(logged)

    adaptive_threshold = float(
        np.expm1(median_value - mad_multiplier * mad_value)
    )

    threshold = max(
        float(absolute_floor),
        adaptive_threshold,
    )

    return threshold, median_value, mad_value


def robust_upper_threshold(
    values: np.ndarray,
    mad_multiplier: float,
    absolute_ceiling: float,
) -> tuple[float, float, float]:
    """
    Calculate an upper threshold on the original scale.

    Returns:
        selected threshold,
        median,
        normalized MAD.
    """

    values = np.asarray(values, dtype=float)

    median_value = float(np.nanmedian(values))
    mad_value = normalized_mad(values)

    adaptive_threshold = (
        median_value + mad_multiplier * mad_value
    )

    threshold = min(
        float(absolute_ceiling),
        float(adaptive_threshold),
    )

    return threshold, median_value, mad_value


def safe_percentage(numerator: int, denominator: int) -> float:
    if denominator == 0:
        return float("nan")

    return 100.0 * float(numerator) / float(denominator)


def resolve_spatial_coordinates(
    adata: ad.AnnData,
) -> np.ndarray | None:
    """Find full-resolution or array coordinates for spatial plotting."""

    if "spatial" in adata.obsm:
        coordinates = np.asarray(adata.obsm["spatial"])

        if (
            coordinates.ndim == 2
            and coordinates.shape[0] == adata.n_obs
            and coordinates.shape[1] >= 2
            and np.isfinite(coordinates[:, :2]).all()
        ):
            return coordinates[:, :2].astype(float)

    coordinate_pairs = [
        ("pxl_col_in_fullres", "pxl_row_in_fullres"),
        ("spatial_x", "spatial_y"),
        ("image_col", "image_row"),
        ("array_col", "array_row"),
    ]

    for x_column, y_column in coordinate_pairs:
        if x_column in adata.obs and y_column in adata.obs:
            coordinates = adata.obs[
                [x_column, y_column]
            ].to_numpy(dtype=float)

            if np.isfinite(coordinates).all():
                return coordinates

    return None


def get_sample_order(
    observation_table: pd.DataFrame,
) -> list[str]:
    """Place AD samples first, followed by controls."""

    sample_information = (
        observation_table[
            ["sample_id", "disease_group"]
        ]
        .drop_duplicates()
        .copy()
    )

    disease_priority = {
        "AD": 0,
        "Alzheimer": 0,
        "Alzheimer disease": 0,
        "control": 1,
        "Control": 1,
    }

    sample_information["disease_priority"] = (
        sample_information["disease_group"]
        .map(disease_priority)
        .fillna(2)
    )

    sample_information = sample_information.sort_values(
        ["disease_priority", "sample_id"]
    )

    return sample_information["sample_id"].tolist()


# ---------------------------------------------------------------------
# Read and validate input
# ---------------------------------------------------------------------

if not INPUT_H5AD.exists():
    raise FileNotFoundError(
        f"Script 41 combined AnnData not found: {INPUT_H5AD}"
    )

print("Auditing GSE220442 Alzheimer Visium quality-control thresholds.")

adata = sc.read_h5ad(INPUT_H5AD)

if adata.n_obs == 0 or adata.n_vars == 0:
    raise RuntimeError("The input AnnData object is empty.")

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

adata.obs[sample_column] = (
    adata.obs[sample_column].astype(str)
)

adata.obs[disease_column] = (
    adata.obs[disease_column].astype(str)
)

adata.obs[layer_column] = (
    adata.obs[layer_column]
    .astype(str)
    .replace({"nan": "Unassigned"})
)

if sparse.issparse(adata.X):
    matrix_values = adata.X.data
else:
    matrix_values = np.asarray(adata.X)

if not np.isfinite(matrix_values).all():
    raise RuntimeError(
        "The raw count matrix contains nonfinite values."
    )

if matrix_values.size and float(matrix_values.min()) < 0:
    raise RuntimeError(
        "The raw count matrix contains negative values."
    )


# ---------------------------------------------------------------------
# Verify or calculate QC metrics
# ---------------------------------------------------------------------

required_metrics = [
    "total_counts",
    "n_genes_by_counts",
    "pct_counts_mt",
]

if not all(
    metric in adata.obs.columns
    for metric in required_metrics
):
    print("Recalculating missing spot-level QC metrics.")

    if "mt" not in adata.var.columns:
        possible_symbol_columns = [
            "gene_symbols",
            "gene_symbol",
            "feature_name",
        ]

        gene_names = pd.Index(
            adata.var_names.astype(str)
        )

        for symbol_column in possible_symbol_columns:
            if symbol_column in adata.var.columns:
                gene_names = pd.Index(
                    adata.var[symbol_column].astype(str)
                )
                break

        adata.var["mt"] = (
            gene_names.str.upper().str.startswith("MT-")
        )

    if int(adata.var["mt"].sum()) == 0:
        raise RuntimeError(
            "No mitochondrial genes could be identified."
        )

    sc.pp.calculate_qc_metrics(
        adata,
        qc_vars=["mt"],
        percent_top=None,
        log1p=False,
        inplace=True,
    )

for metric in required_metrics:
    values = pd.to_numeric(
        adata.obs[metric],
        errors="coerce",
    ).to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise RuntimeError(
            f"QC metric contains nonfinite values: {metric}"
        )

total_counts = adata.obs[
    "total_counts"
].to_numpy(dtype=float)

detected_genes = adata.obs[
    "n_genes_by_counts"
].to_numpy(dtype=float)

mitochondrial_percentage = adata.obs[
    "pct_counts_mt"
].to_numpy(dtype=float)

# Scanpy reports mitochondrial percentage on a 0–100 scale.
# This fallback handles an unexpected 0–1 fraction scale.
if (
    mitochondrial_percentage.size
    and mitochondrial_percentage.max() <= 1.0
):
    mitochondrial_percentage = (
        mitochondrial_percentage * 100.0
    )

sample_values = (
    adata.obs[sample_column].astype(str).to_numpy()
)

disease_values = (
    adata.obs[disease_column].astype(str).to_numpy()
)

layer_values = (
    adata.obs[layer_column].astype(str).to_numpy()
)

sample_order = get_sample_order(
    pd.DataFrame(
        {
            "sample_id": sample_values,
            "disease_group": disease_values,
        }
    )
)

if len(sample_order) != 6:
    raise RuntimeError(
        f"Expected six samples, found {len(sample_order)}."
    )

if len(pd.unique(disease_values)) != 2:
    raise RuntimeError(
        "Expected exactly two disease groups."
    )


# ---------------------------------------------------------------------
# Calculate policy-specific thresholds and pass/fail masks
# ---------------------------------------------------------------------

threshold_records: list[dict] = []
policy_masks: dict[str, np.ndarray] = {}

for policy in POLICIES:
    pass_mask = np.zeros(adata.n_obs, dtype=bool)

    for sample_id in sample_order:
        sample_mask = sample_values == sample_id

        sample_counts = total_counts[sample_mask]
        sample_genes = detected_genes[sample_mask]
        sample_mito = mitochondrial_percentage[sample_mask]

        count_threshold, count_median_log, count_mad_log = (
            robust_lower_threshold(
                sample_counts,
                policy.mad_multiplier,
                policy.absolute_min_counts,
            )
        )

        gene_threshold, gene_median_log, gene_mad_log = (
            robust_lower_threshold(
                sample_genes,
                policy.mad_multiplier,
                policy.absolute_min_genes,
            )
        )

        mito_threshold, mito_median, mito_mad = (
            robust_upper_threshold(
                sample_mito,
                policy.mad_multiplier,
                policy.absolute_max_mito,
            )
        )

        sample_pass = (
            (sample_counts >= count_threshold)
            & (sample_genes >= gene_threshold)
            & (sample_mito <= mito_threshold)
        )

        pass_mask[sample_mask] = sample_pass

        sample_disease = pd.unique(
            disease_values[sample_mask]
        )

        if len(sample_disease) != 1:
            raise RuntimeError(
                f"Sample {sample_id} has multiple disease labels."
            )

        threshold_records.append(
            {
                "policy": policy.name,
                "policy_description": policy.description,
                "sample_id": sample_id,
                "disease_group": sample_disease[0],
                "spots_evaluated": int(sample_mask.sum()),
                "lower_total_counts": count_threshold,
                "lower_detected_genes": gene_threshold,
                "upper_mitochondrial_percentage": mito_threshold,
                "median_log1p_total_counts": count_median_log,
                "mad_log1p_total_counts": count_mad_log,
                "median_log1p_detected_genes": gene_median_log,
                "mad_log1p_detected_genes": gene_mad_log,
                "median_mitochondrial_percentage": mito_median,
                "mad_mitochondrial_percentage": mito_mad,
                "spots_retained": int(sample_pass.sum()),
                "retention_percentage": safe_percentage(
                    int(sample_pass.sum()),
                    int(sample_mask.sum()),
                ),
            }
        )

    policy_masks[policy.name] = pass_mask

threshold_table = pd.DataFrame(threshold_records)

if SELECTED_POLICY not in policy_masks:
    raise RuntimeError(
        f"Selected policy was not evaluated: {SELECTED_POLICY}"
    )

selected_mask = policy_masks[SELECTED_POLICY]

if int(selected_mask.sum()) == 0:
    raise RuntimeError(
        "The selected policy retained no spots."
    )


# ---------------------------------------------------------------------
# Build sample, condition, layer, and spot audit tables
# ---------------------------------------------------------------------

sample_retention_records: list[dict] = []
condition_retention_records: list[dict] = []

for policy in POLICIES:
    pass_mask = policy_masks[policy.name]

    policy_thresholds = (
        threshold_table.loc[
            threshold_table["policy"] == policy.name
        ]
        .set_index("sample_id")
    )

    for sample_id in sample_order:
        sample_mask = sample_values == sample_id
        retained_mask = sample_mask & pass_mask

        thresholds = policy_thresholds.loc[sample_id]

        low_count_failures = int(
            (
                sample_mask
                & (
                    total_counts
                    < thresholds["lower_total_counts"]
                )
            ).sum()
        )

        low_gene_failures = int(
            (
                sample_mask
                & (
                    detected_genes
                    < thresholds["lower_detected_genes"]
                )
            ).sum()
        )

        high_mito_failures = int(
            (
                sample_mask
                & (
                    mitochondrial_percentage
                    > thresholds[
                        "upper_mitochondrial_percentage"
                    ]
                )
            ).sum()
        )

        sample_disease = pd.unique(
            disease_values[sample_mask]
        )[0]

        sample_retention_records.append(
            {
                "policy": policy.name,
                "sample_id": sample_id,
                "disease_group": sample_disease,
                "spots_evaluated": int(sample_mask.sum()),
                "spots_retained": int(retained_mask.sum()),
                "spots_removed": int(
                    sample_mask.sum() - retained_mask.sum()
                ),
                "retention_percentage": safe_percentage(
                    int(retained_mask.sum()),
                    int(sample_mask.sum()),
                ),
                "low_count_flags": low_count_failures,
                "low_gene_flags": low_gene_failures,
                "high_mitochondrial_flags": high_mito_failures,
            }
        )

    for disease_group in pd.unique(disease_values):
        disease_mask = disease_values == disease_group
        retained_mask = disease_mask & pass_mask

        condition_retention_records.append(
            {
                "policy": policy.name,
                "disease_group": disease_group,
                "spots_evaluated": int(disease_mask.sum()),
                "spots_retained": int(retained_mask.sum()),
                "spots_removed": int(
                    disease_mask.sum() - retained_mask.sum()
                ),
                "retention_percentage": safe_percentage(
                    int(retained_mask.sum()),
                    int(disease_mask.sum()),
                ),
            }
        )

sample_retention = pd.DataFrame(
    sample_retention_records
)

condition_retention = pd.DataFrame(
    condition_retention_records
)

layer_frame = pd.DataFrame(
    {
        "cortical_layer": layer_values,
        "disease_group": disease_values,
        "selected_qc_pass": selected_mask,
    }
)

layer_retention = (
    layer_frame
    .groupby(
        ["cortical_layer", "disease_group"],
        dropna=False,
        observed=False,
    )
    .agg(
        spots_evaluated=("selected_qc_pass", "size"),
        spots_retained=("selected_qc_pass", "sum"),
    )
    .reset_index()
)

layer_retention["spots_removed"] = (
    layer_retention["spots_evaluated"]
    - layer_retention["spots_retained"]
)

layer_retention["retention_percentage"] = (
    100.0
    * layer_retention["spots_retained"]
    / layer_retention["spots_evaluated"]
)

selected_thresholds = (
    threshold_table.loc[
        threshold_table["policy"] == SELECTED_POLICY
    ]
    .set_index("sample_id")
)

lower_count_by_spot = np.array(
    [
        selected_thresholds.loc[
            sample_id,
            "lower_total_counts",
        ]
        for sample_id in sample_values
    ],
    dtype=float,
)

lower_gene_by_spot = np.array(
    [
        selected_thresholds.loc[
            sample_id,
            "lower_detected_genes",
        ]
        for sample_id in sample_values
    ],
    dtype=float,
)

upper_mito_by_spot = np.array(
    [
        selected_thresholds.loc[
            sample_id,
            "upper_mitochondrial_percentage",
        ]
        for sample_id in sample_values
    ],
    dtype=float,
)

low_count_flag = total_counts < lower_count_by_spot
low_gene_flag = detected_genes < lower_gene_by_spot
high_mito_flag = (
    mitochondrial_percentage > upper_mito_by_spot
)

failure_reasons: list[str] = []

for low_count, low_gene, high_mito in zip(
    low_count_flag,
    low_gene_flag,
    high_mito_flag,
):
    reasons = []

    if low_count:
        reasons.append("low_counts")

    if low_gene:
        reasons.append("low_genes")

    if high_mito:
        reasons.append("high_mitochondrial_percentage")

    failure_reasons.append(
        "|".join(reasons) if reasons else "pass"
    )

spot_audit = pd.DataFrame(
    {
        "spot_id": adata.obs_names.astype(str),
        "sample_id": sample_values,
        "disease_group": disease_values,
        "cortical_layer": layer_values,
        "total_counts": total_counts,
        "detected_genes": detected_genes,
        "mitochondrial_percentage": mitochondrial_percentage,
        "selected_policy": SELECTED_POLICY,
        "selected_lower_total_counts": lower_count_by_spot,
        "selected_lower_detected_genes": lower_gene_by_spot,
        "selected_upper_mitochondrial_percentage": (
            upper_mito_by_spot
        ),
        "selected_qc_pass": selected_mask,
        "selected_failure_reason": failure_reasons,
    }
)

for policy in POLICIES:
    spot_audit[
        f"qc_pass_{policy.name}"
    ] = policy_masks[policy.name]

threshold_table.to_csv(
    THRESHOLD_TABLE,
    index=False,
)

sample_retention.to_csv(
    SAMPLE_RETENTION_TABLE,
    index=False,
)

condition_retention.to_csv(
    CONDITION_RETENTION_TABLE,
    index=False,
)

layer_retention.to_csv(
    LAYER_RETENTION_TABLE,
    index=False,
)

spot_audit.to_csv(
    SPOT_AUDIT_TABLE,
    index=False,
)


# ---------------------------------------------------------------------
# Create the main QC-threshold audit figure
# ---------------------------------------------------------------------

disease_colors = {
    "AD": "#E66101",
    "Alzheimer": "#E66101",
    "Alzheimer disease": "#E66101",
    "control": "#1B9E77",
    "Control": "#1B9E77",
}

sample_disease_map = (
    pd.DataFrame(
        {
            "sample_id": sample_values,
            "disease_group": disease_values,
        }
    )
    .drop_duplicates()
    .set_index("sample_id")["disease_group"]
    .to_dict()
)

sample_colors = [
    disease_colors.get(
        sample_disease_map[sample_id],
        "#777777",
    )
    for sample_id in sample_order
]

selected_sample_retention = (
    sample_retention.loc[
        sample_retention["policy"] == SELECTED_POLICY
    ]
    .set_index("sample_id")
    .loc[sample_order]
)

fig, axes = plt.subplots(
    2,
    3,
    figsize=(19, 11),
)

fig.suptitle(
    "GSE220442 sample-adaptive Visium quality-control audit",
    fontsize=17,
    fontweight="bold",
)

metric_specs = [
    (
        axes[0, 0],
        total_counts,
        "Raw UMI counts per spot",
        "lower_total_counts",
        True,
    ),
    (
        axes[0, 1],
        detected_genes,
        "Detected genes per spot",
        "lower_detected_genes",
        True,
    ),
    (
        axes[0, 2],
        mitochondrial_percentage,
        "Mitochondrial percentage",
        "upper_mitochondrial_percentage",
        False,
    ),
]

for (
    axis,
    metric_values,
    ylabel,
    threshold_column,
    use_log_scale,
) in metric_specs:
    plot_data = [
        metric_values[sample_values == sample_id]
        for sample_id in sample_order
    ]

    boxplot = axis.boxplot(
        plot_data,
        tick_labels=sample_order,
        showfliers=False,
        patch_artist=True,
        widths=0.65,
    )

    for patch, color in zip(
        boxplot["boxes"],
        sample_colors,
    ):
        patch.set_facecolor(color)
        patch.set_alpha(0.70)

    for position, sample_id in enumerate(
        sample_order,
        start=1,
    ):
        threshold_value = selected_thresholds.loc[
            sample_id,
            threshold_column,
        ]

        axis.scatter(
            position,
            threshold_value,
            marker="_",
            s=250,
            linewidths=3,
            color="black",
            zorder=5,
        )

    axis.set_ylabel(ylabel)
    axis.set_xlabel("Donor")
    axis.tick_params(
        axis="x",
        rotation=35,
    )
    axis.grid(
        axis="y",
        alpha=0.25,
    )

    if use_log_scale:
        axis.set_yscale("log")

axes[0, 0].set_title(
    "Counts with balanced lower thresholds"
)

axes[0, 1].set_title(
    "Genes with balanced lower thresholds"
)

axes[0, 2].set_title(
    "Mitochondrial percentage with balanced upper thresholds"
)

policy_colors = {
    "permissive": "#67A9CF",
    "balanced": "#2166AC",
    "stringent": "#B2182B",
}

x_positions = np.arange(len(sample_order))
bar_width = 0.24

for policy_index, policy in enumerate(POLICIES):
    policy_rates = (
        sample_retention.loc[
            sample_retention["policy"] == policy.name
        ]
        .set_index("sample_id")
        .loc[sample_order, "retention_percentage"]
        .to_numpy(dtype=float)
    )

    axes[1, 0].bar(
        x_positions
        + (
            policy_index
            - (len(POLICIES) - 1) / 2
        )
        * bar_width,
        policy_rates,
        width=bar_width,
        color=policy_colors[policy.name],
        label=policy.name.capitalize(),
    )

axes[1, 0].set_title(
    "Retention under candidate QC policies"
)

axes[1, 0].set_ylabel("Retained spots (%)")
axes[1, 0].set_xlabel("Donor")
axes[1, 0].set_xticks(x_positions)
axes[1, 0].set_xticklabels(
    sample_order,
    rotation=35,
    ha="right",
)
axes[1, 0].set_ylim(0, 105)
axes[1, 0].grid(
    axis="y",
    alpha=0.25,
)
axes[1, 0].legend(
    frameon=False,
)

condition_order = sorted(
    pd.unique(disease_values),
    key=lambda value: (
        0 if str(value).lower() != "control" else 1,
        str(value),
    ),
)

condition_x = np.arange(len(condition_order))

for policy_index, policy in enumerate(POLICIES):
    rates = (
        condition_retention.loc[
            condition_retention["policy"] == policy.name
        ]
        .set_index("disease_group")
        .loc[
            condition_order,
            "retention_percentage",
        ]
        .to_numpy(dtype=float)
    )

    axes[1, 1].bar(
        condition_x
        + (
            policy_index
            - (len(POLICIES) - 1) / 2
        )
        * bar_width,
        rates,
        width=bar_width,
        color=policy_colors[policy.name],
        label=policy.name.capitalize(),
    )

axes[1, 1].set_title(
    "Retention by disease group"
)

axes[1, 1].set_ylabel("Retained spots (%)")
axes[1, 1].set_xticks(condition_x)
axes[1, 1].set_xticklabels(condition_order)
axes[1, 1].set_ylim(0, 105)
axes[1, 1].grid(
    axis="y",
    alpha=0.25,
)

overall_layer_retention = (
    pd.DataFrame(
        {
            "cortical_layer": layer_values,
            "selected_qc_pass": selected_mask,
        }
    )
    .groupby(
        "cortical_layer",
        observed=False,
    )
    .agg(
        spots_evaluated=("selected_qc_pass", "size"),
        spots_retained=("selected_qc_pass", "sum"),
    )
    .reset_index()
)

overall_layer_retention["retention_percentage"] = (
    100.0
    * overall_layer_retention["spots_retained"]
    / overall_layer_retention["spots_evaluated"]
)

preferred_layer_order = [
    "Layer 1",
    "Layer 2",
    "Layer 3",
    "Layer 4",
    "Layer 5",
    "Layer 6",
    "White Matter",
    "Noise",
    "Unassigned",
]

available_layers = (
    overall_layer_retention["cortical_layer"]
    .astype(str)
    .tolist()
)

ordered_layers = [
    layer
    for layer in preferred_layer_order
    if layer in available_layers
]

ordered_layers.extend(
    sorted(
        set(available_layers) - set(ordered_layers)
    )
)

layer_plot = (
    overall_layer_retention
    .set_index("cortical_layer")
    .loc[ordered_layers]
)

layer_y = np.arange(len(layer_plot))

axes[1, 2].barh(
    layer_y,
    layer_plot["retention_percentage"],
    color="#4C78A8",
)

axes[1, 2].set_yticks(layer_y)
axes[1, 2].set_yticklabels(layer_plot.index)
axes[1, 2].invert_yaxis()
axes[1, 2].set_xlim(0, 105)
axes[1, 2].set_xlabel("Retained spots (%)")
axes[1, 2].set_title(
    "Balanced-policy retention by author layer"
)
axes[1, 2].grid(
    axis="x",
    alpha=0.25,
)

legend_handles = [
    Patch(
        facecolor="#E66101",
        alpha=0.70,
        label="AD",
    ),
    Patch(
        facecolor="#1B9E77",
        alpha=0.70,
        label="Control",
    ),
    Patch(
        facecolor="black",
        label="Selected threshold",
    ),
]

fig.legend(
    handles=legend_handles,
    loc="upper center",
    bbox_to_anchor=(0.5, 0.955),
    ncol=3,
    frameon=False,
)

fig.tight_layout(
    rect=(0, 0, 1, 0.93)
)

fig.savefig(
    AUDIT_FIGURE,
    dpi=200,
    bbox_inches="tight",
)

plt.close(fig)


# ---------------------------------------------------------------------
# Plot the spatial locations of selected QC failures
# ---------------------------------------------------------------------

spatial_coordinates = resolve_spatial_coordinates(
    adata
)

spatial_figure_saved = False

if spatial_coordinates is not None:
    figure, axes = plt.subplots(
        2,
        3,
        figsize=(16, 10),
    )

    axes = np.asarray(axes).ravel()

    for axis, sample_id in zip(
        axes,
        sample_order,
    ):
        sample_mask = sample_values == sample_id
        sample_pass = selected_mask[sample_mask]
        coordinates = spatial_coordinates[sample_mask]

        passing_coordinates = coordinates[sample_pass]
        failing_coordinates = coordinates[~sample_pass]

        if passing_coordinates.size:
            axis.scatter(
                passing_coordinates[:, 0],
                passing_coordinates[:, 1],
                s=3,
                color="#BDBDBD",
                alpha=0.65,
                linewidths=0,
                label="Pass",
            )

        if failing_coordinates.size:
            axis.scatter(
                failing_coordinates[:, 0],
                failing_coordinates[:, 1],
                s=5,
                color="#D7301F",
                alpha=0.85,
                linewidths=0,
                label="Fail",
            )

        retained_count = int(sample_pass.sum())
        evaluated_count = int(sample_pass.size)

        axis.set_title(
            f"{sample_id} | {retained_count:,}/{evaluated_count:,} retained"
        )

        axis.set_aspect("equal")
        axis.invert_yaxis()
        axis.set_xticks([])
        axis.set_yticks([])

    figure.suptitle(
        "Spatial distribution of balanced-policy QC decisions",
        fontsize=16,
        fontweight="bold",
    )

    figure.legend(
        handles=[
            Patch(
                facecolor="#BDBDBD",
                label="Pass",
            ),
            Patch(
                facecolor="#D7301F",
                label="Fail",
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=2,
        frameon=False,
    )

    figure.tight_layout(
        rect=(0, 0, 1, 0.92)
    )

    figure.savefig(
        SPATIAL_MASK_FIGURE,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(figure)

    spatial_figure_saved = True


# ---------------------------------------------------------------------
# Summarize selected-policy results
# ---------------------------------------------------------------------

selected_sample_summary = (
    sample_retention.loc[
        sample_retention["policy"] == SELECTED_POLICY
    ]
    .copy()
)

selected_condition_summary = (
    condition_retention.loc[
        condition_retention["policy"] == SELECTED_POLICY
    ]
    .copy()
)

spots_retained = int(selected_mask.sum())
spots_removed = int(adata.n_obs - spots_retained)

overall_retention = safe_percentage(
    spots_retained,
    adata.n_obs,
)

minimum_sample_retention = float(
    selected_sample_summary[
        "retention_percentage"
    ].min()
)

maximum_sample_retention = float(
    selected_sample_summary[
        "retention_percentage"
    ].max()
)

condition_retention_gap = float(
    selected_condition_summary[
        "retention_percentage"
    ].max()
    - selected_condition_summary[
        "retention_percentage"
    ].min()
)

sample_retention_warning = (
    minimum_sample_retention < 70.0
)

condition_balance_warning = (
    condition_retention_gap > 10.0
)

all_samples_retained = bool(
    (
        selected_sample_summary["spots_retained"] > 0
    ).all()
)

if not all_samples_retained:
    raise RuntimeError(
        "At least one donor lost all spots under the selected policy."
    )

policy_description = next(
    policy.description
    for policy in POLICIES
    if policy.name == SELECTED_POLICY
)


# ---------------------------------------------------------------------
# Write validation report
# ---------------------------------------------------------------------

report_lines = [
    "GSE220442 ALZHEIMER VISIUM QC-THRESHOLD AUDIT",
    "================================================",
    "",
    f"Input AnnData: {INPUT_H5AD}",
    f"Spots evaluated: {adata.n_obs:,}",
    f"Genes present: {adata.n_vars:,}",
    f"Samples represented: {len(sample_order)}",
    f"Disease groups represented: {len(pd.unique(disease_values))}",
    f"Author cortical-layer labels represented: {len(pd.unique(layer_values))}",
    "",
    "QC policies evaluated:",
]

for policy in POLICIES:
    report_lines.append(
        f"- {policy.name}: {policy.description}"
    )

report_lines.extend(
    [
        "",
        f"Selected policy: {SELECTED_POLICY}",
        f"Selected-policy definition: {policy_description}",
        (
            "Threshold construction: robust sample-specific median/MAD "
            "thresholds combined with prespecified absolute safeguards"
        ),
        (
            "High-count spots were not removed because genuine Visium tissue "
            "regions can contain substantially different RNA quantities."
        ),
        (
            "Author Noise labels were audited but were not used as automatic "
            "QC exclusion criteria."
        ),
        "",
        f"Spots retained: {spots_retained:,}/{adata.n_obs:,} ({overall_retention:.1f}%)",
        f"Spots removed: {spots_removed:,}",
        (
            "Minimum donor retention: "
            f"{minimum_sample_retention:.1f}%"
        ),
        (
            "Maximum donor retention: "
            f"{maximum_sample_retention:.1f}%"
        ),
        (
            "Absolute disease-group retention difference: "
            f"{condition_retention_gap:.1f} percentage points"
        ),
        "",
        "Selected-policy donor results:",
    ]
)

for sample_id in sample_order:
    sample_row = selected_sample_summary.loc[
        selected_sample_summary["sample_id"] == sample_id
    ].iloc[0]

    threshold_row = selected_thresholds.loc[sample_id]

    report_lines.append(
        (
            f"- {sample_id} ({sample_row['disease_group']}): "
            f"{int(sample_row['spots_retained']):,}/"
            f"{int(sample_row['spots_evaluated']):,} retained "
            f"({sample_row['retention_percentage']:.1f}%); "
            f"counts >= {threshold_row['lower_total_counts']:.1f}, "
            f"genes >= {threshold_row['lower_detected_genes']:.1f}, "
            f"mitochondrial <= "
            f"{threshold_row['upper_mitochondrial_percentage']:.1f}%"
        )
    )

report_lines.extend(
    [
        "",
        "Selected-policy disease-group results:",
    ]
)

for _, row in selected_condition_summary.iterrows():
    report_lines.append(
        (
            f"- {row['disease_group']}: "
            f"{int(row['spots_retained']):,}/"
            f"{int(row['spots_evaluated']):,} retained "
            f"({row['retention_percentage']:.1f}%)"
        )
    )

report_lines.extend(
    [
        "",
        "Review flags:",
        (
            "- Donor-retention flag: "
            + (
                "REVIEW — at least one donor retained less than 70%."
                if sample_retention_warning
                else "passed — every donor retained at least 70%."
            )
        ),
        (
            "- Disease-balance flag: "
            + (
                "REVIEW — AD and control retention differed by more than "
                "10 percentage points."
                if condition_balance_warning
                else "passed — AD and control retention differed by no "
                "more than 10 percentage points."
            )
        ),
        "",
        "Validation checks passed:",
        "- The Script 41 combined raw AnnData object was present and reopened.",
        "- Raw count values were finite and nonnegative.",
        "- All six donors and both disease groups were represented.",
        "- Total counts, detected genes, and mitochondrial percentages were finite.",
        "- QC thresholds were calculated separately within every donor.",
        "- Three prespecified QC policies were compared.",
        "- The balanced policy retained spots from every donor.",
        "- Spot-level pass/fail decisions and failure reasons were saved.",
        "- Donor, disease-group, and cortical-layer retention were quantified.",
        "- The raw AnnData object was not filtered or overwritten.",
        "",
        "Interpretive scope:",
        (
            "- These decisions identify technical outliers relative to each "
            "individual tissue section."
        ),
        (
            "- Different thresholds among donors reflect robust adaptation "
            "to donor and section-level sequencing-depth differences."
        ),
        (
            "- Mitochondrial percentage can reflect technical degradation, "
            "biological state, or both; therefore the selected rule is intentionally cautious."
        ),
        (
            "- Author cortical-layer and Noise labels remain annotations and "
            "are not treated as QC ground truth."
        ),
        (
            "- Disease comparisons must use the six donors as biological "
            "replicates rather than treating spots as independent samples."
        ),
        "",
        f"Python version: {platform.python_version()}",
        f"Scanpy version: {sc.__version__}",
        f"AnnData version: {ad.__version__}",
        f"pandas version: {pd.__version__}",
        f"NumPy version: {np.__version__}",
        f"SciPy version: {sys.modules['scipy'].__version__}",
        f"matplotlib version: {matplotlib.__version__}",
        "",
        f"Threshold table: {THRESHOLD_TABLE}",
        f"Sample-retention table: {SAMPLE_RETENTION_TABLE}",
        f"Condition-retention table: {CONDITION_RETENTION_TABLE}",
        f"Layer-retention table: {LAYER_RETENTION_TABLE}",
        f"Spot audit table: {SPOT_AUDIT_TABLE}",
        f"QC audit figure: {AUDIT_FIGURE}",
    ]
)

if spatial_figure_saved:
    report_lines.append(
        f"Spatial QC mask figure: {SPATIAL_MASK_FIGURE}"
    )
else:
    report_lines.append(
        "Spatial QC mask figure: not created because combined coordinates were unavailable"
    )

VALIDATION_REPORT.write_text(
    "\n".join(report_lines) + "\n",
    encoding="utf-8",
)


# ---------------------------------------------------------------------
# Terminal summary
# ---------------------------------------------------------------------

print("GSE220442 QC-threshold audit completed successfully.")
print(f"Selected policy: {SELECTED_POLICY}")
print(
    f"Spots retained: {spots_retained:,}/{adata.n_obs:,} "
    f"({overall_retention:.1f}%)"
)
print(
    f"Minimum donor retention: {minimum_sample_retention:.1f}%"
)
print(
    "Disease-group retention difference: "
    f"{condition_retention_gap:.1f} percentage points"
)
print(f"Validation report: {VALIDATION_REPORT}")
print(f"QC audit figure: {AUDIT_FIGURE}")

if spatial_figure_saved:
    print(f"Spatial QC mask figure: {SPATIAL_MASK_FIGURE}")
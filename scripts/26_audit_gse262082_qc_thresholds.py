#!/usr/bin/env python3
"""
Audit candidate spot-level QC thresholds for GSE262082.

This script compares several filtering strategies without
modifying or filtering the raw AnnData object. It creates
per-spot pass/fail flags, retention summaries, distribution
plots, and spatial removal maps.
"""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# -----------------------------------------------------------------------------
# 1. Paths
# -----------------------------------------------------------------------------

PROJECT_ROOT = Path.cwd()

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "GSE262082"
    / "gse262082_spatial_raw.h5ad"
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
    TABLE_DIR,
    FIGURE_DIR,
    METADATA_DIR,
):
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

THRESHOLD_FILE = (
    TABLE_DIR
    / "gse262082_qc_threshold_candidates.csv"
)

SUMMARY_FILE = (
    TABLE_DIR
    / "gse262082_qc_sensitivity_summary.csv"
)

AUDIT_FILE = (
    TABLE_DIR
    / "gse262082_spot_qc_filter_audit.csv"
)

DISTRIBUTION_FIGURE = (
    FIGURE_DIR
    / "gse262082_qc_threshold_distributions.png"
)

SPATIAL_FIGURE = (
    FIGURE_DIR
    / "gse262082_qc_threshold_spatial_audit.png"
)

VALIDATION_FILE = (
    METADATA_DIR
    / "gse262082_qc_threshold_audit_validation.txt"
)


# -----------------------------------------------------------------------------
# 2. Helper functions
# -----------------------------------------------------------------------------

def scaled_mad(
    values: np.ndarray,
) -> float:
    """
    Return the normal-consistent median absolute deviation.
    """

    values = np.asarray(
        values,
        dtype=float,
    )

    median = float(
        np.median(values)
    )

    return float(
        1.4826
        * np.median(
            np.abs(values - median)
        )
    )


def robust_lower_cutoff(
    values: np.ndarray,
    n_mad: float = 3.0,
) -> float:
    """
    Calculate a lower cutoff on the log1p scale.
    """

    values = np.asarray(
        values,
        dtype=float,
    )

    transformed = np.log1p(
        values
    )

    median = float(
        np.median(transformed)
    )

    dispersion = scaled_mad(
        transformed
    )

    if dispersion == 0:
        return float(
            np.quantile(
                values,
                0.01,
            )
        )

    return float(
        max(
            0.0,
            np.expm1(
                median
                - n_mad * dispersion
            ),
        )
    )


def robust_upper_cutoff(
    values: np.ndarray,
    n_mad: float = 3.0,
) -> float:
    """
    Calculate an upper cutoff on the original scale.
    """

    values = np.asarray(
        values,
        dtype=float,
    )

    median = float(
        np.median(values)
    )

    dispersion = scaled_mad(
        values
    )

    if dispersion == 0:
        return float(
            np.quantile(
                values,
                0.99,
            )
        )

    return float(
        min(
            100.0,
            median
            + n_mad * dispersion,
        )
    )


def rule_passes(
    frame: pd.DataFrame,
    min_counts: float,
    min_genes: float,
    max_mito: float,
) -> pd.Series:
    """
    Return a spot-retention mask for one QC rule.
    """

    return (
        (
            frame["total_counts"]
            >= min_counts
        )
        & (
            frame["n_genes_by_counts"]
            >= min_genes
        )
        & (
            frame["pct_counts_mt"]
            <= max_mito
        )
    )


# -----------------------------------------------------------------------------
# 3. Read and validate the raw spatial object
# -----------------------------------------------------------------------------

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        "Missing input AnnData object: "
        f"{INPUT_FILE}. "
        "Run Script 25 first."
    )

adata = ad.read_h5ad(
    INPUT_FILE
)

required_obs_columns = {
    "total_counts",
    "n_genes_by_counts",
    "pct_counts_mt",
    "pxl_row_in_fullres",
    "pxl_col_in_fullres",
    "in_tissue",
}

missing_obs_columns = (
    required_obs_columns
    - set(adata.obs.columns)
)

if missing_obs_columns:
    raise ValueError(
        "The input object is missing required "
        "QC columns: "
        + ", ".join(
            sorted(missing_obs_columns)
        )
    )

if (
    "spatial" not in adata.uns
    or len(adata.uns["spatial"]) != 1
):
    raise ValueError(
        "Expected exactly one Visium library "
        "in uns['spatial']."
    )

library_id = next(
    iter(adata.uns["spatial"])
)

spatial_data = (
    adata.uns["spatial"][library_id]
)

if (
    "hires"
    not in spatial_data["images"]
):
    raise ValueError(
        "High-resolution tissue image was "
        "absent from AnnData."
    )

if (
    "tissue_hires_scalef"
    not in spatial_data["scalefactors"]
):
    raise ValueError(
        "High-resolution Visium scale "
        "factor was absent."
    )

qc = adata.obs[
    [
        "total_counts",
        "n_genes_by_counts",
        "pct_counts_mt",
        "pxl_row_in_fullres",
        "pxl_col_in_fullres",
        "in_tissue",
    ]
].copy()

qc.insert(
    0,
    "barcode",
    qc.index.astype(str),
)


# -----------------------------------------------------------------------------
# 4. Define candidate QC rules
# -----------------------------------------------------------------------------

robust_min_counts = (
    robust_lower_cutoff(
        qc["total_counts"].to_numpy()
    )
)

robust_min_genes = (
    robust_lower_cutoff(
        qc[
            "n_genes_by_counts"
        ].to_numpy()
    )
)

robust_max_mito = (
    robust_upper_cutoff(
        qc["pct_counts_mt"].to_numpy()
    )
)

thresholds = pd.DataFrame(
    [
        {
            "rule_id": "technical_floor",
            "rule_label": "Technical floor",
            "min_total_counts": 500.0,
            "min_detected_genes": 200.0,
            "max_pct_mito": 25.0,
            "purpose": (
                "Minimal guardrails against clearly "
                "empty or damaged spots"
            ),
        },
        {
            "rule_id": "robust_mad",
            "rule_label": "Data-driven MAD",
            "min_total_counts": (
                robust_min_counts
            ),
            "min_detected_genes": (
                robust_min_genes
            ),
            "max_pct_mito": (
                robust_max_mito
            ),
            "purpose": (
                "Median plus or minus three "
                "scaled MAD values"
            ),
        },
        {
            "rule_id": "balanced_fixed",
            "rule_label": "Balanced fixed",
            "min_total_counts": 2000.0,
            "min_detected_genes": 1000.0,
            "max_pct_mito": 15.0,
            "purpose": (
                "Moderate fixed thresholds for "
                "sensitivity comparison"
            ),
        },
        {
            "rule_id": "conservative_fixed",
            "rule_label": "Conservative fixed",
            "min_total_counts": 5000.0,
            "min_detected_genes": 2000.0,
            "max_pct_mito": 10.0,
            "purpose": (
                "Strict thresholds used only as "
                "a sensitivity analysis"
            ),
        },
    ]
)

thresholds.to_csv(
    THRESHOLD_FILE,
    index=False,
)


# -----------------------------------------------------------------------------
# 5. Apply candidate rules without filtering AnnData
# -----------------------------------------------------------------------------

summary_rows = []

for rule in thresholds.itertuples(
    index=False
):

    pass_column = (
        f"pass_{rule.rule_id}"
    )

    qc[pass_column] = rule_passes(
        qc,
        min_counts=float(
            rule.min_total_counts
        ),
        min_genes=float(
            rule.min_detected_genes
        ),
        max_mito=float(
            rule.max_pct_mito
        ),
    )

    low_counts = (
        qc["total_counts"]
        < float(rule.min_total_counts)
    )

    low_genes = (
        qc["n_genes_by_counts"]
        < float(rule.min_detected_genes)
    )

    high_mito = (
        qc["pct_counts_mt"]
        > float(rule.max_pct_mito)
    )

    retained = int(
        qc[pass_column].sum()
    )

    removed = int(
        (~qc[pass_column]).sum()
    )

    summary_rows.append(
        {
            "rule_id": rule.rule_id,
            "rule_label": rule.rule_label,
            "min_total_counts": float(
                rule.min_total_counts
            ),
            "min_detected_genes": float(
                rule.min_detected_genes
            ),
            "max_pct_mito": float(
                rule.max_pct_mito
            ),
            "total_spots": int(
                len(qc)
            ),
            "spots_retained": retained,
            "spots_removed": removed,
            "retention_percent": (
                100.0
                * retained
                / len(qc)
            ),
            "spots_below_count_threshold": int(
                low_counts.sum()
            ),
            "spots_below_gene_threshold": int(
                low_genes.sum()
            ),
            "spots_above_mito_threshold": int(
                high_mito.sum()
            ),
        }
    )

summary = pd.DataFrame(
    summary_rows
)

summary.to_csv(
    SUMMARY_FILE,
    index=False,
)

qc.to_csv(
    AUDIT_FILE,
    index=False,
)


# -----------------------------------------------------------------------------
# 6. Plot QC distributions with candidate thresholds
# -----------------------------------------------------------------------------

colors = {
    "technical_floor": "#1B9E77",
    "robust_mad": "#7570B3",
    "balanced_fixed": "#D95F02",
    "conservative_fixed": "#E7298A",
}

fig, axes = plt.subplots(
    1,
    3,
    figsize=(16, 4.8),
)

distribution_specs = [
    (
        "total_counts",
        "min_total_counts",
        "Total UMI counts",
        "lower",
    ),
    (
        "n_genes_by_counts",
        "min_detected_genes",
        "Detected genes",
        "lower",
    ),
    (
        "pct_counts_mt",
        "max_pct_mito",
        "Mitochondrial counts (%)",
        "upper",
    ),
]

for axis, (
    value_column,
    cutoff_column,
    label,
    direction,
) in zip(
    axes,
    distribution_specs,
):

    axis.hist(
        qc[value_column],
        bins=50,
        color="#BDBDBD",
        edgecolor="white",
    )

    for rule in thresholds.itertuples(
        index=False
    ):
        cutoff = float(
            getattr(
                rule,
                cutoff_column,
            )
        )

        axis.axvline(
            cutoff,
            color=colors[rule.rule_id],
            linewidth=1.8,
            linestyle="--",
            label=rule.rule_label,
        )

    axis.set_title(label)
    axis.set_xlabel(label)

    axis.set_ylabel(
        "Number of spots"
    )

    axis.text(
        0.98,
        0.95,
        (
            f"{direction.capitalize()} "
            "threshold"
        ),
        transform=axis.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        color="#444444",
    )

handles, labels = (
    axes[0].get_legend_handles_labels()
)

fig.legend(
    handles,
    labels,
    loc="lower center",
    ncol=4,
    frameon=False,
)

fig.suptitle(
    "GSE262082 candidate spot-level "
    "QC thresholds",
    fontsize=14,
    fontweight="bold",
)

fig.tight_layout(
    rect=(0, 0.10, 1, 0.94)
)

fig.savefig(
    DISTRIBUTION_FIGURE,
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)


# -----------------------------------------------------------------------------
# 7. Plot where each rule would remove spots
# -----------------------------------------------------------------------------

hires_image = (
    spatial_data["images"]["hires"]
)

hires_scale = float(
    spatial_data[
        "scalefactors"
    ]["tissue_hires_scalef"]
)

x_coordinates = (
    qc[
        "pxl_col_in_fullres"
    ].to_numpy()
    * hires_scale
)

y_coordinates = (
    qc[
        "pxl_row_in_fullres"
    ].to_numpy()
    * hires_scale
)

fig, axes = plt.subplots(
    2,
    2,
    figsize=(13, 12),
)

for axis, rule in zip(
    axes.flat,
    thresholds.itertuples(
        index=False
    ),
):

    pass_mask = qc[
        f"pass_{rule.rule_id}"
    ].to_numpy(
        dtype=bool
    )

    axis.imshow(
        hires_image
    )

    axis.scatter(
        x_coordinates[pass_mask],
        y_coordinates[pass_mask],
        color="#2C7FB8",
        s=7,
        alpha=0.55,
        linewidths=0,
        label="Retained",
    )

    axis.scatter(
        x_coordinates[~pass_mask],
        y_coordinates[~pass_mask],
        color="#D7301F",
        s=14,
        alpha=0.90,
        linewidths=0,
        label="Removed",
    )

    retained = int(
        pass_mask.sum()
    )

    removed = int(
        (~pass_mask).sum()
    )

    retention = (
        100.0
        * retained
        / len(pass_mask)
    )

    axis.set_title(
        f"{rule.rule_label}\n"
        f"Retained {retained:,}; "
        f"removed {removed:,} "
        f"({retention:.1f}% retained)",
        fontsize=11,
        fontweight="bold",
    )

    axis.set_axis_off()

handles, labels = (
    axes.flat[0]
    .get_legend_handles_labels()
)

fig.legend(
    handles,
    labels,
    loc="lower center",
    ncol=2,
    frameon=False,
)

fig.suptitle(
    "Spatial sensitivity of candidate "
    "GSE262082 QC rules",
    fontsize=15,
    fontweight="bold",
)

fig.tight_layout(
    rect=(0, 0.04, 1, 0.95)
)

fig.savefig(
    SPATIAL_FIGURE,
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)


# -----------------------------------------------------------------------------
# 8. Validation report
# -----------------------------------------------------------------------------

if len(summary) != len(thresholds):
    raise RuntimeError(
        "Not every candidate rule produced "
        "a summary row."
    )

totals_reconcile = (
    summary["spots_retained"]
    + summary["spots_removed"]
    == len(qc)
)

if not np.all(totals_reconcile):
    raise RuntimeError(
        "Retention and removal totals "
        "did not reconcile."
    )

valid_percentages = (
    (
        summary["retention_percent"]
        >= 0
    )
    & (
        summary["retention_percent"]
        <= 100
    )
)

if not np.all(valid_percentages):
    raise RuntimeError(
        "One or more retention percentages "
        "were invalid."
    )

validation_lines = [
    "GSE262082 QC THRESHOLD SENSITIVITY AUDIT",
    "==========================================",
    "",
    (
        "Input object: "
        f"{INPUT_FILE.resolve()}"
    ),
    (
        "Spots evaluated: "
        f"{len(qc):,}"
    ),
    (
        "Candidate rules evaluated: "
        f"{len(thresholds)}"
    ),
    "",
    "Data-driven MAD cutoffs:",
    (
        "- Minimum total counts: "
        f"{robust_min_counts:,.1f}"
    ),
    (
        "- Minimum detected genes: "
        f"{robust_min_genes:,.1f}"
    ),
    (
        "- Maximum mitochondrial percentage: "
        f"{robust_max_mito:.2f}"
    ),
    "",
    "Retention summary:",
]

for row in summary.itertuples(
    index=False
):
    validation_lines.append(
        f"- {row.rule_label}: retained "
        f"{row.spots_retained:,} of "
        f"{row.total_spots:,} spots "
        f"({row.retention_percent:.1f}%); "
        f"removed {row.spots_removed:,}"
    )

validation_lines.extend(
    [
        "",
        "Validation checks passed:",
        (
            "- The analysis-ready raw AnnData "
            "object was present."
        ),
        (
            "- Required QC and spatial fields "
            "were present."
        ),
        (
            "- Four candidate QC strategies "
            "were evaluated."
        ),
        (
            "- Retained and removed spot counts "
            "reconciled for every rule."
        ),
        (
            "- Per-spot pass/fail decisions were "
            "saved for auditability."
        ),
        (
            "- No spots were filtered and the "
            "input AnnData object was not modified."
        ),
        (
            "- Spatial removal maps were generated "
            "for visual review."
        ),
        "",
        (
            "Threshold table: "
            f"{THRESHOLD_FILE.resolve()}"
        ),
        (
            "Sensitivity summary: "
            f"{SUMMARY_FILE.resolve()}"
        ),
        (
            "Per-spot audit table: "
            f"{AUDIT_FILE.resolve()}"
        ),
        (
            "Distribution figure: "
            f"{DISTRIBUTION_FIGURE.resolve()}"
        ),
        (
            "Spatial audit figure: "
            f"{SPATIAL_FIGURE.resolve()}"
        ),
    ]
)

VALIDATION_FILE.write_text(
    "\n".join(validation_lines) + "\n",
    encoding="utf-8",
)


# -----------------------------------------------------------------------------
# 9. Console summary
# -----------------------------------------------------------------------------

print(
    "GSE262082 QC threshold audit "
    "completed successfully."
)

print(
    f"Spots evaluated: {len(qc):,}"
)

print(
    "Data-driven MAD cutoffs: "
    f"counts >= {robust_min_counts:,.1f}; "
    f"genes >= {robust_min_genes:,.1f}; "
    "mitochondrial percentage <= "
    f"{robust_max_mito:.2f}"
)

for row in summary.itertuples(
    index=False
):
    print(
        f"{row.rule_label}: retained "
        f"{row.spots_retained:,} of "
        f"{row.total_spots:,} spots "
        f"({row.retention_percent:.1f}%)"
    )

print(
    "Validation report: "
    f"{VALIDATION_FILE.resolve()}"
)

print(
    "Distribution figure: "
    f"{DISTRIBUTION_FIGURE.resolve()}"
)

print(
    "Spatial audit figure: "
    f"{SPATIAL_FIGURE.resolve()}"
)
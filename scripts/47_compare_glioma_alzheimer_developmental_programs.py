#!/usr/bin/env python3
"""Cross-dataset comparison of 13 CELLxGENE developmental programs.

Glioma GSE237183 and Alzheimer GSE220442 remain separate studies. Disease
effects are compared at the patient/donor level, and spatial statistics are
compared descriptively. Spots are never treated as biological replicates.
"""

from __future__ import annotations

import platform
import re
import textwrap
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
import numpy as np
import pandas as pd
from scipy import stats


# -----------------------------------------------------------------------------
# Input and output paths
# -----------------------------------------------------------------------------

GLIOMA_PATIENT_PATH = Path(
    "results/tables/gse237183_developmental_program_patient_means.csv"
)
GLIOMA_EFFECT_PATH = Path(
    "results/tables/gse237183_developmental_program_patient_group_statistics.csv"
)
GLIOMA_SPATIAL_PATH = Path(
    "results/tables/gse237183_developmental_program_qc_sensitivity.csv"
)
AD_PATIENT_PATH = Path(
    "results/tables/gse220442_developmental_program_equal_layer_patient_means.csv"
)
AD_EFFECT_PATH = Path(
    "results/tables/gse220442_developmental_program_patient_statistics.csv"
)
AD_SPATIAL_PATH = Path(
    "results/tables/gse220442_developmental_program_pooled_spatial_statistics.csv"
)

SUMMARY_PATH = Path(
    "results/tables/glioma_alzheimer_developmental_program_cross_dataset_summary.csv"
)
METRICS_PATH = Path(
    "results/tables/glioma_alzheimer_developmental_program_cross_dataset_metrics.csv"
)
FIGURE_PATH = Path(
    "results/figures/glioma_alzheimer_developmental_program_comparison.png"
)
REPORT_PATH = Path(
    "data/metadata/glioma_alzheimer_developmental_program_comparison_validation.txt"
)

FDR_LIMIT = 0.05
EXPECTED_PROGRAMS = set(range(1, 14))


# -----------------------------------------------------------------------------
# Helper functions
# -----------------------------------------------------------------------------

def program_number(value):
    match = re.search(r"(\d+)$", str(value).strip())
    if match is None:
        raise ValueError(f"Cannot extract program number from {value!r}.")
    return int(match.group(1))


def clean(value):
    return " ".join(str(value).replace("\\n", " ").split())


def require_columns(table, columns, name):
    missing = [column for column in columns if column not in table.columns]
    if missing:
        raise ValueError(f"{name} is missing columns: {missing}")


def check_programs(table, name):
    observed = set(table["program_number"])
    if observed != EXPECTED_PROGRAMS or table["program_number"].duplicated().any():
        raise ValueError(
            f"{name} must contain one row for every program 1-13; observed "
            f"{sorted(observed)}."
        )


def check_close(observed, expected, description):
    if not np.isclose(float(observed), float(expected), rtol=1e-7, atol=1e-7):
        raise ValueError(
            f"Validation mismatch for {description}: {observed} versus {expected}."
        )


def correlation(x, y, method):
    x = pd.to_numeric(x, errors="coerce").to_numpy(float)
    y = pd.to_numeric(y, errors="coerce").to_numpy(float)
    keep = np.isfinite(x) & np.isfinite(y)

    if keep.sum() < 3:
        return np.nan, np.nan

    result = method(x[keep], y[keep])
    return float(result.statistic), float(result.pvalue)


def installed_version(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return "not available"


# -----------------------------------------------------------------------------
# Load inputs and confirm their structures
# -----------------------------------------------------------------------------

print("Comparing GSE237183 glioma and GSE220442 Alzheimer programs.")

input_paths = [
    GLIOMA_PATIENT_PATH,
    GLIOMA_EFFECT_PATH,
    GLIOMA_SPATIAL_PATH,
    AD_PATIENT_PATH,
    AD_EFFECT_PATH,
    AD_SPATIAL_PATH,
]

missing_files = [str(path) for path in input_paths if not path.is_file()]

if missing_files:
    raise FileNotFoundError(
        "Missing input files:\n- " + "\n- ".join(missing_files)
    )

glioma_patients = pd.read_csv(GLIOMA_PATIENT_PATH)
glioma_effects = pd.read_csv(GLIOMA_EFFECT_PATH)
glioma_spatial = pd.read_csv(GLIOMA_SPATIAL_PATH)
ad_patients = pd.read_csv(AD_PATIENT_PATH)
ad_effects = pd.read_csv(AD_EFFECT_PATH)
ad_spatial = pd.read_csv(AD_SPATIAL_PATH)

require_columns(
    glioma_patients,
    ["patient_id", "disease_group"]
    + [f"devprog_{number:02d}" for number in range(1, 14)],
    "Glioma patient means",
)

require_columns(
    glioma_effects,
    [
        "program_id",
        "query_label",
        "program_label",
        "matched_gene_count",
        "idh_wt_mean_score",
        "idh_mutant_mean_score",
        "mean_difference_wt_minus_mutant",
        "hedges_g_wt_minus_mutant",
        "exact_permutation_p",
        "exact_permutation_fdr",
    ],
    "Glioma disease statistics",
)

require_columns(
    glioma_spatial,
    [
        "program_id",
        "qc_adjusted_pooled_within_sample_morans_i",
        "positive_adjusted_sample_moran_count",
        "samples_with_finite_adjusted_moran",
        "maximum_absolute_residual_qc_correlation",
        "qc_adjusted_spatial_permutation_fdr",
    ],
    "Glioma spatial statistics",
)

require_columns(
    ad_patients,
    ["sample_id", "disease_group"]
    + [f"developmental_program_{number:02d}" for number in range(1, 14)],
    "Alzheimer donor means",
)

require_columns(
    ad_effects,
    [
        "program_id",
        "query_label",
        "program_label",
        "matched_gene_count",
        "mean_ad",
        "mean_control",
        "mean_difference_ad_minus_control",
        "hedges_g_ad_minus_control",
        "exact_permutation_p",
        "exact_permutation_fdr",
    ],
    "Alzheimer disease statistics",
)

require_columns(
    ad_spatial,
    [
        "program_id",
        "samples_evaluated",
        "mean_adjusted_morans_i",
        "positive_adjusted_sample_count",
        "maximum_absolute_qc_spearman",
        "maximum_layer_eta_squared",
        "pooled_adjusted_permutation_fdr",
    ],
    "Alzheimer spatial statistics",
)

for table in [
    glioma_effects,
    glioma_spatial,
    ad_effects,
    ad_spatial,
]:
    table["program_number"] = table["program_id"].map(program_number)

check_programs(
    glioma_effects,
    "Glioma disease statistics",
)
check_programs(
    glioma_spatial,
    "Glioma spatial statistics",
)
check_programs(
    ad_effects,
    "Alzheimer disease statistics",
)
check_programs(
    ad_spatial,
    "Alzheimer spatial statistics",
)


# -----------------------------------------------------------------------------
# Confirm that saved effects reproduce the patient/donor tables
# -----------------------------------------------------------------------------

glioma_group = (
    glioma_patients["disease_group"]
    .astype(str)
    .str.lower()
)

wt_mask = glioma_group.str.contains(
    r"idh[- ]?wt",
    regex=True,
    na=False,
)

mutant_mask = glioma_group.str.contains(
    r"idh[- ]?mutant",
    regex=True,
    na=False,
)

ad_group = (
    ad_patients["disease_group"]
    .astype(str)
    .str.lower()
    .str.strip()
)

ad_mask = ad_group.eq("ad")
control_mask = ad_group.eq("control")

if (int(wt_mask.sum()), int(mutant_mask.sum())) != (5, 6):
    raise ValueError(
        "Expected 5 IDH-WT and 6 IDH-mutant glioma patients."
    )

if (int(ad_mask.sum()), int(control_mask.sum())) != (3, 3):
    raise ValueError(
        "Expected 3 Alzheimer disease and 3 control donors."
    )

for number in range(1, 14):
    glioma_row = glioma_effects.loc[
        glioma_effects["program_number"] == number
    ].iloc[0]

    glioma_column = f"devprog_{number:02d}"

    wt_mean = glioma_patients.loc[
        wt_mask,
        glioma_column,
    ].mean()

    mutant_mean = glioma_patients.loc[
        mutant_mask,
        glioma_column,
    ].mean()

    check_close(
        wt_mean,
        glioma_row["idh_wt_mean_score"],
        f"glioma P{number:02d} WT mean",
    )

    check_close(
        mutant_mean,
        glioma_row["idh_mutant_mean_score"],
        f"glioma P{number:02d} mutant mean",
    )

    check_close(
        wt_mean - mutant_mean,
        glioma_row["mean_difference_wt_minus_mutant"],
        f"glioma P{number:02d} difference",
    )

    ad_row = ad_effects.loc[
        ad_effects["program_number"] == number
    ].iloc[0]

    ad_column = f"developmental_program_{number:02d}"

    mean_ad = ad_patients.loc[
        ad_mask,
        ad_column,
    ].mean()

    mean_control = ad_patients.loc[
        control_mask,
        ad_column,
    ].mean()

    check_close(
        mean_ad,
        ad_row["mean_ad"],
        f"Alzheimer P{number:02d} AD mean",
    )

    check_close(
        mean_control,
        ad_row["mean_control"],
        f"Alzheimer P{number:02d} control mean",
    )

    check_close(
        mean_ad - mean_control,
        ad_row["mean_difference_ad_minus_control"],
        f"Alzheimer P{number:02d} difference",
    )


# -----------------------------------------------------------------------------
# Build the matched 13-program comparison table
# -----------------------------------------------------------------------------

glioma_effect_table = glioma_effects[
    [
        "program_number",
        "query_label",
        "program_label",
        "matched_gene_count",
        "mean_difference_wt_minus_mutant",
        "hedges_g_wt_minus_mutant",
        "exact_permutation_p",
        "exact_permutation_fdr",
    ]
].rename(
    columns={
        "query_label": "glioma_query_label",
        "program_label": "glioma_program_label",
        "matched_gene_count": "glioma_matched_genes",
        "mean_difference_wt_minus_mutant":
            "glioma_mean_difference_wt_minus_mutant",
        "hedges_g_wt_minus_mutant":
            "glioma_hedges_g_wt_minus_mutant",
        "exact_permutation_p": "glioma_exact_p",
        "exact_permutation_fdr": "glioma_exact_fdr",
    }
)

ad_effect_table = ad_effects[
    [
        "program_number",
        "query_label",
        "program_label",
        "matched_gene_count",
        "mean_difference_ad_minus_control",
        "hedges_g_ad_minus_control",
        "exact_permutation_p",
        "exact_permutation_fdr",
    ]
].rename(
    columns={
        "query_label": "ad_query_label",
        "program_label": "ad_program_label",
        "matched_gene_count": "ad_matched_genes",
        "mean_difference_ad_minus_control":
            "ad_mean_difference_ad_minus_control",
        "hedges_g_ad_minus_control":
            "ad_hedges_g_ad_minus_control",
        "exact_permutation_p": "ad_exact_p",
        "exact_permutation_fdr": "ad_exact_fdr",
    }
)

glioma_spatial_table = glioma_spatial[
    [
        "program_number",
        "qc_adjusted_pooled_within_sample_morans_i",
        "positive_adjusted_sample_moran_count",
        "samples_with_finite_adjusted_moran",
        "maximum_absolute_residual_qc_correlation",
        "qc_adjusted_spatial_permutation_fdr",
    ]
].rename(
    columns={
        "qc_adjusted_pooled_within_sample_morans_i":
            "glioma_adjusted_morans_i",
        "positive_adjusted_sample_moran_count":
            "glioma_positive_section_count",
        "samples_with_finite_adjusted_moran":
            "glioma_sections_evaluated",
        "maximum_absolute_residual_qc_correlation":
            "glioma_max_residual_qc_correlation",
        "qc_adjusted_spatial_permutation_fdr":
            "glioma_spatial_fdr",
    }
)

ad_spatial_table = ad_spatial[
    [
        "program_number",
        "mean_adjusted_morans_i",
        "positive_adjusted_sample_count",
        "samples_evaluated",
        "maximum_absolute_qc_spearman",
        "maximum_layer_eta_squared",
        "pooled_adjusted_permutation_fdr",
    ]
].rename(
    columns={
        "mean_adjusted_morans_i":
            "ad_adjusted_morans_i",
        "positive_adjusted_sample_count":
            "ad_positive_section_count",
        "samples_evaluated":
            "ad_sections_evaluated",
        "maximum_absolute_qc_spearman":
            "ad_max_score_qc_spearman",
        "maximum_layer_eta_squared":
            "ad_max_layer_eta_squared",
        "pooled_adjusted_permutation_fdr":
            "ad_spatial_fdr",
    }
)

summary = (
    glioma_effect_table
    .merge(
        ad_effect_table,
        on="program_number",
        validate="one_to_one",
    )
    .merge(
        glioma_spatial_table,
        on="program_number",
        validate="one_to_one",
    )
    .merge(
        ad_spatial_table,
        on="program_number",
        validate="one_to_one",
    )
    .sort_values("program_number")
    .reset_index(drop=True)
)

summary["query_label"] = (
    summary["ad_query_label"]
    .map(clean)
)

summary["program_label"] = (
    summary["ad_program_label"]
    .map(clean)
)

summary["compact_label"] = [
    f"P{number:02d} — {label}"
    for number, label in zip(
        summary["program_number"],
        summary["program_label"],
    )
]

summary["query_label_agrees"] = (
    summary["glioma_query_label"]
    .map(clean)
    .str.casefold()
    ==
    summary["ad_query_label"]
    .map(clean)
    .str.casefold()
)

summary["program_label_agrees"] = (
    summary["glioma_program_label"]
    .map(clean)
    .str.casefold()
    ==
    summary["ad_program_label"]
    .map(clean)
    .str.casefold()
)

summary["matched_gene_count_agrees"] = (
    summary["glioma_matched_genes"]
    ==
    summary["ad_matched_genes"]
)

summary["glioma_disease_fdr_0_05"] = (
    summary["glioma_exact_fdr"] < FDR_LIMIT
)

summary["ad_disease_fdr_0_05"] = (
    summary["ad_exact_fdr"] < FDR_LIMIT
)

summary["effect_direction_concordant"] = (
    np.sign(
        summary["glioma_hedges_g_wt_minus_mutant"]
    )
    ==
    np.sign(
        summary["ad_hedges_g_ad_minus_control"]
    )
)

summary["glioma_spatial_fdr_0_05"] = (
    summary["glioma_spatial_fdr"] < FDR_LIMIT
)

summary["ad_spatial_fdr_0_05"] = (
    summary["ad_spatial_fdr"] < FDR_LIMIT
)

summary["shared_spatial_fdr_0_05"] = (
    summary["glioma_spatial_fdr_0_05"]
    &
    summary["ad_spatial_fdr_0_05"]
)

summary["glioma_positive_every_section"] = (
    summary["glioma_positive_section_count"]
    ==
    summary["glioma_sections_evaluated"]
)

summary["ad_positive_every_section"] = (
    summary["ad_positive_section_count"]
    ==
    summary["ad_sections_evaluated"]
)

summary["positive_every_section_both"] = (
    summary["glioma_positive_every_section"]
    &
    summary["ad_positive_every_section"]
)

summary["glioma_spatial_rank"] = (
    summary["glioma_adjusted_morans_i"]
    .rank(ascending=False)
)

summary["ad_spatial_rank"] = (
    summary["ad_adjusted_morans_i"]
    .rank(ascending=False)
)

summary["mean_spatial_rank"] = (
    summary[
        [
            "glioma_spatial_rank",
            "ad_spatial_rank",
        ]
    ]
    .mean(axis=1)
)


# -----------------------------------------------------------------------------
# Descriptive concordance statistics
# -----------------------------------------------------------------------------

effect_rho, effect_rho_p = correlation(
    summary["glioma_hedges_g_wt_minus_mutant"],
    summary["ad_hedges_g_ad_minus_control"],
    stats.spearmanr,
)

effect_r, effect_r_p = correlation(
    summary["glioma_hedges_g_wt_minus_mutant"],
    summary["ad_hedges_g_ad_minus_control"],
    stats.pearsonr,
)

spatial_rho, spatial_rho_p = correlation(
    summary["glioma_adjusted_morans_i"],
    summary["ad_adjusted_morans_i"],
    stats.spearmanr,
)

spatial_r, spatial_r_p = correlation(
    summary["glioma_adjusted_morans_i"],
    summary["ad_adjusted_morans_i"],
    stats.pearsonr,
)

direction_count = int(
    summary["effect_direction_concordant"].sum()
)

glioma_disease_count = int(
    summary["glioma_disease_fdr_0_05"].sum()
)

ad_disease_count = int(
    summary["ad_disease_fdr_0_05"].sum()
)

shared_spatial_count = int(
    summary["shared_spatial_fdr_0_05"].sum()
)

consistent_spatial_count = int(
    summary["positive_every_section_both"].sum()
)

top_spatial = (
    summary
    .sort_values(
        [
            "mean_spatial_rank",
            "program_number",
        ]
    )
    .iloc[0]
)

metrics = pd.DataFrame(
    [
        {
            "programs_compared":
                len(summary),
            "glioma_patients":
                len(glioma_patients),
            "ad_donors":
                len(ad_patients),
            "effect_direction_concordant_count":
                direction_count,
            "effect_direction_concordant_fraction":
                direction_count / len(summary),
            "effect_spearman_rho":
                effect_rho,
            "effect_spearman_nominal_p":
                effect_rho_p,
            "effect_pearson_r":
                effect_r,
            "effect_pearson_nominal_p":
                effect_r_p,
            "glioma_disease_fdr_0_05_count":
                glioma_disease_count,
            "ad_disease_fdr_0_05_count":
                ad_disease_count,
            "spatial_spearman_rho":
                spatial_rho,
            "spatial_spearman_nominal_p":
                spatial_rho_p,
            "spatial_pearson_r":
                spatial_r,
            "spatial_pearson_nominal_p":
                spatial_r_p,
            "shared_spatial_fdr_0_05_count":
                shared_spatial_count,
            "positive_every_section_both_count":
                consistent_spatial_count,
            "top_shared_spatial_program":
                top_spatial["compact_label"],
        }
    ]
)


# -----------------------------------------------------------------------------
# Save cross-dataset tables
# -----------------------------------------------------------------------------

for path in [
    SUMMARY_PATH,
    METRICS_PATH,
    FIGURE_PATH,
    REPORT_PATH,
]:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

output_columns = [
    "program_number",
    "compact_label",
    "query_label",
    "program_label",
    "query_label_agrees",
    "program_label_agrees",
    "matched_gene_count_agrees",
    "glioma_matched_genes",
    "ad_matched_genes",
    "glioma_mean_difference_wt_minus_mutant",
    "ad_mean_difference_ad_minus_control",
    "glioma_hedges_g_wt_minus_mutant",
    "ad_hedges_g_ad_minus_control",
    "glioma_exact_p",
    "ad_exact_p",
    "glioma_exact_fdr",
    "ad_exact_fdr",
    "glioma_disease_fdr_0_05",
    "ad_disease_fdr_0_05",
    "effect_direction_concordant",
    "glioma_adjusted_morans_i",
    "ad_adjusted_morans_i",
    "glioma_spatial_fdr",
    "ad_spatial_fdr",
    "glioma_spatial_fdr_0_05",
    "ad_spatial_fdr_0_05",
    "shared_spatial_fdr_0_05",
    "glioma_positive_section_count",
    "glioma_sections_evaluated",
    "ad_positive_section_count",
    "ad_sections_evaluated",
    "glioma_positive_every_section",
    "ad_positive_every_section",
    "positive_every_section_both",
    "glioma_spatial_rank",
    "ad_spatial_rank",
    "mean_spatial_rank",
    "glioma_max_residual_qc_correlation",
    "ad_max_score_qc_spearman",
    "ad_max_layer_eta_squared",
]

summary[
    output_columns
].to_csv(
    SUMMARY_PATH,
    index=False,
)

metrics.to_csv(
    METRICS_PATH,
    index=False,
)


# -----------------------------------------------------------------------------
# Four-panel comparison figure
# -----------------------------------------------------------------------------

labels = [
    textwrap.fill(
        label,
        width=30,
    )
    for label in summary["compact_label"].tolist()
]

codes = [
    f"P{number:02d}"
    for number in summary["program_number"]
]

fig, axes = plt.subplots(
    2,
    2,
    figsize=(18, 15),
    constrained_layout=True,
)

fig.suptitle(
    "Shared CELLxGENE developmental programs in glioma and Alzheimer tissue",
    fontsize=17,
    fontweight="bold",
)


# Panel A: Hedges g heatmap

ax = axes[0, 0]

effect_matrix = summary[
    [
        "glioma_hedges_g_wt_minus_mutant",
        "ad_hedges_g_ad_minus_control",
    ]
].to_numpy(float)

effect_limit = max(
    1.0,
    float(
        np.nanmax(
            np.abs(effect_matrix)
        )
    ),
)

image = ax.imshow(
    effect_matrix,
    aspect="auto",
    cmap="coolwarm",
    norm=TwoSlopeNorm(
        vmin=-effect_limit,
        vcenter=0,
        vmax=effect_limit,
    ),
)

ax.set_xticks(
    [0, 1],
    [
        "Glioma\nIDH-WT − IDH-mutant",
        "Alzheimer\nAD − control",
    ],
)

ax.set_yticks(
    range(13),
    labels,
    fontsize=8,
)

ax.set_title(
    "Patient/donor-level effects (Hedges g)"
)

for row in range(13):
    for column in range(2):
        if column == 0:
            significant = summary.loc[
                row,
                "glioma_disease_fdr_0_05",
            ]
        else:
            significant = summary.loc[
                row,
                "ad_disease_fdr_0_05",
            ]

        value = effect_matrix[row, column]

        annotation = (
            f"{value:.2f}"
            + ("*" if significant else "")
        )

        color = (
            "white"
            if abs(value) > 0.55 * effect_limit
            else "black"
        )

        ax.text(
            column,
            row,
            annotation,
            ha="center",
            va="center",
            fontsize=7,
            color=color,
        )

fig.colorbar(
    image,
    ax=ax,
    shrink=0.78,
    label="Hedges g",
)


# Panel B: effect concordance scatterplot

ax = axes[0, 1]

colors = np.where(
    summary["effect_direction_concordant"],
    "#1b9e77",
    "#7570b3",
)

ax.scatter(
    summary["glioma_hedges_g_wt_minus_mutant"],
    summary["ad_hedges_g_ad_minus_control"],
    c=colors,
    s=70,
    edgecolor="black",
    linewidth=0.5,
)

ax.axhline(
    0,
    color="0.5",
    linewidth=1,
)

ax.axvline(
    0,
    color="0.5",
    linewidth=1,
)

for x, y, code in zip(
    summary["glioma_hedges_g_wt_minus_mutant"],
    summary["ad_hedges_g_ad_minus_control"],
    codes,
):
    ax.annotate(
        code,
        (x, y),
        xytext=(4, 4),
        textcoords="offset points",
        fontsize=8,
    )

ax.set_xlabel(
    "Glioma Hedges g: IDH-WT − IDH-mutant"
)

ax.set_ylabel(
    "Alzheimer Hedges g: AD − control"
)

ax.set_title(
    "Descriptive disease-effect concordance"
)

ax.text(
    0.02,
    0.98,
    (
        f"Spearman ρ = {effect_rho:.2f}\n"
        f"Same direction = {direction_count}/13\n"
        "No pooled disease test"
    ),
    transform=ax.transAxes,
    va="top",
    bbox={
        "facecolor": "white",
        "alpha": 0.85,
        "edgecolor": "0.8",
    },
)

ax.grid(alpha=0.2)


# Panel C: adjusted Moran's I heatmap

ax = axes[1, 0]

spatial_matrix = summary[
    [
        "glioma_adjusted_morans_i",
        "ad_adjusted_morans_i",
    ]
].to_numpy(float)

spatial_min = min(
    0.0,
    float(np.nanmin(spatial_matrix)),
)

spatial_max = max(
    0.01,
    float(np.nanmax(spatial_matrix)),
)

image = ax.imshow(
    spatial_matrix,
    aspect="auto",
    cmap="viridis",
    norm=Normalize(
        vmin=spatial_min,
        vmax=spatial_max,
    ),
)

ax.set_xticks(
    [0, 1],
    [
        "Glioma\nQC-adjusted",
        "Alzheimer\nlayer/QC-adjusted",
    ],
)

ax.set_yticks(
    range(13),
    labels,
    fontsize=8,
)

ax.set_title(
    "Residual within-section spatial autocorrelation"
)

for row in range(13):
    for column in range(2):
        if column == 0:
            significant = summary.loc[
                row,
                "glioma_spatial_fdr_0_05",
            ]
        else:
            significant = summary.loc[
                row,
                "ad_spatial_fdr_0_05",
            ]

        value = spatial_matrix[row, column]

        annotation = (
            f"{value:.3f}"
            + ("*" if significant else "")
        )

        midpoint = (
            spatial_min
            + 0.55 * (spatial_max - spatial_min)
        )

        color = (
            "white"
            if value < midpoint
            else "black"
        )

        ax.text(
            column,
            row,
            annotation,
            ha="center",
            va="center",
            fontsize=7,
            color=color,
        )

fig.colorbar(
    image,
    ax=ax,
    shrink=0.78,
    label="Adjusted Moran's I",
)


# Panel D: spatial concordance scatterplot

ax = axes[1, 1]

colors = np.where(
    summary["shared_spatial_fdr_0_05"],
    "#d95f02",
    "#7570b3",
)

ax.scatter(
    summary["glioma_adjusted_morans_i"],
    summary["ad_adjusted_morans_i"],
    c=colors,
    s=70,
    edgecolor="black",
    linewidth=0.5,
)

ax.axhline(
    0,
    color="0.5",
    linewidth=1,
)

ax.axvline(
    0,
    color="0.5",
    linewidth=1,
)

for x, y, code in zip(
    summary["glioma_adjusted_morans_i"],
    summary["ad_adjusted_morans_i"],
    codes,
):
    ax.annotate(
        code,
        (x, y),
        xytext=(4, 4),
        textcoords="offset points",
        fontsize=8,
    )

ax.set_xlabel(
    "Glioma QC-adjusted Moran's I"
)

ax.set_ylabel(
    "Alzheimer layer/QC-adjusted Moran's I"
)

ax.set_title(
    "Descriptive spatial-program concordance"
)

ax.text(
    0.02,
    0.98,
    (
        f"Spearman ρ = {spatial_rho:.2f}\n"
        f"Spatial FDR < 0.05 in both = "
        f"{shared_spatial_count}/13\n"
        "Compare ranks; adjustments differ"
    ),
    transform=ax.transAxes,
    va="top",
    bbox={
        "facecolor": "white",
        "alpha": 0.85,
        "edgecolor": "0.8",
    },
)

ax.grid(alpha=0.2)

fig.text(
    0.5,
    0.002,
    (
        "* Within-study FDR < 0.05. "
        "Programs share genes; cross-study "
        "correlations are descriptive."
    ),
    ha="center",
    fontsize=9,
)

fig.savefig(
    FIGURE_PATH,
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)


# -----------------------------------------------------------------------------
# Validation report
# -----------------------------------------------------------------------------

report = f"""GLIOMA-ALZHEIMER DEVELOPMENTAL-PROGRAM CROSS-DATASET VALIDATION
================================================================

Glioma patient input: {GLIOMA_PATIENT_PATH.resolve()}
Glioma disease-statistics input: {GLIOMA_EFFECT_PATH.resolve()}
Glioma spatial input: {GLIOMA_SPATIAL_PATH.resolve()}
Alzheimer donor input: {AD_PATIENT_PATH.resolve()}
Alzheimer disease-statistics input: {AD_EFFECT_PATH.resolve()}
Alzheimer spatial input: {AD_SPATIAL_PATH.resolve()}

Study representation:
- Glioma: {len(glioma_patients)} patients ({int(wt_mask.sum())} IDH-WT and {int(mutant_mask.sum())} IDH-mutant).
- Alzheimer study: {len(ad_patients)} donors ({int(ad_mask.sum())} AD and {int(control_mask.sum())} controls).
- Shared developmental programs: {len(summary)}.
- Query labels agreed across studies: {bool(summary['query_label_agrees'].all())}.
- Program labels agreed across studies: {bool(summary['program_label_agrees'].all())}.
- Matched-gene counts agreed across studies: {bool(summary['matched_gene_count_agrees'].all())}.

Disease-effect comparison:
- Glioma orientation: IDH-WT minus IDH-mutant Hedges g.
- Alzheimer orientation: AD minus control Hedges g.
- Same-direction effects: {direction_count}/{len(summary)}.
- Descriptive effect Spearman rho: {effect_rho:.3f} (nominal p = {effect_rho_p:.4f}).
- Descriptive effect Pearson r: {effect_r:.3f} (nominal p = {effect_r_p:.4f}).
- Glioma disease-comparison FDR < 0.05: {glioma_disease_count}/{len(summary)}.
- Alzheimer disease-comparison FDR < 0.05: {ad_disease_count}/{len(summary)}.

Spatial comparison:
- Glioma statistics were adjusted for within-section spot-level QC.
- Alzheimer statistics were adjusted for cortical layer and spot-level QC.
- Descriptive spatial Spearman rho: {spatial_rho:.3f} (nominal p = {spatial_rho_p:.4f}).
- Descriptive spatial Pearson r: {spatial_r:.3f} (nominal p = {spatial_r_p:.4f}).
- Adjusted spatial FDR < 0.05 in both studies: {shared_spatial_count}/{len(summary)}.
- Positive in every evaluated section in both studies: {consistent_spatial_count}/{len(summary)}.
- Highest shared spatial rank: {top_spatial['compact_label']}.

Validation checks passed:
- All six required input tables were present and readable.
- Every summary table contained exactly programs 1 through 13 once.
- Programs were matched by numeric ID, preserving duplicate biological labels.
- Saved glioma effects were reproduced from 11 patient means.
- Saved Alzheimer effects were reproduced from 6 donor means.
- Disease comparisons used biological replicates, not spots.
- Prior expression matrices and result tables were not overwritten.

Interpretive scope:
- The clinical contrasts differ and were not pooled into one disease test.
- Cross-study correlations summarize direction and rank concordance only.
- Spatial adjustment differs between studies, so absolute Moran's I values are not exchangeable.
- Scores are relative within each study and do not establish fetal cell identity.
- Programs share genes and are not statistically independent mechanisms.
- Findings are associative and require independent biological validation.

Python version: {platform.python_version()}
pandas version: {installed_version('pandas')}
NumPy version: {installed_version('numpy')}
SciPy version: {installed_version('scipy')}
matplotlib version: {installed_version('matplotlib')}

Cross-dataset table: {SUMMARY_PATH.resolve()}
Metrics table: {METRICS_PATH.resolve()}
Comparison figure: {FIGURE_PATH.resolve()}
"""

REPORT_PATH.write_text(
    report,
    encoding="utf-8",
)

print(
    "Cross-dataset comparison completed successfully."
)
print(
    f"Programs compared: {len(summary)}/13"
)
print(
    f"Disease-effect direction concordance: "
    f"{direction_count}/13"
)
print(
    f"Descriptive effect Spearman rho: "
    f"{effect_rho:.3f}"
)
print(
    f"Adjusted spatial FDR < 0.05 in both studies: "
    f"{shared_spatial_count}/13"
)
print(
    f"Descriptive spatial Spearman rho: "
    f"{spatial_rho:.3f}"
)
print(
    f"Top shared spatial program: "
    f"{top_spatial['compact_label']}"
)
print(
    f"Validation report: {REPORT_PATH.resolve()}"
)
print(
    f"Comparison figure: {FIGURE_PATH.resolve()}"
)
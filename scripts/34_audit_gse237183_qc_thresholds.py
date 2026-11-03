#!/usr/bin/env python3

from __future__ import annotations

import platform
from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


INPUT_DIR = Path(
    "data/processed/GSE237183/source_filtered_samples"
)
METADATA_DIR = Path("data/metadata")
TABLE_DIR = Path("results/tables")
FIGURE_DIR = Path("results/figures")

SAMPLE_DESIGN_PATH = (
    METADATA_DIR
    / "gse237183_sample_design.csv"
)

SAMPLE_SUMMARY_PATH = (
    TABLE_DIR
    / "gse237183_source_filtered_sample_summary.csv"
)

THRESHOLD_TABLE_PATH = (
    TABLE_DIR
    / "gse237183_qc_threshold_candidates.csv"
)

RETENTION_TABLE_PATH = (
    TABLE_DIR
    / "gse237183_qc_sensitivity_summary.csv"
)

SPOT_AUDIT_PATH = (
    TABLE_DIR
    / "gse237183_spot_qc_filter_audit.csv"
)

DISTRIBUTION_FIGURE_PATH = (
    FIGURE_DIR
    / "gse237183_qc_threshold_distributions.png"
)

RETENTION_FIGURE_PATH = (
    FIGURE_DIR
    / "gse237183_qc_rule_retention.png"
)

SPATIAL_FIGURE_PATH = (
    FIGURE_DIR
    / "gse237183_qc_spatial_sensitivity.png"
)

VALIDATION_PATH = (
    METADATA_DIR
    / "gse237183_qc_threshold_audit_validation.txt"
)

EXPECTED_SAMPLES = 19

RULES = [
    {
        "key": "technical_floor",
        "label": "Technical floor",
        "fixed": True,
        "minimum_total_counts": 500,
        "minimum_detected_genes": 300,
        "maximum_mitochondrial_percentage": 35.0,
        "color": "#2ca25f",
    },
    {
        "key": "sample_adaptive_mad",
        "label": "Sample-adaptive MAD",
        "fixed": False,
        "color": "#756bb1",
    },
    {
        "key": "balanced_fixed",
        "label": "Balanced fixed",
        "fixed": True,
        "minimum_total_counts": 1000,
        "minimum_detected_genes": 500,
        "maximum_mitochondrial_percentage": 25.0,
        "color": "#f16913",
    },
    {
        "key": "conservative_fixed",
        "label": "Conservative fixed",
        "fixed": True,
        "minimum_total_counts": 2000,
        "minimum_detected_genes": 1000,
        "maximum_mitochondrial_percentage": 20.0,
        "color": "#dd1c77",
    },
]

GROUP_COLORS = {
    "IDH-WT glioblastoma": "#d95f02",
    "IDH-mutant glioma": "#1b9e77",
}


def normalized_mad(
    values: np.ndarray,
) -> float:

    values = np.asarray(
        values,
        dtype=float,
    )

    median = np.median(values)

    return float(
        1.4826
        * np.median(
            np.abs(
                values - median
            )
        )
    )


def adaptive_thresholds(
    obs: pd.DataFrame,
) -> tuple[int, int, float]:

    total_counts = obs[
        "total_counts"
    ].to_numpy(
        dtype=float
    )

    detected_genes = obs[
        "n_genes_by_counts"
    ].to_numpy(
        dtype=float
    )

    mitochondrial = obs[
        "pct_counts_mt"
    ].to_numpy(
        dtype=float
    )

    log_counts = np.log1p(
        total_counts
    )

    log_genes = np.log1p(
        detected_genes
    )

    counts_lower_log = (
        np.median(log_counts)
        - 3.0
        * normalized_mad(
            log_counts
        )
    )

    genes_lower_log = (
        np.median(log_genes)
        - 3.0
        * normalized_mad(
            log_genes
        )
    )

    mitochondrial_upper = (
        np.median(
            mitochondrial
        )
        + 3.0
        * normalized_mad(
            mitochondrial
        )
    )

    minimum_counts = int(
        np.ceil(
            max(
                100.0,
                np.expm1(
                    counts_lower_log
                ),
            )
        )
    )

    minimum_genes = int(
        np.ceil(
            max(
                100.0,
                np.expm1(
                    genes_lower_log
                ),
            )
        )
    )

    maximum_mitochondrial = float(
        min(
            35.0,
            max(
                15.0,
                mitochondrial_upper,
            ),
        )
    )

    return (
        minimum_counts,
        minimum_genes,
        maximum_mitochondrial,
    )


def rule_thresholds(
    rule: dict[str, object],
    obs: pd.DataFrame,
) -> tuple[int, int, float]:

    if bool(rule["fixed"]):
        return (
            int(
                rule[
                    "minimum_total_counts"
                ]
            ),
            int(
                rule[
                    "minimum_detected_genes"
                ]
            ),
            float(
                rule[
                    "maximum_mitochondrial_percentage"
                ]
            ),
        )

    return adaptive_thresholds(
        obs
    )


def evaluate_rule(
    obs: pd.DataFrame,
    minimum_counts: int,
    minimum_genes: int,
    maximum_mitochondrial: float,
) -> np.ndarray:

    return (
        (
            obs[
                "total_counts"
            ].to_numpy(
                dtype=float
            )
            >= minimum_counts
        )
        & (
            obs[
                "n_genes_by_counts"
            ].to_numpy(
                dtype=float
            )
            >= minimum_genes
        )
        & (
            obs[
                "pct_counts_mt"
            ].to_numpy(
                dtype=float
            )
            <= maximum_mitochondrial
        )
    )


def color_boxplot(
    boxplot: dict[str, object],
    colors: list[str],
) -> None:

    for patch, color in zip(
        boxplot["boxes"],
        colors,
    ):
        patch.set_facecolor(
            color
        )
        patch.set_alpha(
            0.55
        )
        patch.set_edgecolor(
            color
        )

    for median in boxplot[
        "medians"
    ]:
        median.set_color(
            "black"
        )
        median.set_linewidth(
            1.2
        )


def main() -> None:

    required_paths = [
        SAMPLE_DESIGN_PATH,
        SAMPLE_SUMMARY_PATH,
    ]

    for path in required_paths:
        if not path.is_file():
            raise FileNotFoundError(
                f"Required input not found: {path}"
            )

    TABLE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    METADATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    design = pd.read_csv(
        SAMPLE_DESIGN_PATH,
        dtype=str,
    )

    preparation_summary = (
        pd.read_csv(
            SAMPLE_SUMMARY_PATH
        )
    )

    if (
        design.shape[0]
        != EXPECTED_SAMPLES
    ):
        raise RuntimeError(
            f"Expected "
            f"{EXPECTED_SAMPLES} "
            f"samples; found "
            f"{design.shape[0]}."
        )

    if design[
        "gsm"
    ].duplicated().any():
        raise RuntimeError(
            "Duplicated sample "
            "accessions were found."
        )

    if (
        set(
            design["gsm"]
        )
        != set(
            preparation_summary[
                "gsm"
            ]
        )
    ):
        raise RuntimeError(
            "The sample design and "
            "preparation summary differ."
        )

    sample_labels = (
        design[
            "gsm"
        ].tolist()
    )

    sample_colors = [
        GROUP_COLORS[group]
        for group in design[
            "disease_group"
        ]
    ]

    distribution_values = {
        "total_counts": [],
        "n_genes_by_counts": [],
        "pct_counts_mt": [],
    }

    adaptive_markers = {
        "total_counts": [],
        "n_genes_by_counts": [],
        "pct_counts_mt": [],
    }

    threshold_rows = []
    retention_rows = []
    spot_audit_frames = []

    nonfinite_mitochondrial_spots = 0

    (
        spatial_figure,
        spatial_axes,
    ) = plt.subplots(
        5,
        4,
        figsize=(15, 18),
        constrained_layout=True,
    )

    spatial_axes_flat = (
        spatial_axes.ravel()
    )

    for sample_index, sample in enumerate(
        design.itertuples(
            index=False
        )
    ):
        gsm = str(
            sample.gsm
        )

        input_path = (
            INPUT_DIR
            / (
                f"{gsm}_"
                "spatial_source_filtered.h5ad"
            )
        )

        if not input_path.is_file():
            raise FileNotFoundError(
                "Prepared AnnData "
                "not found: "
                f"{input_path}"
            )

        print(
            f"[{sample_index + 1:02d}/"
            f"{EXPECTED_SAMPLES}] "
            f"Auditing {gsm}"
        )

        adata = ad.read_h5ad(
            input_path,
            backed="r",
        )

        try:
            required_obs = {
                "total_counts",
                "n_genes_by_counts",
                "pct_counts_mt",
            }

            missing_obs = (
                required_obs.difference(
                    adata.obs.columns
                )
            )

            if missing_obs:
                raise RuntimeError(
                    f"Missing QC fields "
                    f"for {gsm}: "
                    f"{sorted(missing_obs)}"
                )

            if (
                "spatial"
                not in adata.obsm
            ):
                raise RuntimeError(
                    "Spatial coordinates "
                    f"are missing for {gsm}."
                )

            if (
                gsm
                not in adata.uns.get(
                    "spatial",
                    {},
                )
            ):
                raise RuntimeError(
                    "Spatial image metadata "
                    f"are missing for {gsm}."
                )

            obs = adata.obs[
                [
                    "total_counts",
                    "n_genes_by_counts",
                    "pct_counts_mt",
                ]
            ].copy()

            coordinates = np.asarray(
                adata.obsm[
                    "spatial"
                ]
            )

            spatial_record = (
                adata.uns[
                    "spatial"
                ][gsm]
            )

            lowres_image = np.asarray(
                spatial_record[
                    "images"
                ][
                    "lowres"
                ]
            )

            lowres_scale = float(
                spatial_record[
                    "scalefactors"
                ][
                    "tissue_lowres_scalef"
                ]
            )

        finally:
            adata.file.close()

        if (
            obs.shape[0]
            != coordinates.shape[0]
        ):
            raise RuntimeError(
                "QC rows and coordinates "
                f"differ for {gsm}."
            )

        total_counts = obs[
            "total_counts"
        ].to_numpy(
            dtype=float
        )

        detected_genes = obs[
            "n_genes_by_counts"
        ].to_numpy(
            dtype=float
        )

        mitochondrial = obs[
            "pct_counts_mt"
        ].to_numpy(
            dtype=float
        )

        if not np.isfinite(
            total_counts
        ).all():
            raise RuntimeError(
                "Nonfinite total-count "
                f"values were found for {gsm}."
            )

        if not np.isfinite(
            detected_genes
        ).all():
            raise RuntimeError(
                "Nonfinite detected-gene "
                f"values were found for {gsm}."
            )

        if (
            (total_counts < 0).any()
            or (
                detected_genes < 0
            ).any()
        ):
            raise RuntimeError(
                "Negative QC values "
                f"were found for {gsm}."
            )

        nonfinite_mitochondrial = (
            ~np.isfinite(
                mitochondrial
            )
        )

        invalid_nonzero_mitochondrial = (
            nonfinite_mitochondrial
            & (
                total_counts > 0
            )
        )

        if (
            invalid_nonzero_mitochondrial
            .any()
        ):
            raise RuntimeError(
                "Nonfinite mitochondrial "
                "percentages occurred at "
                "nonzero-count spots for "
                f"{gsm}."
            )

        nonfinite_mitochondrial_spots += int(
            nonfinite_mitochondrial.sum()
        )

        valid_qc = (
            np.isfinite(
                total_counts
            )
            & np.isfinite(
                detected_genes
            )
            & np.isfinite(
                mitochondrial
            )
            & (
                total_counts > 0
            )
            & (
                detected_genes > 0
            )
        )

        if not valid_qc.any():
            raise RuntimeError(
                "No valid QC observations "
                f"remained for {gsm}."
            )

        obs[
            "pct_counts_mt"
        ] = np.where(
            nonfinite_mitochondrial,
            0.0,
            mitochondrial,
        )

        valid_obs = obs.loc[
            valid_qc
        ].copy()

        distribution_values[
            "total_counts"
        ].append(
            np.log10(
                obs[
                    "total_counts"
                ].to_numpy(
                    dtype=float
                )
                + 1.0
            )
        )

        distribution_values[
            "n_genes_by_counts"
        ].append(
            np.log10(
                obs[
                    "n_genes_by_counts"
                ].to_numpy(
                    dtype=float
                )
                + 1.0
            )
        )

        distribution_values[
            "pct_counts_mt"
        ].append(
            obs[
                "pct_counts_mt"
            ].to_numpy(
                dtype=float
            )
        )

        spot_audit = pd.DataFrame(
            {
                "gsm": gsm,
                "barcode": (
                    obs.index.astype(
                        str
                    )
                ),
                "patient_id": str(
                    sample.patient_id
                ),
                "disease_group": str(
                    sample.disease_group
                ),
                "histology": str(
                    sample.histology
                ),
                "surgical_region": str(
                    sample.surgical_region
                ),
                "total_counts": (
                    obs[
                        "total_counts"
                    ].to_numpy(
                        dtype=float
                    )
                ),
                "n_genes_by_counts": (
                    obs[
                        "n_genes_by_counts"
                    ].to_numpy(
                        dtype=float
                    )
                ),
                "pct_counts_mt": (
                    obs[
                        "pct_counts_mt"
                    ].to_numpy(
                        dtype=float
                    )
                ),
                (
                    "source_pct_counts_"
                    "mt_nonfinite"
                ): (
                    nonfinite_mitochondrial
                ),
                "valid_qc_metrics": (
                    valid_qc
                ),
            }
        )

        sample_rule_results = {}

        for rule in RULES:
            (
                minimum_counts,
                minimum_genes,
                maximum_mitochondrial,
            ) = rule_thresholds(
                rule,
                valid_obs,
            )

            retained = evaluate_rule(
                obs,
                minimum_counts,
                minimum_genes,
                maximum_mitochondrial,
            )

            retained &= valid_qc

            rule_key = str(
                rule["key"]
            )

            sample_rule_results[
                rule_key
            ] = retained

            spot_audit[
                f"pass_{rule_key}"
            ] = retained

            retained_count = int(
                retained.sum()
            )

            removed_count = int(
                (~retained).sum()
            )

            retention_percentage = (
                100.0
                * retained_count
                / retained.size
            )

            threshold_rows.append(
                {
                    "gsm": gsm,
                    "patient_id": str(
                        sample.patient_id
                    ),
                    "disease_group": str(
                        sample.disease_group
                    ),
                    "rule_key": rule_key,
                    "rule_label": str(
                        rule["label"]
                    ),
                    "minimum_total_counts": (
                        minimum_counts
                    ),
                    "minimum_detected_genes": (
                        minimum_genes
                    ),
                    (
                        "maximum_"
                        "mitochondrial_percentage"
                    ): (
                        maximum_mitochondrial
                    ),
                }
            )

            retention_rows.append(
                {
                    "gsm": gsm,
                    "patient_id": str(
                        sample.patient_id
                    ),
                    "disease_group": str(
                        sample.disease_group
                    ),
                    "histology": str(
                        sample.histology
                    ),
                    "surgical_region": str(
                        sample.surgical_region
                    ),
                    "rule_key": rule_key,
                    "rule_label": str(
                        rule["label"]
                    ),
                    "spots_evaluated": int(
                        retained.size
                    ),
                    "spots_retained": (
                        retained_count
                    ),
                    "spots_removed": (
                        removed_count
                    ),
                    "retention_percentage": (
                        retention_percentage
                    ),
                }
            )

            if (
                rule_key
                == "sample_adaptive_mad"
            ):
                adaptive_markers[
                    "total_counts"
                ].append(
                    np.log10(
                        minimum_counts
                        + 1.0
                    )
                )

                adaptive_markers[
                    "n_genes_by_counts"
                ].append(
                    np.log10(
                        minimum_genes
                        + 1.0
                    )
                )

                adaptive_markers[
                    "pct_counts_mt"
                ].append(
                    maximum_mitochondrial
                )

        spot_audit_frames.append(
            spot_audit
        )

        adaptive_retained = (
            sample_rule_results[
                "sample_adaptive_mad"
            ]
        )

        plotting_coordinates = (
            coordinates
            * lowres_scale
        )

        axis = spatial_axes_flat[
            sample_index
        ]

        axis.imshow(
            lowres_image
        )

        axis.scatter(
            plotting_coordinates[
                adaptive_retained,
                0,
            ],
            plotting_coordinates[
                adaptive_retained,
                1,
            ],
            s=3,
            c="#3182bd",
            alpha=0.55,
            linewidths=0,
        )

        axis.scatter(
            plotting_coordinates[
                ~adaptive_retained,
                0,
            ],
            plotting_coordinates[
                ~adaptive_retained,
                1,
            ],
            s=6,
            c="#de2d26",
            alpha=0.85,
            linewidths=0,
        )

        axis.set_title(
            f"{gsm}\n"
            f"{adaptive_retained.sum():,}/"
            f"{adaptive_retained.size:,} "
            "retained "
            f"({100.0 * adaptive_retained.mean():.1f}%)",
            fontsize=9,
        )

        axis.set_axis_off()

    spatial_axes_flat[
        -1
    ].set_axis_off()

    spatial_figure.suptitle(
        (
            "Spatial sensitivity of "
            "sample-adaptive QC thresholds "
            "in GSE237183"
        ),
        fontsize=16,
        fontweight="bold",
    )

    spatial_figure.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor="#3182bd",
                label="Retained",
                markersize=6,
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor="#de2d26",
                label="Removed",
                markersize=6,
            ),
        ],
        loc="lower center",
        ncol=2,
        frameon=False,
    )

    spatial_figure.savefig(
        SPATIAL_FIGURE_PATH,
        dpi=220,
        bbox_inches="tight",
    )

    plt.close(
        spatial_figure
    )

    thresholds = pd.DataFrame(
        threshold_rows
    )

    retention = pd.DataFrame(
        retention_rows
    )

    spot_audit_table = pd.concat(
        spot_audit_frames,
        ignore_index=True,
    )

    thresholds.to_csv(
        THRESHOLD_TABLE_PATH,
        index=False,
    )

    retention.to_csv(
        RETENTION_TABLE_PATH,
        index=False,
    )

    spot_audit_table.to_csv(
        SPOT_AUDIT_PATH,
        index=False,
    )

    expected_spots = int(
        preparation_summary[
            "matrix_spots"
        ].sum()
    )

    if (
        spot_audit_table.shape[0]
        != expected_spots
    ):
        raise RuntimeError(
            "The spot-level audit "
            "does not reconcile with "
            "preparation."
        )

    (
        distribution_figure,
        distribution_axes,
    ) = plt.subplots(
        3,
        1,
        figsize=(18, 13),
        sharex=True,
        constrained_layout=True,
    )

    distribution_specs = [
        (
            "total_counts",
            "log10(total UMI counts + 1)",
            [500, 1000, 2000],
        ),
        (
            "n_genes_by_counts",
            "log10(detected genes + 1)",
            [300, 500, 1000],
        ),
        (
            "pct_counts_mt",
            "Mitochondrial counts (%)",
            [35, 25, 20],
        ),
    ]

    for (
        axis,
        (
            field,
            ylabel,
            fixed_values,
        ),
    ) in zip(
        distribution_axes,
        distribution_specs,
    ):
        boxplot = axis.boxplot(
            distribution_values[
                field
            ],
            positions=np.arange(
                1,
                EXPECTED_SAMPLES + 1,
            ),
            widths=0.6,
            patch_artist=True,
            showfliers=False,
        )

        color_boxplot(
            boxplot,
            sample_colors,
        )

        axis.scatter(
            np.arange(
                1,
                EXPECTED_SAMPLES + 1,
            ),
            adaptive_markers[
                field
            ],
            marker="D",
            s=30,
            color="#4a1486",
            zorder=5,
            label=(
                "Sample-adaptive "
                "MAD threshold"
            ),
        )

        fixed_rules = [
            RULES[0],
            RULES[2],
            RULES[3],
        ]

        for (
            rule,
            fixed_value,
        ) in zip(
            fixed_rules,
            fixed_values,
        ):
            if (
                field
                != "pct_counts_mt"
            ):
                plotted_value = (
                    np.log10(
                        fixed_value
                        + 1.0
                    )
                )
            else:
                plotted_value = (
                    fixed_value
                )

            axis.axhline(
                plotted_value,
                color=str(
                    rule["color"]
                ),
                linestyle="--",
                linewidth=1.1,
                alpha=0.9,
                label=str(
                    rule["label"]
                ),
            )

        axis.set_ylabel(
            ylabel
        )

        axis.grid(
            axis="y",
            alpha=0.2,
        )

    distribution_axes[
        0
    ].legend(
        loc="upper left",
        bbox_to_anchor=(
            1.01,
            1.0,
        ),
        frameon=False,
    )

    distribution_axes[
        -1
    ].set_xticks(
        np.arange(
            1,
            EXPECTED_SAMPLES + 1,
        )
    )

    distribution_axes[
        -1
    ].set_xticklabels(
        sample_labels,
        rotation=60,
        ha="right",
        fontsize=8,
    )

    distribution_figure.suptitle(
        (
            "Candidate spot-level QC "
            "thresholds across "
            "GSE237183 samples"
        ),
        fontsize=16,
        fontweight="bold",
    )

    distribution_figure.savefig(
        DISTRIBUTION_FIGURE_PATH,
        dpi=220,
        bbox_inches="tight",
    )

    plt.close(
        distribution_figure
    )

    retention_matrix = (
        retention.pivot(
            index="gsm",
            columns="rule_label",
            values=(
                "retention_percentage"
            ),
        )
        .reindex(
            index=sample_labels,
            columns=[
                str(
                    rule["label"]
                )
                for rule in RULES
            ],
        )
    )

    heatmap_minimum = max(
        0.0,
        float(
            np.floor(
                retention_matrix
                .to_numpy()
                .min()
                / 5.0
            )
            * 5.0
            - 5.0
        ),
    )

    (
        retention_figure,
        retention_axis,
    ) = plt.subplots(
        figsize=(10, 10)
    )

    image = retention_axis.imshow(
        retention_matrix.to_numpy(),
        aspect="auto",
        cmap="YlGnBu",
        vmin=heatmap_minimum,
        vmax=100.0,
    )

    for row in range(
        retention_matrix.shape[0]
    ):
        for column in range(
            retention_matrix.shape[1]
        ):
            value = (
                retention_matrix.iat[
                    row,
                    column,
                ]
            )

            retention_axis.text(
                column,
                row,
                f"{value:.1f}",
                ha="center",
                va="center",
                fontsize=8,
                color=(
                    "black"
                    if value
                    > (
                        heatmap_minimum
                        + 15
                    )
                    else "white"
                ),
            )

    y_labels = [
        (
            f"{row.gsm}  |  "
            + (
                "WT"
                if (
                    row.disease_group
                    == "IDH-WT glioblastoma"
                )
                else "IDHm"
            )
        )
        for row in design.itertuples(
            index=False
        )
    ]

    retention_axis.set_xticks(
        np.arange(
            retention_matrix.shape[
                1
            ]
        )
    )

    retention_axis.set_xticklabels(
        retention_matrix.columns,
        rotation=25,
        ha="right",
    )

    retention_axis.set_yticks(
        np.arange(
            retention_matrix.shape[
                0
            ]
        )
    )

    retention_axis.set_yticklabels(
        y_labels,
        fontsize=8,
    )

    retention_axis.set_title(
        (
            "Percentage of spots retained "
            "by candidate GSE237183 "
            "QC rules"
        ),
        fontsize=14,
        fontweight="bold",
    )

    colorbar = (
        retention_figure.colorbar(
            image,
            ax=retention_axis,
            pad=0.02,
        )
    )

    colorbar.set_label(
        "Spots retained (%)"
    )

    retention_figure.tight_layout()

    retention_figure.savefig(
        RETENTION_FIGURE_PATH,
        dpi=220,
        bbox_inches="tight",
    )

    plt.close(
        retention_figure
    )

    overall_lines = []

    for rule in RULES:
        rule_key = str(
            rule["key"]
        )

        retained_total = int(
            spot_audit_table[
                f"pass_{rule_key}"
            ].sum()
        )

        evaluated_total = int(
            spot_audit_table.shape[
                0
            ]
        )

        removed_total = (
            evaluated_total
            - retained_total
        )

        percentage = (
            100.0
            * retained_total
            / evaluated_total
        )

        overall_lines.append(
            f"- {rule['label']}: "
            f"retained "
            f"{retained_total:,} of "
            f"{evaluated_total:,} spots "
            f"({percentage:.1f}%); "
            f"removed "
            f"{removed_total:,}"
        )

    validation_lines = [
        (
            "GSE237183 QC THRESHOLD "
            "SENSITIVITY AUDIT"
        ),
        (
            "================================"
            "========"
        ),
        "",
        (
            "Samples evaluated: "
            f"{EXPECTED_SAMPLES}"
        ),
        (
            "Spots evaluated: "
            f"{spot_audit_table.shape[0]:,}"
        ),
        (
            "Zero-count spots with "
            "undefined mitochondrial "
            "percentage: "
            f"{nonfinite_mitochondrial_spots:,}"
        ),
        (
            "Candidate QC rules evaluated: "
            f"{len(RULES)}"
        ),
        "",
        "Overall retention summary:",
        *overall_lines,
        "",
        "Sample-adaptive rule definition:",
        (
            "- Lower total-count and "
            "detected-gene cutoffs used "
            "median minus three normalized "
            "MADs on log1p values."
        ),
        (
            "- Minimum lower bounds were "
            "100 counts and 100 detected genes."
        ),
        (
            "- The mitochondrial upper cutoff "
            "used median plus three normalized "
            "MADs."
        ),
        (
            "- The adaptive mitochondrial "
            "cutoff was bounded between "
            "15% and 35%."
        ),
        (
            "- Spots with zero counts or "
            "otherwise invalid QC metrics "
            "were excluded from threshold "
            "estimation and failed every rule."
        ),
        "",
        "Validation checks passed:",
        (
            "- All 19 prepared AnnData "
            "objects were present and readable."
        ),
        (
            "- Required spot-level QC metrics "
            "and spatial coordinates were present."
        ),
        (
            "- Undefined mitochondrial "
            "percentages were limited to "
            "zero-count spots and were "
            "explicitly flagged."
        ),
        (
            "- Four candidate QC strategies "
            "were evaluated independently "
            "for every sample."
        ),
        (
            "- Retained and removed counts "
            "reconciled for every sample "
            "and rule."
        ),
        (
            "- The spot-level audit reconciled "
            "with the preparation summary."
        ),
        (
            "- Sample-specific thresholds and "
            "per-rule retention summaries "
            "were saved."
        ),
        (
            "- Spatial sensitivity maps were "
            "generated for the "
            "sample-adaptive rule."
        ),
        (
            "- No AnnData object was filtered, "
            "normalized, transformed, or "
            "overwritten."
        ),
        (
            "- Patient and disease-group "
            "identifiers were retained in "
            "all audit tables."
        ),
        "",
        (
            "Python version: "
            f"{platform.python_version()}"
        ),
        (
            "AnnData version: "
            f"{ad.__version__}"
        ),
        (
            "pandas version: "
            f"{pd.__version__}"
        ),
        (
            "NumPy version: "
            f"{np.__version__}"
        ),
        (
            "Threshold table: "
            f"{THRESHOLD_TABLE_PATH.resolve()}"
        ),
        (
            "Retention table: "
            f"{RETENTION_TABLE_PATH.resolve()}"
        ),
        (
            "Spot-level audit table: "
            f"{SPOT_AUDIT_PATH.resolve()}"
        ),
        (
            "Distribution figure: "
            f"{DISTRIBUTION_FIGURE_PATH.resolve()}"
        ),
        (
            "Retention figure: "
            f"{RETENTION_FIGURE_PATH.resolve()}"
        ),
        (
            "Spatial sensitivity figure: "
            f"{SPATIAL_FIGURE_PATH.resolve()}"
        ),
    ]

    VALIDATION_PATH.write_text(
        "\n".join(
            validation_lines
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        "GSE237183 QC threshold "
        "sensitivity audit completed "
        "successfully."
    )

    print(
        "Samples evaluated: "
        f"{EXPECTED_SAMPLES}"
    )

    print(
        "Spots evaluated: "
        f"{spot_audit_table.shape[0]:,}"
    )

    for line in overall_lines:
        print(
            line[2:]
        )

    print(
        "Validation report: "
        f"{VALIDATION_PATH.resolve()}"
    )

    print(
        "Distribution figure: "
        f"{DISTRIBUTION_FIGURE_PATH.resolve()}"
    )

    print(
        "Retention figure: "
        f"{RETENTION_FIGURE_PATH.resolve()}"
    )

    print(
        "Spatial sensitivity figure: "
        f"{SPATIAL_FIGURE_PATH.resolve()}"
    )


if __name__ == "__main__":
    main()
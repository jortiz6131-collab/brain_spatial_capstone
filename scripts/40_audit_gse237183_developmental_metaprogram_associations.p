#!/usr/bin/env python3
"""
Audit developmental-program/published-metaprogram associations in GSE237183.

Both score families are residualized separately within each tissue section for
log total counts, log detected genes, and mitochondrial percentage. The 182
developmental/state associations are then recalculated within sections,
equally averaged first within patient and then across patients, and tested with
all 2^11 patient-level sign assignments. Direct gene overlap is quantified for
every program pair. Script 39 inputs are read but never overwritten.
"""

from __future__ import annotations

import platform
import textwrap
from importlib.metadata import version
from itertools import product
from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


# -----------------------------------------------------------------------------
# 1. Paths and settings
# -----------------------------------------------------------------------------

PROJECT_ROOT = Path.cwd()
ACCESSION = "GSE237183"

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / ACCESSION
TABLE_DIR = PROJECT_ROOT / "results" / "tables"
FIGURE_DIR = PROJECT_ROOT / "results" / "figures"
METADATA_DIR = PROJECT_ROOT / "data" / "metadata"

for directory in (TABLE_DIR, FIGURE_DIR, METADATA_DIR):
    directory.mkdir(parents=True, exist_ok=True)

INPUT_H5AD = (
    PROCESSED_DIR / "gse237183_developmental_program_scores.h5ad"
)

DEVELOPMENTAL_COVERAGE_FILE = (
    TABLE_DIR / "gse237183_developmental_program_gene_coverage.csv"
)

METAPROGRAM_COVERAGE_FILE = (
    TABLE_DIR / "gse237183_published_metaprogram_gene_coverage.csv"
)

METAPROGRAM_SPOT_SCORE_FILE = (
    TABLE_DIR / "gse237183_published_metaprogram_spot_scores.csv"
)

RAW_ASSOCIATION_FILE = (
    TABLE_DIR / "gse237183_developmental_metaprogram_associations.csv"
)

SCORE_QC_FILE = (
    TABLE_DIR
    / "gse237183_developmental_metaprogram_score_qc_sensitivity.csv"
)

SAMPLE_ASSOCIATION_FILE = (
    TABLE_DIR
    / "gse237183_developmental_metaprogram_qc_adjusted_sample_correlations.csv"
)

PATIENT_ASSOCIATION_FILE = (
    TABLE_DIR
    / "gse237183_developmental_metaprogram_qc_adjusted_patient_correlations.csv"
)

ADJUSTED_ASSOCIATION_FILE = (
    TABLE_DIR
    / "gse237183_developmental_metaprogram_qc_adjusted_associations.csv"
)

GENE_OVERLAP_FILE = (
    TABLE_DIR / "gse237183_developmental_metaprogram_gene_overlap.csv"
)

SENSITIVITY_FIGURE = (
    FIGURE_DIR
    / "gse237183_developmental_metaprogram_qc_sensitivity.png"
)

VALIDATION_FILE = (
    METADATA_DIR
    / "gse237183_developmental_metaprogram_qc_sensitivity_validation.txt"
)

EXPECTED_SAMPLES = 19
EXPECTED_PATIENTS = 11
EXPECTED_SPOTS = 36_808
EXPECTED_GENES = 21_942
EXPECTED_DEVELOPMENTAL_PROGRAMS = 13
EXPECTED_METAPROGRAMS = 14

EXPECTED_ASSOCIATIONS = (
    EXPECTED_DEVELOPMENTAL_PROGRAMS * EXPECTED_METAPROGRAMS
)

QC_COLUMNS = [
    "total_counts",
    "n_genes_by_counts",
    "pct_counts_mt",
]


# -----------------------------------------------------------------------------
# 2. Helper functions
# -----------------------------------------------------------------------------


def bh_adjust(p_values: np.ndarray) -> np.ndarray:
    p_values = np.asarray(p_values, dtype=float)

    adjusted = np.full_like(
        p_values,
        np.nan,
        dtype=float,
    )

    valid = np.isfinite(p_values)
    valid_values = p_values[valid]

    if valid_values.size == 0:
        return adjusted

    order = np.argsort(valid_values)
    ranked = valid_values[order]
    n_tests = ranked.size

    corrected = (
        ranked
        * n_tests
        / np.arange(1, n_tests + 1)
    )

    corrected = np.minimum.accumulate(
        corrected[::-1]
    )[::-1]

    corrected = np.clip(
        corrected,
        0.0,
        1.0,
    )

    restored = np.empty_like(corrected)
    restored[order] = corrected
    adjusted[valid] = restored

    return adjusted


def safe_spearman(
    x: np.ndarray,
    y: np.ndarray,
) -> float:
    result = spearmanr(
        x,
        y,
        nan_policy="omit",
    )

    value = float(result.statistic)

    if np.isfinite(value):
        return value

    return 0.0


def fisher_z(rho: float) -> float:
    clipped = np.clip(
        rho,
        -0.999999,
        0.999999,
    )

    return float(np.arctanh(clipped))


def inverse_fisher_z(value: float) -> float:
    return float(np.tanh(value))


def exact_sign_flip_test(
    values: np.ndarray,
) -> tuple[float, float, int]:
    values = np.asarray(
        values,
        dtype=float,
    )

    values = values[np.isfinite(values)]

    if values.size == 0:
        return (
            float("nan"),
            float("nan"),
            0,
        )

    observed = float(values.mean())
    extreme = 0
    total = 0
    tolerance = 1e-12

    for signs in product(
        (-1.0, 1.0),
        repeat=values.size,
    ):
        sign_array = np.asarray(signs)

        statistic = float(
            np.mean(values * sign_array)
        )

        if (
            abs(statistic)
            >= abs(observed) - tolerance
        ):
            extreme += 1

        total += 1

    p_value = float(extreme / total)

    return observed, p_value, total


def center_within_samples(
    values: np.ndarray,
    sample_indices: list[np.ndarray],
) -> np.ndarray:
    centered = np.asarray(
        values,
        dtype=float,
    ).copy()

    for indices in sample_indices:
        centered[indices] -= centered[
            indices
        ].mean()

    return centered


def standardize_within_samples(
    values: np.ndarray,
    sample_indices: list[np.ndarray],
) -> np.ndarray:
    values = np.asarray(
        values,
        dtype=float,
    )

    standardized = np.empty_like(values)

    for indices in sample_indices:
        local = values[indices]
        local_mean = float(local.mean())
        local_sd = float(
            local.std(ddof=0)
        )

        if local_sd > 0:
            standardized[indices] = (
                local - local_mean
            ) / local_sd
        else:
            standardized[indices] = 0.0

    return standardized


def residualize_within_samples(
    values: np.ndarray,
    qc_design: np.ndarray,
    sample_indices: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(
        values,
        dtype=float,
    )

    residuals = np.empty_like(values)

    sample_r_squared = np.empty(
        len(sample_indices),
        dtype=float,
    )

    for sample_number, indices in enumerate(
        sample_indices
    ):
        local_values = values[indices]

        local_design = np.column_stack(
            [
                np.ones(
                    indices.size,
                    dtype=float,
                ),
                qc_design[indices],
            ]
        )

        coefficients, _, _, _ = (
            np.linalg.lstsq(
                local_design,
                local_values,
                rcond=None,
            )
        )

        local_fitted = (
            local_design @ coefficients
        )

        local_residuals = (
            local_values - local_fitted
        )

        local_residuals -= (
            local_residuals.mean()
        )

        residuals[indices] = (
            local_residuals
        )

        total_ss = float(
            np.sum(
                (
                    local_values
                    - local_values.mean()
                )
                ** 2
            )
        )

        residual_ss = float(
            np.sum(local_residuals**2)
        )

        if total_ss > 0:
            r_squared = (
                1.0
                - residual_ss / total_ss
            )
        else:
            r_squared = 0.0

        sample_r_squared[
            sample_number
        ] = float(
            np.clip(
                r_squared,
                0.0,
                1.0,
            )
        )

    return residuals, sample_r_squared


def parse_gene_set(
    value: object,
) -> set[str]:
    if pd.isna(value):
        return set()

    return {
        gene.strip().upper()
        for gene in str(value).split(";")
        if gene.strip()
    }


def score_gene_set(
    row: pd.Series,
) -> set[str]:
    genes = parse_gene_set(
        row.get(
            "matched_genes",
            "",
        )
    )

    constant_genes = parse_gene_set(
        row.get(
            "constant_genes_excluded",
            "",
        )
    )

    genes -= constant_genes

    return genes


def wrap_label(
    value: str,
    width: int = 34,
) -> str:
    return "\n".join(
        textwrap.wrap(
            str(value),
            width=width,
        )
    )


def package_version(
    package: str,
) -> str:
    try:
        return version(package)
    except Exception:
        return "not available"


# -----------------------------------------------------------------------------
# 3. Read and validate Script 37 and Script 39 outputs
# -----------------------------------------------------------------------------

required_paths = (
    INPUT_H5AD,
    DEVELOPMENTAL_COVERAGE_FILE,
    METAPROGRAM_COVERAGE_FILE,
    METAPROGRAM_SPOT_SCORE_FILE,
    RAW_ASSOCIATION_FILE,
)

for required_path in required_paths:
    if not required_path.is_file():
        raise FileNotFoundError(
            "Required input not found: "
            f"{required_path}"
        )

adata = ad.read_h5ad(INPUT_H5AD)

developmental_coverage = pd.read_csv(
    DEVELOPMENTAL_COVERAGE_FILE
)

metaprogram_coverage = pd.read_csv(
    METAPROGRAM_COVERAGE_FILE
)

spot_scores = pd.read_csv(
    METAPROGRAM_SPOT_SCORE_FILE,
    dtype={"gsm": str},
)

raw_associations = pd.read_csv(
    RAW_ASSOCIATION_FILE
)

if adata.shape != (
    EXPECTED_SPOTS,
    EXPECTED_GENES,
):
    raise RuntimeError(
        "Expected "
        f"{(EXPECTED_SPOTS, EXPECTED_GENES)}; "
        f"found {adata.shape}."
    )

for column in [
    "gsm",
    "patient_id",
    "disease_group",
    *QC_COLUMNS,
]:
    if column not in adata.obs.columns:
        raise RuntimeError(
            "The scored object lacks "
            f"obs['{column}']."
        )

developmental_available = (
    developmental_coverage.loc[
        developmental_coverage[
            "score_available"
        ]
        .astype(str)
        .str.lower()
        .isin(["true", "1"])
    ]
    .copy()
)

metaprogram_available = (
    metaprogram_coverage.loc[
        metaprogram_coverage[
            "score_available"
        ]
        .astype(str)
        .str.lower()
        .isin(["true", "1"])
    ]
    .copy()
)

if (
    len(developmental_available)
    != EXPECTED_DEVELOPMENTAL_PROGRAMS
):
    raise RuntimeError(
        "Expected 13 scoreable "
        "developmental programs."
    )

if (
    len(metaprogram_available)
    != EXPECTED_METAPROGRAMS
):
    raise RuntimeError(
        "Expected 14 scoreable "
        "published metaprograms."
    )

if (
    len(raw_associations)
    != EXPECTED_ASSOCIATIONS
):
    raise RuntimeError(
        "The Script 39 association "
        "table is incomplete."
    )

developmental_required = {
    "program_id",
    "program_label",
    "display_label",
    "matched_genes",
}

metaprogram_required = {
    "program_id",
    "metaprogram",
    "matched_genes",
}

raw_required = {
    "developmental_program_id",
    "metaprogram_id",
    "mean_patient_spearman_rho",
    "exact_sign_flip_p",
    "exact_sign_flip_fdr",
}

if not developmental_required.issubset(
    developmental_available.columns
):
    raise RuntimeError(
        "The developmental coverage "
        "table is incomplete."
    )

if not metaprogram_required.issubset(
    metaprogram_available.columns
):
    raise RuntimeError(
        "The metaprogram coverage "
        "table is incomplete."
    )

if not raw_required.issubset(
    raw_associations.columns
):
    raise RuntimeError(
        "The Script 39 association "
        "table is incomplete."
    )

developmental_ids = (
    developmental_available[
        "program_id"
    ]
    .astype(str)
    .tolist()
)

metaprogram_ids = (
    metaprogram_available[
        "program_id"
    ]
    .astype(str)
    .tolist()
)

missing_developmental = [
    program_id
    for program_id in developmental_ids
    if program_id
    not in adata.obs.columns
]

missing_metaprograms = [
    program_id
    for program_id in metaprogram_ids
    if program_id
    not in spot_scores.columns
]

if missing_developmental:
    raise RuntimeError(
        "Missing developmental scores: "
        + ", ".join(
            missing_developmental
        )
    )

if missing_metaprograms:
    raise RuntimeError(
        "Missing metaprogram scores: "
        + ", ".join(
            missing_metaprograms
        )
    )

spot_required = {
    "spot_id",
    "gsm",
    "patient_id",
    "disease_group",
}

if not spot_required.issubset(
    spot_scores.columns
):
    raise RuntimeError(
        "The Script 39 spot-score "
        "table is incomplete."
    )

if len(spot_scores) != adata.n_obs:
    raise RuntimeError(
        "The AnnData and spot-score "
        "tables have different sizes."
    )

# Align by sample and spot rather than
# assuming that CSV row order is unchanged.
spot_scores["spot_id"] = (
    spot_scores["spot_id"].astype(str)
)

spot_scores["gsm"] = (
    spot_scores["gsm"].astype(str)
)

observed_key = (
    pd.MultiIndex.from_frame(
        spot_scores[
            ["gsm", "spot_id"]
        ]
    )
)

desired_key = pd.MultiIndex.from_arrays(
    [
        adata.obs["gsm"]
        .astype(str)
        .to_numpy(),
        adata.obs_names.astype(str),
    ],
    names=["gsm", "spot_id"],
)

if (
    observed_key.has_duplicates
    or desired_key.has_duplicates
):
    raise RuntimeError(
        "Sample/spot identifiers "
        "are not unique."
    )

if set(observed_key) != set(desired_key):
    raise RuntimeError(
        "The AnnData and spot-score "
        "identifiers disagree."
    )

spot_scores.index = observed_key

spot_scores = (
    spot_scores.loc[desired_key]
    .reset_index(drop=True)
)

sample_values = (
    adata.obs["gsm"]
    .astype(str)
    .to_numpy()
)

patient_values = (
    adata.obs["patient_id"]
    .astype(str)
    .to_numpy()
)

disease_values = (
    adata.obs["disease_group"]
    .astype(str)
    .to_numpy()
)

sample_order = list(
    pd.unique(sample_values)
)

patient_order = list(
    pd.unique(patient_values)
)

sample_indices = [
    np.where(
        sample_values == gsm
    )[0]
    for gsm in sample_order
]

if len(sample_order) != EXPECTED_SAMPLES:
    raise RuntimeError(
        "Expected 19 samples; "
        f"found {len(sample_order)}."
    )

if len(patient_order) != EXPECTED_PATIENTS:
    raise RuntimeError(
        "Expected 11 patients; "
        f"found {len(patient_order)}."
    )

if not np.array_equal(
    spot_scores["patient_id"]
    .astype(str)
    .to_numpy(),
    patient_values,
):
    raise RuntimeError(
        "Patient labels disagree "
        "after spot alignment."
    )

if not np.array_equal(
    spot_scores["disease_group"]
    .astype(str)
    .to_numpy(),
    disease_values,
):
    raise RuntimeError(
        "Disease labels disagree "
        "after spot alignment."
    )

all_numeric = adata.obs[
    [
        *QC_COLUMNS,
        *developmental_ids,
    ]
].to_numpy(float)

all_metaprogram_values = (
    spot_scores[
        metaprogram_ids
    ].to_numpy(float)
)

if (
    not np.isfinite(
        all_numeric
    ).all()
    or not np.isfinite(
        all_metaprogram_values
    ).all()
):
    raise RuntimeError(
        "Nonfinite score or QC "
        "values were found."
    )


# -----------------------------------------------------------------------------
# 4. Construct the within-section QC design
# -----------------------------------------------------------------------------

log_total_counts = np.log1p(
    adata.obs[
        "total_counts"
    ].to_numpy(float)
)

log_detected_genes = np.log1p(
    adata.obs[
        "n_genes_by_counts"
    ].to_numpy(float)
)

pct_mito = adata.obs[
    "pct_counts_mt"
].to_numpy(float)

qc_design = np.column_stack(
    [
        standardize_within_samples(
            log_total_counts,
            sample_indices,
        ),
        standardize_within_samples(
            log_detected_genes,
            sample_indices,
        ),
        standardize_within_samples(
            pct_mito,
            sample_indices,
        ),
    ]
)

if not np.isfinite(qc_design).all():
    raise RuntimeError(
        "The within-section QC design "
        "contains nonfinite values."
    )

developmental_raw = {
    program_id: adata.obs[
        program_id
    ].to_numpy(float)
    for program_id
    in developmental_ids
}

metaprogram_raw = {
    program_id: spot_scores[
        program_id
    ].to_numpy(float)
    for program_id
    in metaprogram_ids
}

developmental_adjusted = {}
metaprogram_adjusted = {}
score_qc_rows = []


def audit_and_residualize_score(
    score_family: str,
    program_id: str,
    program_label: str,
    values: np.ndarray,
) -> np.ndarray:
    centered = center_within_samples(
        values,
        sample_indices,
    )

    residuals, sample_r_squared = (
        residualize_within_samples(
            values,
            qc_design,
            sample_indices,
        )
    )

    raw_ss = float(
        np.sum(centered**2)
    )

    residual_ss = float(
        np.sum(residuals**2)
    )

    if raw_ss > 0:
        variance_explained = (
            1.0
            - residual_ss / raw_ss
        )
    else:
        variance_explained = 0.0

    variance_explained = float(
        np.clip(
            variance_explained,
            0.0,
            1.0,
        )
    )

    raw_qc_rhos = [
        safe_spearman(
            centered,
            qc_design[:, column],
        )
        for column in range(
            qc_design.shape[1]
        )
    ]

    residual_qc_rhos = [
        safe_spearman(
            residuals,
            qc_design[:, column],
        )
        for column in range(
            qc_design.shape[1]
        )
    ]

    score_qc_rows.append(
        {
            "score_family":
                score_family,
            "program_id":
                program_id,
            "program_label":
                program_label,
            "variance_explained_by_within_section_qc":
                variance_explained,
            "median_section_qc_r_squared":
                float(
                    np.median(
                        sample_r_squared
                    )
                ),
            "maximum_section_qc_r_squared":
                float(
                    np.max(
                        sample_r_squared
                    )
                ),
            "raw_rho_log_total_counts":
                raw_qc_rhos[0],
            "raw_rho_log_detected_genes":
                raw_qc_rhos[1],
            "raw_rho_pct_mito":
                raw_qc_rhos[2],
            "maximum_absolute_raw_qc_correlation":
                max(
                    abs(value)
                    for value
                    in raw_qc_rhos
                ),
            "residual_rho_log_total_counts":
                residual_qc_rhos[0],
            "residual_rho_log_detected_genes":
                residual_qc_rhos[1],
            "residual_rho_pct_mito":
                residual_qc_rhos[2],
            "maximum_absolute_residual_qc_correlation":
                max(
                    abs(value)
                    for value
                    in residual_qc_rhos
                ),
        }
    )

    return residuals


print(
    "Residualizing developmental and "
    "published-metaprogram scores "
    "within sections."
)

for row in (
    developmental_available
    .itertuples(index=False)
):
    developmental_adjusted[
        row.program_id
    ] = audit_and_residualize_score(
        "developmental",
        row.program_id,
        row.display_label,
        developmental_raw[
            row.program_id
        ],
    )

for row in (
    metaprogram_available
    .itertuples(index=False)
):
    metaprogram_adjusted[
        row.program_id
    ] = audit_and_residualize_score(
        "published_metaprogram",
        row.program_id,
        row.metaprogram,
        metaprogram_raw[
            row.program_id
        ],
    )

score_qc = pd.DataFrame(
    score_qc_rows
)

score_qc.to_csv(
    SCORE_QC_FILE,
    index=False,
)


# -----------------------------------------------------------------------------
# 5. Quantify direct gene overlap
# -----------------------------------------------------------------------------

developmental_gene_sets = {
    str(row["program_id"]):
        score_gene_set(row)
    for _, row
    in developmental_available.iterrows()
}

metaprogram_gene_sets = {
    str(row["program_id"]):
        score_gene_set(row)
    for _, row
    in metaprogram_available.iterrows()
}

gene_overlap_rows = []

for developmental in (
    developmental_available
    .itertuples(index=False)
):
    developmental_genes = (
        developmental_gene_sets[
            developmental.program_id
        ]
    )

    for metaprogram in (
        metaprogram_available
        .itertuples(index=False)
    ):
        metaprogram_genes = (
            metaprogram_gene_sets[
                metaprogram.program_id
            ]
        )

        shared = sorted(
            developmental_genes
            & metaprogram_genes
        )

        union = (
            developmental_genes
            | metaprogram_genes
        )

        if union:
            jaccard = (
                len(shared)
                / len(union)
            )
        else:
            jaccard = 0.0

        gene_overlap_rows.append(
            {
                "developmental_program_id":
                    developmental.program_id,
                "developmental_program_label":
                    developmental.program_label,
                "developmental_display_label":
                    developmental.display_label,
                "metaprogram_id":
                    metaprogram.program_id,
                "metaprogram":
                    metaprogram.metaprogram,
                "developmental_score_gene_count":
                    len(
                        developmental_genes
                    ),
                "metaprogram_score_gene_count":
                    len(
                        metaprogram_genes
                    ),
                "shared_gene_count":
                    len(shared),
                "jaccard_gene_overlap":
                    jaccard,
                "shared_genes":
                    "; ".join(shared),
            }
        )

gene_overlap = pd.DataFrame(
    gene_overlap_rows
)

gene_overlap.to_csv(
    GENE_OVERLAP_FILE,
    index=False,
)


# -----------------------------------------------------------------------------
# 6. Recalculate raw and QC-adjusted associations
# -----------------------------------------------------------------------------

sample_metadata = (
    adata.obs[
        [
            "gsm",
            "patient_id",
            "disease_group",
        ]
    ]
    .astype(str)
    .drop_duplicates()
)

if sample_metadata[
    "gsm"
].duplicated().any():
    raise RuntimeError(
        "A tissue section has "
        "inconsistent metadata."
    )

sample_metadata = (
    sample_metadata
    .set_index("gsm")
)

sample_rows = []

print(
    "Recalculating 182 "
    "developmental/state associations "
    "after QC adjustment."
)

for developmental_number, developmental in enumerate(
    developmental_available.itertuples(
        index=False
    ),
    start=1,
):
    raw_developmental = (
        developmental_raw[
            developmental.program_id
        ]
    )

    adjusted_developmental = (
        developmental_adjusted[
            developmental.program_id
        ]
    )

    for metaprogram in (
        metaprogram_available
        .itertuples(index=False)
    ):
        raw_metaprogram = (
            metaprogram_raw[
                metaprogram.program_id
            ]
        )

        adjusted_metaprogram = (
            metaprogram_adjusted[
                metaprogram.program_id
            ]
        )

        for gsm, indices in zip(
            sample_order,
            sample_indices,
        ):
            raw_rho = safe_spearman(
                raw_developmental[
                    indices
                ],
                raw_metaprogram[
                    indices
                ],
            )

            adjusted_rho = (
                safe_spearman(
                    adjusted_developmental[
                        indices
                    ],
                    adjusted_metaprogram[
                        indices
                    ],
                )
            )

            metadata = (
                sample_metadata.loc[gsm]
            )

            sample_rows.append(
                {
                    "developmental_program_id":
                        developmental.program_id,
                    "developmental_program_label":
                        developmental.program_label,
                    "developmental_display_label":
                        developmental.display_label,
                    "metaprogram_id":
                        metaprogram.program_id,
                    "metaprogram":
                        metaprogram.metaprogram,
                    "gsm":
                        gsm,
                    "patient_id":
                        metadata[
                            "patient_id"
                        ],
                    "disease_group":
                        metadata[
                            "disease_group"
                        ],
                    "spot_count":
                        int(indices.size),
                    "raw_within_section_spearman_rho":
                        raw_rho,
                    "raw_fisher_z":
                        fisher_z(raw_rho),
                    "qc_adjusted_within_section_spearman_rho":
                        adjusted_rho,
                    "qc_adjusted_fisher_z":
                        fisher_z(
                            adjusted_rho
                        ),
                    "rho_change_after_qc_adjustment":
                        adjusted_rho
                        - raw_rho,
                }
            )

    print(
        f"[{developmental_number:02d}/"
        f"{EXPECTED_DEVELOPMENTAL_PROGRAMS:02d}] "
        f"{developmental.display_label}"
    )

sample_associations = pd.DataFrame(
    sample_rows
)

sample_associations.to_csv(
    SAMPLE_ASSOCIATION_FILE,
    index=False,
)

association_keys = [
    "developmental_program_id",
    "developmental_program_label",
    "developmental_display_label",
    "metaprogram_id",
    "metaprogram",
]

patient_rows = []

for key_values, pair_rows in (
    sample_associations.groupby(
        association_keys,
        observed=True,
        sort=False,
    )
):
    key_lookup = dict(
        zip(
            association_keys,
            key_values,
        )
    )

    for patient_id, local in (
        pair_rows.groupby(
            "patient_id",
            observed=True,
            sort=False,
        )
    ):
        raw_patient_z = float(
            local[
                "raw_fisher_z"
            ].mean()
        )

        adjusted_patient_z = float(
            local[
                "qc_adjusted_fisher_z"
            ].mean()
        )

        patient_rows.append(
            {
                **key_lookup,
                "patient_id":
                    patient_id,
                "disease_group":
                    local[
                        "disease_group"
                    ].iloc[0],
                "sample_count":
                    int(local.shape[0]),
                "raw_patient_mean_fisher_z":
                    raw_patient_z,
                "raw_patient_mean_spearman_rho":
                    inverse_fisher_z(
                        raw_patient_z
                    ),
                "qc_adjusted_patient_mean_fisher_z":
                    adjusted_patient_z,
                "qc_adjusted_patient_mean_spearman_rho":
                    inverse_fisher_z(
                        adjusted_patient_z
                    ),
            }
        )

patient_associations = pd.DataFrame(
    patient_rows
)

patient_associations.to_csv(
    PATIENT_ASSOCIATION_FILE,
    index=False,
)


# -----------------------------------------------------------------------------
# 7. Patient-level exact inference
# -----------------------------------------------------------------------------

raw_lookup = raw_associations.set_index(
    [
        "developmental_program_id",
        "metaprogram_id",
    ]
)

if raw_lookup.index.has_duplicates:
    raise RuntimeError(
        "The Script 39 association "
        "keys are duplicated."
    )

summary_rows = []

for key_values, pair_rows in (
    patient_associations.groupby(
        association_keys,
        observed=True,
        sort=False,
    )
):
    key_lookup = dict(
        zip(
            association_keys,
            key_values,
        )
    )

    raw_patient_z = pair_rows[
        "raw_patient_mean_fisher_z"
    ].to_numpy(float)

    adjusted_patient_z = pair_rows[
        "qc_adjusted_patient_mean_fisher_z"
    ].to_numpy(float)

    (
        raw_observed_z,
        raw_p,
        total_assignments,
    ) = exact_sign_flip_test(
        raw_patient_z
    )

    (
        adjusted_observed_z,
        adjusted_p,
        adjusted_assignments,
    ) = exact_sign_flip_test(
        adjusted_patient_z
    )

    original = raw_lookup.loc[
        (
            key_lookup[
                "developmental_program_id"
            ],
            key_lookup[
                "metaprogram_id"
            ],
        )
    ]

    original_rho = float(
        original[
            "mean_patient_spearman_rho"
        ]
    )

    recalculated_raw_rho = (
        inverse_fisher_z(
            raw_observed_z
        )
    )

    adjusted_rho = inverse_fisher_z(
        adjusted_observed_z
    )

    adjusted_patient_rhos = (
        pair_rows[
            "qc_adjusted_patient_mean_spearman_rho"
        ]
    )

    if abs(original_rho) > 1e-12:
        retention_fraction = (
            abs(adjusted_rho)
            / abs(original_rho)
        )
    else:
        retention_fraction = np.nan

    summary_rows.append(
        {
            **key_lookup,
            "patient_count":
                int(pair_rows.shape[0]),
            "original_mean_patient_spearman_rho":
                original_rho,
            "recalculated_raw_mean_patient_spearman_rho":
                recalculated_raw_rho,
            "raw_recalculation_absolute_difference":
                abs(
                    original_rho
                    - recalculated_raw_rho
                ),
            "original_exact_sign_flip_p":
                float(
                    original[
                        "exact_sign_flip_p"
                    ]
                ),
            "original_exact_sign_flip_fdr":
                float(
                    original[
                        "exact_sign_flip_fdr"
                    ]
                ),
            "recalculated_raw_exact_sign_flip_p":
                raw_p,
            "qc_adjusted_mean_patient_spearman_rho":
                adjusted_rho,
            "qc_adjusted_median_patient_spearman_rho":
                float(
                    adjusted_patient_rhos
                    .median()
                ),
            "qc_adjusted_minimum_patient_spearman_rho":
                float(
                    adjusted_patient_rhos
                    .min()
                ),
            "qc_adjusted_maximum_patient_spearman_rho":
                float(
                    adjusted_patient_rhos
                    .max()
                ),
            "qc_adjusted_positive_patient_count":
                int(
                    np.sum(
                        adjusted_patient_rhos
                        .to_numpy(float)
                        > 0
                    )
                ),
            "qc_adjusted_exact_sign_flip_p":
                adjusted_p,
            "exact_sign_assignments":
                adjusted_assignments,
            "rho_change_after_qc_adjustment":
                adjusted_rho
                - original_rho,
            "absolute_rho_retention_fraction":
                retention_fraction,
            "association_direction_preserved":
                (
                    np.sign(adjusted_rho)
                    == np.sign(original_rho)
                ),
        }
    )

    if (
        total_assignments
        != adjusted_assignments
    ):
        raise RuntimeError(
            "Raw and adjusted sign tests "
            "used different sizes."
        )

adjusted_associations = pd.DataFrame(
    summary_rows
)

adjusted_associations[
    "qc_adjusted_exact_sign_flip_fdr"
] = bh_adjust(
    adjusted_associations[
        "qc_adjusted_exact_sign_flip_p"
    ].to_numpy(float)
)

adjusted_associations[
    "qc_adjusted_association_fdr_0_05"
] = (
    adjusted_associations[
        "qc_adjusted_exact_sign_flip_fdr"
    ]
    < 0.05
)

adjusted_associations = (
    adjusted_associations.merge(
        gene_overlap,
        on=association_keys,
        how="left",
        validate="one_to_one",
    )
)

adjusted_associations = (
    adjusted_associations.sort_values(
        [
            "qc_adjusted_exact_sign_flip_fdr",
            "qc_adjusted_exact_sign_flip_p",
        ],
        kind="mergesort",
    )
    .reset_index(drop=True)
)

adjusted_associations.to_csv(
    ADJUSTED_ASSOCIATION_FILE,
    index=False,
)


# -----------------------------------------------------------------------------
# 8. Sensitivity figure
# -----------------------------------------------------------------------------

developmental_order = (
    developmental_available[
        "program_id"
    ]
    .astype(str)
    .tolist()
)

metaprogram_order = (
    metaprogram_available[
        "program_id"
    ]
    .astype(str)
    .tolist()
)

developmental_labels = (
    developmental_available
    .set_index("program_id")[
        "display_label"
    ]
    .to_dict()
)

metaprogram_labels = (
    metaprogram_available
    .set_index("program_id")[
        "metaprogram"
    ]
    .to_dict()
)

heatmap_values = (
    adjusted_associations.pivot(
        index=(
            "developmental_program_id"
        ),
        columns="metaprogram_id",
        values=(
            "qc_adjusted_mean_patient_"
            "spearman_rho"
        ),
    )
    .loc[
        developmental_order,
        metaprogram_order,
    ]
)

heatmap_fdr = (
    adjusted_associations.pivot(
        index=(
            "developmental_program_id"
        ),
        columns="metaprogram_id",
        values=(
            "qc_adjusted_exact_sign_"
            "flip_fdr"
        ),
    )
    .loc[
        developmental_order,
        metaprogram_order,
    ]
)

figure, axes = plt.subplots(
    1,
    2,
    figsize=(18, 8.8),
    gridspec_kw={
        "width_ratios": [
            0.85,
            1.55,
        ]
    },
)

scatter = axes[0].scatter(
    adjusted_associations[
        "original_mean_patient_spearman_rho"
    ],
    adjusted_associations[
        "qc_adjusted_mean_patient_spearman_rho"
    ],
    c=adjusted_associations[
        "shared_gene_count"
    ],
    cmap="viridis",
    s=38,
    alpha=0.85,
    edgecolors="white",
    linewidths=0.35,
)

all_rhos = np.concatenate(
    [
        adjusted_associations[
            "original_mean_patient_spearman_rho"
        ].to_numpy(),
        adjusted_associations[
            "qc_adjusted_mean_patient_spearman_rho"
        ].to_numpy(),
    ]
)

scatter_min = (
    min(
        float(all_rhos.min()),
        0.0,
    )
    - 0.025
)

scatter_max = (
    max(
        float(all_rhos.max()),
        0.0,
    )
    + 0.025
)

axes[0].plot(
    [
        scatter_min,
        scatter_max,
    ],
    [
        scatter_min,
        scatter_max,
    ],
    linestyle="--",
    color="0.55",
    linewidth=1.0,
)

axes[0].axhline(
    0.0,
    color="0.75",
    linewidth=0.8,
)

axes[0].axvline(
    0.0,
    color="0.75",
    linewidth=0.8,
)

axes[0].set_xlim(
    scatter_min,
    scatter_max,
)

axes[0].set_ylim(
    scatter_min,
    scatter_max,
)

axes[0].set_xlabel(
    "Original mean patient "
    "Spearman correlation"
)

axes[0].set_ylabel(
    "QC-adjusted mean patient "
    "Spearman correlation"
)

axes[0].set_title(
    "Original versus "
    "QC-adjusted associations"
)

colorbar = figure.colorbar(
    scatter,
    ax=axes[0],
    fraction=0.047,
    pad=0.04,
)

colorbar.set_label(
    "Directly shared score genes"
)

maximum_absolute = max(
    float(
        np.abs(
            heatmap_values.to_numpy()
        ).max()
    ),
    0.05,
)

image = axes[1].imshow(
    heatmap_values.to_numpy(),
    aspect="auto",
    cmap="RdBu_r",
    norm=TwoSlopeNorm(
        vmin=-maximum_absolute,
        vcenter=0.0,
        vmax=maximum_absolute,
    ),
)

axes[1].set_xticks(
    np.arange(
        len(metaprogram_order)
    )
)

axes[1].set_xticklabels(
    [
        metaprogram_labels[value]
        for value
        in metaprogram_order
    ],
    rotation=45,
    ha="right",
    fontsize=8,
)

axes[1].set_yticks(
    np.arange(
        len(developmental_order)
    )
)

axes[1].set_yticklabels(
    [
        wrap_label(
            developmental_labels[
                value
            ],
            width=31,
        )
        for value
        in developmental_order
    ],
    fontsize=7.2,
)

axes[1].set_xlabel(
    "Published glioma metaprogram"
)

axes[1].set_ylabel(
    "Developmental program"
)

axes[1].set_title(
    "Associations after "
    "within-section QC adjustment"
)

for row_number in range(
    len(developmental_order)
):
    for column_number in range(
        len(metaprogram_order)
    ):
        current_fdr = float(
            heatmap_fdr.iloc[
                row_number,
                column_number,
            ]
        )

        if current_fdr < 0.05:
            axes[1].text(
                column_number,
                row_number,
                "*",
                ha="center",
                va="center",
                color="black",
                fontsize=9,
                fontweight="bold",
            )

heatmap_colorbar = figure.colorbar(
    image,
    ax=axes[1],
    fraction=0.028,
    pad=0.025,
)

heatmap_colorbar.set_label(
    "QC-adjusted mean "
    "patient correlation"
)

axes[1].text(
    1.0,
    -0.14,
    (
        "* Exact patient sign-flip "
        "FDR < 0.05"
    ),
    transform=axes[1].transAxes,
    ha="right",
    va="top",
    fontsize=8,
)

figure.suptitle(
    (
        "QC sensitivity of "
        "developmental-program "
        "relationships with "
        "glioma states"
    ),
    fontsize=15,
    fontweight="bold",
    y=0.99,
)

figure.subplots_adjust(
    left=0.055,
    right=0.965,
    bottom=0.26,
    top=0.91,
    wspace=0.38,
)

figure.savefig(
    SENSITIVITY_FIGURE,
    dpi=300,
    bbox_inches="tight",
)

plt.close(figure)


# -----------------------------------------------------------------------------
# 9. Final validation and audit report
# -----------------------------------------------------------------------------

expected_sample_rows = (
    EXPECTED_ASSOCIATIONS
    * EXPECTED_SAMPLES
)

expected_patient_rows = (
    EXPECTED_ASSOCIATIONS
    * EXPECTED_PATIENTS
)

if (
    len(sample_associations)
    != expected_sample_rows
):
    raise RuntimeError(
        "The sample-level association "
        "table is incomplete."
    )

if (
    len(patient_associations)
    != expected_patient_rows
):
    raise RuntimeError(
        "The patient-level association "
        "table is incomplete."
    )

if (
    len(adjusted_associations)
    != EXPECTED_ASSOCIATIONS
):
    raise RuntimeError(
        "The adjusted association "
        "table is incomplete."
    )

if (
    len(gene_overlap)
    != EXPECTED_ASSOCIATIONS
):
    raise RuntimeError(
        "The gene-overlap table "
        "is incomplete."
    )

maximum_recalculation_difference = float(
    adjusted_associations[
        "raw_recalculation_absolute_difference"
    ].max()
)

if maximum_recalculation_difference > 1e-8:
    raise RuntimeError(
        "Raw Script 39 associations "
        "were not reproduced within "
        "tolerance; maximum absolute "
        "difference = "
        f"{maximum_recalculation_difference:.3g}."
    )

raw_significant_count = int(
    np.sum(
        adjusted_associations[
            "original_exact_sign_flip_fdr"
        ]
        < 0.05
    )
)

adjusted_significant_count = int(
    adjusted_associations[
        "qc_adjusted_association_fdr_0_05"
    ].sum()
)

adjusted_positive_count = int(
    np.sum(
        adjusted_associations[
            "qc_adjusted_mean_patient_spearman_rho"
        ]
        > 0
    )
)

direction_preserved_count = int(
    adjusted_associations[
        "association_direction_preserved"
    ].sum()
)

overlap_pair_count = int(
    np.sum(
        gene_overlap[
            "shared_gene_count"
        ]
        > 0
    )
)

maximum_shared_genes = int(
    gene_overlap[
        "shared_gene_count"
    ].max()
)

median_absolute_change = float(
    adjusted_associations[
        "rho_change_after_qc_adjustment"
    ]
    .abs()
    .median()
)

finite_retention = (
    adjusted_associations[
        "absolute_rho_retention_fraction"
    ]
    .replace(
        [
            np.inf,
            -np.inf,
        ],
        np.nan,
    )
    .dropna()
)

median_retention = float(
    finite_retention.median()
)

maximum_qc_variance = float(
    score_qc[
        "variance_explained_by_within_section_qc"
    ].max()
)

maximum_residual_qc_rho = float(
    score_qc[
        "maximum_absolute_residual_qc_correlation"
    ].max()
)

overlap_raw_rho = safe_spearman(
    adjusted_associations[
        "shared_gene_count"
    ].to_numpy(float),
    adjusted_associations[
        "original_mean_patient_spearman_rho"
    ].to_numpy(float),
)

overlap_adjusted_rho = safe_spearman(
    adjusted_associations[
        "shared_gene_count"
    ].to_numpy(float),
    adjusted_associations[
        "qc_adjusted_mean_patient_spearman_rho"
    ].to_numpy(float),
)

strongest_adjusted = (
    adjusted_associations.sort_values(
        "qc_adjusted_mean_patient_spearman_rho",
        ascending=False,
    )
    .iloc[0]
)

weakest_adjusted = (
    adjusted_associations.sort_values(
        "qc_adjusted_mean_patient_spearman_rho",
        ascending=True,
    )
    .iloc[0]
)

validation_lines = [
    (
        "GSE237183 DEVELOPMENTAL/"
        "METAPROGRAM QC SENSITIVITY "
        "VALIDATION"
    ),
    "=" * 61,
    "",
    (
        "Samples represented: "
        f"{EXPECTED_SAMPLES}"
    ),
    (
        "Patients represented: "
        f"{EXPECTED_PATIENTS}"
    ),
    (
        "Spots evaluated: "
        f"{adata.n_obs:,}"
    ),
    (
        "Developmental programs "
        "evaluated: "
        f"{EXPECTED_DEVELOPMENTAL_PROGRAMS}"
    ),
    (
        "Published metaprograms "
        "evaluated: "
        f"{EXPECTED_METAPROGRAMS}"
    ),
    (
        "Program pairs evaluated: "
        f"{EXPECTED_ASSOCIATIONS}"
    ),
    (
        "QC covariates: log1p total "
        "counts, log1p detected genes, "
        "and mitochondrial percentage"
    ),
    (
        "QC adjustment: separate "
        "ordinary least-squares model "
        "within each tissue section "
        "for every score"
    ),
    (
        "Association inference: "
        "within-section Spearman "
        "correlation, equal section "
        "averaging within patient, "
        "exact 2^11 patient sign flips"
    ),
    "",
    (
        "Original associations at "
        "FDR < 0.05: "
        f"{raw_significant_count}/"
        f"{EXPECTED_ASSOCIATIONS}"
    ),
    (
        "QC-adjusted associations at "
        "FDR < 0.05: "
        f"{adjusted_significant_count}/"
        f"{EXPECTED_ASSOCIATIONS}"
    ),
    (
        "QC-adjusted associations "
        "with positive rho: "
        f"{adjusted_positive_count}/"
        f"{EXPECTED_ASSOCIATIONS}"
    ),
    (
        "Associations retaining their "
        "original direction: "
        f"{direction_preserved_count}/"
        f"{EXPECTED_ASSOCIATIONS}"
    ),
    (
        "Median absolute rho change "
        "after QC adjustment: "
        f"{median_absolute_change:.3f}"
    ),
    (
        "Median absolute adjusted-to-"
        "original rho ratio: "
        f"{median_retention:.3f}"
    ),
    (
        "Maximum score variance "
        "explained by within-section "
        "QC: "
        f"{100.0 * maximum_qc_variance:.1f}%"
    ),
    (
        "Maximum absolute residual "
        "score/QC Spearman "
        "correlation: "
        f"{maximum_residual_qc_rho:.3f}"
    ),
    (
        "Pairs sharing at least one "
        "score gene: "
        f"{overlap_pair_count}/"
        f"{EXPECTED_ASSOCIATIONS}"
    ),
    (
        "Maximum directly shared "
        "genes in one pair: "
        f"{maximum_shared_genes}"
    ),
    (
        "Shared-gene-count "
        "correlation with original "
        "rho: "
        f"{overlap_raw_rho:.3f}"
    ),
    (
        "Shared-gene-count "
        "correlation with "
        "QC-adjusted rho: "
        f"{overlap_adjusted_rho:.3f}"
    ),
    (
        "Strongest QC-adjusted "
        "association: "
        f"{strongest_adjusted['developmental_display_label']} / "
        f"{strongest_adjusted['metaprogram']} "
        "(rho = "
        f"{strongest_adjusted['qc_adjusted_mean_patient_spearman_rho']:.3f}, "
        "FDR = "
        f"{strongest_adjusted['qc_adjusted_exact_sign_flip_fdr']:.4f})"
    ),
    (
        "Weakest QC-adjusted "
        "association: "
        f"{weakest_adjusted['developmental_display_label']} / "
        f"{weakest_adjusted['metaprogram']} "
        "(rho = "
        f"{weakest_adjusted['qc_adjusted_mean_patient_spearman_rho']:.3f}, "
        "FDR = "
        f"{weakest_adjusted['qc_adjusted_exact_sign_flip_fdr']:.4f})"
    ),
    "",
    "Validation checks passed:",
    (
        "- The scored AnnData object "
        "and all required Script 39 "
        "tables were present."
    ),
    (
        "- Exactly 36,808 spots, "
        "19 sections, 11 patients, "
        "13 developmental programs, "
        "and 14 metaprograms were "
        "represented."
    ),
    (
        "- Spot identifiers and "
        "sample, patient, and disease "
        "labels agreed after explicit "
        "alignment."
    ),
    (
        "- Program-score and QC "
        "values were finite."
    ),
    (
        "- Every score was adjusted "
        "separately within each tissue "
        "section."
    ),
    (
        "- Raw Script 39 patient-level "
        "associations were reproduced "
        "within numerical tolerance."
    ),
    (
        "- Section correlations were "
        "Fisher-transformed and equally "
        "averaged within patient."
    ),
    (
        "- QC-adjusted inference used "
        "all 2^11 patient-level sign "
        "assignments and BH correction "
        "across 182 pairs."
    ),
    (
        "- Direct score-gene overlap "
        "was quantified for every "
        "developmental/metaprogram pair."
    ),
    (
        "- Script 37 and Script 39 "
        "inputs and results were not "
        "overwritten."
    ),
    (
        "- Complete score-, sample-, "
        "patient-, pair-, and "
        "gene-overlap audit tables "
        "were saved."
    ),
    "",
    "Interpretive scope:",
    (
        "- Persistence after adjustment "
        "supports relationships beyond "
        "the three measured spot-level "
        "QC variables."
    ),
    (
        "- Attenuation or sign changes "
        "indicate QC sensitivity and "
        "do not by themselves establish "
        "biological absence."
    ),
    (
        "- Directly shared score genes "
        "can contribute mechanically "
        "to correlations; the overlap "
        "table identifies these pairs."
    ),
    (
        "- Both score families were "
        "derived from the same "
        "mixed-cell Visium spots, so "
        "associations are contextual "
        "rather than independent "
        "validation."
    ),
    (
        "- Patient-level inference "
        "remains limited to 11 patients "
        "and does not establish lineage, "
        "cell identity, or causality."
    ),
    "",
    (
        "Python version: "
        f"{platform.python_version()}"
    ),
    (
        "Scanpy version: "
        f"{package_version('scanpy')}"
    ),
    (
        "AnnData version: "
        f"{package_version('anndata')}"
    ),
    (
        "pandas version: "
        f"{package_version('pandas')}"
    ),
    (
        "NumPy version: "
        f"{package_version('numpy')}"
    ),
    (
        "SciPy version: "
        f"{package_version('scipy')}"
    ),
    (
        "matplotlib version: "
        f"{package_version('matplotlib')}"
    ),
    "",
    (
        "Score QC table: "
        f"{SCORE_QC_FILE.resolve()}"
    ),
    (
        "Sample association table: "
        f"{SAMPLE_ASSOCIATION_FILE.resolve()}"
    ),
    (
        "Patient association table: "
        f"{PATIENT_ASSOCIATION_FILE.resolve()}"
    ),
    (
        "QC-adjusted association table: "
        f"{ADJUSTED_ASSOCIATION_FILE.resolve()}"
    ),
    (
        "Gene-overlap table: "
        f"{GENE_OVERLAP_FILE.resolve()}"
    ),
    (
        "Sensitivity figure: "
        f"{SENSITIVITY_FIGURE.resolve()}"
    ),
]

VALIDATION_FILE.write_text(
    "\n".join(validation_lines)
    + "\n"
)

print(
    "GSE237183 developmental/"
    "metaprogram QC sensitivity "
    "audit completed successfully."
)

print(
    "Raw associations reproduced; "
    "maximum absolute rho difference: "
    f"{maximum_recalculation_difference:.3g}"
)

print(
    "QC-adjusted associations at "
    "FDR < 0.05: "
    f"{adjusted_significant_count}/"
    f"{EXPECTED_ASSOCIATIONS}"
)

print(
    "Median absolute adjusted-to-"
    "original rho ratio: "
    f"{median_retention:.3f}"
)

print(
    "Pairs sharing at least one "
    "score gene: "
    f"{overlap_pair_count}/"
    f"{EXPECTED_ASSOCIATIONS}"
)

print(
    "Validation report: "
    f"{VALIDATION_FILE.resolve()}"
)

print(
    "Sensitivity figure: "
    f"{SENSITIVITY_FIGURE.resolve()}"
)

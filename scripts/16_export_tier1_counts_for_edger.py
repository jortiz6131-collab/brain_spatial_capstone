#!/usr/bin/env python3
"""Export finalized Tier 1 CELLxGENE pseudobulk counts for edgeR.

The H5AD count matrix is stored as samples by genes. edgeR expects genes by
samples, so this script transposes the selected raw integer count matrix and
writes it in compressed Matrix Market format. Sample and gene tables preserve
the exact row/column ordering used in the exported matrix.

Inputs
------
data/processed/cellxgene_fine_pseudobulk_raw_counts.h5ad
results/tables/cellxgene_final_analysis_manifest.csv
results/tables/cellxgene_de_design_estimability_by_cell_type.csv

Outputs
-------
data/processed/edger_input/cellxgene_tier1_core_counts_genes_by_samples.mtx.gz
data/processed/edger_input/cellxgene_tier1_core_samples.csv
data/processed/edger_input/cellxgene_tier1_core_genes.csv
data/processed/edger_input/cellxgene_tier1_core_export_validation.txt
data/processed/edger_input/cellxgene_tier1_core_checksums.sha256
"""

from __future__ import annotations

import gzip
import hashlib
from pathlib import Path
import sys

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmwrite


PROJECT_ROOT = Path(__file__).resolve().parents[1]

H5AD_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "cellxgene_fine_pseudobulk_raw_counts.h5ad"
)

MANIFEST_PATH = (
    PROJECT_ROOT
    / "results"
    / "tables"
    / "cellxgene_final_analysis_manifest.csv"
)

AUDIT_PATH = (
    PROJECT_ROOT
    / "results"
    / "tables"
    / "cellxgene_de_design_estimability_by_cell_type.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "edger_input"
)

MATRIX_PATH = (
    OUTPUT_DIR
    / "cellxgene_tier1_core_counts_genes_by_samples.mtx.gz"
)

SAMPLE_PATH = (
    OUTPUT_DIR
    / "cellxgene_tier1_core_samples.csv"
)

GENE_PATH = (
    OUTPUT_DIR
    / "cellxgene_tier1_core_genes.csv"
)

VALIDATION_PATH = (
    OUTPUT_DIR
    / "cellxgene_tier1_core_export_validation.txt"
)

CHECKSUM_PATH = (
    OUTPUT_DIR
    / "cellxgene_tier1_core_checksums.sha256"
)

TIER1_LABEL = "Tier 1: Primary cell-type analysis"
MIN_DONORS_PER_CONTRAST_GROUP = 3


def require_columns(
    frame: pd.DataFrame,
    columns: list[str],
    label: str,
) -> None:
    """Stop if a required table field is absent."""
    missing = [
        column
        for column in columns
        if column not in frame.columns
    ]

    if missing:
        raise ValueError(
            f"{label} is missing required columns: {missing}"
        )


def sha256sum(
    path: Path,
    chunk_size: int = 1024 * 1024,
) -> str:
    """Calculate a SHA256 digest without loading a whole file."""
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)

    return digest.hexdigest()


def assign_analysis_scope(
    row: pd.Series,
) -> str:
    """Assign the evidence category established by the audit."""
    complete = bool(
        row["all_7_stages_present"]
    )

    replicated = (
        int(
            row[
                "minimum_samples_per_observed_stage"
            ]
        )
        >= MIN_DONORS_PER_CONTRAST_GROUP
    )

    if complete and replicated:
        return "primary_full_lifespan"

    if complete and not replicated:
        return (
            "exploratory_full_lifespan_sparse_stage"
        )

    if not complete and replicated:
        return "secondary_postnatal"

    return "exploratory_postnatal_sparse_stage"


def main() -> None:
    """Export the finalized Tier 1 count matrix."""
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    for path in [
        H5AD_PATH,
        MANIFEST_PATH,
        AUDIT_PATH,
    ]:
        if not path.exists():
            raise FileNotFoundError(
                f"Required input not found: {path}"
            )

    manifest = pd.read_csv(
        MANIFEST_PATH
    )

    require_columns(
        manifest,
        [
            "pseudobulk_id",
            "donor_id",
            "developmental_group",
            "sex",
            "analysis_lineage",
            "analysis_cell_type",
            "assays",
            "analysis_tier",
            "core_analysis_include",
            "total_raw_counts",
        ],
        "Final analysis manifest",
    )

    if manifest[
        "pseudobulk_id"
    ].duplicated().any():
        duplicates = manifest.loc[
            manifest[
                "pseudobulk_id"
            ].duplicated(),
            "pseudobulk_id",
        ].tolist()

        raise ValueError(
            "Duplicate pseudobulk IDs in manifest: "
            f"{duplicates[:10]}"
        )

    selected = manifest.loc[
        manifest[
            "core_analysis_include"
        ].eq(True)
        & manifest[
            "analysis_tier"
        ].eq(TIER1_LABEL)
    ].copy()

    if selected.empty:
        raise ValueError(
            "No finalized core Tier 1 samples "
            "were selected."
        )

    audit = pd.read_csv(
        AUDIT_PATH
    )

    require_columns(
        audit,
        [
            "analysis_cell_type",
            "all_7_stages_present",
            (
                "minimum_samples_per_"
                "observed_stage"
            ),
        ],
        "Developmental design audit",
    )

    if audit[
        "analysis_cell_type"
    ].duplicated().any():
        raise ValueError(
            "Design audit contains duplicate "
            "analysis cell types."
        )

    audit = audit.copy()

    audit[
        "de_analysis_scope"
    ] = audit.apply(
        assign_analysis_scope,
        axis=1,
    )

    audit_fields = [
        "analysis_cell_type",
        "all_7_stages_present",
        (
            "minimum_samples_per_"
            "observed_stage"
        ),
        "de_analysis_scope",
    ]

    selected = selected.merge(
        audit[audit_fields],
        on="analysis_cell_type",
        how="left",
        validate="many_to_one",
    )

    if selected[
        "de_analysis_scope"
    ].isna().any():
        missing = selected.loc[
            selected[
                "de_analysis_scope"
            ].isna(),
            "analysis_cell_type",
        ].unique()

        raise ValueError(
            "Missing audit classification for: "
            f"{missing.tolist()}"
        )

    stage_replication = (
        selected.groupby(
            [
                "analysis_cell_type",
                "developmental_group",
            ],
            observed=True,
        )["donor_id"]
        .nunique()
        .rename("stage_n_donors")
        .reset_index()
    )

    selected = selected.merge(
        stage_replication,
        on=[
            "analysis_cell_type",
            "developmental_group",
        ],
        how="left",
        validate="many_to_one",
    )

    selected[
        "pairwise_stage_eligible"
    ] = (
        selected["stage_n_donors"]
        >= MIN_DONORS_PER_CONTRAST_GROUP
    )

    selected[
        "omnibus_stage_test_include"
    ] = True

    adata = ad.read_h5ad(
        H5AD_PATH,
        backed="r",
    )

    h5ad_ids = pd.Index(
        adata.obs_names.astype(str),
        name="pseudobulk_id",
    )

    if h5ad_ids.has_duplicates:
        raise ValueError(
            "H5AD observation names are not unique."
        )

    selected_ids = set(
        selected[
            "pseudobulk_id"
        ].astype(str)
    )

    missing_in_h5ad = sorted(
        selected_ids.difference(
            set(h5ad_ids)
        )
    )

    if missing_in_h5ad:
        raise ValueError(
            "Selected pseudobulk IDs absent "
            "from H5AD: "
            f"{missing_in_h5ad[:10]}"
        )

    selected_mask = h5ad_ids.isin(
        selected_ids
    )

    selected_h5ad_ids = h5ad_ids[
        selected_mask
    ]

    row_indices = np.flatnonzero(
        selected_mask
    )

    selected = (
        selected.set_index(
            "pseudobulk_id",
            drop=False,
        )
        .loc[selected_h5ad_ids]
        .reset_index(drop=True)
    )

    if (
        selected[
            "pseudobulk_id"
        ].tolist()
        != selected_h5ad_ids.tolist()
    ):
        raise AssertionError(
            "Sample metadata order does not "
            "match H5AD row order."
        )

    counts = (
        adata[
            row_indices,
            :,
        ]
        .to_memory()
        .X
    )

    if not sparse.issparse(counts):
        counts = sparse.csr_matrix(
            counts
        )
    else:
        counts = counts.tocsr()

    expected_shape = (
        len(selected),
        adata.n_vars,
    )

    if counts.shape != expected_shape:
        raise AssertionError(
            "Unexpected selected matrix shape: "
            f"{counts.shape}; "
            f"expected {expected_shape}"
        )

    if (
        counts.data.size
        and np.min(counts.data) < 0
    ):
        raise ValueError(
            "Count matrix contains negative values."
        )

    if not np.issubdtype(
        counts.dtype,
        np.integer,
    ):
        if not np.allclose(
            counts.data,
            np.round(counts.data),
        ):
            raise ValueError(
                "Count matrix contains "
                "non-integer values."
            )

        counts = counts.astype(
            np.int64
        )
    else:
        counts = counts.astype(
            np.int64,
            copy=False,
        )

    matrix_total = int(
        counts.sum()
    )

    metadata_total = int(
        pd.to_numeric(
            selected["total_raw_counts"],
            errors="raise",
        ).sum()
    )

    if matrix_total != metadata_total:
        raise AssertionError(
            "Count conservation failed: "
            f"matrix={matrix_total}, "
            f"metadata={metadata_total}"
        )

    selected.insert(
        0,
        "matrix_column",
        np.arange(
            1,
            len(selected) + 1,
        ),
    )

    selected.to_csv(
        SAMPLE_PATH,
        index=False,
    )

    genes = adata.var.copy()

    genes.insert(
        0,
        "gene_id",
        adata.var_names.astype(str),
    )

    genes.insert(
        0,
        "matrix_row",
        np.arange(
            1,
            adata.n_vars + 1,
        ),
    )

    if genes[
        "gene_id"
    ].duplicated().any():
        raise ValueError(
            "H5AD gene identifiers are not unique."
        )

    genes.to_csv(
        GENE_PATH,
        index=False,
    )

    # edgeR expects genes by samples.
    genes_by_samples = (
        counts
        .transpose()
        .tocoo()
    )

    with gzip.open(
        MATRIX_PATH,
        "wb",
        compresslevel=6,
    ) as handle:
        mmwrite(
            handle,
            genes_by_samples,
            field="integer",
            symmetry="general",
        )

    if (
        not MATRIX_PATH.exists()
        or MATRIX_PATH.stat().st_size == 0
    ):
        raise IOError(
            "Compressed Matrix Market export "
            "was not created."
        )

    scope_counts = (
        selected[
            "de_analysis_scope"
        ]
        .value_counts()
        .sort_index()
    )

    eligible_stage_rows = int(
        selected[
            "pairwise_stage_eligible"
        ].sum()
    )

    validation_lines = [
        "CELLxGENE TIER 1 CORE EDGER EXPORT",
        "===================================",
        f"Source H5AD: {H5AD_PATH}",
        f"Source manifest: {MANIFEST_PATH}",
        "Matrix orientation: genes x samples",
        f"Genes: {counts.shape[1]:,}",
        f"Samples: {counts.shape[0]:,}",
        f"Nonzero entries: {counts.nnz:,}",
        (
            "Matrix total counts: "
            f"{matrix_total:,}"
        ),
        (
            "Metadata total counts: "
            f"{metadata_total:,}"
        ),
        (
            "Counts conserved exactly: "
            f"{matrix_total == metadata_total}"
        ),
        f"Integer count dtype: {counts.dtype}",
        (
            "Pairwise minimum donors per group: "
            f"{MIN_DONORS_PER_CONTRAST_GROUP}"
        ),
        (
            "Sample rows eligible for their "
            "stage in pairwise tests: "
            f"{eligible_stage_rows:,}"
        ),
        "",
        "Analysis-scope sample counts:",
    ]

    validation_lines.extend(
        f"- {scope}: {count:,}"
        for scope, count
        in scope_counts.items()
    )

    VALIDATION_PATH.write_text(
        "\n".join(validation_lines) + "\n",
        encoding="utf-8",
    )

    exported_paths = [
        MATRIX_PATH,
        SAMPLE_PATH,
        GENE_PATH,
        VALIDATION_PATH,
    ]

    checksums = [
        (
            sha256sum(path),
            path.name,
        )
        for path in exported_paths
    ]

    CHECKSUM_PATH.write_text(
        "".join(
            f"{digest}  {name}\n"
            for digest, name
            in checksums
        ),
        encoding="utf-8",
    )

    print(
        "edgeR input export completed "
        "successfully."
    )

    print(
        "Genes x samples: "
        f"{counts.shape[1]:,} "
        f"x {counts.shape[0]:,}"
    )

    print(
        f"Nonzero entries: {counts.nnz:,}"
    )

    print(
        "Total counts conserved: "
        f"{matrix_total:,}"
    )

    print(
        "Analysis-scope sample counts:"
    )

    for scope, count in (
        scope_counts.items()
    ):
        print(
            f"  {scope}: {count:,}"
        )

    print(
        f"Matrix: {MATRIX_PATH}"
    )

    print(
        f"Validation: {VALIDATION_PATH}"
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(
            f"ERROR: {error}",
            file=sys.stderr,
        )
        raise
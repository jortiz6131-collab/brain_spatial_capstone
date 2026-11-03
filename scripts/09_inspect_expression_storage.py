"""
Inspect expression storage in the CELLxGENE H5AD file.

The purpose is to determine whether raw integer RNA counts are stored
in adata.X, adata.raw.X, or an AnnData layer before constructing
donor-level pseudobulk expression matrices.
"""

from pathlib import Path

import anndata as ad
import numpy as np
from scipy import sparse


PROJECT_DIR = Path(__file__).resolve().parents[1]

H5AD_PATH = (
    PROJECT_DIR
    / "data/raw/cellxgene"
    / "1a38e762-2465-418f-b81c-6a4bce261c34.h5ad"
)

OUTPUT_PATH = (
    PROJECT_DIR
    / "data/metadata"
    / "cellxgene_expression_storage_validation.txt"
)


def inspect_matrix(matrix_name, matrix, n_obs, n_vars):
    """Inspect a small deterministic sample from an expression matrix."""

    number_sampled_cells = min(50, n_obs)

    row_indices = np.unique(
        np.linspace(
            0,
            n_obs - 1,
            num=number_sampled_cells,
            dtype=int,
        )
    )

    sampled_matrix = matrix[row_indices, :]

    if hasattr(sampled_matrix, "to_memory"):
        sampled_matrix = sampled_matrix.to_memory()

    if sparse.issparse(sampled_matrix):
        nonzero_values = sampled_matrix.data
        sampled_nonzero_count = sampled_matrix.nnz
        sampled_cell_totals = np.asarray(
            sampled_matrix.sum(axis=1)
        ).ravel()
        matrix_storage = type(sampled_matrix).__name__
    else:
        sampled_array = np.asarray(sampled_matrix)
        nonzero_values = sampled_array[
            sampled_array != 0
        ]
        sampled_nonzero_count = int(
            np.count_nonzero(sampled_array)
        )
        sampled_cell_totals = sampled_array.sum(axis=1)
        matrix_storage = type(sampled_array).__name__

    if nonzero_values.size == 0:
        minimum_nonzero = np.nan
        maximum_nonzero = np.nan
        all_finite = True
        all_nonnegative = True
        integer_like = False
        maximum_integer_difference = np.nan
        fractional_value_count = 0
    else:
        nonzero_values = np.asarray(
            nonzero_values,
            dtype=np.float64,
        )

        all_finite = bool(
            np.isfinite(nonzero_values).all()
        )

        all_nonnegative = bool(
            (nonzero_values >= 0).all()
        )

        integer_differences = np.abs(
            nonzero_values - np.round(nonzero_values)
        )

        maximum_integer_difference = float(
            integer_differences.max()
        )

        fractional_value_count = int(
            (integer_differences > 1e-8).sum()
        )

        integer_like = bool(
            fractional_value_count == 0
        )

        minimum_nonzero = float(
            nonzero_values.min()
        )

        maximum_nonzero = float(
            nonzero_values.max()
        )

    result = {
        "matrix_name": matrix_name,
        "matrix_object_type": type(matrix).__name__,
        "sample_storage_type": matrix_storage,
        "dtype": str(matrix.dtype),
        "shape": tuple(matrix.shape),
        "sampled_cells": len(row_indices),
        "sampled_nonzero_values": int(
            sampled_nonzero_count
        ),
        "minimum_nonzero_value": minimum_nonzero,
        "maximum_nonzero_value": maximum_nonzero,
        "all_values_finite": all_finite,
        "all_values_nonnegative": all_nonnegative,
        "integer_like_nonzero_values": integer_like,
        "fractional_value_count": fractional_value_count,
        "maximum_integer_difference": (
            maximum_integer_difference
        ),
        "minimum_sampled_cell_total": float(
            sampled_cell_totals.min()
        ),
        "median_sampled_cell_total": float(
            np.median(sampled_cell_totals)
        ),
        "maximum_sampled_cell_total": float(
            sampled_cell_totals.max()
        ),
    }

    return result


if not H5AD_PATH.exists():
    raise FileNotFoundError(
        f"H5AD file was not found:\n{H5AD_PATH}"
    )

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True,
)

print("Opening CELLxGENE H5AD in backed mode...")

adata = ad.read_h5ad(
    H5AD_PATH,
    backed="r",
)

print(f"Cells: {adata.n_obs:,}")
print(f"Genes: {adata.n_vars:,}")
print(f"Layers: {list(adata.layers.keys())}")
print(f"Raw object present: {adata.raw is not None}")
print()

matrix_results = []

print("Inspecting adata.X...")

matrix_results.append(
    inspect_matrix(
        matrix_name="adata.X",
        matrix=adata.X,
        n_obs=adata.n_obs,
        n_vars=adata.n_vars,
    )
)

for layer_name in adata.layers.keys():
    print(f"Inspecting layer: {layer_name}")

    matrix_results.append(
        inspect_matrix(
            matrix_name=f"adata.layers['{layer_name}']",
            matrix=adata.layers[layer_name],
            n_obs=adata.n_obs,
            n_vars=adata.n_vars,
        )
    )

if adata.raw is not None:
    print("Inspecting adata.raw.X...")

    matrix_results.append(
        inspect_matrix(
            matrix_name="adata.raw.X",
            matrix=adata.raw.X,
            n_obs=adata.raw.n_obs,
            n_vars=adata.raw.n_vars,
        )
    )


# Identify gene-identifier metadata.
var_columns = list(adata.var.columns)

gene_symbol_candidates = [
    "feature_name",
    "gene_symbol",
    "gene_name",
]

gene_symbol_column = next(
    (
        column
        for column in gene_symbol_candidates
        if column in adata.var.columns
    ),
    None,
)

example_gene_ids = (
    adata.var_names[:10]
    .astype(str)
    .tolist()
)

if gene_symbol_column is not None:
    example_gene_symbols = (
        adata.var[gene_symbol_column]
        .iloc[:10]
        .astype(str)
        .tolist()
    )
else:
    example_gene_symbols = []


# Determine which matrices appear compatible with raw-count aggregation.
raw_count_candidates = []

for result in matrix_results:
    if (
        result["all_values_finite"]
        and result["all_values_nonnegative"]
        and result["integer_like_nonzero_values"]
    ):
        raw_count_candidates.append(
            result["matrix_name"]
        )


validation_lines = [
    "CELLxGENE EXPRESSION STORAGE VALIDATION",
    "=======================================",
    "",
    f"H5AD path: {H5AD_PATH}",
    f"Cells: {adata.n_obs:,}",
    f"Genes: {adata.n_vars:,}",
    f"AnnData layers: {list(adata.layers.keys())}",
    f"Raw object present: {adata.raw is not None}",
    "",
    "FEATURE METADATA",
    f"Variable-index name: {adata.var_names.name}",
    f"Variable metadata columns: {var_columns}",
    f"Gene-symbol column detected: {gene_symbol_column}",
    f"Example gene identifiers: {example_gene_ids}",
    f"Example gene symbols: {example_gene_symbols}",
    "",
    "MATRIX INSPECTION RESULTS",
]

for result in matrix_results:
    validation_lines.extend(
        [
            "",
            f"Matrix: {result['matrix_name']}",
            (
                "Matrix object type: "
                f"{result['matrix_object_type']}"
            ),
            (
                "Sample storage type: "
                f"{result['sample_storage_type']}"
            ),
            f"Data type: {result['dtype']}",
            f"Shape: {result['shape']}",
            f"Sampled cells: {result['sampled_cells']}",
            (
                "Sampled nonzero values: "
                f"{result['sampled_nonzero_values']:,}"
            ),
            (
                "Minimum nonzero value: "
                f"{result['minimum_nonzero_value']}"
            ),
            (
                "Maximum nonzero value: "
                f"{result['maximum_nonzero_value']}"
            ),
            (
                "All values finite: "
                f"{result['all_values_finite']}"
            ),
            (
                "All values nonnegative: "
                f"{result['all_values_nonnegative']}"
            ),
            (
                "Integer-like nonzero values: "
                f"{result['integer_like_nonzero_values']}"
            ),
            (
                "Fractional sampled values: "
                f"{result['fractional_value_count']:,}"
            ),
            (
                "Maximum distance from integer: "
                f"{result['maximum_integer_difference']}"
            ),
            (
                "Minimum sampled cell total: "
                f"{result['minimum_sampled_cell_total']}"
            ),
            (
                "Median sampled cell total: "
                f"{result['median_sampled_cell_total']}"
            ),
            (
                "Maximum sampled cell total: "
                f"{result['maximum_sampled_cell_total']}"
            ),
        ]
    )

validation_lines.extend(
    [
        "",
        "RAW-COUNT CANDIDATE MATRICES",
        (
            str(raw_count_candidates)
            if raw_count_candidates
            else "No integer-like candidate matrix detected."
        ),
        "",
        "INTERPRETATION RULE",
        (
            "A raw-count candidate must contain finite, "
            "nonnegative, integer-like expression values."
        ),
        (
            "The final source matrix must be confirmed before "
            "pseudobulk aggregation."
        ),
    ]
)

OUTPUT_PATH.write_text(
    "\n".join(validation_lines) + "\n",
    encoding="utf-8",
)

adata.file.close()

print()
print("Expression-storage inspection completed.")
print(f"Raw-count candidates: {raw_count_candidates}")
print()
print("Validation report:")
print(OUTPUT_PATH)
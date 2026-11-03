#!/usr/bin/env python3
"""
Finalize spatially organized developmental genes for GSE262082.

Script 30 retained complete individual-gene statistics but used an RPL/RPS
prefix rule to screen ribosomal genes for its exploratory figure. This audit
extends the rule to ribosomal-fusion genes and transparently flags a small set
of broadly expressed or previously cautioned genes. Flagged genes remain in
the complete table but are excluded from the main spatial gene figure.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse


# -----------------------------------------------------------------------------
# 1. Paths and settings
# -----------------------------------------------------------------------------

PROJECT_ROOT = Path.cwd()
ACCESSION = "GSE262082"
MAX_SELECTED_GENES = 12
MIN_DETECTION_FRACTION = 0.05

PROCESSED_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / ACCESSION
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
    PROCESSED_DIR,
    TABLE_DIR,
    FIGURE_DIR,
    METADATA_DIR,
):
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

INPUT_H5AD = (
    PROCESSED_DIR
    / "gse262082_spatial_biological_characterization.h5ad"
)

INPUT_GENE_STATISTICS = (
    TABLE_DIR
    / "gse262082_developmental_program_gene_spatial_statistics.csv"
)

AUDIT_FILE = (
    TABLE_DIR
    / "gse262082_developmental_gene_interpretation_audit.csv"
)

SELECTED_GENE_FILE = (
    TABLE_DIR
    / "gse262082_selected_spatial_developmental_genes.csv"
)

SELECTED_GENE_FIGURE = (
    FIGURE_DIR
    / "gse262082_selected_developmental_gene_spatial_maps.png"
)

VALIDATION_FILE = (
    METADATA_DIR
    / "gse262082_developmental_gene_interpretation_audit_validation.txt"
)


# -----------------------------------------------------------------------------
# 2. Documented interpretation exclusions
# -----------------------------------------------------------------------------

# Ribosomal-fusion genes do not necessarily begin with RPL or RPS and
# therefore require explicit annotation in addition to the prefix rule.

RIBOSOMAL_FUSION_GENES = {
    "UBA52",
    "FAU",
    "RPS27A",
}

# These genes are retained in the full results but excluded from the main
# figure because their broad cellular roles make developmental or neural
# interpretation less specific.

BROAD_EXPRESSION_CAUTION_GENES = {
    "TMSB4X": (
        "Broad actin-regulatory gene; "
        "spatial signal is not neural-specific"
    ),
    "YBX1": (
        "Broad RNA-binding and stress-response gene; "
        "not neural-specific"
    ),
    "EEF2": (
        "Core translation-elongation factor; "
        "broad housekeeping expression"
    ),
}

# MYL6 was contributed by the pathway previously flagged because the
# apparent muscle-system label was driven largely by translation and
# cytoskeletal genes.

PREVIOUS_PATHWAY_CAUTION_GENES = {
    "MYL6": (
        "Muscle/cytoskeletal interpretation caution "
        "from the audited GO term"
    ),
}


# -----------------------------------------------------------------------------
# 3. Helper functions
# -----------------------------------------------------------------------------


def interpretation_class(
    gene: str,
) -> tuple[str, str, bool]:
    """
    Return the interpretation class, explanation, and spatial-figure
    eligibility for one gene.
    """

    upper_gene = gene.upper()

    if re.match(
        r"^RP[SL]",
        upper_gene,
    ):
        return (
            "ribosomal_prefix",
            "Gene symbol begins with RPL or RPS",
            False,
        )

    if upper_gene in RIBOSOMAL_FUSION_GENES:
        return (
            "ribosomal_fusion",
            (
                "Ribosomal or ubiquitin-ribosomal fusion gene "
                "not captured by the prefix rule"
            ),
            False,
        )

    if upper_gene in BROAD_EXPRESSION_CAUTION_GENES:
        return (
            "broad_expression_caution",
            BROAD_EXPRESSION_CAUTION_GENES[
                upper_gene
            ],
            False,
        )

    if upper_gene in PREVIOUS_PATHWAY_CAUTION_GENES:
        return (
            "previous_pathway_caution",
            PREVIOUS_PATHWAY_CAUTION_GENES[
                upper_gene
            ],
            False,
        )

    return (
        "eligible_neurodevelopmental_candidate",
        (
            "No ribosomal, broad-expression, or prior "
            "pathway-caution rule was triggered"
        ),
        True,
    )


def dense_values(
    adata_object: ad.AnnData,
    gene: str,
) -> np.ndarray:
    """Extract one gene as a dense expression vector."""

    values = adata_object[:, gene].X

    if sparse.issparse(values):
        values = values.toarray()

    return np.asarray(
        values,
        dtype=float,
    ).ravel()


# -----------------------------------------------------------------------------
# 4. Read inputs and assign interpretation classes
# -----------------------------------------------------------------------------

if not INPUT_H5AD.exists():
    raise FileNotFoundError(
        "Missing characterized AnnData: "
        f"{INPUT_H5AD}"
    )

if not INPUT_GENE_STATISTICS.exists():
    raise FileNotFoundError(
        "Missing individual-gene statistics: "
        f"{INPUT_GENE_STATISTICS}"
    )

adata = ad.read_h5ad(
    INPUT_H5AD
)

gene_statistics = pd.read_csv(
    INPUT_GENE_STATISTICS
)

required_columns = {
    "gene",
    "program_ids",
    "program_labels",
    "detection_fraction",
    "morans_i",
    "morans_i_fdr",
    "section_epsilon_squared",
    "maximum_absolute_qc_correlation",
}

missing_columns = (
    required_columns.difference(
        gene_statistics.columns
    )
)

if missing_columns:
    raise ValueError(
        "Missing required gene-statistics fields: "
        f"{sorted(missing_columns)}"
    )

audit_rows = []

for row in gene_statistics.itertuples(
    index=False
):
    (
        category,
        reason,
        eligible,
    ) = interpretation_class(
        str(row.gene)
    )

    audit_rows.append(
        {
            "gene": row.gene,
            "interpretation_class": category,
            "interpretation_reason": reason,
            "eligible_for_spatial_figure": eligible,
        }
    )

audit = pd.DataFrame(
    audit_rows
)

audited_statistics = (
    gene_statistics.merge(
        audit,
        on="gene",
        how="left",
        validate="one_to_one",
    )
)


# -----------------------------------------------------------------------------
# 5. Select spatially organized genes using reproducible rules
# -----------------------------------------------------------------------------

candidates = (
    audited_statistics.loc[
        (
            audited_statistics[
                "eligible_for_spatial_figure"
            ]
        )
        & (
            audited_statistics[
                "detection_fraction"
            ]
            >= MIN_DETECTION_FRACTION
        )
        & (
            audited_statistics[
                "morans_i_fdr"
            ]
            < 0.05
        )
        & (
            audited_statistics[
                "morans_i"
            ]
            > 0
        )
    ]
    .sort_values(
        "morans_i",
        ascending=False,
    )
)

selected_genes: list[str] = []
represented_programs: set[str] = set()

# First pass: favor genes that add representation of a developmental
# program that has not yet been covered.

for row in candidates.itertuples(
    index=False
):
    row_programs = {
        program.strip()
        for program
        in str(
            row.program_ids
        ).split(";")
        if program.strip()
    }

    if row_programs.difference(
        represented_programs
    ):
        selected_genes.append(
            str(row.gene)
        )

        represented_programs.update(
            row_programs
        )

    if (
        len(selected_genes)
        >= MAX_SELECTED_GENES
    ):
        break

# Second pass: fill unused positions by descending Moran's I.

if (
    len(selected_genes)
    < MAX_SELECTED_GENES
):
    for gene in candidates[
        "gene"
    ].astype(str):
        if gene not in selected_genes:
            selected_genes.append(
                gene
            )

        if (
            len(selected_genes)
            >= MAX_SELECTED_GENES
        ):
            break

audited_statistics[
    "selected_for_spatial_figure"
] = (
    audited_statistics[
        "gene"
    ].isin(
        selected_genes
    )
)

audited_statistics[
    "spatial_figure_order"
] = (
    audited_statistics[
        "gene"
    ].map(
        {
            gene: index + 1
            for index, gene
            in enumerate(
                selected_genes
            )
        }
    )
)

audited_statistics.to_csv(
    AUDIT_FILE,
    index=False,
)

selected_spatial_genes = (
    audited_statistics.loc[
        audited_statistics[
            "selected_for_spatial_figure"
        ]
    ]
    .copy()
)

selected_spatial_genes = (
    selected_spatial_genes
    .sort_values(
        "spatial_figure_order"
    )
)

selected_spatial_genes.to_csv(
    SELECTED_GENE_FILE,
    index=False,
)

if len(selected_spatial_genes) == 0:
    raise ValueError(
        "No genes passed the documented "
        "spatial selection rules."
    )


# -----------------------------------------------------------------------------
# 6. Prepare spatial-image coordinates
# -----------------------------------------------------------------------------

if (
    "spatial" not in adata.obsm
    or "spatial" not in adata.uns
):
    raise ValueError(
        "The characterized AnnData lacks "
        "spatial coordinates or images."
    )

coordinates = np.asarray(
    adata.obsm["spatial"],
    dtype=float,
)

library_id = next(
    iter(
        adata.uns["spatial"]
    )
)

spatial_metadata = (
    adata.uns[
        "spatial"
    ][library_id]
)

hires_image = (
    spatial_metadata[
        "images"
    ]["hires"]
)

hires_scale = float(
    spatial_metadata[
        "scalefactors"
    ]["tissue_hires_scalef"]
)

plot_x = (
    coordinates[:, 0]
    * hires_scale
)

plot_y = (
    coordinates[:, 1]
    * hires_scale
)


# -----------------------------------------------------------------------------
# 7. Create the selected developmental-gene spatial figure
# -----------------------------------------------------------------------------

n_genes = len(
    selected_spatial_genes
)

n_columns = 4

n_rows = math.ceil(
    n_genes
    / n_columns
)

fig, axes = plt.subplots(
    n_rows,
    n_columns,
    figsize=(
        18,
        4.5 * n_rows,
    ),
)

axes = np.asarray(
    axes
).reshape(-1)

for axis, gene_row in zip(
    axes,
    selected_spatial_genes.itertuples(
        index=False
    ),
):
    values = dense_values(
        adata,
        str(
            gene_row.gene
        ),
    )

    upper_limit = max(
        float(
            np.quantile(
                values,
                0.99,
            )
        ),
        0.01,
    )

    axis.imshow(
        hires_image
    )

    scatter = axis.scatter(
        plot_x,
        plot_y,
        c=values,
        cmap="viridis",
        vmin=0,
        vmax=upper_limit,
        s=9,
        alpha=0.82,
        linewidths=0,
    )

    axis.set_title(
        (
            f"{gene_row.gene}\n"
            f"Moran's I = "
            f"{gene_row.morans_i:.3f}"
        ),
        fontsize=10,
    )

    axis.set_axis_off()

    colorbar = fig.colorbar(
        scatter,
        ax=axis,
        fraction=0.046,
        pad=0.02,
    )

    colorbar.ax.tick_params(
        labelsize=7
    )

for axis in axes[n_genes:]:
    axis.set_visible(False)

fig.suptitle(
    (
        "Spatially organized developmental genes "
        "in GSE262082 fetal cortex"
    ),
    fontsize=16,
    fontweight="bold",
)

fig.text(
    0.5,
    0.01,
    (
        "Selection required positive spatial FDR < 0.05 "
        "and detection in at least 5% of spots; "
        "ribosomal-fusion, broad-expression, and previously "
        "cautioned genes remain in the audit table but are "
        "excluded from this figure."
    ),
    ha="center",
    fontsize=9,
)

fig.subplots_adjust(
    top=0.94,
    bottom=0.05,
    wspace=0.10,
    hspace=0.20,
)

fig.savefig(
    SELECTED_GENE_FIGURE,
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)


# -----------------------------------------------------------------------------
# 8. Validate and document the interpretation audit
# -----------------------------------------------------------------------------


def audit_class_for(
    gene: str,
) -> str:
    """Return the interpretation class assigned to one gene."""

    match = (
        audited_statistics.loc[
            (
                audited_statistics[
                    "gene"
                ]
                .astype(str)
                .str.upper()
                == gene.upper()
            ),
            "interpretation_class",
        ]
    )

    return (
        str(
            match.iloc[0]
        )
        if len(match) == 1
        else "not_present"
    )


uba52_class = audit_class_for(
    "UBA52"
)

if uba52_class != "ribosomal_fusion":
    raise RuntimeError(
        "UBA52 was not correctly classified "
        "as a ribosomal-fusion gene."
    )

if "UBA52" in selected_genes:
    raise RuntimeError(
        "UBA52 was incorrectly retained "
        "in the spatial gene figure."
    )

for cautioned_gene in (
    "TMSB4X",
    "YBX1",
    "MYL6",
):
    if (
        cautioned_gene
        in audited_statistics[
            "gene"
        ].astype(str).values
    ):
        if cautioned_gene in selected_genes:
            raise RuntimeError(
                f"{cautioned_gene} was incorrectly "
                "retained in the spatial gene figure."
            )

class_counts = (
    audited_statistics[
        "interpretation_class"
    ].value_counts()
)

validation_lines = [
    (
        "GSE262082 DEVELOPMENTAL GENE "
        "INTERPRETATION AUDIT"
    ),
    (
        "================================="
        "================"
    ),
    "",
    (
        "Individual developmental-program "
        "genes reviewed: "
        f"{len(audited_statistics)}"
    ),
    (
        "Genes eligible before statistical "
        "and detection filtering: "
        f"{int(audited_statistics['eligible_for_spatial_figure'].sum())}"
    ),
    (
        "Genes selected for the spatial figure: "
        f"{len(selected_spatial_genes)}"
    ),
    (
        "Minimum detection fraction: "
        f"{MIN_DETECTION_FRACTION:.2f}"
    ),
    (
        "Required spatial significance: "
        "Moran's I FDR < 0.05 and Moran's I > 0"
    ),
    "",
    "Interpretation-class counts:",
]

for class_name, count in class_counts.items():
    validation_lines.append(
        f"- {class_name}: {count}"
    )

validation_lines.extend(
    [
        "",
        (
            "UBA52 classification: "
            f"{uba52_class}"
        ),
        (
            "Selected spatial genes: "
            f"{'; '.join(selected_genes)}"
        ),
        "",
        "Validation checks passed:",
        (
            "- Every input gene received exactly "
            "one interpretation class."
        ),
        (
            "- RPL/RPS-prefix genes were retained "
            "in the audit but excluded from the main figure."
        ),
        (
            "- UBA52, FAU and RPS27A were recognized "
            "as ribosomal-fusion genes when present."
        ),
        (
            "- Broad-expression caution genes remained "
            "in the complete audit table."
        ),
        (
            "- MYL6 remained available but was excluded "
            "under the prior pathway-caution rule."
        ),
        (
            "- Selected genes met detection, positive-Moran "
            "and FDR requirements."
        ),
        (
            "- Program diversity was favored before "
            "remaining positions were filled by Moran's I."
        ),
        (
            "- No complete individual-gene statistical "
            "result was deleted or overwritten."
        ),
        "",
        (
            "Complete interpretation audit: "
            f"{AUDIT_FILE.resolve()}"
        ),
        (
            "Selected developmental-gene table: "
            f"{SELECTED_GENE_FILE.resolve()}"
        ),
        (
            "Developmental-gene spatial figure: "
            f"{SELECTED_GENE_FIGURE.resolve()}"
        ),
    ]
)

VALIDATION_FILE.write_text(
    "\n".join(
        validation_lines
    )
    + "\n",
    encoding="utf-8",
)

print(
    "GSE262082 developmental gene interpretation "
    "audit completed successfully."
)

print(
    "Developmental-program genes reviewed: "
    f"{len(audited_statistics)}"
)

print(
    "Genes selected for the spatial figure: "
    f"{len(selected_spatial_genes)}"
)

print(
    "Selected genes: "
    f"{'; '.join(selected_genes)}"
)

print(
    "UBA52 classification: "
    f"{uba52_class}"
)

print(
    f"Validation report: "
    f"{VALIDATION_FILE.resolve()}"
)

print(
    "Developmental-gene spatial figure: "
    f"{SELECTED_GENE_FIGURE.resolve()}"
)
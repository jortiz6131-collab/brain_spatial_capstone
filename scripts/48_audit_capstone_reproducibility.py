#!/usr/bin/env python3
"""Audit capstone reproducibility without rerunning biological analyses.

This script:
1. Syntax-checks every Python and R analysis script.
2. Verifies critical reports, tables, figures, and documentation.
3. Checks readability of saved tables, figures, reports, and AnnData files.
4. Creates SHA-256 checksums for reproducibility-critical artifacts.
5. Captures package and conda-environment information.
6. Summarizes Git tracking status without changing the repository.

Raw archives and large processed AnnData objects are inventoried but are not
hashed, copied, modified, or loaded into memory.
"""

from __future__ import annotations

import csv
import hashlib
import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

try:
    import h5py
except ImportError:
    h5py = None

try:
    import pandas as pd
except ImportError:
    pd = None

try:
    from PIL import Image
except ImportError:
    Image = None


# -----------------------------------------------------------------------------
# Project paths
# -----------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SCRIPTS_DIR = PROJECT_ROOT / "scripts"
DOCS_DIR = PROJECT_ROOT / "docs"
METADATA_DIR = PROJECT_ROOT / "data" / "metadata"
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TABLES_DIR = PROJECT_ROOT / "results" / "tables"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
ENVIRONMENTS_DIR = PROJECT_ROOT / "environments"

MANIFEST_PATH = (
    TABLES_DIR
    / "capstone_reproducibility_manifest.csv"
)

REQUIRED_PATH = (
    TABLES_DIR
    / "capstone_required_deliverables_audit.csv"
)

SCRIPT_AUDIT_PATH = (
    TABLES_DIR
    / "capstone_script_syntax_audit.csv"
)

H5AD_AUDIT_PATH = (
    TABLES_DIR
    / "capstone_h5ad_structure_audit.csv"
)

ENVIRONMENT_PATH = (
    TABLES_DIR
    / "capstone_environment_versions.csv"
)

CHECKSUM_PATH = (
    METADATA_DIR
    / "capstone_reproducibility_checksums.sha256"
)

AUDIT_REPORT_PATH = (
    METADATA_DIR
    / "capstone_reproducibility_audit.txt"
)

AUDIT_SUMMARY_PATH = (
    DOCS_DIR
    / "reproducibility_audit_summary.md"
)

CONDA_HISTORY_PATH = (
    ENVIRONMENTS_DIR
    / "brain_spatial_core_from_history.yml"
)

PIP_FREEZE_PATH = (
    ENVIRONMENTS_DIR
    / "brain_spatial_core_pip_freeze.txt"
)

GENERATED_PATHS = {
    MANIFEST_PATH.resolve(),
    REQUIRED_PATH.resolve(),
    SCRIPT_AUDIT_PATH.resolve(),
    H5AD_AUDIT_PATH.resolve(),
    ENVIRONMENT_PATH.resolve(),
    CHECKSUM_PATH.resolve(),
    AUDIT_REPORT_PATH.resolve(),
    AUDIT_SUMMARY_PATH.resolve(),
    CONDA_HISTORY_PATH.resolve(),
    PIP_FREEZE_PATH.resolve(),
}


# -----------------------------------------------------------------------------
# Critical deliverables
# -----------------------------------------------------------------------------

REQUIRED_FILES = [
    # Living documentation
    (
        "documentation",
        "docs/report_ready_interpretations.md",
    ),
    (
        "documentation",
        "docs/analysis_decisions_log.md",
    ),
    (
        "documentation",
        "documentation/PROJECT_LOG.md",
    ),

    # Final CELLxGENE program resource
    (
        "cellxgene_table",
        "results/tables/"
        "cellxgene_developmental_report_pathways_annotated.csv",
    ),
    (
        "cellxgene_validation",
        "data/metadata/"
        "cellxgene_developmental_enrichment_validation.txt",
    ),
    (
        "cellxgene_validation",
        "data/metadata/"
        "cellxgene_final_analysis_scope_validation.txt",
    ),

    # Fetal cortex GSE262082
    (
        "gse262082_table",
        "results/tables/"
        "gse262082_developmental_program_scores.csv",
    ),
    (
        "gse262082_table",
        "results/tables/"
        "gse262082_developmental_program_spatial_statistics.csv",
    ),
    (
        "gse262082_validation",
        "data/metadata/"
        "gse262082_preparation_validation.txt",
    ),
    (
        "gse262082_validation",
        "data/metadata/"
        "gse262082_filter_normalization_validation.txt",
    ),
    (
        "gse262082_validation",
        "data/metadata/"
        "gse262082_dimensionality_reduction_validation.txt",
    ),
    (
        "gse262082_validation",
        "data/metadata/"
        "gse262082_developmental_program_mapping_validation.txt",
    ),
    (
        "gse262082_figure",
        "results/figures/"
        "gse262082_developmental_program_spatial_summary.png",
    ),

    # Glioma GSE237183
    (
        "gse237183_table",
        "results/tables/"
        "gse237183_developmental_program_gene_coverage.csv",
    ),
    (
        "gse237183_table",
        "results/tables/"
        "gse237183_developmental_program_patient_group_statistics.csv",
    ),
    (
        "gse237183_table",
        "results/tables/"
        "gse237183_developmental_program_qc_sensitivity.csv",
    ),
    (
        "gse237183_validation",
        "data/metadata/"
        "gse237183_preparation_validation.txt",
    ),
    (
        "gse237183_validation",
        "data/metadata/"
        "gse237183_filter_normalization_validation.txt",
    ),
    (
        "gse237183_validation",
        "data/metadata/"
        "gse237183_embedding_validation.txt",
    ),
    (
        "gse237183_validation",
        "data/metadata/"
        "gse237183_developmental_program_validation.txt",
    ),
    (
        "gse237183_validation",
        "data/metadata/"
        "gse237183_developmental_program_qc_sensitivity_validation.txt",
    ),
    (
        "gse237183_figure",
        "results/figures/"
        "gse237183_developmental_program_patient_comparison.png",
    ),
    (
        "gse237183_figure",
        "results/figures/"
        "gse237183_developmental_program_spatial_summary.png",
    ),
    (
        "gse237183_figure",
        "results/figures/"
        "gse237183_developmental_program_qc_sensitivity.png",
    ),

    # Alzheimer GSE220442
    (
        "gse220442_table",
        "results/tables/"
        "gse220442_developmental_program_gene_coverage.csv",
    ),
    (
        "gse220442_table",
        "results/tables/"
        "gse220442_developmental_program_patient_statistics.csv",
    ),
    (
        "gse220442_table",
        "results/tables/"
        "gse220442_developmental_program_pooled_spatial_statistics.csv",
    ),
    (
        "gse220442_validation",
        "data/metadata/"
        "gse220442_preparation_validation.txt",
    ),
    (
        "gse220442_validation",
        "data/metadata/"
        "gse220442_qc_threshold_validation.txt",
    ),
    (
        "gse220442_validation",
        "data/metadata/"
        "gse220442_filter_normalize_validation.txt",
    ),
    (
        "gse220442_validation",
        "data/metadata/"
        "gse220442_dimensionality_validation.txt",
    ),
    (
        "gse220442_validation",
        "data/metadata/"
        "gse220442_developmental_program_validation.txt",
    ),
    (
        "gse220442_validation",
        "data/metadata/"
        "gse220442_developmental_program_spatial_validation.txt",
    ),
    (
        "gse220442_figure",
        "results/figures/"
        "gse220442_compartment_qc_normalization_summary.png",
    ),
    (
        "gse220442_figure",
        "results/figures/"
        "gse220442_raw_harmony_embedding_comparison.png",
    ),
    (
        "gse220442_figure",
        "results/figures/"
        "gse220442_developmental_program_disease_summary.png",
    ),
    (
        "gse220442_figure",
        "results/figures/"
        "gse220442_developmental_program_spatial_statistics.png",
    ),

    # Cross-dataset synthesis
    (
        "cross_dataset_table",
        "results/tables/"
        "glioma_alzheimer_developmental_program_"
        "cross_dataset_summary.csv",
    ),
    (
        "cross_dataset_table",
        "results/tables/"
        "glioma_alzheimer_developmental_program_"
        "cross_dataset_metrics.csv",
    ),
    (
        "cross_dataset_validation",
        "data/metadata/"
        "glioma_alzheimer_developmental_program_"
        "comparison_validation.txt",
    ),
    (
        "cross_dataset_figure",
        "results/figures/"
        "glioma_alzheimer_developmental_program_"
        "comparison.png",
    ),
]


# -----------------------------------------------------------------------------
# Utility functions
# -----------------------------------------------------------------------------

def relative(path):
    """Return a stable project-relative POSIX path."""

    try:
        return (
            path.resolve()
            .relative_to(PROJECT_ROOT.resolve())
            .as_posix()
        )
    except ValueError:
        return str(path.resolve())


def human_size(size_bytes):
    """Format bytes using binary units."""

    value = float(size_bytes)

    for unit in [
        "B",
        "KiB",
        "MiB",
        "GiB",
        "TiB",
    ]:
        if value < 1024 or unit == "TiB":
            return f"{value:.1f} {unit}"

        value /= 1024

    return f"{value:.1f} TiB"


def sha256_file(path, chunk_size=1024 * 1024):
    """Calculate SHA-256 without loading the file into memory."""

    digest = hashlib.sha256()

    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)

            if not chunk:
                break

            digest.update(chunk)

    return digest.hexdigest()


def write_csv(path, rows, fieldnames):
    """Write a deterministic CSV file."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)


def run_command(command, cwd=PROJECT_ROOT):
    """Run a read-only command and capture its output."""

    return subprocess.run(
        command,
        cwd=cwd,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )


def text_readable(path):
    """Check that a text file contains readable content."""

    try:
        text = path.read_text(
            encoding="utf-8",
            errors="replace",
        )

        if not text.strip():
            return False, "empty text file"

        return (
            True,
            f"{len(text.splitlines()):,} lines",
        )

    except OSError as error:
        return False, str(error)


def table_readable(path):
    """Read a table header and five rows."""

    if pd is None:
        return (
            True,
            "pandas unavailable; nonempty file only",
        )

    try:
        if path.name.endswith(
            (
                ".tsv",
                ".tsv.gz",
            )
        ):
            separator = "\t"
        else:
            separator = ","

        sample = pd.read_csv(
            path,
            sep=separator,
            nrows=5,
            low_memory=False,
        )

        return (
            True,
            f"{len(sample.columns)} columns; "
            f"sampled {len(sample)} rows",
        )

    except Exception as error:
        return (
            False,
            f"table read error: {error}",
        )


def png_readable(path):
    """Validate a PNG using Pillow when available."""

    if Image is None:
        with path.open("rb") as handle:
            valid = (
                handle.read(8)
                == b"\x89PNG\r\n\x1a\n"
            )

        return valid, "PNG signature checked"

    try:
        with Image.open(path) as image:
            width, height = image.size
            image.verify()

        return (
            True,
            f"{width} x {height} pixels",
        )

    except Exception as error:
        return (
            False,
            f"image verification error: {error}",
        )


def pdf_readable(path):
    """Check the PDF signature."""

    try:
        with path.open("rb") as handle:
            valid = handle.read(5) == b"%PDF-"

        return valid, "PDF signature checked"

    except OSError as error:
        return False, str(error)


def generic_readability(path):
    """Dispatch a lightweight check by file extension."""

    lower_name = path.name.lower()

    if lower_name.endswith(
        (
            ".csv",
            ".csv.gz",
            ".tsv",
            ".tsv.gz",
        )
    ):
        return table_readable(path)

    if lower_name.endswith(
        (
            ".txt",
            ".md",
            ".py",
            ".r",
            ".yml",
            ".yaml",
        )
    ):
        return text_readable(path)

    if lower_name.endswith(".png"):
        return png_readable(path)

    if lower_name.endswith(".pdf"):
        return pdf_readable(path)

    return True, "nonempty binary file"


# -----------------------------------------------------------------------------
# Create output directories and capture the environment
# -----------------------------------------------------------------------------

for directory in [
    TABLES_DIR,
    METADATA_DIR,
    DOCS_DIR,
    ENVIRONMENTS_DIR,
]:
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

environment_warnings = []

pip_result = run_command(
    [
        sys.executable,
        "-m",
        "pip",
        "freeze",
    ]
)

if (
    pip_result.returncode == 0
    and pip_result.stdout.strip()
):
    PIP_FREEZE_PATH.write_text(
        pip_result.stdout,
        encoding="utf-8",
    )
else:
    environment_warnings.append(
        "Could not capture pip freeze output."
    )

conda_executable = shutil.which("conda")

if conda_executable:
    conda_result = run_command(
        [
            conda_executable,
            "env",
            "export",
            "--from-history",
        ]
    )

    if (
        conda_result.returncode == 0
        and conda_result.stdout.strip()
    ):
        CONDA_HISTORY_PATH.write_text(
            conda_result.stdout,
            encoding="utf-8",
        )
    else:
        environment_warnings.append(
            "Conda was found, but environment export failed."
        )

else:
    environment_warnings.append(
        "Conda executable was not found on PATH."
    )

environment_rows = []

for distribution in metadata.distributions():
    name = (
        distribution.metadata.get("Name")
        or "unknown"
    )

    environment_rows.append(
        {
            "package": name,
            "version": distribution.version,
        }
    )

environment_rows = sorted(
    {
        row["package"].casefold(): row
        for row in environment_rows
    }.values(),
    key=lambda row: row["package"].casefold(),
)

write_csv(
    ENVIRONMENT_PATH,
    environment_rows,
    [
        "package",
        "version",
    ],
)


# -----------------------------------------------------------------------------
# Syntax-check Python and R scripts
# -----------------------------------------------------------------------------

script_rows = []
script_failures = []
script_warnings = []

python_scripts = sorted(
    SCRIPTS_DIR.glob("*.py")
)

r_scripts = sorted(
    SCRIPTS_DIR.glob("*.R")
)

for script in python_scripts:
    try:
        source = script.read_text(
            encoding="utf-8"
        )

        compile(
            source,
            str(script),
            "exec",
        )

        status = "PASS"
        detail = "Python syntax valid"

    except Exception as error:
        status = "FAIL"

        detail = (
            f"{type(error).__name__}: {error}"
        )

        script_failures.append(
            f"{relative(script)}: {detail}"
        )

    script_rows.append(
        {
            "script": relative(script),
            "language": "Python",
            "status": status,
            "detail": detail,
        }
    )

rscript_executable = shutil.which(
    "Rscript"
)

for script in r_scripts:
    if rscript_executable is None:
        status = "WARN"

        detail = (
            "Rscript unavailable; syntax not parsed"
        )

        script_warnings.append(
            f"{relative(script)} was not parsed "
            "because Rscript is unavailable."
        )

    else:
        expression = (
            f"parse(file={str(script)!r})"
        )

        result = run_command(
            [
                rscript_executable,
                "--vanilla",
                "-e",
                expression,
            ]
        )

        if result.returncode == 0:
            status = "PASS"
            detail = "R syntax valid"

        else:
            status = "FAIL"

            detail = (
                result.stderr
                or result.stdout
            )

            detail = (
                detail.strip()
                .replace("\n", " ")[-500:]
            )

            script_failures.append(
                f"{relative(script)}: {detail}"
            )

    script_rows.append(
        {
            "script": relative(script),
            "language": "R",
            "status": status,
            "detail": detail,
        }
    )

write_csv(
    SCRIPT_AUDIT_PATH,
    script_rows,
    [
        "script",
        "language",
        "status",
        "detail",
    ],
)


# -----------------------------------------------------------------------------
# Verify required deliverables
# -----------------------------------------------------------------------------

required_rows = []
required_failures = []

for category, relative_path in REQUIRED_FILES:
    path = PROJECT_ROOT / relative_path

    exists = path.is_file()

    size_bytes = (
        path.stat().st_size
        if exists
        else 0
    )

    nonempty = (
        exists
        and size_bytes > 0
    )

    if nonempty:
        readable, detail = generic_readability(
            path
        )
    else:
        readable = False

        detail = (
            "missing"
            if not exists
            else "empty"
        )

    status = (
        "PASS"
        if exists and nonempty and readable
        else "FAIL"
    )

    if status == "FAIL":
        required_failures.append(
            f"{relative_path}: {detail}"
        )

    required_rows.append(
        {
            "category": category,
            "path": relative_path,
            "exists": exists,
            "size_bytes": size_bytes,
            "size_human": human_size(
                size_bytes
            ),
            "readable": readable,
            "status": status,
            "detail": detail,
        }
    )

write_csv(
    REQUIRED_PATH,
    required_rows,
    [
        "category",
        "path",
        "exists",
        "size_bytes",
        "size_human",
        "readable",
        "status",
        "detail",
    ],
)


# -----------------------------------------------------------------------------
# Audit processed AnnData structure without loading matrices
# -----------------------------------------------------------------------------

h5ad_rows = []
h5ad_failures = []
h5ad_warnings = []

if PROCESSED_DIR.exists():
    h5ad_files = sorted(
        PROCESSED_DIR.rglob("*.h5ad")
    )
else:
    h5ad_files = []

for path in h5ad_files:
    size_bytes = path.stat().st_size

    if h5py is None:
        status = "WARN"
        detail = "h5py unavailable; size only"
        root_keys = ""

        h5ad_warnings.append(
            f"Could not inspect {relative(path)} "
            "because h5py is unavailable."
        )

    else:
        try:
            with h5py.File(path, "r") as handle:
                keys = sorted(
                    handle.keys()
                )

                root_keys = "|".join(keys)

                expected = {
                    "X",
                    "obs",
                    "var",
                }

                missing_keys = sorted(
                    expected.difference(keys)
                )

                if missing_keys:
                    status = "WARN"

                    detail = (
                        "opened; missing conventional keys "
                        f"{missing_keys}"
                    )

                    h5ad_warnings.append(
                        f"{relative(path)}: {detail}"
                    )

                else:
                    status = "PASS"

                    detail = (
                        "HDF5 opened; X/obs/var present"
                    )

        except Exception as error:
            status = "FAIL"

            detail = (
                f"{type(error).__name__}: {error}"
            )

            root_keys = ""

            h5ad_failures.append(
                f"{relative(path)}: {detail}"
            )

    h5ad_rows.append(
        {
            "path": relative(path),
            "size_bytes": size_bytes,
            "size_human": human_size(
                size_bytes
            ),
            "status": status,
            "root_keys": root_keys,
            "detail": detail,
        }
    )

write_csv(
    H5AD_AUDIT_PATH,
    h5ad_rows,
    [
        "path",
        "size_bytes",
        "size_human",
        "status",
        "root_keys",
        "detail",
    ],
)


# -----------------------------------------------------------------------------
# Build the reproducibility manifest and checksums
# -----------------------------------------------------------------------------

manifest_roots = [
    SCRIPTS_DIR,
    DOCS_DIR,
    METADATA_DIR,
    TABLES_DIR,
    FIGURES_DIR,
    ENVIRONMENTS_DIR,
]

manifest_files = []

for root in manifest_roots:
    if not root.exists():
        continue

    for path in root.rglob("*"):
        if not path.is_file():
            continue

        if (
            "__pycache__" in path.parts
            or path.suffix == ".pyc"
        ):
            continue

        if path.resolve() in GENERATED_PATHS:
            continue

        manifest_files.append(path)

manifest_files = sorted(
    set(manifest_files),
    key=lambda path: relative(path),
)

manifest_rows = []
manifest_failures = []
checksum_lines = []

for path in manifest_files:
    size_bytes = path.stat().st_size

    readable, detail = generic_readability(
        path
    )

    status = (
        "PASS"
        if size_bytes > 0 and readable
        else "FAIL"
    )

    if status == "FAIL":
        manifest_failures.append(
            f"{relative(path)}: {detail}"
        )

    if size_bytes > 0:
        digest = sha256_file(path)
    else:
        digest = ""

    if digest:
        checksum_lines.append(
            f"{digest}  {relative(path)}"
        )

    if path.is_relative_to(SCRIPTS_DIR):
        category = "script"

    elif path.is_relative_to(DOCS_DIR):
        category = "documentation"

    elif path.is_relative_to(METADATA_DIR):
        category = "metadata"

    elif path.is_relative_to(TABLES_DIR):
        category = "table"

    elif path.is_relative_to(FIGURES_DIR):
        category = "figure"

    elif path.is_relative_to(ENVIRONMENTS_DIR):
        category = "environment"

    else:
        category = "other"

    modified_utc = datetime.fromtimestamp(
        path.stat().st_mtime,
        tz=timezone.utc,
    ).isoformat()

    manifest_rows.append(
        {
            "category": category,
            "path": relative(path),
            "size_bytes": size_bytes,
            "size_human": human_size(
                size_bytes
            ),
            "modified_utc": modified_utc,
            "sha256": digest,
            "readable": readable,
            "status": status,
            "detail": detail,
        }
    )

write_csv(
    MANIFEST_PATH,
    manifest_rows,
    [
        "category",
        "path",
        "size_bytes",
        "size_human",
        "modified_utc",
        "sha256",
        "readable",
        "status",
        "detail",
    ],
)

CHECKSUM_PATH.write_text(
    "\n".join(checksum_lines) + "\n",
    encoding="utf-8",
)


# -----------------------------------------------------------------------------
# Inventory storage and inspect Git status without changing it
# -----------------------------------------------------------------------------

def directory_size(root):
    total = 0

    if root.exists():
        for path in root.rglob("*"):
            if not path.is_file():
                continue

            try:
                total += path.stat().st_size
            except OSError:
                pass

    return total


directory_sizes = {
    "data/raw":
        directory_size(RAW_DIR),
    "data/processed":
        directory_size(PROCESSED_DIR),
    "data/metadata":
        directory_size(METADATA_DIR),
    "results/tables":
        directory_size(TABLES_DIR),
    "results/figures":
        directory_size(FIGURES_DIR),
    "scripts":
        directory_size(SCRIPTS_DIR),
    "docs":
        directory_size(DOCS_DIR),
}

git_result = run_command(
    [
        "git",
        "status",
        "--porcelain",
    ]
)

git_lines = [
    line
    for line in git_result.stdout.splitlines()
    if line.strip()
]

git_modified = sum(
    1
    for line in git_lines
    if not line.startswith("??")
)

git_untracked = sum(
    1
    for line in git_lines
    if line.startswith("??")
)

git_warnings = []

if git_result.returncode != 0:
    git_warnings.append(
        "Git status could not be read."
    )

elif git_untracked > 0:
    git_warnings.append(
        f"Git reports {git_untracked} untracked paths. "
        "Do not use 'git add .' until .gitignore is reviewed."
    )

if (
    RAW_DIR.exists()
    and any(
        line.startswith("?? data/raw")
        for line in git_lines
    )
):
    git_warnings.append(
        "Raw data are currently visible to Git as untracked "
        "and should normally be ignored."
    )

if (
    PROCESSED_DIR.exists()
    and any(
        line.startswith("?? data/processed")
        for line in git_lines
    )
):
    git_warnings.append(
        "Processed AnnData files are currently visible to Git "
        "as untracked and should normally be ignored."
    )


# -----------------------------------------------------------------------------
# Determine status and write human-readable reports
# -----------------------------------------------------------------------------

failures = (
    script_failures
    + required_failures
    + h5ad_failures
    + manifest_failures
)

warnings = (
    environment_warnings
    + script_warnings
    + h5ad_warnings
    + git_warnings
)

if failures:
    overall_status = "FAIL"

elif warnings:
    overall_status = "PASS WITH WARNINGS"

else:
    overall_status = "PASS"

timestamp_utc = (
    datetime.now(timezone.utc)
    .isoformat()
)

python_pass = sum(
    row["status"] == "PASS"
    and row["language"] == "Python"
    for row in script_rows
)

r_pass = sum(
    row["status"] == "PASS"
    and row["language"] == "R"
    for row in script_rows
)

required_pass = sum(
    row["status"] == "PASS"
    for row in required_rows
)

h5ad_pass = sum(
    row["status"] == "PASS"
    for row in h5ad_rows
)

manifest_pass = sum(
    row["status"] == "PASS"
    for row in manifest_rows
)

validation_reports = sorted(
    METADATA_DIR.glob("*validation*.txt")
)

report_lines = [
    "CAPSTONE REPRODUCIBILITY AND DELIVERABLES AUDIT",
    "=" * 51,
    "",
    f"Audit timestamp (UTC): {timestamp_utc}",
    f"Project root: {PROJECT_ROOT}",
    f"Overall audit status: {overall_status}",
    "",
    "Audit scope:",
    "- Biological analyses were not rerun.",
    "- Python and R source files were syntax checked.",
    "- Required deliverables were checked for presence, size, and readability.",
    "- AnnData files were opened only at the HDF5 structural level.",
    "- Raw and processed data were not hashed, copied, or modified.",
    "- Git status was inspected but no Git changes were made.",
    "",
    "Script syntax:",
    f"- Python scripts discovered: {len(python_scripts)}",
    f"- Python scripts passing syntax: {python_pass}/{len(python_scripts)}",
    f"- R scripts discovered: {len(r_scripts)}",
    f"- R scripts passing syntax: {r_pass}/{len(r_scripts)}",
    "",
    "Deliverables:",
    f"- Required deliverables passing: {required_pass}/{len(required_rows)}",
    f"- Validation reports discovered: {len(validation_reports)}",
    f"- Manifest artifacts passing readability: {manifest_pass}/{len(manifest_rows)}",
    "",
    "Processed AnnData:",
    f"- AnnData files discovered: {len(h5ad_rows)}",
    f"- AnnData files passing HDF5 structure checks: {h5ad_pass}/{len(h5ad_rows)}",
    "",
    "Project storage:",
]

for name, size_bytes in directory_sizes.items():
    report_lines.append(
        f"- {name}: {human_size(size_bytes)}"
    )

report_lines.extend(
    [
        "",
        "Git working tree:",
        f"- Modified/tracked status entries: {git_modified}",
        f"- Untracked status entries: {git_untracked}",
        "- No files were staged or committed by this audit.",
        "",
        "Failures:",
    ]
)

if failures:
    report_lines.extend(
        f"- {failure}"
        for failure in failures
    )
else:
    report_lines.append("- None.")

report_lines.extend(
    [
        "",
        "Warnings:",
    ]
)

if warnings:
    report_lines.extend(
        f"- {warning}"
        for warning in warnings
    )
else:
    report_lines.append("- None.")

report_lines.extend(
    [
        "",
        "Generated audit artifacts:",
        f"- Script syntax audit: {SCRIPT_AUDIT_PATH}",
        f"- Required-deliverables audit: {REQUIRED_PATH}",
        f"- AnnData structure audit: {H5AD_AUDIT_PATH}",
        f"- Reproducibility manifest: {MANIFEST_PATH}",
        f"- SHA-256 checksums: {CHECKSUM_PATH}",
        f"- Environment versions: {ENVIRONMENT_PATH}",
        f"- Pip freeze: {PIP_FREEZE_PATH}",
        f"- Conda history export: {CONDA_HISTORY_PATH}",
        f"- Markdown summary: {AUDIT_SUMMARY_PATH}",
        "",
        "Interpretation:",
        "- PASS means that the audited artifacts were present and structurally readable.",
        "- PASS does not independently reproduce every biological result.",
        "- A full clean-room reproduction would require downloading source data and rerunning the pipeline.",
        "- Git warnings must be resolved before the repository is pushed to a remote host.",
        "",
        f"Python version: {platform.python_version()}",
        f"Platform: {platform.platform()}",
    ]
)

AUDIT_REPORT_PATH.write_text(
    "\n".join(report_lines) + "\n",
    encoding="utf-8",
)

summary_lines = [
    "# Reproducibility Audit Summary",
    "",
    f"- **Overall status:** {overall_status}",
    f"- **Audit time (UTC):** {timestamp_utc}",
    f"- **Python syntax:** {python_pass}/{len(python_scripts)} passed",
    f"- **R syntax:** {r_pass}/{len(r_scripts)} passed",
    f"- **Required deliverables:** {required_pass}/{len(required_rows)} passed",
    f"- **AnnData structural checks:** {h5ad_pass}/{len(h5ad_rows)} passed",
    f"- **Manifest artifacts:** {manifest_pass}/{len(manifest_rows)} readable",
    f"- **Validation reports:** {len(validation_reports)} discovered",
    f"- **Git untracked entries:** {git_untracked}",
    "",
    "## Important Interpretation",
    "",
    "This audit checked code syntax, file presence, readability, checksums, environment metadata, and basic AnnData structure. It did not rerun the biological analyses.",
    "",
    "## Next Action",
    "",
    "Review failures and warnings in `data/metadata/capstone_reproducibility_audit.txt`. After the audit passes, review `.gitignore` before staging any files.",
]

AUDIT_SUMMARY_PATH.write_text(
    "\n".join(summary_lines) + "\n",
    encoding="utf-8",
)


# -----------------------------------------------------------------------------
# Terminal summary
# -----------------------------------------------------------------------------

print(
    "Capstone reproducibility audit completed."
)
print(
    f"Overall status: {overall_status}"
)
print(
    f"Python syntax: "
    f"{python_pass}/{len(python_scripts)} passed"
)
print(
    f"R syntax: "
    f"{r_pass}/{len(r_scripts)} passed"
)
print(
    f"Required deliverables: "
    f"{required_pass}/{len(required_rows)} passed"
)
print(
    f"AnnData structure: "
    f"{h5ad_pass}/{len(h5ad_rows)} passed"
)
print(
    f"Manifest artifacts: "
    f"{manifest_pass}/{len(manifest_rows)} readable"
)
print(
    f"Git untracked entries: {git_untracked}"
)
print(
    f"Failures: {len(failures)}"
)
print(
    f"Warnings: {len(warnings)}"
)
print(
    f"Audit report: {AUDIT_REPORT_PATH}"
)
print(
    f"Manifest: {MANIFEST_PATH}"
)
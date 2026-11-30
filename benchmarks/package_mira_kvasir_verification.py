"""Add final holdout verification to the executed Hyper-Kvasir notebook and bundle."""

import shutil
import zipfile

import nbformat
from nbclient import NotebookClient

from run_mira_kvasir_notebook import NOTES, OUTPUTS, RESULTS, SESSION, WORK


def main():
    current = nbformat.read(SESSION / NOTES, as_version=4)
    code = [cell for cell in current.cells if cell.cell_type == "code"]
    if any(cell.execution_count is None or any(item.output_type == "error" for item in cell.outputs) for cell in code):
        raise RuntimeError("Hyper-Kvasir does not have a completed full notebook")
    cell = nbformat.v4.new_code_cell(
        "import subprocess\n"
        "import sys\n"
        "from pathlib import Path\n\n"
        f"work = Path({str(WORK)!r})\n"
        "audit = subprocess.run(\n"
        "    [sys.executable, str(work / 'verify_mira_kvasir_holdouts.py')],\n"
        "    capture_output=True, text=True, encoding='utf-8', check=True,\n"
        ")\n"
        "print(audit.stdout, end='')"
    )
    current.cells.extend([nbformat.v4.new_markdown_cell(
        "## Held-out verification\n\n"
        "Verify both models' predictions against the same test image IDs and labels for each task. "
        "Compare hashes of decoded RGB pixels and dimensions across the original splits."
    ), cell])
    client = NotebookClient(current, kernel_name="mira-rocm", resources={"metadata": {"path": str(WORK)}})
    with client.setup_kernel():
        client.execute_cell(cell, len(current.cells) - 1, execution_count=max(item.execution_count for item in code) + 1)
    nbformat.validate(current)

    archive_path = OUTPUTS / RESULTS
    pending_archive = archive_path.with_suffix(".tmp")
    shutil.copyfile(archive_path, pending_archive)
    extra_files = {
        "provenance/decoded_image_overlap_audit.json": SESSION / "decoded_image_overlap_audit.json",
        "provenance/decoded_image_shas.csv": SESSION / "decoded_image_shas.csv",
        "provenance/heldout_verification.json": SESSION / "heldout_verification.json",
        "code/audit_decoded_image_overlap.py": WORK / "audit_decoded_image_overlap.py",
        "code/verify_mira_kvasir_holdouts.py": WORK / "verify_mira_kvasir_holdouts.py",
    }
    with zipfile.ZipFile(pending_archive, "a", compression=zipfile.ZIP_DEFLATED) as archive:
        if set(extra_files) & set(archive.namelist()):
            raise ValueError("The Hyper-Kvasir archive already contains holdout verification")
        for name, path in extra_files.items():
            archive.write(path, name)
    with zipfile.ZipFile(pending_archive) as archive:
        if archive.testzip() is not None:
            raise OSError("The updated Hyper-Kvasir bundle failed its integrity check")

    notebook_path = OUTPUTS / NOTES
    pending_notebook = notebook_path.with_suffix(".tmp")
    nbformat.write(current, pending_notebook)
    pending_notebook.replace(notebook_path)
    pending_archive.replace(archive_path)


if __name__ == "__main__":
    main()

"""Execute the original notebook's Hyper-Kvasir sections on a verified complete local cohort."""

import argparse
import json
import os
import shutil
import zipfile
from pathlib import Path

import nbformat
from nbclient import NotebookClient


WORK = Path(__file__).resolve().parent
SESSION = WORK / "mira-kvasir-full"
ORIGINAL = WORK.parent / "MIRA_MCP_Revision_Experiments.ipynb"
OUTPUTS = WORK.parent / "outputs"
NOTES = "MIRA-MCP_Hyper-Kvasir_Full_Executed.ipynb"
RESULTS = "MIRA-MCP_Hyper-Kvasir_Full_Results.zip"


def make_notebook(dataset, prepare_only=False):
    original = nbformat.read(ORIGINAL, as_version=4)
    bootstrap = nbformat.v4.new_code_cell(
        "import torch\n"
        "if not torch.version.hip or not torch.cuda.is_available():\n"
        "    raise RuntimeError('A working ROCm device is required')\n"
        "torch.backends.cudnn.enabled = False\n"
        "print(torch.cuda.get_device_name(0))"
    )
    original.cells[2].source = original.cells[2].source.replace(
        'pin_memory=device.startswith("cuda")', 'pin_memory=False'
    ).replace('non_blocking=True', 'non_blocking=False')
    original.cells[2].source = original.cells[2].source.replace(
        '    print(time.strftime("%H:%M:%S"), msg, flush=True)',
        '    entry = f"{time.strftime(\'%H:%M:%S\')} {msg}"\n'
        '    print(entry, flush=True)\n'
        '    with Path("training.log").open("a", encoding="utf-8") as stream:\n'
        '        stream.write(entry + "\\n")',
    )
    inventory = nbformat.v4.new_code_cell(
        f"kv_dir = Path({str(dataset)!r})\n"
        "discovered = L.discover_kvasir(kv_dir)\n"
        "expected = {'kvasir_landmarks': 4104, 'kvasir_pathological': 2642, 'kvasir_quality': 1925, 'kvasir_therapeutic': 1991}\n"
        "counts = {key: len(rows) for key, rows in discovered.items()}\n"
        "print(f'Hyper-Kvasir expected {expected}; found {counts}')\n"
        "if counts != expected:\n"
        "    raise ValueError('The Hyper-Kvasir source is missing labeled images')\n"
        "DATA = {**discovered, 'brats': pd.DataFrame(), 'lits': pd.DataFrame()}\n"
        "FACTS['dataset_counts'] = counts\n"
        "FACTS['dataset_paths'] = {'kvasir': str(kv_dir)}"
    )
    original.cells[12].source = original.cells[12].source.replace(
        '    if bad:\n        print(f"{k}: dropping {bad} unreadable files"); SPLITS[k] = SPLITS[k][SPLITS[k]["readable"] == 1]',
        '    if bad:\n        raise OSError(f"{k}: {bad} unreadable files")',
    )
    cells = [nbformat.v4.new_markdown_cell(
        "# MIRA-MCP Hyper-Kvasir full run\n\n"
        "The original notebook's four Hyper-Kvasir tasks run on the verified labeled release. "
        "Each backbone uses the original image-level split and the original validation and stopping rules."
    )]
    if not prepare_only:
        cells.append(bootstrap)
    cells.extend(original.cells[index] for index in (1, 2, 3, 4, 5, 6))
    cells.append(inventory)
    cells.extend(original.cells[index] for index in (8, 9, 11, 12))
    if not prepare_only:
        cells.extend(original.cells[index] for index in (13, 14, 17, 18, 19, 20, 21, 22, 23, 24))
    for cell in cells:
        if cell.cell_type == "code":
            cell.execution_count = None
            cell.outputs = []
    notebook = nbformat.v4.new_notebook(cells=cells)
    notebook.metadata.kernelspec = {"name": "mira-rocm", "display_name": "Python (MIRA Radeon)", "language": "python"}
    return notebook


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--verification", type=Path, help="Simula archive CRC audit to include in the results")
    args = parser.parse_args()
    dataset = args.dataset.resolve(strict=True)
    if args.verification:
        verification = json.loads(args.verification.read_text(encoding="utf-8"))
        if verification.get("crc_verified_staged_images") != 10662:
            raise ValueError("The provided checksum report does not verify the full labeled release")
    run = SESSION / "full"
    SESSION.mkdir(exist_ok=True)
    OUTPUTS.mkdir(exist_ok=True)
    os.environ.update({
        "MIRA_DATA_ROOT": str(dataset.parent), "MIRA_OUT": str(run),
        "MIRA_QUICK": "0", "MIRA_DEVICE": "cpu" if args.prepare_only else "cuda", "MIRA_WORKERS": "0", "MIRA_BATCH": "8",
        "MIRA_PRETRAINED": "1", "PYTHONUTF8": "1", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    })
    notebook = make_notebook(dataset, args.prepare_only)
    progress = SESSION / ("Hyper-Kvasir_prepared.ipynb" if args.prepare_only else NOTES)

    def persist():
        temporary = progress.with_suffix(".tmp")
        nbformat.write(notebook, temporary)
        temporary.replace(progress)

    def completed(cell, cell_index, **_):
        persist()
        print(f"Hyper-Kvasir notebook cell {cell_index} completed", flush=True)

    client = NotebookClient(notebook, kernel_name="mira-rocm", timeout=-1,
                            resources={"metadata": {"path": str(SESSION)}}, on_cell_executed=completed)
    try:
        client.execute()
    finally:
        persist()
    nbformat.validate(notebook)
    if args.prepare_only:
        return
    archive_path = run / "mira_revision_results.zip"
    with zipfile.ZipFile(archive_path) as archive:
        if archive.testzip() is not None:
            raise OSError("The Hyper-Kvasir results ZIP failed its integrity check")
    for path, name in ((progress, NOTES), (archive_path, RESULTS)):
        temporary = (OUTPUTS / name).with_suffix(".tmp")
        shutil.copyfile(path, temporary)
        if name == RESULTS and args.verification:
            with zipfile.ZipFile(temporary, "a", compression=zipfile.ZIP_DEFLATED) as archive:
                archive.write(args.verification, "provenance/Hyper-Kvasir_provider_crc_audit.json")
            with zipfile.ZipFile(temporary) as archive:
                if archive.testzip() is not None:
                    raise OSError("The Hyper-Kvasir audit could not be included in the results ZIP")
        temporary.replace(OUTPUTS / name)


if __name__ == "__main__":
    main()

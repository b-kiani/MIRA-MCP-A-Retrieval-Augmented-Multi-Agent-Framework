"""Execute the original LiTS task in a separate notebook when its full cohort is available."""

import argparse
import os
import zipfile
from pathlib import Path

import nbformat
from nbclient import NotebookClient

from run_mira_lits import DEFAULT_DATASET, LIBRARY_DIR


WORK = Path(__file__).resolve().parent
RUN = WORK / "mira-lits" / "full"
OUTPUTS = WORK.parent / "outputs"
NAME = "MIRA-MCP_LiTS_Full_Executed.ipynb"
RESULTS = "MIRA-MCP_LiTS_Full_Results.zip"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    args = parser.parse_args()
    dataset = str(args.dataset.resolve(strict=True))
    RUN.parent.mkdir(parents=True, exist_ok=True)
    OUTPUTS.mkdir(exist_ok=True)
    for name, value in (("PYTHONUTF8", "1"), ("OMP_NUM_THREADS", "2"), ("MKL_NUM_THREADS", "1"), ("OPENBLAS_NUM_THREADS", "1")):
        os.environ.setdefault(name, value)
    notebook = nbformat.v4.new_notebook(cells=[
        nbformat.v4.new_markdown_cell(
            "# MIRA-MCP LiTS full run\n\n"
            "The original notebook's LiTS task uses the union of liver and tumour labels. "
            "This run uses its seeded case split and evaluates every slice of each held-out scan. "
            "Overlap is scored in the original voxel order and surface distances use the corresponding CT spacing."
        ),
        nbformat.v4.new_code_cell(
            "import subprocess\n"
            "import sys\n"
            "from pathlib import Path\n\n"
            "work = Path.cwd()\n"
            "with (work / 'mira-lits' / 'full_notebook.log').open('a', encoding='utf-8') as log:\n"
            "    with subprocess.Popen(\n"
            f"        [sys.executable, '-u', str(work / 'run_mira_lits.py'), '--dataset', {dataset!r}],\n"
            "        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,\n"
            "        encoding='utf-8', errors='replace',\n"
            "    ) as run:\n"
            "        for line in run.stdout:\n"
            "            log.write(line)\n"
            "            log.flush()\n"
            "            print(line, end='', flush=True)\n"
            "        if run.wait():\n"
            "            raise RuntimeError(f'LiTS exited with code {run.returncode}')"
        ),
        nbformat.v4.new_code_cell(
            "import json\n"
            "import math\n"
            "import pandas as pd\n\n"
            "results_dir = work / 'mira-lits' / 'full'\n"
            "identity = json.loads((results_dir / 'run_config.json').read_text(encoding='utf-8'))\n"
            "summary = json.loads((results_dir / 'lits_results.json').read_text(encoding='utf-8'))\n"
            "scores = pd.read_csv(results_dir / 'seg' / 'lits_test_per_case.csv')\n"
            "holdout = {row['case_id'] for row in identity['cases'] if row['split'] == 'test'}\n"
            "assert scores.case_id.is_unique and set(scores.case_id) == holdout\n"
            "assert math.isclose(scores.dice_3d.mean(), summary['dice_mean'])\n"
            "assert math.isclose(scores.iou_3d.mean(), summary['iou_mean'])\n"
            "print('The saved scores match the LiTS held-out manifest.')"
        ),
    ])
    notebook.metadata.kernelspec = {
        "name": "mira-rocm", "display_name": "Python (MIRA Radeon)", "language": "python",
    }
    client = NotebookClient(notebook, kernel_name="mira-rocm", timeout=-1,
                            resources={"metadata": {"path": str(WORK)}})
    try:
        client.execute()
    finally:
        nbformat.write(notebook, RUN.parent / NAME)
    nbformat.validate(notebook)
    temporary = OUTPUTS / (NAME + ".tmp")
    nbformat.write(notebook, temporary)
    temporary.replace(OUTPUTS / NAME)

    files = {
        "run_config.json": RUN / "run_config.json",
        "lits_results.json": RUN / "lits_results.json",
        "lits_test_per_case.csv": RUN / "seg" / "lits_test_per_case.csv",
        "source/run_mira_lits.py": WORK / "run_mira_lits.py",
        "source/run_mira_spleen.py": WORK / "run_mira_spleen.py",
        "source/mira_rev_lib.py": LIBRARY_DIR / "mira_rev_lib.py",
    }
    files.update({f"histories/{path.name}": path for path in (RUN / "histories").glob("*.csv")})
    temporary_zip = OUTPUTS / (RESULTS + ".tmp")
    with zipfile.ZipFile(temporary_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, path in sorted(files.items()):
            archive.write(path, name)
    with zipfile.ZipFile(temporary_zip) as archive:
        if archive.testzip() is not None:
            raise OSError("The LiTS results ZIP failed its integrity check")
    temporary_zip.replace(OUTPUTS / RESULTS)


if __name__ == "__main__":
    main()

"""Generate and execute the expanded MIRA-MCP benchmark notebook."""

import argparse
import os
from pathlib import Path

import nbformat
from nbclient import NotebookClient


WORK = Path(__file__).resolve().parent
RUNS = WORK / "mira-additional-runs"


def make_notebook(mode, kernel):
    intro = nbformat.v4.new_markdown_cell(
        "# MIRA-MCP additional benchmarks\n\n"
        "PneumoniaMNIST uses the provider's validation and test sets and exact-pixel auditing. "
        "MSD Spleen uses a seeded split of the released labeled CT cases. "
        "Warsaw uses a patient-grouped split of paired postoperative MRI exams. "
        "Quick mode exercises the adapters on smaller inputs. Each benchmark prints its evaluation and saves detailed outputs."
    )
    bootstrap = nbformat.v4.new_code_cell(
        "import subprocess\n"
        "import sys\n"
        "from pathlib import Path\n\n"
        "work = Path.cwd()\n"
        "logs = work / 'mira-additional-runs' / 'logs'\n"
        "logs.mkdir(exist_ok=True)\n\n"
        "def run_benchmark(script, arguments, name):\n"
        "    with (logs / f'{name}.log').open('w', encoding='utf-8') as log:\n"
        "        with subprocess.Popen(\n"
        "            [sys.executable, '-u', str(work / script), *arguments],\n"
        "            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,\n"
        "            text=True, encoding='utf-8', errors='replace',\n"
        "        ) as process:\n"
        "            for line in process.stdout:\n"
        "                log.write(line)\n"
        "                log.flush()\n"
        "                print(line, end='', flush=True)\n"
        "            if process.wait():\n"
        "                raise RuntimeError(f'{name} exited with code {process.returncode}')\n"
    )
    benchmarks = [
        ("PneumoniaMNIST", "run_mira_pneumonia.py", ["--mode", mode], f"pneumoniamnist_{mode}"),
        ("MSD Task09 Spleen", "run_mira_spleen.py", ["--mode", mode], f"msd_spleen_{mode}"),
        ("Warsaw postoperative glioma", "run_mira_warsaw.py", [mode], f"warsaw_{mode}"),
    ]
    if mode == "full":
        benchmarks.append(("Held-out verification", "verify_mira_expansion.py", [], "heldout_verification"))
    cells = [intro, bootstrap]
    for title, script, arguments, name in benchmarks:
        cells.extend((
            nbformat.v4.new_markdown_cell(f"## {title}"),
            nbformat.v4.new_code_cell(f"run_benchmark({script!r}, {arguments!r}, {name!r})"),
        ))
    notebook = nbformat.v4.new_notebook(cells=cells)
    notebook.metadata.kernelspec = {"name": kernel, "display_name": "Python (MIRA Radeon)", "language": "python"}
    return notebook


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("quick", "full"), required=True)
    parser.add_argument("--kernel", default="mira-rocm")
    args = parser.parse_args()
    for name, value in (("PYTHONUTF8", "1"), ("OMP_NUM_THREADS", "2"), ("MKL_NUM_THREADS", "1"), ("OPENBLAS_NUM_THREADS", "1")):
        os.environ.setdefault(name, value)
    RUNS.mkdir(exist_ok=True)
    destination = RUNS / f"MIRA-MCP_Expanded_Benchmarks_{args.mode}_executed.ipynb"
    temporary = destination.with_suffix(".tmp")
    notebook = make_notebook(args.mode, args.kernel)

    def persist():
        nbformat.write(notebook, temporary)
        temporary.replace(destination)

    def completed(cell, cell_index, **_):
        persist()
        errors = [item for item in cell.get("outputs", []) if item.output_type == "error"]
        print(f"Notebook cell {cell_index}: {'failed' if errors else 'completed'}", flush=True)
        for item in errors:
            print(f"{item.ename}: {item.evalue}", flush=True)

    client = NotebookClient(
        notebook, kernel_name=args.kernel, timeout=-1, allow_errors=True,
        resources={"metadata": {"path": str(WORK)}}, on_cell_executed=completed,
    )
    try:
        client.execute()
    finally:
        persist()
    if any(item.output_type == "error" for cell in notebook.cells for item in cell.get("outputs", [])):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

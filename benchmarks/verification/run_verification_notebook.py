"""Execute the MIRA verification notebook and bundle its measured evidence."""

import argparse
import os
import shutil
import zipfile
from pathlib import Path
from textwrap import dedent

import nbformat
from nbclient import NotebookClient


HERE = Path(__file__).resolve().parent
NOTEBOOK = "MIRA-MCP_Stronger_Verification_Executed.ipynb"
ARCHIVE = "MIRA-MCP_Stronger_Verification_Results.zip"
FIGURE = "MIRA-MCP_Robustness_Levels.png"


def code(source):
    return nbformat.v4.new_code_cell(dedent(source).strip())


def markdown(source):
    return nbformat.v4.new_markdown_cell(dedent(source).strip())


def build_notebook(source, kernel):
    cells = [
        markdown("""
            # MIRA-MCP held-out verification

            These experiments reuse frozen model checkpoints and the original held-out partitions. They test paired discrimination, confidence transfer, a segmentation failure tail, and performance across controlled image degradation levels.

            The statistical comparisons are retrospective. Confidence intervals describe the coded resampling units of the saved holdouts. Rare classes with one test image have no within-class variability to estimate. Exact-image checks cover decoded repetitions. The observed corrupted inputs are controlled simulations.
        """),
        code(f"""
            import json
            import os
            from pathlib import Path

            import numpy as np
            import pandas as pd
            from IPython.display import display

            root = Path(os.environ.get("MIRA_STRENGTH_RESULTS", {str(source)!r}))
            pd.set_option("display.float_format", lambda value: f"{{value:.6f}}")
            task_names = {{
                "pneumoniamnist": "PneumoniaMNIST",
                "kvasir_landmarks": "Hyper-Kvasir landmarks",
                "kvasir_pathological": "Hyper-Kvasir pathological findings",
                "kvasir_quality": "Hyper-Kvasir mucosal-view quality",
                "kvasir_therapeutic": "Hyper-Kvasir therapeutic interventions",
                "msd_spleen": "MSD Spleen",
                "warsaw": "Warsaw postoperative glioma",
                "lits": "LiTS liver/tumour union",
            }}
            backbone_names = {{"resnet18": "ResNet-18", "densenet121": "DenseNet-121"}}
        """),
        markdown("""
            ## Paired model comparison

            Resample exact-image groups within each class and apply the same resampled weights to both classifiers. Holm-adjust the five primary AUC tests. The reported percentile intervals are pointwise. Original test rows contribute to the point estimates.
        """),
        code("""
            comparison_json = json.loads((root / "comparison_results.json").read_text(encoding="utf-8"))
            comparison = pd.read_csv(root / "comparison_results.csv")
            primary = comparison.loc[comparison.primary].copy()
            assert len(primary) == 5 and primary.task.is_unique
            for info in comparison_json["tasks"].values():
                assert info["exact_image_audit"]["test_rows_matching_train_used_or_val"] == 0
            primary["task"] = primary.task.map(task_names)
            display(primary[["task", "test_rows", "test_exact_units", "resnet18", "densenet121", "delta",
                             "ci95_low", "ci95_high", "p_holm"]].reset_index(drop=True))
            print("Holdouts with zero exact-image matches to training or validation", len(primary))
            pathology = comparison[comparison.task.eq("kvasir_pathological") & comparison.metric.eq("balanced_accuracy")]
            display(pathology[["resnet18", "densenet121", "delta", "ci95_low", "ci95_high"]].reset_index(drop=True))
            singleton = comparison[comparison.metric.eq("recall") & comparison.positive_exact_units.eq(1)]
            display(singleton[["task", "class", "positive_exact_units", "resnet18", "densenet121"]].reset_index(drop=True))
        """),
        markdown("""
            ## Validation-only confidence calibration

            Fit a scalar temperature and two empirical confidence policies using each model's original validation split. Apply them to held-out images. Risk is the error rate among accepted predictions. See [temperature scaling](https://proceedings.mlr.press/v70/guo17a.html) and [selective classification](https://papers.neurips.cc/paper_files/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html).
        """),
        code("""
            calibration = pd.read_csv(root / "calibration_summary.csv")
            policies = pd.read_csv(root / "calibration_policies.csv")
            assert len(calibration) == 20 and len(policies) == 40
            loss = calibration.pivot(index=["task", "model"], columns="version", values="test_nll")
            print("Model and task pairs with lower test NLL after temperature scaling",
                  int((loss.temperature_scaled < loss.raw).sum()), "/", len(loss))
            display(loss.round(6))
            for name, group in policies.groupby("policy", sort=False):
                print(name, "test policies missing the validation target", int((~group.test_target_met).sum()), "/", len(group))
            raw_pneumonia = policies[policies.task.eq("pneumoniamnist") & policies.version.eq("raw") & policies.policy.eq("target_risk")]
            display(raw_pneumonia[["model", "target", "val_risk", "test_risk", "test_coverage"]].reset_index(drop=True))
        """),
        markdown("""
            ## Clean segmentation and boundary errors

            Verify case and patient identities against the original manifests. Compare Dice and IoU overlap with HD95 boundary distance on the same evaluation units. Warsaw uncertainty resamples patients after averaging each patient's examinations.
        """),
        code("""
            segmentation = json.loads((root / "segmentation_verification.json").read_text(encoding="utf-8"))["datasets"]
            records = []
            for dataset, item in segmentation.items():
                scores = item["metrics"]["per_patient"] if dataset == "warsaw" else item["metrics"]
                records.append({"dataset": task_names[dataset], "unit": item["held_out_unit"], **scores})
            display(pd.DataFrame(records))
            tail = segmentation["lits"]["tail"]
            for name in ("hd95_above_20_mm", "dice_at_least_0_90_and_hd95_above_20_mm"):
                print("LiTS", name, tail[name]["count"], "/", tail[name]["denominator"])
            print("LiTS maximum observed HD95 in mm", round(tail["hd95_mm_quantiles"]["max"], 3))
            print("Warsaw patient-cluster bootstrap", json.dumps(segmentation["warsaw"]["patient_cluster_bootstrap"]))
        """),
        markdown("""
            ## Classification at increasing corruption levels

            Replay each checkpoint on the archived evaluation cache. Apply blur, brightness reduction, and additive noise after resizing and before normalization. Use identical noise realizations across backbones and severity levels. Score distinct test images and use paired class-stratified bootstrap intervals for change in balanced accuracy. The highest severity is shown below. The CSV includes every level. [Common-corruption robustness benchmark](https://arxiv.org/abs/1903.12261)
        """),
        code("""
            stress_protocol = json.loads((root / "robustness" / "protocol.json").read_text(encoding="utf-8"))
            assert stress_protocol["mode"] == "full"
            classifier = pd.read_csv(root / "robustness" / "metrics.csv")
            assert len(classifier) == 100
            assert not classifier.duplicated(["task", "backbone", "condition", "level"]).any()
            clean = classifier[classifier.level.eq(0)].set_index(["task", "backbone"]).balanced_accuracy.rename("clean")
            severe = classifier[classifier.level.eq(3)].pivot(index=["task", "backbone"], columns="condition", values="balanced_accuracy")
            view = clean.to_frame().join(severe)
            assert len(view) == 10 and view.notna().all().all()
            print("Clean predictions replayed on hardware for model and task pairs", len(view))
            display(view.round(4))
            maximum = classifier[classifier.level.eq(3)].nsmallest(1, "balanced_accuracy_change")
            display(maximum[["task", "backbone", "condition", "balanced_accuracy_change", "change_ci95_low", "change_ci95_high"]].round(4))
        """),
        markdown("""
            ## Transfer of the frozen confidence policy under corruption

            Apply each raw-probability confidence threshold fitted to the validation risk target to every classification condition. True labels are used to measure accepted error after the policy has been applied. Risk is undefined when the policy accepts zero images.
        """),
        code("""
            frozen = policies[policies.version.eq("raw") & policies.policy.eq("target_risk")]
            transfer = []
            for row in frozen.itertuples(index=False):
                path = root / "robustness" / f"{row.task}__{row.model}_predictions.csv"
                predictions = pd.read_csv(path, dtype={"image_id": str})
                columns = [col for col in predictions if col.startswith("prob_")]
                labels = np.asarray([col.removeprefix("prob_") for col in columns])
                clean_ids = set(predictions.loc[predictions.level.eq(0), "image_id"])
                assert len(clean_ids) == row.test_total
                for (condition, level), group in predictions.groupby(["condition", "level"], sort=False):
                    assert group.image_id.is_unique and set(group.image_id) == clean_ids
                    probabilities = group[columns].to_numpy()
                    assert np.isfinite(probabilities).all() and np.allclose(probabilities.sum(axis=1), 1)
                    admitted = probabilities.max(axis=1) >= row.threshold
                    errors = labels[probabilities.argmax(axis=1)] != group.y_true.to_numpy()
                    accepted = int(admitted.sum())
                    missed = int(errors[admitted].sum())
                    transfer.append({"task": row.task, "backbone": row.model, "condition": condition, "level": level,
                                     "threshold": row.threshold, "target_risk": row.target, "accepted": accepted,
                                     "tested": len(group), "errors": missed, "coverage": accepted / len(group),
                                     "risk": missed / accepted if accepted else None})
            shifted = pd.DataFrame(transfer)
            assert len(shifted) == 100
            shifted.to_csv(root / "shifted_selective_policy.csv", index=False)
            stress = shifted[shifted.level.eq(3)].copy()
            stress["target_exceeded"] = stress.risk.gt(stress.target_risk)
            print("Highest-severity policies exceeding the test risk target", int(stress.target_exceeded.sum()),
                  "/", int(stress.risk.notna().sum()))
            print("Highest-severity policies accepting zero images", int(stress.accepted.eq(0).sum()))
            display(stress.nlargest(3, "risk")[["task", "backbone", "condition", "risk", "coverage", "errors", "accepted"]].round(4))
        """),
        markdown("""
            ## Segmentation at increasing blur levels

            Score all held-out volumes with the archived model and a fixed mask threshold. Apply Gaussian blur in the plane of each preprocessed input slice. Severity is measured in pixels on each original evaluation grid. Pair each blurred score with its clean replay. Average across a patient's examinations before resampling Warsaw patients. The Spleen results are descriptive for its small holdout. LiTS scores the union of the liver and tumour regions.
        """),
        code("""
            blur_protocol = json.loads((root / "segmentation_blur" / "protocol.json").read_text(encoding="utf-8"))
            assert blur_protocol["mode"] == "full"
            blur = pd.read_csv(root / "segmentation_blur" / "metrics.csv")
            assert len(blur) == 12 and not blur.duplicated(["dataset", "level"]).any()
            display(blur[["dataset", "unit", "n", "level", "sigma_pixels", "dice_3d", "dice_change",
                          "change_ci95_low", "change_ci95_high"]].round(4))
        """),
    ]
    notebook = nbformat.v4.new_notebook(cells=cells)
    notebook.metadata.kernelspec = {"name": kernel, "display_name": "Python (MIRA Radeon)", "language": "python"}
    return notebook


def bundle(output, source, notebook_path):
    files = {
        "comparison_results.json", "comparison_results.csv", "calibration_results.json", "calibration_summary.csv",
        "calibration_policies.csv", "segmentation_verification.json", "segmentation_paired_case_evidence.csv",
        "segmentation_warsaw_patient_evidence.csv", "shifted_selective_policy.csv",
    }
    scripts = {"comparison.py", "calibration.py", "segmentation_verify.py", "robustness_levels.py",
               "segmentation_blur.py", "plot_strength.py", "run_verification_notebook.py"}
    destination = output / ARCHIVE
    pending = destination.with_suffix(".tmp")
    with zipfile.ZipFile(pending, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(files):
            archive.write(source / name, name)
        for stage in ("robustness", "segmentation_blur"):
            for path in sorted((source / stage).iterdir()):
                if path.suffix in {".json", ".csv"}:
                    archive.write(path, f"{stage}/{path.name}")
        for name in sorted(scripts):
            archive.write(HERE / name, f"source/{name}")
        archive.write(notebook_path, NOTEBOOK)
        archive.write(source / FIGURE, FIGURE)
        archive.writestr("README.md", "# MIRA-MCP held-out verification\n\n"
                         "The executed notebook shows all verification stages. The CSV and JSON files preserve paired result evidence and run settings. "
                         "To rerun the report cells after extracting this ZIP, set `MIRA_STRENGTH_RESULTS` to the directory containing the result files.\n")
    with zipfile.ZipFile(pending) as archive:
        if archive.testzip() is not None:
            raise OSError("The MIRA verification bundle failed its ZIP integrity check")
    pending.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kernel", default="mira-rocm")
    args = parser.parse_args()
    source, output = args.results.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    os.environ["MIRA_STRENGTH_RESULTS"] = str(source)
    notebook = build_notebook(source, args.kernel)
    client = NotebookClient(notebook, kernel_name=args.kernel, timeout=180,
                            resources={"metadata": {"path": str(HERE)}})
    client.execute()
    nbformat.validate(notebook)
    destination = output / NOTEBOOK
    pending = destination.with_suffix(".tmp")
    nbformat.write(notebook, pending)
    bundle(output, source, pending)
    pending.replace(destination)
    shutil.copyfile(source / FIGURE, output / FIGURE)


if __name__ == "__main__":
    main()

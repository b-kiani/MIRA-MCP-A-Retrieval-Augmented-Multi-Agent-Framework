"""Verify existing held-out MIRA segmentation outputs and describe their failure tails."""

import argparse
import ast
import hashlib
import json
from pathlib import Path, PureWindowsPath

import nibabel as nib
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
DEFAULT_WARSAW = Path.home() / "Documents" / "Datasets" / "Warsaw_Glioma_Zenodo_22205631"
METRICS = ("dice_3d", "iou_3d", "hd95_mm")
COUNTS = ("gt_voxels", "pred_voxels", "n_fg_slices", "n_bg_slices", "bg_slices_with_fp")
LOW_DICE = 0.75
HIGH_HD95_MM = 20.0
HIGH_DICE = 0.90
BOOTSTRAP_SEED = 42
BOOTSTRAP_DRAWS = 10000


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    return pd.read_csv(path, dtype={"case_id": str, "patient_id": str})


def finite(value):
    return float(value) if np.isfinite(value) else None


def source_hashes(work, paths):
    return {path.relative_to(work).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def check_manifest(manifest, scores):
    if manifest.case_id.isna().any() or manifest.case_id.duplicated().any() or set(manifest.split) != {"train", "val", "test"}:
        raise ValueError("Manifest must assign each nonmissing case ID to exactly one split")
    test = manifest[manifest.split.eq("test")]
    if scores.case_id.duplicated().any() or set(scores.case_id) != set(test.case_id):
        raise ValueError("Case metrics do not match the complete held-out manifest")
    counts = {"cases": manifest.groupby("split").case_id.nunique().to_dict()}
    if "patient_id" in manifest:
        if manifest.patient_id.isna().any() or manifest.groupby("patient_id").split.nunique().ne(1).any():
            raise ValueError("Warsaw manifest has missing patient IDs or patients in multiple splits")
        if scores.set_index("case_id").patient_id.to_dict() != test.set_index("case_id").patient_id.to_dict():
            raise ValueError("Case and patient IDs disagree with the Warsaw manifest")
        counts["patients"] = manifest.groupby("split").patient_id.nunique().to_dict()
    return counts


def check_seeded_assignments(manifest, unit, seed, validation_fraction, test_fraction):
    units = sorted(manifest[unit].unique()) if unit == "patient_id" else manifest[unit].tolist()
    order = np.random.default_rng(seed).permutation(units)
    n_test = max(1, round(test_fraction * len(order)))
    n_val = max(1, round(validation_fraction * len(order)))
    partitions = {"test": order[:n_test], "val": order[n_test:n_test + n_val], "train": order[n_test + n_val:]}
    for split, assigned in partitions.items():
        if set(assigned) != set(manifest.loc[manifest.split.eq(split), unit]):
            raise ValueError(f"Saved {unit} membership in {split} is inconsistent with the seeded split")


def check_metrics(scores):
    values = scores[list(COUNTS)].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any() or (values != np.round(values)).any():
        raise ValueError("Expected nonnegative integer voxel and slice counts")
    overlap = scores[["dice_3d", "iou_3d", "confidence"]].to_numpy(dtype=float)
    if not np.isfinite(overlap).all() or (overlap < 0).any() or (overlap > 1).any():
        raise ValueError("Dice, IoU and confidence must be finite and in [0, 1]")
    sizes = scores.gt_voxels + scores.pred_voxels
    intersection = scores.dice_3d * sizes / 2
    if not np.allclose(intersection, np.round(intersection), rtol=0, atol=1e-7):
        raise ValueError("Reported Dice does not imply an integral intersection size")
    intersection = intersection.round()
    if (intersection > scores[["gt_voxels", "pred_voxels"]].min(axis=1)).any():
        raise ValueError("Reported Dice implies more intersecting voxels than one mask contains")
    nonempty = sizes.gt(0)
    expected_iou = intersection[nonempty] / (sizes[nonempty] - intersection[nonempty])
    if not np.allclose(scores.loc[nonempty, "iou_3d"], expected_iou, rtol=0, atol=1e-12):
        raise ValueError("Reported Dice and IoU disagree for the same masks")
    if (scores.loc[~nonempty, ["dice_3d", "iou_3d"]] != 1).any().any():
        raise ValueError("Both-empty masks must use the run's Dice and IoU convention")
    defined = scores.gt_voxels.gt(0) & scores.pred_voxels.gt(0)
    if not defined.equals(scores.hd95_mm.notna()) or not np.isfinite(scores.loc[defined, "hd95_mm"]).all():
        raise ValueError("HD95 must be defined when both masks are nonempty")
    if scores.hd95_mm.lt(0).any() or scores.bg_slices_with_fp.gt(scores.n_bg_slices).any():
        raise ValueError("Negative surface distance or false-positive-slice count exceeds background count")
    slice_dice = scores.mean_slice_dice_fg
    if not scores.n_fg_slices.gt(0).equals(slice_dice.notna()) or not slice_dice.dropna().between(0, 1).all():
        raise ValueError("Invalid foreground slice Dice")
    if not scores.gt_voxels.gt(0).equals(scores.n_fg_slices.gt(0)):
        raise ValueError("Ground-truth voxel and foreground-slice presence disagree")


def processed_spacing(path, ct):
    image = nib.load(path)
    if len(image.shape) != 3:
        raise ValueError(f"Expected three-dimensional NIfTI: {path}")
    x, y, z = map(float, image.header.get_zooms()[:3])
    spacing = (x * image.shape[0] / 256, y * image.shape[1] / 256, z) if ct else (x, y, z)
    if image.header.get_xyzt_units()[0] not in {"mm", "unknown"}:
        raise ValueError(f"Unexpected NIfTI spatial units: {path}")
    return spacing


def evidence(scores, spacing, dataset):
    scales = np.asarray([spacing[case] for case in scores.case_id], dtype=float)
    if scales.shape != (len(scores), 3) or not np.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError("Invalid analysis-grid spacing")
    return scores.assign(
        dataset=dataset,
        spacing_x_mm=scales[:, 0], spacing_y_mm=scales[:, 1], spacing_z_mm=scales[:, 2],
        gt_volume_ml=scores.gt_voxels * np.prod(scales, axis=1) / 1000,
    )


def metric_summary(frame):
    return {
        "units": len(frame),
        "dice_mean": finite(frame.dice_3d.mean()),
        "iou_mean": finite(frame.iou_3d.mean()),
        "hd95_median_mm": finite(frame.hd95_mm.median()),
        "hd95_defined_units": int(frame.hd95_mm.notna().sum()),
        "all_three_defined_units": int(frame[list(METRICS)].notna().all(axis=1).sum()),
    }


def quantiles(values, probabilities):
    return {key: finite(values.quantile(p)) for key, p in probabilities.items()}


def tail_summary(frame):
    finite_hd95 = frame.hd95_mm.dropna()
    return {
        "dice_quantiles": quantiles(frame.dice_3d, {"min": 0, "p10": 0.10, "median": 0.50}),
        "hd95_mm_quantiles": quantiles(finite_hd95, {"median": 0.50, "p90": 0.90, "max": 1}),
        "dice_below_0_75": {"count": int(frame.dice_3d.lt(LOW_DICE).sum()), "denominator": len(frame)},
        "hd95_above_20_mm": {"count": int(finite_hd95.gt(HIGH_HD95_MM).sum()), "denominator": len(finite_hd95)},
        "dice_at_least_0_90_and_hd95_above_20_mm": {
            "count": int((frame.dice_3d.ge(HIGH_DICE) & frame.hd95_mm.gt(HIGH_HD95_MM)).sum()),
            "denominator": len(finite_hd95),
        },
    }


def volume_analysis(frame):
    median = float(frame.gt_volume_ml.median())
    below_or_equal = frame.gt_volume_ml.le(median)
    return {
        "median_gt_volume_ml": median,
        "at_or_below_median": metric_summary(frame[below_or_equal]),
        "above_median": metric_summary(frame[~below_or_equal]),
    }, np.where(below_or_equal, "at_or_below_median", "above_median")


def patient_macro(exams):
    return exams.groupby("patient_id", sort=True).agg(
        exam_count=("case_id", "size"), dice_3d=("dice_3d", "mean"), iou_3d=("iou_3d", "mean"),
        hd95_mm=("hd95_mm", "median"), exams_with_hd95=("hd95_mm", "count"), gt_volume_ml=("gt_volume_ml", "mean"),
    ).reset_index()


def patient_cluster_bootstrap(patients):
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(len(patients), size=(BOOTSTRAP_DRAWS, len(patients)))
    paired = patients[list(METRICS)].to_numpy()[draws]
    output = {}
    for index, metric in enumerate(METRICS):
        samples = paired[:, :, index]
        samples = samples[np.isfinite(samples).any(axis=1)]
        statistic = np.nanmedian if metric == "hd95_mm" else np.nanmean
        estimates = statistic(samples, axis=1)
        output[metric] = {
            "ci95": np.percentile(estimates, [2.5, 97.5]).tolist() if len(estimates) else [None, None],
            "defined_resamples": len(estimates),
        }
    return output


def check_summary(expected, observed, keys, counts=None):
    for reported, computed in keys.items():
        left, right = expected[reported], observed[computed]
        equal = left is right if left is None or right is None else np.isclose(left, right, rtol=0, atol=1e-12)
        if not equal:
            raise ValueError(f"Reported summary field {reported} disagrees with the held-out rows")
    if counts is not None and counts != expected["cases"]:
        raise ValueError("Reported split counts disagree with the manifest")


def check_patient_table(path, patients):
    previous = read_csv(path).sort_values("patient_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(previous, patients[previous.columns], check_dtype=False, rtol=0, atol=1e-12)


def audit_ct(work, dataset, spleen_image_dir):
    spleen = dataset == "msd_spleen"
    folder = work / ("mira-spleen" if spleen else "mira-lits") / "full"
    manifest_path = folder / "run_config.json"
    scores_path = folder / ("spleen_test_per_case.csv" if spleen else "seg/lits_test_per_case.csv")
    report_path = folder / ("spleen_results.json" if spleen else "lits_results.json")
    config = read_json(manifest_path)
    report = read_json(report_path)
    if config["mode"] != "full" or report["mode"] != "full":
        raise ValueError("Expected completed full-run inputs")
    manifest, scores = pd.DataFrame(config["cases"]), read_csv(scores_path)
    counts = check_manifest(manifest, scores)
    check_seeded_assignments(manifest, "case_id", config["config"]["seed"], 0.15, 0.15)
    check_metrics(scores)
    if spleen:
        paths = manifest.set_index("case_id").volume.to_dict()
        spacing = {
            case: processed_spacing(
                Path(paths[case]) if spleen_image_dir is None else spleen_image_dir / PureWindowsPath(paths[case]).name,
                ct=True,
            )
            for case in scores.case_id
        }
    else:
        spacing = {row.case_id: ast.literal_eval(row.spacing) for row in scores.itertuples(index=False)}
    rows = evidence(scores, spacing, dataset)
    summary = metric_summary(rows)
    check_summary(report, summary, {
        "dice_mean": "dice_mean", "iou_mean": "iou_mean", "hd95_median_mm": "hd95_median_mm",
    }, counts["cases"])
    volume, rows["volume_cohort"] = volume_analysis(rows)
    return {
        "source_sha256": source_hashes(work, (manifest_path, scores_path, report_path)),
        "held_out_unit": "case", "split_counts": counts, "metrics": summary,
        "spacing_source": "CT NIfTI header adjusted to the 256-pixel evaluation grid" if spleen else "CT-derived spacing saved with each test case",
        "tail": tail_summary(rows), "exploratory_volume_cohorts": volume,
        "gt_empty": int(rows.gt_voxels.eq(0).sum()), "prediction_empty": int(rows.pred_voxels.eq(0).sum()),
    }, rows


def audit_warsaw(work, dataset_dir):
    folder = work / "mira-warsaw-full"
    manifest_path, scores_path = folder / "splits.csv", folder / "test_per_case.csv"
    config_path, report_path, patient_path = (folder / name for name in ("run_config.json", "results.json", "test_per_patient.csv"))
    config, report = read_json(config_path), read_json(report_path)
    if config["mode"] != "full" or config["split_unit"] != "patient" or any(report[key] != value for key, value in config.items()):
        raise ValueError("Expected matching full Warsaw patient-split configuration and report")
    manifest, scores = read_csv(manifest_path), read_csv(scores_path)
    counts = check_manifest(manifest, scores)
    check_seeded_assignments(manifest, "patient_id", config["configuration"]["seed"], config["validation_fraction"], config["test_fraction"])
    check_metrics(scores)
    paths = {}
    scan_root = dataset_dir / "2_2_postop_scans_coreg_extracted"
    for path in scan_root.rglob("*_brain_t2w.nii.gz"):
        case = path.name.removesuffix("_brain_t2w.nii.gz")
        if case in paths:
            raise ValueError(f"Duplicate Warsaw T2 input for {case}")
        paths[case] = path
    spacing = {case: processed_spacing(paths[case], ct=False) for case in scores.case_id}
    exams = evidence(scores, spacing, "warsaw")
    patients = patient_macro(exams)
    check_patient_table(patient_path, patients)
    summaries = {"per_exam": metric_summary(exams), "per_patient": metric_summary(patients)}
    keys = {
        "count": "units", "dice_3d_mean": "dice_mean", "iou_3d_mean": "iou_mean",
        "hd95_mm_median": "hd95_median_mm", "hd95_defined_count": "hd95_defined_units",
    }
    for unit, summary in summaries.items():
        check_summary(report[f"{unit}_summary"], summary, keys)
    volume, patients["volume_cohort"] = volume_analysis(patients)
    exams["volume_cohort"] = exams.patient_id.map(patients.set_index("patient_id").volume_cohort)
    return {
        "source_sha256": source_hashes(work, (manifest_path, scores_path, config_path, report_path, patient_path)),
        "held_out_unit": "patient", "split_counts": counts, "metrics": summaries,
        "spacing_source": "Matched T2 MRI NIfTI header on the original evaluation grid",
        "exams_per_held_out_patient": patients.exam_count.value_counts().sort_index().to_dict(),
        "tail": {"per_exam": tail_summary(exams), "per_patient": tail_summary(patients)},
        "exploratory_volume_cohorts_per_patient": volume,
        "gt_empty_exams": int(exams.gt_voxels.eq(0).sum()), "prediction_empty_exams": int(exams.pred_voxels.eq(0).sum()),
        "patient_cluster_bootstrap": patient_cluster_bootstrap(patients),
    }, exams, patients


def write_atomic(path, contents):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(contents, encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=HERE.parent, help="Folder containing the three completed run directories")
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--warsaw-data", type=Path, default=DEFAULT_WARSAW, help="Local Warsaw release directory for voxel spacing")
    parser.add_argument("--spleen-image-dir", type=Path, help="Override the manifest paths with this local imagesTr directory")
    args = parser.parse_args()

    spleen, spleen_cases = audit_ct(args.work_dir, "msd_spleen", args.spleen_image_dir)
    lits, lits_cases = audit_ct(args.work_dir, "lits", args.spleen_image_dir)
    warsaw, warsaw_exams, warsaw_patients = audit_warsaw(args.work_dir, args.warsaw_data)
    result = {
        "analysis": {
            "scope": "Retrospective verification of three completed held-out runs from their saved per-case outputs",
            "checks": ["exact held-out ID and split matches", "seeded split replay", "metric ranges and denominators", "overlap consistency with voxel counts", "reported aggregate reproduction"],
            "paired_metrics": "All three metrics, where defined, correspond to the same prediction and reference for each row. Dice and IoU are algebraically related.",
            "hd95": "Median over units with defined HD95; undefined when either mask is empty. Separate denominators are shown.",
            "volume": "Processed-grid GT positive voxels times the spacing product in mL. At-or-below versus above the held-out median. Exploratory and unadjusted.",
            "warsaw_macro": "Mean examination Dice and IoU and median finite examination HD95 per patient; then equal weight per patient. Mean exam GT volume per patient defines the volume cohorts.",
            "bootstrap": {
                "method": "Paired percentile intervals by resampling whole held-out patient clusters for equal-patient Warsaw estimates, with no model refitting",
                "seed": BOOTSTRAP_SEED, "replicates": BOOTSTRAP_DRAWS,
            },
            "interpretation": "Internal research benchmarks. MSD Spleen statistics are descriptive for six observed cases only. Volume cohorts and tail thresholds are exploratory and have no clinical decision interpretation.",
            "numpy_version": np.__version__, "pandas_version": pd.__version__, "nibabel_version": nib.__version__,
        },
        "datasets": {"msd_spleen": spleen, "warsaw": warsaw, "lits": lits},
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_cases = pd.concat([spleen_cases, warsaw_exams, lits_cases], ignore_index=True)
    columns = ["dataset", "case_id", "patient_id", *METRICS, "gt_voxels", "pred_voxels", "n_fg_slices", "n_bg_slices",
               "bg_slices_with_fp", "spacing_x_mm", "spacing_y_mm", "spacing_z_mm", "gt_volume_ml", "volume_cohort"]
    write_atomic(args.output_dir / "segmentation_paired_case_evidence.csv", all_cases[columns].to_csv(index=False))
    write_atomic(args.output_dir / "segmentation_warsaw_patient_evidence.csv", warsaw_patients.to_csv(index=False))
    formatted = json.dumps(result, indent=2, allow_nan=False)
    write_atomic(args.output_dir / "segmentation_verification.json", formatted + "\n")
    print(formatted)


if __name__ == "__main__":
    main()

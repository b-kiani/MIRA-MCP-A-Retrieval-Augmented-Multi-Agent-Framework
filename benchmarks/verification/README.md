# Held-out verification

Run this suite after completing the classification and segmentation notebook runs. It uses their saved splits, predictions, checkpoints, and evaluation inputs. The comparisons are retrospective and conditional on the fitted checkpoints. Checkpoint replay confirms that the clean scores use the original evaluation inputs.

| Stage | Measures |
| --- | --- |
| Paired discrimination | AUC and balanced accuracy on the same test rows, exact-image audits, class-stratified resampling of exact-image groups, and Holm adjustment for the five primary AUC comparisons |
| Calibration and rejection | Held-out NLL, Brier score, ECE, risk and coverage with temperature and thresholds fitted on validation |
| Clean segmentation | Paired overlap and boundary metrics, explicit HD95 denominators, patient-cluster uncertainty for Warsaw, and exploratory target-volume strata |
| Classification corruptions | Original checkpoints replayed across blur, brightness reduction, and Gaussian noise levels on distinct held-out images |
| Segmentation blur | Paired overlap changes at increasing in-plane blur on all held-out cases, with Warsaw aggregated by patient |
| Policy transfer | Frozen validation thresholds evaluated on the same corrupted test inputs, with accepted errors and coverage reported together |

Intervals for corruption changes are pointwise. Rare labels with a single exact test image have no within-label sampling variability to estimate. Pixel hashing detects exact duplicates. Spleen estimates describe the observed holdout. Data corruption is simulated in the original evaluation preprocessing. The implementation follows the general ideas of [common-corruption benchmarks](https://arxiv.org/abs/1903.12261), [temperature scaling](https://proceedings.mlr.press/v70/guo17a.html), and [selective classification](https://papers.neurips.cc/paper_files/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html).

## Run on the saved holdouts

Use the ROCm Python environment and `mira-rocm` Jupyter kernel from the parent [benchmark instructions](../README.md). The first three commands reuse existing scores and can run independently on the CPU. Run the two checkpoint replay commands in series on the GPU. The current training run folders and original image paths must be available to replay the saved checkpoints.

```powershell
$miraRuns = 'benchmarks'
$miraEvidence = 'benchmarks/verification-results'
$miraPneumoniaNpz = 'C:/path/to/pneumoniamnist_224.npz'
New-Item -ItemType Directory -Path $miraEvidence -Force | Out-Null

python benchmarks/verification/comparison.py --pneumonia-run "$miraRuns/mira-additional-runs/pneumoniamnist_full" --pneumonia-npz $miraPneumoniaNpz --kvasir-run "$miraRuns/mira-kvasir-full/full" --kvasir-hashes "$miraRuns/mira-kvasir-full/decoded_image_shas.csv" --output-prefix "$miraEvidence/comparison_results"
python benchmarks/verification/calibration.py --output-dir $miraEvidence
python benchmarks/verification/segmentation_verify.py --work-dir $miraRuns --output-dir $miraEvidence
python benchmarks/verification/robustness_levels.py --input-root $miraRuns --output "$miraEvidence/classification-smoke" --smoke
python benchmarks/verification/robustness_levels.py --input-root $miraRuns --output "$miraEvidence/robustness"
python benchmarks/verification/segmentation_blur.py --input-root $miraRuns --output "$miraEvidence/segmentation-smoke" --smoke
python benchmarks/verification/segmentation_blur.py --input-root $miraRuns --output "$miraEvidence/segmentation_blur"
python benchmarks/verification/plot_strength.py --classification "$miraEvidence/robustness/metrics.csv" --segmentation "$miraEvidence/segmentation_blur/metrics.csv" --output "$miraEvidence/MIRA-MCP_Robustness_Levels.png"
python benchmarks/verification/run_verification_notebook.py --results $miraEvidence --output outputs
```

The output bundles contain the full score tables and the verification methods. The figure shows paired changes from each clean replay. The archive can be extracted elsewhere and reopened by setting `MIRA_STRENGTH_RESULTS` to the extracted directory.

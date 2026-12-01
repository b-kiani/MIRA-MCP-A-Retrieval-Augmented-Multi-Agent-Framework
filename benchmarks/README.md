# Expanded MIRA-MCP benchmarks

These experiments exercise overlapping parts of the revision notebook across additional imaging cohorts. PneumoniaMNIST compares the two classification backbones on the same test images. MSD Spleen and Warsaw evaluate the notebook’s 2D U-Net on held-out 3D exams.

## Data layout

The data root defaults to `Documents/Datasets` in the running account’s home directory. Set `MIRA_DATA_ROOT` to use a different location.

| Official distribution | Location relative to the data root |
| --- | --- |
| [PneumoniaMNIST 224](https://zenodo.org/records/10519652) | `MIRA-MCP/MedMNIST_PneumoniaMNIST/pneumoniamnist_224.npz` |
| [Medical Segmentation Decathlon Task09 Spleen](https://medicaldecathlon.com/dataaws/) | `MIRA-MCP/MSD_Task09_Spleen/Task09_Spleen.tar` |
| [Warsaw postoperative glioma](https://zenodo.org/records/22205631) | Extract `2_2_postop_scans_coreg.zip` and `3_2_postop_masks.zip` into `Warsaw_Glioma_Zenodo_22205631/2_2_postop_scans_coreg_extracted` and `Warsaw_Glioma_Zenodo_22205631/3_2_postop_masks_extracted` |

PneumoniaMNIST keeps the release’s validation and test sets. Full training removes exact-pixel repeats within training and exact overlaps with either held-out split. The full run reports both official test rows and distinct test images. The Spleen test set is a case holdout from the labeled release. Warsaw keeps all paired exams from one patient in the same split and scores whole-tumour labels 1–3. The verification step compares the prediction files to the holdout manifests and computes bootstrap intervals at the corresponding image, case, or patient level.

## Run

Use Python with compatible ROCm builds of PyTorch and torchvision for your AMD GPU. Install the notebook and preprocessing dependencies into that same environment.

```sh
python -m pip install numpy pandas scikit-learn scipy Pillow nibabel opencv-python matplotlib nbformat nbclient ipykernel filelock
python -m ipykernel install --user --name mira-rocm --display-name "Python (MIRA Radeon)"
python benchmarks/run_mira_expanded_notebook.py --mode quick
python benchmarks/run_mira_expanded_notebook.py --mode full
```

The runner saves its executed notebook and logs under `benchmarks/mira-additional-runs`. It processes the benchmarks in series on the GPU. The quick run checks that the adapters, model training, and evaluation work before the full run.

## Original LiTS and Hyper-Kvasir tasks

The LiTS adapter uses the original case split and liver-plus-tumour target. It processes CT slices without loading a whole scan as floating-point data and evaluates masks using their voxel correspondence. Supply a local directory containing the paired labeled CT and mask files.

The Hyper-Kvasir runner uses the original notebook’s model training, report audit, and labeled-image splits. The pixel audit checks for exact decoded duplicates across those splits and verifies that the two models use the same held-out image IDs. Supply the extracted [Hyper-Kvasir labeled release](https://datasets.simula.no/hyper-kvasir/).

```sh
python benchmarks/run_mira_lits_notebook.py --dataset /path/to/lits
python benchmarks/run_mira_kvasir_notebook.py --dataset /path/to/labeled-images
python benchmarks/audit_decoded_image_overlap.py --dataset /path/to/labeled-images
python benchmarks/package_mira_kvasir_verification.py
```

These runners write their executed notebooks and results ZIPs to `outputs/`.

## Held-out verification

The [verification suite](verification/README.md) compares frozen checkpoints on paired test predictions, checks confidence calibration and rejection, audits segmentation failure tails, and replays the original test inputs across fixed image-corruption levels.

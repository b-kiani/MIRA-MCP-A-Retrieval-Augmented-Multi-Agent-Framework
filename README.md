# MIRA-MCP revision experiments

`MIRA_MCP_Revision_Experiments.ipynb` runs the MIRA-MCP revision experiments for medical image classification and segmentation. It builds patient- or case-level splits, compares ResNet and DenseNet classifiers, evaluates U-Net segmentation per volume, and generates calibration, Grad-CAM, and reporting artifacts. All agents are deterministic Python functions; no large language model is used at inference time.

## Data layout

The datasets are obtained from their original providers and are not redistributed. Set `MIRA_DATA_ROOT` to the local dataset root before running the notebook.

| Dataset | Path relative to `MIRA_DATA_ROOT` | Required files and expected count | Official source |
| --- | --- | --- | --- |
| NIH ChestX-ray14 | `Chest/NIH ChestX-ray14` | Metadata CSV and all image parts. 112,120 images from 30,805 patients. | [NIH Box](https://nihcc.app.box.com/v/ChestXray-NIHCC) |
| MURA v1.1 | `MSK/MURA-v1.1` | `train` and `valid` trees. 40,005 images. | [Stanford AIMI on Redivis](https://stanford.redivis.com/datasets/cv1a-apytk3j44) |
| Hyper-Kvasir | `ENT/hyper-kvasir/labeled-images` | Upper and lower GI folders. 10,662 labeled images. | [Simula](https://datasets.simula.no/hyper-kvasir/) |
| BraTS 2024 adult glioma post-treatment | `Brain/training_data1_v2` | Main and additional training data. 1,621 cases with four MRI sequences and a mask each. | [Synapse project](https://www.synapse.org/Synapse:syn53708249), [access instructions](https://www.synapse.org/Synapse:syn64952546) |
| LiTS 2017 | `Liver/LiTS(train_test)` | Both training batches. 131 CT volume and segmentation pairs. | [LiTS challenge](https://competitions.codalab.org/competitions/17094) |

For the historical ChestX-ray14 split audit, place the prior `02_classification_manifest.csv` and prediction CSVs directly under `mira_mcp_outputs` in the data root. The notebook can also use `mira_mcp_v3_outputs` in the data root when `mira_mcp_outputs` is absent.

## Run on Windows

Use Python 3.12 and an NVIDIA GPU with a driver compatible with the PyTorch CUDA wheel. The requirements use the official PyTorch CUDA package index. Verify CUDA access and register the kernel from the environment before running the notebook.

```powershell
python -m pip install -r requirements.txt
python -c "import torch; assert torch.cuda.is_available(), 'CUDA is unavailable'; print(torch.cuda.get_device_name(0))"
python -m ipykernel install --sys-prefix --name mira-revision
$env:MIRA_DATA_ROOT = 'D:\Datasets\Datasets'
$env:MIRA_QUICK = '1'
python -m nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=mira-revision --ExecutePreprocessor.timeout=-1 --output quicktest_executed.ipynb MIRA_MCP_Revision_Experiments.ipynb
```

Check the CUDA device, dataset counts, and split audit in the quick test before launching the full run.

```powershell
$env:MIRA_QUICK = '0'
python -m nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=mira-revision --ExecutePreprocessor.timeout=-1 --output full_run_executed.ipynb MIRA_MCP_Revision_Experiments.ipynb
python -m nbconvert --to html full_run_executed.ipynb
```

The notebook generates `mira_rev_lib.py`, `mira_mcp_core.py`, and `mira_kb.json`. The quick test writes to `mira_revision_outputs_quicktest` and the full run writes to `mira_revision_outputs` under the data root by default. The results ZIP contains split records, validation and test predictions, training histories, segmentation metrics, figures, Grad-CAM examples, core reports, generated code, and `revision_facts.json`. Keep the results ZIP and executed notebooks in the approved research workspace.

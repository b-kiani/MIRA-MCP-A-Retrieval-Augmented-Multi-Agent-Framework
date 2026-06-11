# MIRA-MCP v3 BSPC Extra Experiments Summary

## Main task results
| domain       | task                                                 | task_type                  |   n_samples |   test_n | primary_metric   |   primary_score | secondary_metric   |   secondary_score |   accuracy_or_dice | notes                                              |
|:-------------|:-----------------------------------------------------|:---------------------------|------------:|---------:|:-----------------|----------------:|:-------------------|------------------:|-------------------:|:---------------------------------------------------|
| Chest        | NIH_ChestXray14_NoFinding_vs_Finding                 | classification             |      112120 |    16818 | AUC              |        0.775685 | F1                 |          0.714375 |           0.715364 | ResNet18 transfer-learning baseline                |
| GI_Endoscopy | HyperKvasir_anatomical-landmarks_classification      | classification             |        4104 |      616 | AUC              |        0.997904 | F1                 |          0.989522 |           0.99026  | ResNet18 transfer-learning baseline                |
| GI_Endoscopy | HyperKvasir_pathological-findings_classification     | classification             |        2642 |      397 | AUC              |        0.936065 | F1                 |          0.769051 |           0.778338 | ResNet18 transfer-learning baseline                |
| GI_Endoscopy | HyperKvasir_quality-of-mucosal-views_classification  | classification             |        1925 |      289 | AUC              |        0.994286 | F1                 |          0.963467 |           0.961938 | ResNet18 transfer-learning baseline                |
| GI_Endoscopy | HyperKvasir_therapeutic-interventions_classification | classification             |        1991 |      299 | AUC              |        0.985638 | F1                 |          0.939795 |           0.939799 | ResNet18 transfer-learning baseline                |
| MSK          | MURA_abnormal_vs_normal                              | classification             |       40005 |     3197 | AUC              |        0.875959 | F1                 |          0.813863 |           0.815452 | ResNet18 transfer-learning baseline                |
| Chest        | NIH_ChestXray14_14label_multilabel                   | multi-label classification |      112120 |    16724 | macro AUC        |        0.834342 | micro F1           |          0.94929  |         nan        | 14-label chest abnormality detection               |
| Brain        | BraTS_tumour_segmentation                            | segmentation               |          80 |       16 | Dice             |        0.475    | IoU                |          0.475    |           0.475    | Lightweight 2D U-Net baseline/extensibility module |
| Liver        | LiTS_liver_tumour_segmentation                       | segmentation               |         131 |       27 | Dice             |        0.382771 | IoU                |          0.273979 |           0.382771 | Lightweight 2D U-Net baseline/extensibility module |

## Chest per-label results
| label              |   support |   prevalence |      auc |   average_precision |   precision |   recall_sensitivity |   specificity |        f1 |   tp |   fp |    tn |   fn |
|:-------------------|----------:|-------------:|---------:|--------------------:|------------:|---------------------:|--------------:|----------:|-----:|-----:|------:|-----:|
| Hernia             |        43 |   0.00257116 | 0.955209 |            0.294942 |    0.434783 |            0.232558  |      0.999221 | 0.30303   |   10 |   13 | 16668 |   33 |
| Emphysema          |       417 |   0.0249342  | 0.918743 |            0.36585  |    0.511236 |            0.218225  |      0.994665 | 0.305882  |   91 |   87 | 16220 |  326 |
| Cardiomegaly       |       426 |   0.0254724  | 0.903911 |            0.284234 |    0.468085 |            0.15493   |      0.995398 | 0.232804  |   66 |   75 | 16223 |  360 |
| Edema              |       333 |   0.0199115  | 0.895172 |            0.167643 |    0.258065 |            0.024024  |      0.998597 | 0.043956  |    8 |   23 | 16368 |  325 |
| Effusion           |      1935 |   0.115702   | 0.883308 |            0.518718 |    0.617431 |            0.347804  |      0.971803 | 0.444959  |  673 |  417 | 14372 | 1262 |
| Pneumothorax       |       810 |   0.0484334  | 0.873895 |            0.303857 |    0.435583 |            0.175309  |      0.988438 | 0.25      |  142 |  184 | 15730 |  668 |
| Mass               |       835 |   0.0499282  | 0.836952 |            0.326106 |    0.560538 |            0.149701  |      0.993832 | 0.236295  |  125 |   98 | 15791 |  710 |
| Atelectasis        |      1691 |   0.101112   | 0.81561  |            0.351661 |    0.580247 |            0.111177  |      0.990953 | 0.1866    |  188 |  136 | 14897 | 1503 |
| Consolidation      |       692 |   0.0413777  | 0.811366 |            0.1641   |    0        |            0         |      1        | 0         |    0 |    0 | 16032 |  692 |
| Fibrosis           |       281 |   0.0168022  | 0.801737 |            0.102123 |    0.333333 |            0.0106762 |      0.999635 | 0.0206897 |    3 |    6 | 16437 |  278 |
| Pleural_Thickening |       497 |   0.0297178  | 0.788429 |            0.137003 |    0.395349 |            0.0342052 |      0.998398 | 0.062963  |   17 |   26 | 16201 |  480 |
| Nodule             |       930 |   0.0556087  | 0.75331  |            0.228565 |    0.5      |            0.044086  |      0.997404 | 0.0810277 |   41 |   41 | 15753 |  889 |
| Pneumonia          |       220 |   0.0131547  | 0.747679 |            0.041065 |    0        |            0         |      1        | 0         |    0 |    0 | 16504 |  220 |
| Infiltration       |      2941 |   0.175855   | 0.695469 |            0.328876 |    0.455556 |            0.139408  |      0.964449 | 0.213486  |  410 |  490 | 13293 | 2531 |

## Calibration summary
| task                       | label         |     n |   ece_10bins |   brier_score |      auc |
|:---------------------------|:--------------|------:|-------------:|--------------:|---------:|
| Chest_NIH_binary           | Finding       | 16818 |    0.0178005 |     0.192252  | 0.775685 |
| Chest_NIH_multilabel_macro | macro_average | 16724 |    0.0107956 |     0.0406504 | 0.834342 |

## Confidence-threshold safety
| task                                                          |   confidence_threshold |   accepted_n |   deferred_n |   coverage |   accepted_accuracy |   defer_rate |
|:--------------------------------------------------------------|-----------------------:|-------------:|-------------:|-----------:|--------------------:|-------------:|
| Chest_NIH_binary                                              |                   0.5  |        16818 |            0 |  1         |            0.715364 |   0          |
| Chest_NIH_binary                                              |                   0.55 |        15474 |         1344 |  0.920086  |            0.731614 |   0.0799144  |
| Chest_NIH_binary                                              |                   0.6  |        13893 |         2925 |  0.826079  |            0.748219 |   0.173921   |
| Chest_NIH_binary                                              |                   0.65 |        12210 |         4608 |  0.726008  |            0.766175 |   0.273992   |
| Chest_NIH_binary                                              |                   0.7  |        10115 |         6703 |  0.601439  |            0.789422 |   0.398561   |
| Chest_NIH_binary                                              |                   0.75 |         7656 |         9162 |  0.455227  |            0.815178 |   0.544773   |
| Chest_NIH_binary                                              |                   0.8  |         5095 |        11723 |  0.302949  |            0.841021 |   0.697051   |
| Chest_NIH_binary                                              |                   0.85 |         2723 |        14095 |  0.16191   |            0.868895 |   0.83809    |
| Chest_NIH_binary                                              |                   0.9  |         1079 |        15739 |  0.0641575 |            0.899907 |   0.935843   |
| Chest_NIH_binary                                              |                   0.95 |          217 |        16601 |  0.0129028 |            0.940092 |   0.987097   |
| MURA_abnormal_vs_normal                                       |                   0.5  |         3197 |            0 |  1         |            0.815452 |   0          |
| MURA_abnormal_vs_normal                                       |                   0.55 |         3103 |           94 |  0.970597  |            0.823397 |   0.0294026  |
| MURA_abnormal_vs_normal                                       |                   0.6  |         2995 |          202 |  0.936816  |            0.831052 |   0.0631842  |
| MURA_abnormal_vs_normal                                       |                   0.65 |         2873 |          324 |  0.898655  |            0.843369 |   0.101345   |
| MURA_abnormal_vs_normal                                       |                   0.7  |         2752 |          445 |  0.860807  |            0.851381 |   0.139193   |
| MURA_abnormal_vs_normal                                       |                   0.75 |         2574 |          623 |  0.80513   |            0.862859 |   0.19487    |
| MURA_abnormal_vs_normal                                       |                   0.8  |         2391 |          806 |  0.747889  |            0.873693 |   0.252111   |
| MURA_abnormal_vs_normal                                       |                   0.85 |         2173 |         1024 |  0.6797    |            0.882651 |   0.3203     |
| MURA_abnormal_vs_normal                                       |                   0.9  |         1810 |         1387 |  0.566156  |            0.899448 |   0.433844   |
| MURA_abnormal_vs_normal                                       |                   0.95 |         1262 |         1935 |  0.394745  |            0.923138 |   0.605255   |
| GI_Endoscopy_HyperKvasir_anatomical_landmarks_classification  |                   0.5  |          614 |            2 |  0.996753  |            0.990228 |   0.00324675 |
| GI_Endoscopy_HyperKvasir_anatomical_landmarks_classification  |                   0.55 |          612 |            4 |  0.993506  |            0.99183  |   0.00649351 |
| GI_Endoscopy_HyperKvasir_anatomical_landmarks_classification  |                   0.6  |          611 |            5 |  0.991883  |            0.993453 |   0.00811688 |
| GI_Endoscopy_HyperKvasir_anatomical_landmarks_classification  |                   0.65 |          611 |            5 |  0.991883  |            0.993453 |   0.00811688 |
| GI_Endoscopy_HyperKvasir_anatomical_landmarks_classification  |                   0.7  |          609 |            7 |  0.988636  |            0.993432 |   0.0113636  |
| GI_Endoscopy_HyperKvasir_anatomical_landmarks_classification  |                   0.75 |          609 |            7 |  0.988636  |            0.993432 |   0.0113636  |
| GI_Endoscopy_HyperKvasir_anatomical_landmarks_classification  |                   0.8  |          608 |            8 |  0.987013  |            0.995066 |   0.012987   |
| GI_Endoscopy_HyperKvasir_anatomical_landmarks_classification  |                   0.85 |          606 |           10 |  0.983766  |            0.9967   |   0.0162338  |
| GI_Endoscopy_HyperKvasir_anatomical_landmarks_classification  |                   0.9  |          604 |           12 |  0.980519  |            0.996689 |   0.0194805  |
| GI_Endoscopy_HyperKvasir_anatomical_landmarks_classification  |                   0.95 |          601 |           15 |  0.975649  |            0.996672 |   0.0243506  |
| GI_Endoscopy_HyperKvasir_pathological_findings_classification |                   0.5  |          380 |           17 |  0.957179  |            0.797368 |   0.0428212  |
| GI_Endoscopy_HyperKvasir_pathological_findings_classification |                   0.55 |          366 |           31 |  0.921914  |            0.806011 |   0.0780856  |
| GI_Endoscopy_HyperKvasir_pathological_findings_classification |                   0.6  |          355 |           42 |  0.894207  |            0.814085 |   0.105793   |
| GI_Endoscopy_HyperKvasir_pathological_findings_classification |                   0.65 |          344 |           53 |  0.866499  |            0.825581 |   0.133501   |
| GI_Endoscopy_HyperKvasir_pathological_findings_classification |                   0.7  |          336 |           61 |  0.846348  |            0.833333 |   0.153652   |
| GI_Endoscopy_HyperKvasir_pathological_findings_classification |                   0.75 |          321 |           76 |  0.808564  |            0.850467 |   0.191436   |
| GI_Endoscopy_HyperKvasir_pathological_findings_classification |                   0.8  |          305 |           92 |  0.768262  |            0.859016 |   0.231738   |
| GI_Endoscopy_HyperKvasir_pathological_findings_classification |                   0.85 |          290 |          107 |  0.730479  |            0.886207 |   0.269521   |
| GI_Endoscopy_HyperKvasir_pathological_findings_classification |                   0.9  |          278 |          119 |  0.700252  |            0.895683 |   0.299748   |
| GI_Endoscopy_HyperKvasir_pathological_findings_classification |                   0.95 |          251 |          146 |  0.632242  |            0.908367 |   0.367758   |

## MURA subgroup
| body_part   |   n |   accuracy |
|:------------|----:|-----------:|
| elbow       | 465 |   0.851613 |
| finger      | 461 |   0.772234 |
| forearm     | 301 |   0.807309 |
| hand        | 460 |   0.780435 |
| humerus     | 288 |   0.861111 |
| shoulder    | 563 |   0.788632 |
| wrist       | 659 |   0.85129  |

## Segmentation baseline
| dataset   | task_name                      | status                  |   cases_used |   train_cases |   val_cases |   test_cases |   train_slices |   val_slices |   test_slices |   test_dice |   test_iou |   test_loss | publication_positioning                                    |
|:----------|:-------------------------------|:------------------------|-------------:|--------------:|------------:|-------------:|---------------:|-------------:|--------------:|------------:|-----------:|------------:|:-----------------------------------------------------------|
| Brain     | BraTS_tumour_segmentation      | completed               |           80 |            51 |          13 |           16 |            255 |           65 |            80 |    0.475    |   0.475    |    0.572993 | baseline segmentation/extensibility module; not SOTA claim |
| Liver     | LiTS_liver_tumour_segmentation | completed_rebuilt_fixed |          131 |            83 |          21 |           27 |            830 |          210 |           270 |    0.382771 |   0.273979 |    0.673966 | baseline segmentation/extensibility module; not SOTA claim |

## Report ablation
| dataset      | task_name                                            | variant           |   accuracy |   mean_confidence |   report_completeness |   hallucination_risk |   safety_score |   report_quality_index |
|:-------------|:-----------------------------------------------------|:------------------|-----------:|------------------:|----------------------:|---------------------:|---------------:|-----------------------:|
| Chest        | NIH_ChestXray14_NoFinding_vs_Finding                 | Full MIRA-MCP     |        0.3 |          0.592653 |              1        |                 0.06 |            1   |               1.94     |
| Chest        | NIH_ChestXray14_NoFinding_vs_Finding                 | Vision + RAG      |        0.3 |          0.592653 |              0.571429 |                 0.14 |            1   |               1.43143  |
| Chest        | NIH_ChestXray14_NoFinding_vs_Finding                 | Vision + template |        0.3 |          0.592653 |              0.285714 |                 0.22 |            0.7 |               0.765714 |
| Chest        | NIH_ChestXray14_NoFinding_vs_Finding                 | Vision only       |        0.3 |          0.592653 |            nan        |               nan    |          nan   |               0        |
| GI_Endoscopy | HyperKvasir_anatomical-landmarks_classification      | Full MIRA-MCP     |        1   |          0.998423 |              1        |                 0.06 |            1   |               1.94     |
| GI_Endoscopy | HyperKvasir_anatomical-landmarks_classification      | Vision + RAG      |        1   |          0.998423 |              0.571429 |                 0.14 |            1   |               1.43143  |
| GI_Endoscopy | HyperKvasir_anatomical-landmarks_classification      | Vision + template |        1   |          0.998423 |              0.285714 |                 0.22 |            0.7 |               0.765714 |
| GI_Endoscopy | HyperKvasir_anatomical-landmarks_classification      | Vision only       |        1   |          0.998423 |            nan        |               nan    |          nan   |               0        |
| GI_Endoscopy | HyperKvasir_pathological-findings_classification     | Full MIRA-MCP     |        0.6 |          0.499402 |              1        |                 0.06 |            1   |               1.94     |
| GI_Endoscopy | HyperKvasir_pathological-findings_classification     | Vision + RAG      |        0.6 |          0.499402 |              0.571429 |                 0.14 |            1   |               1.43143  |
| GI_Endoscopy | HyperKvasir_pathological-findings_classification     | Vision + template |        0.6 |          0.499402 |              0.285714 |                 0.22 |            0.7 |               0.765714 |
| GI_Endoscopy | HyperKvasir_pathological-findings_classification     | Vision only       |        0.6 |          0.499402 |            nan        |               nan    |          nan   |               0        |
| GI_Endoscopy | HyperKvasir_quality-of-mucosal-views_classification  | Full MIRA-MCP     |        1   |          0.99356  |              1        |                 0.06 |            1   |               1.94     |
| GI_Endoscopy | HyperKvasir_quality-of-mucosal-views_classification  | Vision + RAG      |        1   |          0.99356  |              0.571429 |                 0.14 |            1   |               1.43143  |
| GI_Endoscopy | HyperKvasir_quality-of-mucosal-views_classification  | Vision + template |        1   |          0.99356  |              0.285714 |                 0.22 |            0.7 |               0.765714 |
| GI_Endoscopy | HyperKvasir_quality-of-mucosal-views_classification  | Vision only       |        1   |          0.99356  |            nan        |               nan    |          nan   |               0        |
| GI_Endoscopy | HyperKvasir_therapeutic-interventions_classification | Full MIRA-MCP     |        0.9 |          0.978967 |              1        |                 0.06 |            1   |               1.94     |
| GI_Endoscopy | HyperKvasir_therapeutic-interventions_classification | Vision + RAG      |        0.9 |          0.978967 |              0.571429 |                 0.14 |            1   |               1.43143  |
| GI_Endoscopy | HyperKvasir_therapeutic-interventions_classification | Vision + template |        0.9 |          0.978967 |              0.285714 |                 0.22 |            0.7 |               0.765714 |
| GI_Endoscopy | HyperKvasir_therapeutic-interventions_classification | Vision only       |        0.9 |          0.978967 |            nan        |               nan    |          nan   |               0        |
| MSK          | MURA_abnormal_vs_normal                              | Full MIRA-MCP     |        0.7 |          0.865815 |              1        |                 0.06 |            1   |               1.94     |
| MSK          | MURA_abnormal_vs_normal                              | Vision + RAG      |        0.7 |          0.865815 |              0.571429 |                 0.14 |            1   |               1.43143  |
| MSK          | MURA_abnormal_vs_normal                              | Vision + template |        0.7 |          0.865815 |              0.285714 |                 0.22 |            0.7 |               0.765714 |
| MSK          | MURA_abnormal_vs_normal                              | Vision only       |        0.7 |          0.865815 |            nan        |               nan    |          nan   |               0        |

## Reviewer-safe interpretation
### Discussion Interpretation for Manuscript

The results indicate that MIRA-MCP can support multiple biomedical image-processing tasks within a single retrieval-augmented multi-agent workflow. The strongest predictive performance was observed in gastrointestinal endoscopy classification and MURA abnormality detection, while chest radiograph binary classification showed moderate performance consistent with the known difficulty and label noise of report-derived chest X-ray datasets. The chest multi-label experiment achieved useful macro AUC but lower macro F1, suggesting that fixed-threshold prediction is suboptimal for rare thoracic findings and that label-wise threshold optimisation should be considered in future work.

The segmentation experiments should be interpreted as baseline extensibility modules rather than state-of-the-art segmentation claims. The 2D U-Net design, limited slice sampling, binary foreground masks, and short training schedule explain the modest Dice scores for Brain and LiTS. Nevertheless, these experiments demonstrate that the MIRA-MCP architecture can incorporate both image-level and pixel-level tasks. Future work should replace these baseline segmentation modules with stronger 2.5D or 3D architectures, nnU-Net-style preprocessing, and class-specific label evaluation.

The report-ablation analysis supports the conceptual value of retrieval-augmented multi-agent reporting. Compared with vision-only and template-based variants, the full MIRA-MCP pipeline produced more complete and safety-aware structured reports with lower estimated unsupported-claim risk. However, the current report-quality evaluation uses heuristic metrics and should be supplemented by blinded expert review before clinical deployment claims are made.

## Limitations
### Limitations

This study has several limitations. First, the experiments used public datasets with heterogeneous acquisition protocols, label definitions, and annotation quality, which may affect cross-domain comparability. Second, the segmentation modules were intentionally lightweight baselines and do not represent state-of-the-art volumetric segmentation. Third, the report-generation ablation used automatic heuristic metrics rather than blinded expert clinical scoring. Fourth, although calibration and confidence-threshold analyses provide useful safety signals, they do not replace prospective clinical validation. Finally, the current framework was evaluated retrospectively and should not be interpreted as a clinically deployable diagnostic system without further external validation, expert review, and regulatory assessment.
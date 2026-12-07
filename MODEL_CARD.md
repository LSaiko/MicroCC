# Model Card — MicroCC

> Research/bioimage-analysis tool. Not a medical or diagnostic device.

## Details
- **Model:** YOLOv8s (Ultralytics), single class `nucleus`, 1280 px, COCO-pretrained, evaluated at conf 0.4.
- **Task:** nucleus detection for counting; count = number of boxes.
- **Weights:** release tag **v0.2.0** (GitHub release asset `microcc-yolov8s-bbbc039-v0.2.0.pt`, https://github.com/LSaiko/MicroCC/releases/tag/v0.2.0; v0.1.0 is superseded). Local `runs/` weights are not versioned.
- **Compared against:** RT-DETR-L, Faster R-CNN, RetinaNet, FCOS, Cellpose (zero-shot and fine-tuned), StarDist (REPORT.md).

## Data
BBBC039: 200 fluorescence fields (U2OS, Hoechst), 520x696. Custom split 160/40 (seed 0); official BBBC039 split used for the 3-seed study. Ground-truth boxes derived from watershed instance masks, fragments < 25 px² dropped. Licence: BBBC039 is **CC0** ("Copyright: CC0. To the extent possible under law, the various contributors of the imagesets have waived all copyright"; page also shows "Copyright @2021 Broad Institute"). Source: https://bbbc.broadinstitute.org/BBBC039, checked 2026-12-06. Recommended citation: Caicedo et al. 2018 (BBBC039v1) and Ljosa et al., Nature Methods, 2012.

## Results (40-image val split, from README)
| Metric | Value |
|---|---|
| mAP@50 | 0.980 |
| mAP@50:95 | 0.821 |
| Count MAE | 1.8 nuclei/image |
| Count MAPE | 2.1 % |
| Count bias | -5 over 3853 |

3-seed official test split (REPORT §2.1): F1@0.5 0.937–0.943 across models, per-model sigma <= 0.004. Cross-dataset zero-shot (DSB2018): RT-DETR-L F1@0.5 0.80 vs YOLOv8s 0.67; within-modality fluorescence count error 7–9%, far fluorescence 37–43%, breaks on H&E/brightfield.

## Intended use
Counting nuclei in similar fluorescence assays (single-channel, ~15–40 px nuclei, up to ~140/image).

## Out of scope
Clinical or diagnostic use; brightfield/H&E; very different magnifications or stains without re-validation.

## Limitations
Single dataset, single cell line; ~5–6% label ambiguity sets an F1 ceiling; YOLO is the weaker out-of-domain choice.

## Risks (ISO 14971-style, informal)
| Hazard | Control | Status |
|---|---|---|
| Biased counts on new assay | Re-tune conf, validate before use | Open |
| Count bias -5 over 3853 | Reported | Low |

## Verification evidence (IEC 62304 language)
Benchmark harness outputs, `runs/*/eval_results.json`, REPORT.md. Code-path tests (`tests/`) and CI exist; they do not measure model accuracy.

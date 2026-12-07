# Architecture overview — MicroCC

## Purpose
Count nuclei in fluorescence microscopy images by detection: one box per nucleus, count = number of boxes. Research/bioimage tool; not a medical device.

## Data flow
```
BBBC039 (200 U2OS Hoechst fields, 520x696)
  -> semantic masks -> watershed instance masks -> tight boxes (fragments < 25 px² dropped)
  -> split 160 train / 40 val (seed 0)  [official BBBC039 split used for 3-seed runs]
  -> detector (YOLOv8s 1280 px | RT-DETR-L 960 | Faster R-CNN | RetinaNet | FCOS) or segmenter (Cellpose, StarDist)
  -> per-model confidence sweep -> count = len(boxes) at tuned conf
  -> one torchmetrics harness: mAP@50/75, mAR@500, F1@0.5, count MAE/MAPE
```

## Layout (top level)
| Path | Role |
|---|---|
| `bbbc039/`, `bbbc039_meta/` | Data prep, training/eval scripts, usage notebook (`usage_example.ipynb`, Colab) |
| `dataset/`, `dataset_official/`, `labels/`, `mask/` | Prepared data, official split, labels |
| `compare/` | Cross-model benchmark (`results.json`, `RESULTS.md`) |
| `runs/` | Training runs (detect, count_head, `eval_results.json`) |
| `showcase/` | Figures used in README |
| `REPORT.md` | Technical report, findings §2.x, limitations §3, follow-ups §4, robustness roadmap §5 |

## Key design findings
- Architecture is not the lever in-domain; detection caps, label quality and confidence threshold are.
- Robustness differs: zero-shot DSB2018 F1@0.5 RT-DETR-L 0.80 vs YOLOv8s 0.67.
- Global threshold is a hard baseline; three attempts to learn better failed.

## Risk view (informal)
| Hazard | Control |
|---|---|
| Miscounts on out-of-domain stain/modality | Documented transfer limits (H&E/brightfield breaks) |
| Wrong confidence after swapping model | Per-model tuned conf |
| Label noise (5–6% inter-labeller disagreement) | Reported as F1 ceiling |

## Verification
Verification: `tests/test_synthetic.py` (10 synthetic-data tests, CPU) and `.github/workflows/tests.yml`; script-style checks in `bbbc039/test_*.py` need the real dataset. Model evidence is the benchmark harness and `eval_results.json`.

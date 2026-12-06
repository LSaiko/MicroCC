# CLAUDE.md — MicroCC

Nucleus counting by detection on BBBC039 (YOLOv8s headline) plus a 7-model benchmark. See `README.md`, `REPORT.md`, `MODEL_CARD.md`, `overview_architecture.md`.

## Claude role
**Reviewer / maintainer only.** No Anthropic API call. Claude helps with code, harness checks and docs.
- NEVER: quote a result not in `REPORT.md`, `compare/RESULTS.md`, `runs/*/eval_results.json` or README. Unknown = `TODO`.
- NEVER: compare detectors at a fixed confidence; calibration is per-model (optimal 0.40–0.70).
- ALWAYS audit `max_det` / `detections_per_img` / `topk_candidates` before benchmarking dense counting (COCO defaults clip recall at ~100 nuclei/image).
- NEVER commit raw BBBC039 data or new weights without checking `.gitattributes`/size.

## Confidence
Counting uses a per-model tuned confidence (YOLOv8s 0.40). Portfolio three-band routing (HIGH >= 0.80, AMBIGUOUS 0.55–0.79, LOW < 0.55) is **not implemented**; counts come from one global threshold. Per-image threshold learning was tried and failed (REPORT §2.6).

## Hardware
RTX 5060 8 GB: YOLOv8s 1280 px batch 4 (5.4 GB); RT-DETR-L 960 px batch 4 (1280 OOMs).

## Regulatory language (IEC 62304 / ISO 14971)
Research/bioimage-analysis code, not a medical or diagnostic device. Lifecycle/risk wording is design awareness only.

## Palette
`#22d3ee`, `#f97316`, `#94a3b8` for new charts.

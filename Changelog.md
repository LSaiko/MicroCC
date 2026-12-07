# Changelog — MicroCC

Newest first; dates from git history (29 commits, 2026-09-07 to 2026-09-09).

## Unreleased (branch `ci/add-tests-and-ci`)
- Tests: `tests/test_synthetic.py` (10 pytest tests, synthetic data, CPU; masks_to_yolo, count_head, build_dataset helpers) and GitHub Actions `tests.yml`. Existing `bbbc039/test_*.py` are script-style and need the real dataset; unchanged.

## Docs (branch `docs/claude-docs-and-model-cards`)
- Docs: add `CLAUDE.md`, `overview_architecture.md`, `MODEL_CARD.md`, this changelog.

## 2026-09-09
- REPORT §5 robustness / multi-dataset roadmap.
- Follow-ups F (StarDist) and G (equal-effort torchvision retrain).

## 2026-09-08
- Follow-ups A–E, H, H2: 3-seed official-split run, cross-dataset DSB2018, NMS-free test, label-vs-model residual, learned threshold, count-native density model, count-consistency loss (negative).

## 2026-09-07
- Initial BBBC039 YOLOv8 cell counter: data prep, training, evaluation, Colab usage notebook.
- Comparison study: YOLOv8s, Faster R-CNN, RetinaNet, RT-DETR-L, FCOS; significance analysis; README trade-off tables.

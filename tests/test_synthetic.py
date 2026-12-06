"""CPU-only tests on synthetic data: no BBBC039, no weights, no downloads.

The script-style checks in bbbc039/test_*.py need the real dataset and are kept as-is.
"""
import cv2
import numpy as np
import pytest
import segmentation_models_pytorch as smp
import torch

import build_dataset
import count_head
from masks_to_yolo import instances, mask_to_yolo_lines


def test_instance_mask_gives_one_box_per_label():
    m = np.zeros((100, 100), np.uint16)
    m[10:30, 10:40] = 7
    for i, v in enumerate((21, 40, 55, 88, 120)):
        m[60:72, 5 + i * 15: 17 + i * 15] = v
    lines = mask_to_yolo_lines(m)
    assert len(lines) == 6
    cls, cx, cy, w, h = lines[0].split()
    assert cls == "0"
    assert (float(cx), float(cy), float(w), float(h)) == pytest.approx((0.25, 0.20, 0.30, 0.20))


def test_empty_and_tiny_masks_yield_no_boxes():
    assert mask_to_yolo_lines(np.zeros((50, 50), np.uint8)) == []
    noisy = np.zeros((50, 50), np.uint16)
    noisy[0:2, 0:2] = 3
    assert mask_to_yolo_lines(noisy) == []


def test_binary_mask_uses_connected_components():
    b = np.zeros((60, 60), np.uint8)
    b[5:20, 5:20] = 255
    b[35:55, 35:55] = 255
    assert len(list(instances(b))) == 2


def test_semantic_mask_splits_two_nuclei_and_includes_boundary_ring():
    sem = np.zeros((80, 80), np.uint8)
    sem[10:28, 10:28] = 1
    sem[9, 9:29] = 2
    sem[40:64, 40:70] = 1
    sem[39, 40:71] = 2
    lines = mask_to_yolo_lines(sem)
    assert len(lines) == 2
    assert float(lines[0].split()[4]) * 80 >= 18


def test_rgba_mask_label_channel():
    rgba = np.zeros((80, 80, 4), np.uint8)
    rgba[..., 3] = 255
    rgba[10:30, 10:30, 2] = 1
    rgba[45:70, 45:70, 2] = 1
    assert len(mask_to_yolo_lines(rgba)) == 2


def test_density_map_conserves_mass_and_handles_empty():
    pts = [(50, 40), (120, 200), (300, 100), (10, 10)]
    assert count_head.density_map(pts, 320, 256).sum() == pytest.approx(len(pts), abs=1e-4)
    assert count_head.density_map([], 320, 256).sum() == 0.0


def test_density_dataset_target_integrates_to_count(tmp_path):
    (tmp_path / "images" / "val").mkdir(parents=True)
    (tmp_path / "labels" / "val").mkdir(parents=True)
    cv2.imwrite(str(tmp_path / "images" / "val" / "a.png"),
                np.random.RandomState(0).randint(0, 255, (256, 320), dtype=np.uint8))
    boxes = [(0.2, 0.3), (0.5, 0.5), (0.8, 0.6)]
    (tmp_path / "labels" / "val" / "a.txt").write_text(
        "\n".join(f"0 {x} {y} 0.05 0.05" for x, y in boxes))
    x, d, cnt = count_head.DensityDataset(tmp_path, "val", train=False)[0]
    assert float(cnt) == 3
    assert d.shape[-2:] == (x.shape[-2] // count_head.POOL, x.shape[-1] // count_head.POOL)
    assert float(d.sum()) / count_head.SCALE == pytest.approx(3, abs=1e-2)


def test_dmap_pools_to_density_grid_and_is_nonnegative():
    model = smp.Unet("resnet18", encoder_weights=None, in_channels=3, classes=1).eval()
    x = torch.randn(1, 3, 64, 96)
    with torch.no_grad():
        p = count_head.dmap(model, x)
    assert p.shape == (1, 1, 64 // count_head.POOL, 96 // count_head.POOL)
    assert float(p.min()) >= 0.0


def test_fluoro_to_rgb_is_green_only_uint8():
    rgb = build_dataset.fluoro_to_rgb(np.arange(0, 400, dtype=np.uint16).reshape(20, 20))
    assert rgb.dtype == np.uint8 and rgb.shape == (20, 20, 3)
    assert rgb[..., 0].max() == 0 and rgb[..., 2].max() == 0 and rgb[..., 1].max() == 255


def test_load_split_names_reads_stems(tmp_path):
    (tmp_path / "training.txt").write_text("img_a.tif\nimg_b.tif\n\n")
    (tmp_path / "test.txt").write_text("img_c.tif\n")
    assert build_dataset.load_split_names(tmp_path) == {
        "train": {"img_a", "img_b"}, "test": {"img_c"}}

"""Local SAM 3 masks (runs in the SAM 3 venv on a GPU)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sam3 = pytest.importorskip("sam3")

from inference.perception.segmentation import Segmenter  # noqa: E402

CHECKPOINT_DIR = Path(
    os.environ.get("SAM3_CHECKPOINT_DIR", "/home/scc/pb24261876/ws/third_party_eval/checkpoints/sam3")
)
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not (CHECKPOINT_DIR / "sam3.pt").is_file(), reason="needs a GPU and SAM 3"
)


@pytest.fixture(scope="module")
def segmenter():
    return Segmenter(str(CHECKPOINT_DIR), "cuda")


def test_a_box_prompt_segments_the_object_in_the_box(segmenter):
    rng = np.random.default_rng(0)
    height, width = 360, 640
    v, u = np.mgrid[0:height, 0:width]
    background = 110 + 20 * np.sin(u / 23.0) * np.cos(v / 17.0)
    rgb = np.clip(background[..., None] + rng.normal(0, 4, (height, width, 3)), 0, 255)
    ellipse = ((u - 220) / 70.0) ** 2 + ((v - 190) / 45.0) ** 2 <= 1.0
    rgb[ellipse] = (200, 40, 30)
    rgb[100:260, 420:520] = (30, 60, 190)  # a distractor next to it
    mask = segmenter.segment(rgb.astype(np.uint8), box_xyxy=np.array([140.0, 135.0, 300.0, 245.0]))
    assert mask.shape == (height, width) and mask.dtype == bool
    iou = (mask & ellipse).sum() / (mask | ellipse).sum()
    assert iou > 0.9


def test_a_text_prompt_segments_the_named_object(segmenter):
    from PIL import Image

    image = Image.open(Path(sam3.__file__).parents[1] / "assets" / "images" / "truck.jpg").convert("RGB")
    rgb = np.asarray(image)
    mask = segmenter.segment(rgb, text="truck")
    assert mask.shape == rgb.shape[:2] and mask.dtype == bool
    assert mask.mean() > 0.05
    assert not segmenter.segment(rgb, text="truck", box_xyxy=np.array([0.0, 0.0, 5.0, 5.0])).any()

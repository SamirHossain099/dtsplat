"""Frames must come from the requested split even when file names repeat across splits."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from dts.tsplus_bridge import attach_times


def make_scene(root):
    for k, (split, time, alpha) in enumerate((("train", 0.1, 255), ("test", 0.5, 128), ("val", 0.9, 0))):
        (root / split).mkdir()
        Image.fromarray(np.full((4, 4, 4), alpha, np.uint8)).save(root / split / "r_000.png")
        (root / f"transforms_{split}.json").write_text(
            json.dumps({"frames": [{"file_path": f"./{split}/r_000", "time": time}]}))


@pytest.mark.parametrize("split,time,alpha", [("train", 0.1, 1.0), ("test", 0.5, 128 / 255), ("val", 0.9, 0.0)])
def test_time_and_mask_come_from_the_split(tmp_path, split, time, alpha):
    make_scene(tmp_path)
    cam = SimpleNamespace(image_name="r_000")
    attach_times([cam], tmp_path, split, load_alpha=True)
    assert cam.time == time
    assert float(cam.gt_alpha.mean()) == pytest.approx(alpha, abs=1e-5)


def test_missing_frame_is_an_error(tmp_path):
    make_scene(tmp_path)
    with pytest.raises(KeyError):
        attach_times([SimpleNamespace(image_name="r_999")], tmp_path, "train")

# SPDX-License-Identifier: Apache-2.0
"""The stream fingerprint identifies frames (image id, sequence id, frame index), not pixels; the optional image content
digest (`uavsl run --hash-images`) covers the image files and is checked by `uavsl validate`."""
import json
import os
import shutil

import numpy as np

from uav_shiftlab.backends.mock.synthetic import make_dataset
from uav_shiftlab.cli import main
from uav_shiftlab.core.runner import RunStore
from uav_shiftlab.core.stream import StreamManifest
from uav_shiftlab.reproducibility.run_config import config_id


def write_images(root, coco, imgs):
    for im in coco["images"]:
        p = os.path.join(root, im["file_name"])
        os.makedirs(os.path.dirname(p), exist_ok=True)
        np.save(p, imgs[im["file_name"]])
        os.replace(p + ".npy", p)


def test_fingerprint_is_frame_identity_and_digest_covers_content(tmp_path):
    coco, imgs = make_dataset(frames=4)
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    write_images(a, coco, imgs)
    shutil.copytree(a, b)
    sa, sb = StreamManifest.from_coco(coco, a), StreamManifest.from_coco(coco, b)
    assert sa.fingerprint() == sb.fingerprint()
    assert sa.image_content_digest() == sb.image_content_digest()           # moved directory, same bytes
    with open(sb.frames[5].path, "r+b") as f:                                # change pixel bytes in one file
        f.seek(-1, 2)
        f.write(b"\x01")
    assert sa.fingerprint() == sb.fingerprint()                              # identity unchanged ...
    da, db = sa.image_content_digest(), sb.image_content_digest()            # ... content digest changed
    assert da["stream"] != db["stream"]
    changed = [s for s in da["per_sequence"] if da["per_sequence"][s] != db["per_sequence"][s]]
    assert changed == [sb.frames[5].seq_id]


def test_validate_checks_recorded_image_content(tmp_path, capsys):
    coco, imgs = make_dataset(frames=3)
    root = str(tmp_path / "images")
    write_images(root, coco, imgs)
    st = StreamManifest.from_coco(coco, root)
    cfg = {"method": "x", "stream_fingerprint": st.fingerprint(), "image_content": st.image_content_digest()}
    d = str(tmp_path / "run")
    store = RunStore(d)
    store.write_config(cfg)
    json.dump({"sha256": {}, "inputs": {}, "run_config": cfg, "config_id": config_id(cfg),
               "declared_frames": st.frame_identities(), "image_root": root,
               "image_files": [os.path.relpath(f.path, root) for f in st.frames]},
              open(os.path.join(d, "manifest.json"), "w"))
    assert main(["validate", d]) == 0
    moved = str(tmp_path / "moved")
    shutil.move(root, moved)
    assert main(["validate", d, "--images", moved]) == 0                     # moved, same content
    with open(os.path.join(moved, coco["images"][0]["file_name"]), "r+b") as f:
        f.seek(-1, 2)
        f.write(b"\x02")
    assert main(["validate", d, "--images", moved]) == 1
    assert "image content unchanged:        False" in capsys.readouterr().out

# SPDX-License-Identifier: Apache-2.0
"""P3 (boundary policy) derives the expected sequence boundaries from the declared stream and counts the events.

Includes the two counterexamples reported for v1.0.0, which passed its P3 check: a repeated sequence_start event, and a
sequence change where both the boundary flag and the event are missing."""
import copy
import json
import os

import pytest

from uav_shiftlab.backends.mock.methods import AdaptiveThreshold
from uav_shiftlab.backends.mock.synthetic import make_dataset
from uav_shiftlab.cli import main
from uav_shiftlab.core.runner import OnlineRunner
from uav_shiftlab.core.stream import StreamManifest
from uav_shiftlab.protocols.audit import audit_trace, check_p3


@pytest.fixture(scope="module")
def data():
    coco, imgs = make_dataset(frames=6)
    st = StreamManifest.from_coco(coco, "")
    tr = OnlineRunner(AdaptiveThreshold(), st, lambda p: imgs[p]).run()
    return coco, imgs, st, tr


def boundary_frames(tr):
    return [f for f in tr["frames"] if f["boundary"]]


def p3_fails(tr):
    rep = audit_trace(tr)
    return not rep["P3_boundary_policy"]["pass"] and not rep["pass"]


def test_correct_trace_passes_and_boundaries_come_from_the_manifest(data):
    _, _, st, tr = data
    assert audit_trace(tr)["pass"]
    starts = [k for k, s in enumerate(st.frames) if k == 0 or s.seq_id != st.frames[k - 1].seq_id]
    assert [f["i"] for f in boundary_frames(tr)] == starts == [0, 6, 12]


def test_counterexample_repeated_sequence_start_event(data):
    tr = copy.deepcopy(data[3])
    boundary_frames(tr)[1]["events"].insert(0, "sequence_start")
    assert p3_fails(tr)


def test_counterexample_boundary_flag_and_event_both_missing(data):
    tr = copy.deepcopy(data[3])
    f = boundary_frames(tr)[1]
    f["boundary"] = False
    f["events"].remove("sequence_start")
    assert p3_fails(tr)


def test_spurious_boundary_inside_a_sequence(data):
    tr = copy.deepcopy(data[3])
    f = tr["frames"][3]                      # inside the first sequence; flag and event forged together
    f["boundary"] = True
    f["events"].insert(0, "sequence_start")
    assert p3_fails(tr)


def test_sequence_start_after_predict(data):
    tr = copy.deepcopy(data[3])
    ev = boundary_frames(tr)[1]["events"]
    ev.remove("sequence_start")
    ev.insert(ev.index("predict") + 1, "sequence_start")
    assert p3_fails(tr)


def test_recorded_sequence_id_must_match_the_manifest(data):
    tr = copy.deepcopy(data[3])
    tr["frames"][2]["seq"] = "S02"
    rep = audit_trace(tr)
    assert not rep["P3_boundary_policy"]["pass"] and not rep["P4_stream_integrity"]["pass"]


def test_p3_fails_without_declared_sequences(data):
    tr = copy.deepcopy(data[3])
    del tr["declared_frames"]
    res = check_p3(tr)
    assert not res["pass"] and "declared sequence ids unavailable" in res["violations"][0]["detail"]


def test_total_number_of_events_is_checked(data):
    tr = copy.deepcopy(data[3])
    tr["frames"][0]["events"].append("sequence_start")
    res = check_p3(tr)
    assert any("in total" in v.get("detail", "") for v in res["violations"])


def _old_style_run(tmp_path, data):
    """A run directory as written by v1.0.0: the manifest has no declared_frames."""
    coco, imgs, st, _ = data
    d = str(tmp_path / "run")
    OnlineRunner(AdaptiveThreshold(), st, lambda p: imgs[p]).run(run_dir=d, checkpoint_every=5)
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"runner": "x", "declared_stream": st.image_ids(), "stream_fingerprint": st.fingerprint(),
                   "boundary_policy": dict(AdaptiveThreshold.boundary_policy)}, f)
    split = str(tmp_path / "split.json")
    json.dump(coco, open(split, "w"))
    return d, split


def test_cli_audit_of_an_old_run_needs_the_split_file(tmp_path, data):
    d, split = _old_style_run(tmp_path, data)
    assert main(["audit", d]) == 1                              # P3 cannot be checked independently
    assert main(["audit", d, "--coco", split]) == 0            # declared stream rebuilt from the split file
    assert json.load(open(os.path.join(d, "audit.json")))["pass"]


def test_cli_audit_rejects_a_split_file_that_does_not_reproduce_the_stream(tmp_path, data):
    d, split = _old_style_run(tmp_path, data)
    coco = json.load(open(split))
    for im in coco["images"]:
        if im["video"] == "S02":
            im["video"] = "S03"                                 # relabelled sequences -> other fingerprint
    json.dump(coco, open(split, "w"))
    with pytest.raises(SystemExit, match="stream fingerprint"):
        main(["audit", d, "--coco", split])

# SPDX-License-Identifier: Apache-2.0
"""Protocol audit of an online-TTA trace recorded by uav_shiftlab.core.runner.OnlineRunner.

Checks (docs/PROTOCOL_SPEC.md):
  P1 predict-before-update  the emitted predictions of frame t come from the state theta_{t-1}
  P2 state continuity       nothing changes the state between frames; boundary changes only where declared "reset"
  P3 boundary policy        exactly one sequence_start event, before predict, at every sequence boundary derived from
                            the declared stream, and none elsewhere
  P4 stream integrity       processed frames == declared stream (no duplicate, missing or reordered frame, same
                            sequence id and frame index for every image id)
  P5 single emission        exactly one emission per frame, only for that frame's image id

The declared stream is `trace["declared_frames"]` ([image_id, seq_id, frame_id] per position, written by the runner
from the stream manifest, or rebuilt for older runs by `uavsl audit RUN_DIR --coco SPLIT.json`). P3 derives the
expected boundaries from it and does not rely on the boundary flags that the runner records; without it, P3 fails.
"""
MAX_LISTED = 20


def _result(viol):
    return {"pass": not viol, "n_violations": len(viol), "violations": viol[:MAX_LISTED]}


def check_p1(trace):
    viol = []
    for f in trace["frames"]:
        ev = f["events"]
        if "adapt" in ev and ev.index("adapt") < ev.index("predict"):
            viol.append({"i": f["i"], "detail": "adapt() called before predict()"})
        elif f["state_after_predict"] != f["state_before"]:
            viol.append({"i": f["i"], "detail": "predict() changed the method state"})
    return _result(viol)


def check_p2(trace):
    viol, policy = [], trace.get("boundary_policy") or {}
    frames = trace["frames"]
    for prev, f in zip(frames, frames[1:]):
        post_prev = prev["state_post"]
        if f["state_pre"] != post_prev:
            viol.append({"i": f["i"], "detail": "state changed between frames outside the runner"})
        pre = f["state_before"]
        for comp, h in pre.items():
            if post_prev.get(comp) == h:
                continue
            if f.get("boundary") and policy.get(comp) == "reset":
                continue
            viol.append({"i": f["i"], "image_id": f["image_id"], "component": comp,
                         "detail": "state at frame start differs from the end of the previous frame"
                                   + (" (sequence boundary, policy keep)" if f.get("boundary") else "")})
    return _result(viol)


def check_p3(trace):
    declared = trace.get("declared_frames")
    if not declared:
        return _result([{"detail": "declared sequence ids unavailable: the boundaries cannot be derived independently "
                                   "(for runs of UAV-ShiftLab < 1.1: uavsl audit RUN_DIR --coco SPLIT.json)"}])
    seq_of = {int(iid): sid for iid, sid, _ in declared}
    viol, prev_seq, n_expected, n_events = [], None, 0, 0
    for k, f in enumerate(trace["frames"]):
        ev = f["events"]
        if f["image_id"] not in seq_of:
            viol.append({"i": f["i"], "detail": "frame not in the declared stream"})
            continue
        seq = seq_of[f["image_id"]]
        expected = k == 0 or seq != prev_seq          # independent of the recorded `boundary` flag
        prev_seq = seq
        n = ev.count("sequence_start")
        n_expected += expected
        n_events += n
        if n != int(expected):
            viol.append({"i": f["i"], "detail": f"{n} sequence_start events, expected {int(expected)}"
                                                + (" (declared sequence boundary)" if expected else "")})
        elif expected and "predict" in ev and ev.index("sequence_start") > ev.index("predict"):
            viol.append({"i": f["i"], "detail": "sequence_start event after predict()"})
        if bool(f.get("boundary")) != expected:
            viol.append({"i": f["i"], "detail": "recorded boundary flag disagrees with the declared stream"})
        if f.get("seq", seq) != seq:
            viol.append({"i": f["i"], "detail": f"recorded sequence {f.get('seq')!r}, declared {seq!r}"})
    if n_events != n_expected:
        viol.append({"detail": f"{n_events} sequence_start events in total, {n_expected} declared sequence starts"})
    return _result(viol)


def check_p4(trace):
    seen = [f["image_id"] for f in trace["frames"]]
    declared = list(trace["declared_stream"])
    viol = []
    dup = sorted({x for x in seen if seen.count(x) > 1})
    if dup:
        viol.append({"detail": "duplicate frames", "image_ids": dup})
    missing = sorted(set(declared) - set(seen))
    if missing:
        viol.append({"detail": "declared frames never processed", "image_ids": missing})
    extra = sorted(set(seen) - set(declared))
    if extra:
        viol.append({"detail": "frames not in the declared stream", "image_ids": extra})
    if not viol and seen != declared:
        viol.append({"detail": "frames processed in a different order than declared"})
    ident = {int(iid): [sid, int(fid)] for iid, sid, fid in trace.get("declared_frames") or []}
    wrong = sorted(f["image_id"] for f in trace["frames"] if f["image_id"] in ident and "seq" in f
                   and [f["seq"], f.get("frame_id")] != ident[f["image_id"]])
    if wrong:
        viol.append({"detail": "sequence id or frame index differs from the declared stream", "image_ids": wrong})
    return _result(viol)


def check_p5(trace):
    viol = []
    for f in trace["frames"]:
        if f["events"].count("emit") != 1:
            viol.append({"i": f["i"], "detail": f"{f['events'].count('emit')} emissions"})
        if f["emitted"]["n"] and f["emitted"]["image_ids"] != [f["image_id"]]:
            viol.append({"i": f["i"], "detail": "predictions emitted for another image id"})
    return _result(viol)


CHECKS = {"P1_predict_before_update": check_p1, "P2_state_continuity": check_p2, "P3_boundary_policy": check_p3,
          "P4_stream_integrity": check_p4, "P5_single_emission": check_p5}


def audit_trace(trace) -> dict:
    res = {name: fn(trace) for name, fn in CHECKS.items()}
    res["pass"] = all(r["pass"] for r in res.values())
    return res

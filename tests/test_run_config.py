# SPDX-License-Identifier: Apache-2.0
"""A run directory is bound to its configuration: a resume (or a repeated command on a completed run) with a different
result-defining option is refused before any file changes; operational changes are allowed and logged."""
import json
import os

import pytest

from uav_shiftlab.backends.mock.methods import AdaptiveThreshold
from uav_shiftlab.backends.mock.synthetic import make_dataset
from uav_shiftlab.cli import (RUN_OPERATIONAL_OPTIONS, RUN_OTHER_OPTIONS, RUN_RESULT_OPTIONS, build_parser,
                              requested_run_config)
from uav_shiftlab.core.runner import OnlineRunner, RunStore
from uav_shiftlab.core.stream import StreamManifest
from uav_shiftlab.reproducibility.run_config import ResumeConfigError, config_id


@pytest.fixture(scope="module")
def data():
    coco, imgs = make_dataset(frames=8)
    return coco, imgs, StreamManifest.from_coco(coco, "")


BASE = {"schema": "test", "method": "adaptive_threshold", "tta_config": {"lr": 1e-4, "ema": 0.996},
        "overrides": None, "seed": 0, "order": "original", "limit_per_seq": 0, "frozen": False, "violation": "none",
        "inputs_sha256": {"weights": "w0", "init_adapters": None}, "stream_fingerprint": "fp",
        "checkpoint_every": 4, "snapshot_every": 0, "threads": 0,
        "code": {"version": "1.1.0", "git_commit": "c0", "git_dirty": False}, "image_content": None}


def cfg(**changes):
    out = json.loads(json.dumps(BASE))
    for k, v in changes.items():
        node, *path = k.split("__")
        if path:
            out[node][path[0]] = v
        else:
            out[k] = v
    return out


def runner(data):
    _, imgs, st = data
    return OnlineRunner(AdaptiveThreshold(), st, lambda p: imgs[p])


def strip(trace):
    return [{k: v for k, v in f.items() if k != "sec"} for f in trace["frames"]]


def interrupted(data, d, config, stop=6):
    assert runner(data).run(run_dir=d, checkpoint_every=4, stop_after=stop, run_config=config) is None
    return len(RunStore(d).records()), os.path.getmtime(os.path.join(d, RunStore.CKPT))


def test_config_is_written_and_resume_with_the_same_config_is_identical(data, tmp_path):
    ref = runner(data).run()
    d = str(tmp_path / "run")
    interrupted(data, d, cfg())
    assert RunStore(d).read_config() == cfg()
    res = runner(data).run(run_dir=d, checkpoint_every=4, run_config=cfg())
    assert strip(res) == strip(ref)


@pytest.mark.parametrize("change", [
    {"overrides": {"lr": 1e-3}}, {"tta_config__lr": 1e-3}, {"frozen": True}, {"violation": "adapt_before_predict"},
    {"seed": 1}, {"order": "reverse"}, {"limit_per_seq": 5}, {"inputs_sha256__init_adapters": "a1"},
    {"inputs_sha256__weights": "w1"}, {"method": "tent"}])
def test_resume_with_a_different_result_defining_option_is_refused(data, tmp_path, change):
    d = str(tmp_path / "run")
    n, mtime = interrupted(data, d, cfg())
    field = next(iter(change)).replace("__", ".")
    with pytest.raises(ResumeConfigError, match=field.split(".")[0]):
        runner(data).run(run_dir=d, checkpoint_every=4, run_config=cfg(**change))
    assert len(RunStore(d).records()) == n                                   # nothing was changed
    assert os.path.getmtime(os.path.join(d, RunStore.CKPT)) == mtime
    assert RunStore(d).read_config() == cfg()


def test_operational_changes_are_allowed_and_logged(data, tmp_path):
    ref = runner(data).run()
    d = str(tmp_path / "run")
    interrupted(data, d, cfg())
    res = runner(data).run(run_dir=d, checkpoint_every=2, run_config=cfg(checkpoint_every=2, threads=2))
    assert strip(res) == strip(ref)
    log = json.load(open(os.path.join(d, RunStore.RESUMES)))
    assert log[0]["operational_changes"] == {"checkpoint_every": [4, 2], "threads": [0, 2]}


def test_completed_run_with_another_config_is_refused_not_skipped(data, tmp_path):
    d = str(tmp_path / "run")
    a = runner(data).run(run_dir=d, checkpoint_every=4, run_config=cfg())
    with pytest.raises(ResumeConfigError, match="frozen"):
        runner(data).run(run_dir=d, checkpoint_every=4, run_config=cfg(frozen=True))
    b = runner(data).run(run_dir=d, checkpoint_every=4, run_config=cfg())     # same config: skipped, not recomputed
    assert strip(a) == strip(b)


def test_code_change_is_refused_unless_allowed_and_then_logged(data, tmp_path):
    d = str(tmp_path / "run")
    interrupted(data, d, cfg())
    new_code = cfg(code__git_commit="c1")
    with pytest.raises(ResumeConfigError, match="code.git_commit"):
        runner(data).run(run_dir=d, checkpoint_every=4, run_config=new_code)
    runner(data).run(run_dir=d, checkpoint_every=4, run_config=new_code, allow_code_change=True)
    log = json.load(open(os.path.join(d, RunStore.RESUMES)))
    assert log[0]["code_changes"] == {"git_commit": ["c0", "c1"]}


def test_recorded_image_digest_must_match(data, tmp_path):
    d = str(tmp_path / "run")
    interrupted(data, d, cfg(image_content={"stream": "h0"}))
    with pytest.raises(ResumeConfigError, match="image_content"):
        runner(data).run(run_dir=d, checkpoint_every=4, run_config=cfg(image_content={"stream": "h1"}))


def test_run_directory_without_recorded_config_is_refused(data, tmp_path):
    d = str(tmp_path / "run")
    interrupted(data, d, None)                       # as written by UAV-ShiftLab < 1.1
    with pytest.raises(ResumeConfigError, match="no recorded run configuration"):
        runner(data).run(run_dir=d, checkpoint_every=4, run_config=cfg())


def test_checkpoint_of_another_config_is_refused(data, tmp_path):
    d = str(tmp_path / "run")
    interrupted(data, d, cfg())
    RunStore(d).write_config(cfg(seed=7))            # config file replaced behind the run's back
    with pytest.raises(ResumeConfigError, match="checkpoint"):
        runner(data).run(run_dir=d, checkpoint_every=4, run_config=cfg(seed=7))


# ----------------------------------------------------------------------------------- uavsl run -> run configuration
def _run_options():
    sub = next(a for a in build_parser()._actions if a.dest == "cmd")
    return {a.dest for a in sub.choices["run"]._actions if a.dest != "help"}


def test_every_option_of_uavsl_run_is_classified():
    assert _run_options() == set(RUN_RESULT_OPTIONS) | set(RUN_OPERATIONAL_OPTIONS) | set(RUN_OTHER_OPTIONS)


def _requested(argv, tmp_path, coco):
    """requested_run_config as cmd_run builds it, without Detectron2 (profiles and inputs are files in tmp_path)."""
    a = build_parser().parse_args(argv)
    stream = StreamManifest.from_coco(coco, a.images, order=a.order, limit_per_seq=a.limit_per_seq)
    prof = tmp_path / f"{a.method}.yaml"
    prof.write_text(a.method)
    tcfg = dict({"method": a.method, "lr": 1e-4}, **(json.loads(a.overrides) if a.overrides else {}))
    files = {"tta_profile": str(prof), "split_json": a.coco,
             "init_adapters": os.path.abspath(a.init_adapters) if a.init_adapters else None}
    return requested_run_config(a, stream, tcfg, files)


def test_result_defining_options_change_the_config_id_and_operational_ones_do_not(data, tmp_path):
    coco = data[0]
    split, split2, adapters = tmp_path / "split.json", tmp_path / "split2.json", tmp_path / "adapters.pth"
    split.write_text(json.dumps(coco))
    split2.write_text(json.dumps(coco) + " ")
    adapters.write_bytes(b"adapters")
    base = ["run", "--method", "mean_teacher", "--coco", str(split), "--images", "img", "--assets-root", "assets",
            "--out", "runs/a"]
    ref = config_id(_requested(base, tmp_path, coco))
    result = {"method": ["--method", "tent"], "coco": ["--coco", str(split2)], "order": ["--order", "reverse"],
              "seed": ["--seed", "1"], "limit_per_seq": ["--limit-per-seq", "3"],
              "init_adapters": ["--init-adapters", str(adapters)], "overrides": ["--overrides", '{"lr": 0.001}'],
              "frozen": ["--frozen"], "violation": ["--violation", "adapt_before_predict"]}
    other = {"checkpoint_every": ["--checkpoint-every", "7"], "snapshot_every": ["--snapshot-every", "100"],
             "threads": ["--threads", "2"], "images": ["--images", "elsewhere"], "out": ["--out", "runs/b"],
             "assets_root": ["--assets-root", "other"], "allow_test": ["--allow-test"],
             "allow_code_change": ["--allow-code-change"], "hash_images": ["--hash-images"]}
    assert set(result) == set(RUN_RESULT_OPTIONS)
    assert set(other) == set(RUN_OPERATIONAL_OPTIONS) | set(RUN_OTHER_OPTIONS)
    for opt, extra in result.items():
        assert config_id(_requested(base + extra, tmp_path, coco)) != ref, opt
    for opt, extra in other.items():
        assert config_id(_requested(base + extra, tmp_path, coco)) == ref, opt

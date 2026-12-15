# SPDX-License-Identifier: Apache-2.0
"""Run configurations: the complete, resolved configuration that defines the result of an online run.

A run directory is bound to the configuration it was started with. The configuration is written to run_config.json
when the run starts, its identifier is stored in every checkpoint, and every later invocation on the same directory
(resume after an interruption, or the same command after the run has completed) must request a compatible
configuration; otherwise it is refused with the list of the fields that differ.

Fields
  result-defining  every field except the ones below; any difference is refused
  operational      OPERATIONAL fields (checkpoint interval, snapshot interval, CPU threads): allowed to change on a
                   resume, and every change is logged in resume_log.json
  code             version and git commit of the package: a change is refused unless explicitly allowed
                   (allow_code_change=True, `uavsl run --allow-code-change`), and an allowed change is logged
  image_content    optional digest of the image files (`uavsl run --hash-images`); compared whenever it was
                   recorded when the run started
"""
import hashlib
import json

SCHEMA = "uav_shiftlab.run_config/1"
OPERATIONAL = ("checkpoint_every", "snapshot_every", "threads")
SPECIAL = ("code", "image_content")


class ResumeConfigError(ValueError):
    """An invocation requested a configuration that is incompatible with the one recorded in the run directory."""


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def result_part(cfg: dict) -> dict:
    return {k: v for k, v in cfg.items() if k not in OPERATIONAL and k not in SPECIAL}


def config_id(cfg: dict) -> str:
    """SHA-256 of the result-defining fields (canonical JSON). Operational fields, code and image digests excluded."""
    return hashlib.sha256(canonical(result_part(cfg)).encode()).hexdigest()


def _flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict) and v:
            out.update(_flat(v, key + "."))
        else:
            out[key] = v
    return out


def diff(recorded: dict, requested: dict, keys=None) -> dict:
    """{field: (recorded, requested)} for every differing (nested) field; JSON round trip so tuples equal lists."""
    a, b = json.loads(canonical(recorded)), json.loads(canonical(requested))
    if keys is not None:
        a, b = {k: a.get(k) for k in keys}, {k: b.get(k) for k in keys}
    fa, fb = _flat(a), _flat(b)
    return {k: (fa.get(k), fb.get(k)) for k in sorted(set(fa) | set(fb)) if fa.get(k) != fb.get(k)}


def check_compatible(recorded: dict, requested: dict, allow_code_change=False) -> dict:
    """Raises ResumeConfigError if `requested` may not continue a run started with `recorded`.
    Returns the allowed changes ({"operational": {...}, "code": {...}}, empty dicts if none) for the resume log."""
    problems = diff(result_part(recorded), result_part(requested))
    if recorded.get("image_content") is not None:
        problems.update({f"image_content.{k}": v for k, v in
                         diff(recorded["image_content"], requested.get("image_content") or {}).items()})
    code = diff(recorded.get("code") or {}, requested.get("code") or {}, keys=("version", "git_commit"))
    if code and not allow_code_change:
        problems.update({f"code.{k}": v for k, v in code.items()})
    if problems:
        lines = "\n".join(f"  {k}: recorded {v[0]!r}, requested {v[1]!r}" for k, v in problems.items())
        raise ResumeConfigError("the requested configuration differs from the one this run directory was started "
                                f"with (use a new output directory for a different configuration):\n{lines}")
    return {"operational": diff({k: recorded.get(k) for k in OPERATIONAL}, {k: requested.get(k) for k in OPERATIONAL}),
            "code": code}

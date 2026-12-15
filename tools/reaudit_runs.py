# SPDX-License-Identifier: Apache-2.0
"""Re-audit recorded engine runs with the current protocol audit, without modifying the run directories.

For runs written by version 1.0 (no `declared_frames` in the manifest), the declared stream is rebuilt from the split
file named in the manifest (<coco-dir>/<split>.json) and must reproduce the recorded stream fingerprint.

  python3 tools/reaudit_runs.py --coco-dir /path/coco --out results/reaudit.json \
      --name-map S5/=e1_seeds/ RUN_DIR [RUN_DIR ...]
"""
import argparse
import json
import os
import sys

SX = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(SX, "src"))

from uav_shiftlab import __version__  # noqa: E402
from uav_shiftlab.cli import _trace  # noqa: E402
from uav_shiftlab.protocols.audit import audit_trace  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--coco-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--root", default="", help="run names are relative to this directory")
    ap.add_argument("--name-map", action="append", default=[], help="OLD=NEW prefix rename for the report (repeatable)")
    a = ap.parse_args()
    ren = [tuple(x.split("=", 1)) for x in a.name_map]
    rows = {}
    for d in sorted(a.run_dirs):
        name = os.path.relpath(d, a.root) if a.root else d
        for old, new in ren:
            if name.startswith(old):
                name = new + name[len(old):]
                break
        man = json.load(open(os.path.join(d, "manifest.json")))
        old_audit = json.load(open(os.path.join(d, "audit.json"))) if os.path.exists(os.path.join(d, "audit.json")) else {}
        try:
            rep = audit_trace(_trace(d, os.path.join(a.coco_dir, man["split"] + ".json")))
        except (SystemExit, KeyError) as e:     # KeyError: not an engine trace (e.g. runs of the original scripts)
            rows[name] = {"error": f"{type(e).__name__}: {e}"}
            print(f"{name}: ERROR {e}", flush=True)
            continue
        failed = sorted(k for k, v in rep.items() if k != "pass" and not v["pass"])
        failed_before = sorted(k for k, v in old_audit.items() if k != "pass" and not v["pass"])
        rows[name] = {"violation": man.get("violation"), "frozen": man.get("frozen"), "order": man.get("order"),
                      "pass": rep["pass"], "failed_checks": failed, "pass_v1_0": old_audit.get("pass"),
                      "failed_checks_v1_0": failed_before,
                      "p3_violations": rep["P3_boundary_policy"]["n_violations"],
                      "p4_violations": rep["P4_stream_integrity"]["n_violations"]}
        print(f"{name}: pass={rep['pass']} failed={failed} (v1.0: {old_audit.get('pass')} {failed_before})", flush=True)
    summary = {"uav_shiftlab": __version__, "n_runs": len(rows),
               "n_errors": sum("error" in r for r in rows.values()),
               "n_same_result_as_v1_0": sum(r.get("failed_checks") == r.get("failed_checks_v1_0") for r in rows.values()),
               "n_p3_failures": sum(r.get("p3_violations", 0) > 0 for r in rows.values()), "runs": rows}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(summary, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "runs"}))


if __name__ == "__main__":
    main()

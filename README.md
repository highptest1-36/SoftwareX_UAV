# UAV-ShiftLab

**An auditable and resumable framework for online test-time adaptation of UAV video object detectors.**

License: [Apache-2.0](LICENSE) (identical copy: [Licence.txt](Licence.txt); see also [NOTICE](NOTICE)).

Archived release v1.1.0 (Zenodo): https://doi.org/10.5281/zenodo.25777298 (previous release v1.0.0: https://doi.org/10.5281/zenodo.23600081)  
Source detector checkpoint and WHW source statistics (Zenodo): https://doi.org/10.5281/zenodo.23598442

Online TTA results are easy to get subtly wrong: a model may be updated on a frame before its prediction for that
frame is recorded, state may be reset (or not) at sequence boundaries without anyone noticing, frames may be
processed twice after a crash, and two methods may be compared on different stream orders. UAV-ShiftLab runs
online TTA methods frame by frame, records a complete protocol trace, audits it, and makes long GPU runs
interruptible and resumable without changing their result.

## Components

| Component | Path |
|---|---|
| Label-free stream manifests (original / reverse / permuted sequence orders, fingerprints) | `src/uav_shiftlab/core/stream.py` |
| Plugin interface (`predict` / `adapt` / declared boundary policy / state fingerprints) | `src/uav_shiftlab/core/method.py` |
| Online runner (predict → record → adapt) with protocol traces and mid-stream checkpoint/resume | `src/uav_shiftlab/core/runner.py` |
| Protocol audit P1–P5 (predict-before-update, state continuity, boundary policy, stream integrity, single emission) | `src/uav_shiftlab/protocols/audit.py` |
| Deliberate protocol violations for impact studies (adapt-before-predict, silent per-sequence reset) | `src/uav_shiftlab/protocols/violations.py` |
| Frame-by-frame trace comparison with tolerance profiles | `src/uav_shiftlab/reproducibility/trace_compare.py` |
| Run manifests (environment, code version, SHA-256 of every input) | `src/uav_shiftlab/reproducibility/manifest.py` |
| COCO-style evaluation for UAV video (class-agnostic and 3-class, tiny < 16 px, ignore regions, per sequence) | `src/uav_shiftlab/evaluation/coco_eval.py` |
| Diagnostics: windowed AP (drift), stream-order sensitivity, pseudo-label audit; fixed-reference forgetting | `src/uav_shiftlab/diagnostics/`, `tools/forgetting_eval.py` |
| Mock backend: synthetic day/night streams, toy detector and methods (NumPy only, for tests and the demo) | `src/uav_shiftlab/backends/mock/` |
| Detectron2 backend: Faster R-CNN R50-FPN with trainable FPN adapters; Source only, Mean Teacher, Tent, WHW | `src/uav_shiftlab/backends/detectron2/` |
| Command line `uavsl` (demo, run, audit, eval, compare, validate) | `src/uav_shiftlab/cli.py` |

## Quick start (CPU, no GPU, no dataset)

```bash
pip install -e ".[dev]"
python -m pytest -q            # engine, protocol audit (incl. deliberate violations), trace comparison, resume
uavsl demo --out outputs/demo  # synthetic day -> night stream, two toy methods, audit, ~10 s
```

```python
from uav_shiftlab.backends.mock.synthetic import make_dataset
from uav_shiftlab.backends.mock.methods import SourceOnly, AdaptiveThreshold
from uav_shiftlab.core.stream import StreamManifest
from uav_shiftlab.core.runner import OnlineRunner
from uav_shiftlab.protocols.audit import audit_trace
from uav_shiftlab.evaluation.coco_eval import evaluate

coco, images = make_dataset()                      # day sequence followed by two night sequences
stream = StreamManifest.from_coco(coco, image_root="")
for method in (SourceOnly(), AdaptiveThreshold()):
    runner = OnlineRunner(method, stream, load=lambda p: images[p])
    trace = runner.run()
    ap = evaluate(coco, runner.coco_detections(), modes=("agnostic",))["agnostic"]["AP50"]
    print(method.name, "AP50", ap, "protocol OK:", audit_trace(trace)["pass"])
```

The synthetic streams demonstrate the software (protocol, state handling, evaluation); they make no claim about
detection performance on real aerial video.

## Writing a method

A method implements `predict(view) -> (Detections, cache)` (must not change its state), `adapt(view, cache) ->
UpdateEvent`, `state_fingerprint()` (hashes of every state component), optionally `state_dict()` /
`load_state_dict()` for checkpoint/resume, and declares for every state component whether it is kept or reset at a
sequence boundary (`boundary_policy`). Complete examples, including `state_dict()` / `load_state_dict()`:

- `src/uav_shiftlab/backends/mock/methods.py`: `SourceOnly` and `AdaptiveThreshold` (NumPy only), with boundary
  policies, state fingerprints and checkpoint state;
- `src/uav_shiftlab/backends/detectron2/plugins.py`: the Detectron2 methods (adapters, teacher, optimizer, method
  statistics and RNG states in the checkpoint).

The tests show what the interface guarantees, and run on a CPU in seconds:

```bash
python -m pytest -q tests/test_resume.py            # interrupted + resumed run == uninterrupted run, frame by frame
python -m pytest -q tests/test_engine_protocol.py   # each protocol violation is flagged by the matching check
python -m pytest -q tests/test_run_config.py        # resuming with another configuration is refused
```

`tests/test_resume.py` stops `AdaptiveThreshold` after a given frame, resumes it in a fresh object from the last
checkpoint and requires every trace field and every prediction to equal those of an uninterrupted run.

## Detectron2 methods on UAVDT (optional backend)

```bash
ARGS="--method mean_teacher --coco /path/coco/test_night.json --images /path/UAV-benchmark-M \
      --assets-root /path/assets --seed 0 --checkpoint-every 250 --allow-test"
uavsl run $ARGS --out outputs/mt_s0                 # a run (re-running it after an interruption resumes it)
uavsl run $ARGS --out outputs/mt_s0_repeat          # an independent repeat: same command, new output directory
uavsl audit outputs/mt_s0                           # P1-P5
uavsl compare outputs/mt_s0 outputs/mt_s0_repeat    # frame-by-frame divergence of two runs (A/A, A/B)
uavsl validate outputs/mt_s0                        # inputs unchanged since the run? profile files intact?
```

**Repeat, resume, skip.** A new `--out` starts a new, independent run from the first frame; on a GPU, an A/A repeat
shows the run-to-run variation of the kernels (on a CPU it is identical). The same command on an interrupted run
directory resumes it from the last checkpoint; on a completed run directory it does nothing. A run directory is bound to
its configuration (`run_config.json`): a command with a different result-defining option (method, profile overrides,
seed, order, `--frozen`, `--violation`, input files, ...) on an existing run directory is refused and the differing
fields are listed; a different code version needs `--allow-code-change`. `--hash-images` also records a digest of the
image files (the stream fingerprint identifies frames, not pixels). Details: [docs/PROTOCOL_SPEC.md](docs/PROTOCOL_SPEC.md).

Profiles (`src/uav_shiftlab/backends/detectron2/profiles/uavdt/`, SHA-256 in `PROFILE_SHA256.json`) are reference
implementations of published methods under one parameterization: the same frozen detector, the same residual FPN
adapters as the only trainable parameters, the same stream protocol and evaluation. They differ in the adaptation
objective, the optimizer settings, the prediction (teacher) model and the rule that triggers an update:

| Profile | Adaptation objective | Optimizer (adapters) | Prediction model | Update rule |
|---|---|---|---|---|
| `source_only` | none | none (adapters unused) | source detector | never |
| `mean_teacher` | Faster R-CNN RPN and ROI losses on teacher detections with score ≥ 0.7 | Adam, lr 1e-4, feature dropout 0.1 | EMA teacher (momentum 0.996), updated after every student update | frames with ≥ 1 pseudo-label (otherwise `skip_gate`) |
| `tent` | entropy of the ROI classifier over the RPN proposals | Adam, lr 3e-6 | the adapted model itself | every frame |
| `whw` | image- and object-level alignment of features to source statistics | SGD, momentum 0.9, lr 3e-6, gradient clipping 1.0 | the adapted model itself | frames that meet the WHW "when" criterion (otherwise `skip_when`) |

Relation to the original methods: Tent originally updates the affine parameters of batch normalization layers; the
Detectron2 ResNet-50 backbone uses frozen batch normalization, so the Tent objective is applied to the adapters. WHW
follows the official implementation (objectives, "when" criterion and their hyper-parameters) with the adapters after
the FPN instead of in every backbone block, and a batch size of one. Mean Teacher uses fixed-threshold pseudo-labels and
an EMA teacher. Learning rates of Tent and WHW were selected on development splits.

A run directory holds `manifest.json`, `run_config.json`, `config.resolved.yaml`, `trace.jsonl`, `predictions.jsonl`,
`checkpoint.pkl`, `metrics.json`, `audit.json` (and `snapshots/` with `--snapshot-every`). Test splits require
`--allow-test`: tune on development splits only.

Installation of PyTorch/Detectron2 and the expected data/asset layout: [docs/INSTALL.md](docs/INSTALL.md).

## Results and reproducibility

[docs/RESULTS.md](docs/RESULTS.md) (generated from `results/runs_summary.json` by `tools/results_report.py`) reports
the agreement of the engine with the original research code on an A100, the main runs (3 seeds), forgetting, the
protocol-violation impact study and stream-order sensitivity. `experiments/run_experiments.sh` reruns sections 2–4.

On CPU, the Detectron2 methods are bitwise deterministic for a given thread count: `tools/trace_capture.py` records
complete traces on short development-split fixtures and compares a new code version with them field by field;
`tools/run_resume_check.sh` interrupts runs in one process and resumes them in another, and requires the resumed
trace to equal the uninterrupted one. The protocol and the trace format are specified in
[docs/PROTOCOL_SPEC.md](docs/PROTOCOL_SPEC.md).

## Data

The experiments use **UAVDT** (Du et al., ECCV 2018), which its authors provide for research purposes only. It is
**not** redistributed here. Download from the official page, https://sites.google.com/view/grli-uavdt/
(mirror listing the same original files: https://github.com/dataset-ninja/uavdt/blob/main/DOWNLOAD.md):

- *UAVDT-Benchmark-M* (images, `UAV-benchmark-M/`)
- *DET/MOT toolkit* (ground truth, `UAV-benchmark-MOTD_v1.0/GT/`)
- *Attributes* (`M_attr/`)

then build the splits and COCO files with `tools/prepare_uavdt.py` ([docs/INSTALL.md](docs/INSTALL.md)). The source
detector checkpoint and the WHW statistics are published separately on Zenodo, https://doi.org/10.5281/zenodo.23598442 (see docs/INSTALL.md). If you use the
data, cite the UAVDT paper:

```bibtex
@inproceedings{du2018uavdt,
  title     = {The Unmanned Aerial Vehicle Benchmark: Object Detection and Tracking},
  author    = {Du, Dawei and Qi, Yuankai and Yu, Hongyang and Yang, Yifan and Duan, Kaiwen and Li, Guorong and
               Zhang, Weigang and Huang, Qingming and Tian, Qi},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year      = {2018}
}
```

## Repository layout

```
src/uav_shiftlab/   core · protocols · evaluation · diagnostics · reproducibility · datasets · backends/{mock,detectron2}
tests/              CPU tests (Detectron2 tests are skipped when it is not installed)
tools/              UAVDT preparation, source training/statistics, trace capture/compare, resume check,
                    forgetting evaluation, run summaries, results report
experiments/        GPU runbook of the reported experiments
results/            summaries of the reported runs (input of docs/RESULTS.md)
docs/               installation, protocol specification, results
```

## Citation

If you use UAV-ShiftLab, please cite the software (metadata in [CITATION.cff](CITATION.cff); GitHub's
"Cite this repository" button gives APA and BibTeX):

```bibtex
@software{uavshiftlab2026,
  title   = {UAV-ShiftLab: An auditable and resumable framework for online test-time adaptation of UAV video object detectors},
  author  = {Ha, Cao-Phuc and Nguyen Vu Minh, Anh and Nguyen Quoc, Huy and Nguyen Van, Bay and Duong Thi Hong, Ha and Ho Huong, Thien and Lam Tran Tuan, Dzi and Le, Phu-Nguyen},
  year    = {2026},
  version = {1.1.0},
  doi     = {10.5281/zenodo.25777298},
  url     = {https://github.com/highptest1-36/SoftwareX_UAV},
  license = {Apache-2.0}
}
```

A journal article describing the software is in preparation; its reference will be added here once published.

## Contact

Questions and bug reports: GitHub issues, or phuchc36@gmail.com and nguyenlp@vaa.edu.vn.

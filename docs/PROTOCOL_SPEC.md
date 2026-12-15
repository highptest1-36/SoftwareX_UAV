# Online TTA protocol specification (v1.1)

## Model of computation

A stream is an ordered list of frames x_1 … x_N grouped into sequences. A method holds a state θ (trainable
parameters, teacher, optimizer moments, memories such as trackers, running statistics, RNG). For every frame t:

1. if t starts a sequence: `on_sequence_start` (state components change only as declared in `boundary_policy`);
2. **predict**: ŷ_t = f_{θ_{t−1}}(x_t) — must not change θ;
3. **record** ŷ_t (exactly once, for this frame only);
4. **adapt**: θ_t = U(θ_{t−1}, x_t) — may use frame t and earlier frames, never labels.

Ground truth is only joined with the recorded predictions by the evaluator after the stream has ended.

## Checks

| Id | Name | Rule | Evidence in the trace |
|---|---|---|---|
| P1 | predict-before-update | ŷ_t is produced from θ_{t−1} | `predict` precedes `adapt`, and the state fingerprint after `predict` equals the one before it |
| P2 | state continuity | state at the start of frame t equals state at the end of frame t−1; at a sequence boundary a component may change only if its policy is `reset` | state fingerprints / parameter hashes before and after every frame |
| P3 | boundary policy | boundary handling happens exactly at sequence starts | the expected boundaries are derived from the declared stream (a frame starts a sequence when its declared sequence id differs from that of the previous processed frame), independently of the boundary flags recorded by the runner; exactly one `sequence_start` event, before `predict`, on every such frame and none on any other frame; the recorded boundary flag and sequence id of every frame agree with the declared stream; the total number of `sequence_start` events equals the number of declared sequence starts. Without the declared sequence ids, P3 fails |
| P4 | stream integrity | processed frames equal the declared stream (no duplicates, drops, reordering) | per-frame image ids vs. the declared manifest, and the recorded sequence id and frame index of every image id vs. the declared ones |
| P5 | single emission | exactly one emission per frame, only for that frame's image id | `emit` events and emitted image ids |
| P6 | label isolation | methods never receive labels | by construction: `FrameView` carries pixels and stream position only; canary test: corrupting all ground truth leaves predictions unchanged |

## Declared stream and fingerprints

The declared stream is recorded as `declared_frames`, a list of `[image_id, seq_id, frame_id]` in stream order, in the
trace header and in the run manifest. Run directories written by version 1.0 lack it; `uavsl audit RUN_DIR --coco
SPLIT.json` rebuilds it from the split file and accepts the result only if it reproduces the stream fingerprint
recorded when the run started.

The **stream fingerprint** is a frame-identity and sequence fingerprint: the SHA-256 of the ordered
`(image_id, seq_id, frame_id)` list. It identifies which frames were processed, in which order and grouped into which
sequences. It is computed without reading the images, so it does not establish that the pixel content is unchanged:
image content consistency is an external assumption. `uavsl run --hash-images` (opt-in, it reads every image file once)
additionally records the SHA-256 of every image file, combined per sequence and over the stream; a resume then
requires the same digest, and `uavsl validate RUN_DIR [--images ROOT]` recomputes it.

## Run configuration, resumption and repeats

A run directory is bound to the configuration it was started with. `run_config.json` records the complete resolved
configuration: method, resolved TTA profile (after `--overrides`), seed, sequence order, frames per sequence, `--frozen`,
`--violation`, the SHA-256 of every input file (detector weights, profiles, source statistics, split file, initial
adapters), the stream fingerprint, the code version and, with `--hash-images`, the image digest. Its identifier (the
SHA-256 of the result-defining fields) is stored in every checkpoint.

| Invocation on a run directory | Behaviour |
|---|---|
| new directory | a new, independent run from the first frame (also an independent repeat of an earlier command) |
| interrupted run, compatible configuration | resume from the last checkpoint; trace and prediction files are truncated to it; `resume_log.json` records the resumption |
| completed run, compatible configuration | nothing is recomputed |
| any existing run, different result-defining field | refused before any file changes; the differing fields are listed |
| different code version (git commit or package version) | refused unless `--allow-code-change`; then logged in `resume_log.json` |
| directory without `run_config.json` (version 1.0) that has a checkpoint or is complete | refused (cannot be verified) |

Operational options (`--checkpoint-every`, `--snapshot-every`, `--threads`) may change on a resume; each change is
logged. Note that on CPU a different thread count can change floating-point results.

## Boundary policy of the shipped Detectron2 profiles

`source_only`, `mean_teacher`, `tent` and `whw` adapt continually over the whole stream: every state component
(student and teacher adapters, optimizer moments, WHW running statistics, RNG states) is **kept** at sequence
boundaries. A method with per-sequence state (e.g. a tracker) declares that component `reset`; the audit then accepts
a change of that component, and only at a sequence boundary.

## Trace contents and comparison

Per frame (`trace.jsonl`): image id, sequence, boundary flag, event sequence, emitted boxes / scores / classes,
decision (`update` / `skip_gate` / `skip_when` / `no_adaptation`) and reason, losses, method-specific update details
(e.g. the number of pseudo-labels), and SHA-256 fingerprints of the state at four points (before the boundary hook,
before `predict`, after `predict`, after `adapt`): student and teacher adapters, optimizer state, extra method state,
torch and NumPy RNG states.

`uav_shiftlab.reproducibility.trace_compare` compares two traces of the same stream field by field. On CPU (fp32,
fixed thread count) two runs of the same code are bitwise identical, so a code change that is meant to preserve
behaviour must reproduce every field (`tools/trace_capture.py --ref`), on the same CPU type: floating-point results
can differ between CPU models. On GPU, kernels are not bitwise deterministic; two runs are compared by their
decisions, emitted boxes and the final metric (`uavsl compare`), with the run-to-run variation of the same code (A/A)
as the reference scale.

# Changelog

## 1.1.0

Protocol audit, run configuration and documentation, following the review of the SoftwareX submission.
Per-frame trace records are unchanged: on the CPU fixtures, every trace field of version 1.1.0 equals version 1.0.0.

- **P3 (boundary policy) is derived from the declared stream.** The expected sequence boundaries come from the
  sequence ids of the declared stream (`declared_frames` in the trace header and the run manifest), not from the
  boundary flags recorded by the runner. P3 requires exactly one `sequence_start` event, before `predict`, at every
  boundary and none elsewhere, checks the recorded boundary flags and sequence ids, and checks the total number of
  events. A repeated `sequence_start` event, or a sequence change without both the boundary flag and the event, now
  fails P3 (both passed in 1.0.0). P3 fails when the declared sequence ids are unavailable.
- **P4** also compares the recorded sequence id and frame index of every image id with the declared stream.
- `uavsl audit RUN_DIR --coco SPLIT.json` rebuilds the declared stream of a 1.0.0 run from its split file and accepts
  it only if it reproduces the stream fingerprint recorded by the run; `--out` writes the report elsewhere.
- **Run configuration.** Every run records its complete resolved configuration in `run_config.json` (method, resolved
  profile after `--overrides`, seed, order, frames per sequence, `--frozen`, `--violation`, SHA-256 of all input files,
  stream fingerprint, code version); its identifier is stored in every checkpoint. A resume, or the same command on a
  completed run, with a different result-defining option is refused before any file changes, and the differing
  fields are listed (1.0.0 checked only the input hashes and the stream fingerprint). A different code version needs
  `--allow-code-change` and is logged; operational options (checkpoint and snapshot intervals, threads) may change and
  are logged.
- **Image content.** The stream fingerprint is documented as a frame-identity and sequence fingerprint (it does not
  read the images). The new opt-in `uavsl run --hash-images` records a SHA-256 digest of the image files, which a resume
  must reproduce and `uavsl validate RUN_DIR [--images ROOT]` recomputes.
- `uavsl validate` also checks that `run_config.json` matches the manifest, and no longer imports the Detectron2 backend.
- Documentation: protocol specification v1.1; README sections on repeat / resume / skip, on plugin examples and their
  tests, and a table of the reference methods (objective, optimizer, prediction model, update rule) with their relation
  to the original methods.
- Tests: 38 -> 69 (P3 counterexamples, run-configuration compatibility, classification of every `uavsl run` option,
  image content digest).

## 1.0.0

First release.

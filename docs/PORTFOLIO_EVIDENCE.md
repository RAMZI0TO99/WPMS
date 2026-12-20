# WPMS portfolio evidence

WPMS is a computer-vision prototype with a small, testable presence state machine. This page gives a reviewer a camera-free path to the behavior that can be verified on any Python installation.

## Synthetic trace

Run the trace from a fresh checkout.

```bash
python -m unittest discover -s tests -v
python -m examples.state_machine_trace
```

The current local result is eight passing standard-library tests. The trace confirms an entry after three consecutive observations and an exit after the five-second grace period. It uses a synthetic track ID and does not read a camera, model, or personal image.

## Restart behavior

`src/database.py` closes any session left open by an abrupt stop at the next startup timestamp. That produces a measurable interruption duration in the dashboard and avoids the previous zero-duration artifact created by setting `exit_time` equal to `entry_time`.

## Full pipeline boundary

The full monitor still needs a camera or video file, YOLO weights, optional manager reference photos, and a compatible CUDA or CPU environment. The repository does not publish detection accuracy, face-recognition accuracy, or latency benchmarks. The synthetic trace proves state-machine behavior only.

The dashboard reads local SQLite records and does not establish persistent identity across cameras. Keep reference photos and recorded footage authorized and outside commits.

## Release boundary

This is an experimental local prototype. Its strongest reproducible surface is the state machine, SQLite event lifecycle, and dashboard data path. Camera deployment requires evaluation under the intended workplace conditions.

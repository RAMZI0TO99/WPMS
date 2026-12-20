"""Print a deterministic entry and exit trace without a camera or model."""

import json
from queue import Queue
from unittest.mock import patch

from src.tracker_state import StateMachine


def run_trace() -> list[tuple]:
    events = Queue()
    state = StateMachine(events, camera_id="synthetic-camera", min_frames=3)

    with patch("src.tracker_state.time.time", return_value=100.0) as clock:
        for timestamp in (100.0, 101.0, 102.0):
            clock.return_value = timestamp
            state.update_track(7, "Manager")
            state.process_exits()

        clock.return_value = 110.0
        expired = state.process_exits()

    assert expired == [7]
    return [events.get_nowait(), events.get_nowait()]


def main() -> None:
    print(json.dumps(run_trace()))


if __name__ == "__main__":
    main()

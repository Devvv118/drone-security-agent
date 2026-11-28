"""Simulated real-time ingestion: frames arrive one at a time, at a fixed pace.

No Kafka, no threads, no queue: just a lazy frame source, a pacing loop and the same
per-item pipeline steps the batch path uses.

    frame source (lazy)  ->  pace (>= interval_s apart)  ->  analyse ONE frame (Gemini)
         ->  store + index + log  ->  rules  ->  alerts          (repeat)

Design notes
  * With `learn_vehicles=True`, the first frame is shown to the VLM before anything is
    streamed; every name it gives the vehicles in it (several per vehicle) is added to the
    KNOWN vehicles. Only then does the paced stream start, with that first frame included.
  * One frame is in flight at any time, so there is nothing to rate-limit. The pacing
    interval is the API budget: 1 call per `interval_s`.
  * The interval is measured start-to-start. If Gemini answers slower than the interval
    the stream simply runs late (no catching up in bursts, no dropped frames).
  * Telemetry is still simulated: either a ready-made list released by timestamp (the
    synthetic day), or a `TelemetrySimulator` that produces one record per arriving frame.
  * A frame that cannot be analysed is stored as UNPROCESSED (see models.unprocessed_frame)
    and the stream carries on.
  * Everything is committed after every frame, so the dashboard / CLI can read the
    database while the stream is still running.
"""
import time
from itertools import chain
from typing import Callable, Iterable, Iterator, List, Optional

from .models import UNPROCESSED, Alert, Frame, Telemetry


def paced(items: Iterable, interval_s: float, sleep: Callable[[float], None] = time.sleep,
          clock: Callable[[], float] = time.monotonic) -> Iterator:
    """Yield `items` one by one, each at least `interval_s` after the previous one was
    handed out (so the time the consumer spends on an item counts towards the wait).

    `sleep` and `clock` can be replaced, which is how the tests run it without waiting.
    """
    next_due: Optional[float] = None
    for item in items:
        if next_due is not None and interval_s > 0:
            wait = next_due - clock()
            if wait > 0:
                sleep(wait)
        started = clock()
        yield item
        next_due = started + interval_s


def _field(rec, name: str):
    return rec[name] if isinstance(rec, dict) else getattr(rec, name)


def run_stream(pipeline, frames: Iterable, telemetry: Iterable = (), telemetry_sim=None,
               interval_s: float = 5.0, on_frame: Optional[Callable[[Frame, List[Alert]], None]] = None,
               reset: bool = True, learn_vehicles: bool = False, sleep: Callable[[float], None] = time.sleep,
               clock: Callable[[], float] = time.monotonic) -> dict:
    """Feed `frames` through `pipeline` one at a time, `interval_s` apart.

    frames        any iterable of frame dicts / Frame objects; a generator is pulled lazily
    telemetry     ready-made records, each released just before the first frame at or after
                  its timestamp (anything left over is flushed at the end)
    telemetry_sim a `synthetic.TelemetrySimulator`; one record is produced per frame
    on_frame      called after each frame as on_frame(frame, new_alerts), for live display
    learn_vehicles  name the vehicles in the first frame and add them to the known list
                    before the stream starts

    Returns {"counts", "alerts", "frames", "unprocessed", "learned_vehicles"}. Ctrl-C / exceptions leave
    everything processed so far safely committed.
    """
    tels = sorted((t if isinstance(t, Telemetry) else Telemetry.from_dict(t) for t in telemetry),
                  key=lambda t: t.ts)
    next_tel = 0
    current: Optional[Telemetry] = None
    alerts: List[Alert] = []
    n_frames = n_unprocessed = 0

    pipeline.begin(reset)
    learned: List[str] = []
    if learn_vehicles:
        frames = iter(frames)
        first = next(frames, None)
        if first is not None:
            learned = pipeline.learn_known_vehicles(first)
            frames = chain([first], frames)
    try:
        for rec in paced(frames, interval_s, sleep, clock):
            ts, zone = _field(rec, "ts"), _field(rec, "location")

            # 1. drone state that exists by now (simulated telemetry)
            while next_tel < len(tels) and tels[next_tel].ts <= ts:
                current = tels[next_tel]
                alerts.extend(pipeline.ingest_telemetry(current))
                next_tel += 1
            if telemetry_sim is not None:
                current = telemetry_sim.step(ts, zone)
                alerts.extend(pipeline.ingest_telemetry(current))

            # 2. exactly one frame goes to the analyzer (Gemini)
            frame = pipeline.analyze_one(rec)

            # 3. store, index, log, rules
            new = pipeline.ingest_frame(frame, current)
            alerts.extend(new)
            n_frames += 1
            if frame.status == UNPROCESSED:
                n_unprocessed += 1
            pipeline.db.commit()
            if on_frame:
                on_frame(frame, new)

        for tel in tels[next_tel:]:  # telemetry that outlived the last frame
            alerts.extend(pipeline.ingest_telemetry(tel))
    finally:
        pipeline.db.commit()

    return {"counts": pipeline.db.counts(), "alerts": alerts,
            "frames": n_frames, "unprocessed": n_unprocessed, "learned_vehicles": learned}

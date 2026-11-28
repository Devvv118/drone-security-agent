"""Synthetic data generator.

Telemetry and video frames are generated together on ONE shared timeline (so the
drone is always where the frame says it is) but written to TWO separate streams:
  data/telemetry.jsonl  - one record per tick, all day (heartbeat, even when docked)
  data/frames.jsonl     - one record per tick while the drone is airborne

A "frame" is simulated as a text description plus the structured detections a
real detector/VLM would produce from the pixels (see analyzers.py).

Nothing here runs on import. Call generate_scenario() / write_scenario().
"""
import json
import random
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .config import (BASE_LAT, BASE_LON, DATA_DIR, DEFAULT_DAY, PATROL_ROUTE, ZONES,
                     TelemetryConfig)
from .models import Detection, Frame, Telemetry


@dataclass
class ScriptedEvent:
    start: str  # "HH:MM" inclusive
    end: str  # "HH:MM" exclusive
    location: str
    detection: Detection


def _e(start: str, end: str, location: str, **kw) -> ScriptedEvent:
    return ScriptedEvent(start, end, location, Detection(**kw))


F150 = dict(
    object_type="vehicle", label="Blue Ford F150", subtype="truck",
    color="blue", make_model="Ford F150",
)

# The scripted "day in the life" of the property (default 60 s tick).
#
# Built so that EVERY rule in rules.ALL_RULES fires at least once (see RULE_TRIGGERS) and so
# that there are several ordinary situations that must NOT raise an alert (NORMAL_WINDOWS).
# Frames carry the detections a real detector / VLM would produce from video, so this is
# the data to use when video is generated synthetically.
DEFAULT_EVENTS: List[ScriptedEvent] = [
    # --- Night -------------------------------------------------------------------------
    # Person standing at the gate -> after_hours_person (00:00) + loitering (00:01).
    _e("00:00", "00:04", "main_gate", object_type="person", label="Person",
       activity="standing", track_id="P1"),
    # Unknown vehicle in the backyard (stay is below the dwell time) -> unknown_vehicle_night.
    _e("02:30", "02:36", "backyard", object_type="vehicle", label="Black Toyota Camry",
       subtype="sedan", color="black", make_model="Toyota Camry",
       activity="parked", track_id="V1"),
    # Person climbing the restricted perimeter fence -> restricted_zone + suspicious_activity.
    _e("03:15", "03:18", "perimeter_fence", object_type="person", label="Person",
       activity="climbing_fence", track_id="P2"),

    # --- Day: normal situations (no alert expected) ------------------------------------
    # Known truck enters the property once (a single entry is fine).
    _e("08:30", "08:33", "main_gate", activity="entering", track_id="V2", **F150),
    # Two people walking together: below the group-size threshold of 3.
    _e("09:15", "09:18", "main_gate", object_type="person", label="Person",
       activity="walking", track_id="P8"),
    _e("09:15", "09:18", "main_gate", object_type="person", label="Person",
       activity="walking", track_id="P9"),
    # A person stops for a single frame: far below the loiter time.
    _e("11:00", "11:01", "backyard", object_type="person", label="Person",
       activity="standing", track_id="P10"),
    # Known truck parked in the garage (known vehicles never trigger the dwell rule).
    _e("12:00", "12:10", "garage", activity="parked", track_id="V3", **F150),
    # Delivery van drives in and a pedestrian walks past.
    _e("14:10", "14:14", "main_gate", object_type="vehicle", label="White Mercedes Sprinter",
       subtype="van", color="white", make_model="Mercedes Sprinter",
       activity="entering", track_id="V5"),
    _e("15:00", "15:03", "main_gate", object_type="person", label="Person",
       activity="walking", track_id="P3"),
    # Unknown visitor car drives in once, by day, and does not stay.
    _e("16:20", "16:23", "main_gate", object_type="vehicle", label="Red Maruti Swift",
       subtype="hatchback", color="red", make_model="Maruti Swift",
       activity="entering", track_id="V7"),

    # --- Day / evening: situations that must raise an alert ----------------------------
    # Unknown grey sedan sits at the gate for 16 min -> unknown_vehicle_dwell (10:30).
    _e("10:20", "10:36", "main_gate", object_type="vehicle", label="Grey Honda Civic",
       subtype="sedan", color="grey", make_model="Honda Civic",
       activity="parked", track_id="V6"),
    # The known truck enters a second time -> repeat_vehicle_entry (17:45).
    _e("17:45", "17:48", "main_gate", activity="entering", track_id="V4", **F150),
    # Three people walking together in the backyard -> group_gathering (18:30).
    _e("18:30", "18:34", "backyard", object_type="person", label="Person",
       activity="walking", track_id="P4"),
    _e("18:30", "18:34", "backyard", object_type="person", label="Person",
       activity="walking", track_id="P5"),
    _e("18:30", "18:34", "backyard", object_type="person", label="Person",
       activity="walking", track_id="P6"),
    # A person running through the garage -> suspicious_activity (19:10).
    _e("19:10", "19:13", "garage", object_type="person", label="Person",
       activity="running", track_id="P7"),
]

# Routine patrol windows (no events scripted, so frames are "No activity").
DEFAULT_PATROLS = [("06:00", "06:08"), ("13:00", "13:08"), ("21:00", "21:08")]

# Telemetry anomalies injected at HH:MM. Keys: altitude_m, battery_pct, speed_mps,
# lat_shift (degrees added to latitude, 0.001 ~ 111 m).
DEFAULT_ANOMALIES: Dict[str, dict] = {
    "13:04": {"altitude_m": 75.0},   # -> altitude_breach
    "13:06": {"speed_mps": 18.0},    # -> speed_breach
    "13:07": {"lat_shift": 0.003},   # -> geofence_breach (~330 m from the dock)
    "21:05": {"battery_pct": 14.0},  # -> low_battery
}

# Coverage map: rule id -> "HH:MM" of the first alert the default day (60 s tick, default
# RuleConfig) is built to raise. tests/test_pipeline.py checks that every rule in
# rules.ALL_RULES is listed here and fires at that time, so a new rule cannot be added
# without scripting data for it.
RULE_TRIGGERS: Dict[str, str] = {
    "after_hours_person": "00:00",
    "loitering": "00:01",
    "unknown_vehicle_night": "02:30",
    "restricted_zone": "03:15",
    "suspicious_activity": "03:15",
    "altitude_breach": "13:04",
    "speed_breach": "13:06",
    "geofence_breach": "13:07",
    "unknown_vehicle_dwell": "10:30",
    "repeat_vehicle_entry": "17:45",
    "group_gathering": "18:30",
    "low_battery": "21:05",
}

# Normal situations: (start, end) "HH:MM", end exclusive. No alert may fire inside these.
NORMAL_WINDOWS: List[Tuple[str, str]] = [
    ("06:00", "06:08"),  # routine patrol, nothing seen
    ("08:30", "08:33"),  # known truck enters once
    ("09:15", "09:18"),  # two people walking (below group size)
    ("11:00", "11:01"),  # person stops for one frame (below loiter time)
    ("12:00", "12:10"),  # known truck parked in the garage
    ("14:10", "14:14"),  # delivery van enters
    ("15:00", "15:03"),  # pedestrian walks past
    ("16:20", "16:23"),  # unknown visitor car enters by day and leaves
    ("21:00", "21:05"),  # routine patrol before the battery anomaly
]


def _sec(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 3600 + int(m) * 60


def describe(frame_id: int, location: str, dets: List[Detection]) -> str:
    where = location.replace("_", " ")
    if not dets:
        return f"Frame {frame_id}: No activity at {where}"
    parts = []
    for d in dets:
        sub = f" ({d.subtype})" if d.subtype else ""
        parts.append(f"{d.label}{sub} {d.activity.replace('_', ' ')}")
    return f"Frame {frame_id}: " + "; ".join(parts) + f" at {where}"


def generate_scenario(
    day: str = DEFAULT_DAY,
    interval_s: int = 60,
    events: Optional[List[ScriptedEvent]] = None,
    patrols: Optional[List[Tuple[str, str]]] = None,
    anomalies: Optional[Dict[str, dict]] = None,
    seed: int = 7,
    tel_cfg: Optional[TelemetryConfig] = None,
) -> Tuple[List[Telemetry], List[Frame]]:
    """Return (telemetry, frames) for one 24h day. Deterministic for a given seed."""
    rng = random.Random(seed)
    events = DEFAULT_EVENTS if events is None else events
    patrols = DEFAULT_PATROLS if patrols is None else patrols
    anomalies = DEFAULT_ANOMALIES if anomalies is None else anomalies
    tc = tel_cfg or TelemetryConfig()

    start = datetime.fromisoformat(f"{day}T00:00:00")
    telemetry: List[Telemetry] = []
    frames: List[Frame] = []
    battery = tc.battery_start_pct
    frame_id = 0

    for i in range(24 * 3600 // interval_s):
        t = start + timedelta(seconds=i * interval_s)
        sod = t.hour * 3600 + t.minute * 60 + t.second

        active = [e for e in events if _sec(e.start) <= sod < _sec(e.end)]
        location = active[0].location if active else None
        if location is None:
            for p_start, p_end in patrols:
                if _sec(p_start) <= sod < _sec(p_end):
                    stop = ((sod - _sec(p_start)) // 120) % len(PATROL_ROUTE)
                    location = PATROL_ROUTE[stop]
                    break

        airborne = location is not None
        loc = location or "dock"

        if airborne:
            battery = max(5.0, battery - tc.battery_drain_pct_per_min * interval_s / 60)
            altitude = round(tc.cruise_altitude_m
                             + rng.uniform(-tc.altitude_jitter_m, tc.altitude_jitter_m), 1)
            speed = round(rng.uniform(0.0, tc.max_patrol_speed_mps), 1)
        else:
            battery = min(100.0, battery + tc.dock_recharge_pct_per_min * interval_s / 60)
            altitude, speed = 0.0, 0.0

        lat_shift = 0.0
        if t.second == 0:
            override = anomalies.get(t.strftime("%H:%M"), {})
            battery = override.get("battery_pct", battery)
            altitude = override.get("altitude_m", altitude)
            speed = override.get("speed_mps", speed)
            lat_shift = override.get("lat_shift", 0.0)

        dlat, dlon = ZONES[loc]
        telemetry.append(Telemetry(
            ts=t.isoformat(), lat=round(BASE_LAT + dlat + lat_shift, 6), lon=round(BASE_LON + dlon, 6),
            altitude_m=altitude, battery_pct=round(battery, 1), speed_mps=speed,
            location=loc, status="patrolling" if airborne else "docked",
        ))

        if airborne:
            frame_id += 1
            dets = [replace(e.detection) for e in active if e.location == loc]
            frames.append(Frame(frame_id, t.isoformat(), loc, describe(frame_id, loc, dets), dets))

    return telemetry, frames


class TelemetrySimulator:
    """Incremental drone-state model: call `step(ts, zone)` once per frame, in time order.

    Model: the drone hovers at `cruise_altitude_m` (+/- jitter) over the zone centre
    (+/- GPS noise), moves at up to `max_patrol_speed_mps`, and drains battery in
    proportion to the time since the previous step (capped at `max_step_s`, since the
    gaps between separate clips are not flown time). A step in the "dock" zone is a
    docked drone: altitude 0, speed 0. Deterministic for a given seed.

    The live stream uses this directly (telemetry is still simulated, just produced one
    record at a time); `telemetry_for_frames` is the same thing run over a whole list.
    """

    def __init__(self, tel_cfg: Optional[TelemetryConfig] = None, seed: int = 7,
                 max_step_s: float = 120.0):
        self.tc = tel_cfg or TelemetryConfig()
        self.rng = random.Random(seed)
        self.max_step_s = max_step_s
        self.battery = self.tc.battery_start_pct
        self.prev: Optional[datetime] = None

    def step(self, ts: str, loc: str) -> Telemetry:
        tc, rng = self.tc, self.rng
        t = datetime.fromisoformat(ts)
        if self.prev is not None:
            elapsed = min(max((t - self.prev).total_seconds(), 0.0), self.max_step_s)
            self.battery = max(0.0, self.battery - tc.battery_drain_pct_per_min * elapsed / 60)
        self.prev = t
        dlat, dlon = ZONES.get(loc, ZONES["dock"])
        docked = loc == "dock"
        jit = tc.position_jitter_deg
        return Telemetry(
            ts=ts,
            lat=round(BASE_LAT + dlat + rng.uniform(-jit, jit), 6),
            lon=round(BASE_LON + dlon + rng.uniform(-jit, jit), 6),
            altitude_m=0.0 if docked else round(
                tc.cruise_altitude_m + rng.uniform(-tc.altitude_jitter_m, tc.altitude_jitter_m), 1),
            battery_pct=round(self.battery, 1),
            speed_mps=0.0 if docked else round(rng.uniform(0.0, tc.max_patrol_speed_mps), 1),
            location=loc,
            status="docked" if docked else "patrolling",
        )


def telemetry_for_frames(frames, tel_cfg: Optional[TelemetryConfig] = None,
                         seed: int = 7, max_step_s: float = 120.0) -> List[Telemetry]:
    """One telemetry record for each frame split (same timestamp, same zone).

    Used for real clips: the frame sampler decides *when* frames exist, and this
    produces the drone state at exactly those moments, so telemetry and video line up
    one-to-one. `frames` are frame dicts or Frame objects (anything with ts + location).
    See `TelemetrySimulator` for the flight model.
    """
    sim = TelemetrySimulator(tel_cfg, seed, max_step_s)
    recs = sorted(((f["ts"], f["location"]) if isinstance(f, dict) else (f.ts, f.location)
                   for f in frames), key=lambda x: x[0])
    return [sim.step(ts, loc) for ts, loc in recs]


def write_jsonl(path: Path, records: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")


def load_jsonl(path: Path) -> List[dict]:
    with open(path, "r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_scenario(telemetry: List[Telemetry], frames: List[Frame], out_dir: Path = DATA_DIR):
    """Write the two streams to out_dir and return their paths."""
    from dataclasses import asdict

    out_dir = Path(out_dir)
    t_path, f_path = out_dir / "telemetry.jsonl", out_dir / "frames.jsonl"
    write_jsonl(t_path, [asdict(t) for t in telemetry])
    write_jsonl(f_path, [f.to_dict() for f in frames])
    return t_path, f_path

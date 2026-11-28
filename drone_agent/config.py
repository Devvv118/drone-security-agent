"""Central configuration: paths, zones, and every tunable setting.

Four settings groups, all editable from the dashboard's "Developer settings" tab and
persisted to data/settings.json:
  RuleConfig       - thresholds / lists used by the security rules
  VideoConfig      - how real clips are sampled into frames
  TelemetryConfig  - how synthetic drone telemetry is generated
  StreamConfig     - pacing of the simulated real-time stream
"""
import json
import os
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

DATA_DIR = Path("data")
DB_PATH = DATA_DIR / "security.db"
TELEMETRY_FILE = DATA_DIR / "telemetry.jsonl"
FRAMES_FILE = DATA_DIR / "frames.jsonl"
VLM_CACHE_DIR = DATA_DIR / "vlm_cache"  # per-frame Gemini results (saves quota on reruns)
VIDEO_FRAMES_DIR = DATA_DIR / "video_frames"  # extracted JPEGs
SETTINGS_FILE = DATA_DIR / "settings.json"  # saved developer settings
VIDEOS_DIR = Path("video_clips")  # drop your clips here; the dashboard lists them
VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv", ".webm")

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash"


def gemini_model() -> str:
    """Single place that decides which Gemini model the VLM and the agent use."""
    return os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL


DEFAULT_DAY = "2026-11-27"

# Property origin and per-zone offsets (degrees). Purely illustrative.
BASE_LAT, BASE_LON = 12.9165, 79.1325
ZONES = {
    "dock": (0.0, 0.0),
    "main_gate": (0.0006, 0.0000),
    "garage": (0.0002, 0.0004),
    "backyard": (-0.0003, 0.0003),
    "perimeter_fence": (-0.0006, -0.0002),
}
PATROL_ROUTE = ["main_gate", "garage", "backyard", "perimeter_fence"]

# Activity vocabulary the VLM is asked to use (also the choices in the settings UI).
PERSON_ACTIVITIES = ("standing", "walking", "running", "loitering", "idle",
                     "climbing_fence", "carrying_object", "unknown")
VEHICLE_ACTIVITIES = ("parked", "idle", "stopped", "entering", "leaving", "driving", "unknown")


@dataclass(frozen=True)
class RuleConfig:
    # ---- Night window: [22:00, 05:00) -------------------------------------
    night_start_hour: int = 22
    night_end_hour: int = 5

    # ---- People -------------------------------------------------------------
    # Loitering: stationary person in one zone for >= loiter_seconds.
    # A gap larger than loiter_gap_seconds between sightings resets the timer.
    loiter_seconds: int = 60
    loiter_gap_seconds: int = 180
    stationary_activities: tuple = ("standing", "loitering", "idle")
    # Group gathering: this many (or more) people in one frame.
    group_size_threshold: int = 3
    # Activities that are worth an alert on their own, whatever the time of day.
    suspicious_activities: tuple = ("climbing_fence", "running")

    # ---- Zones ----------------------------------------------------------------
    # Zones where any detection is an alert.
    restricted_zones: tuple = ("perimeter_fence",)

    # ---- Vehicles -----------------------------------------------------------
    # Lower-case vehicle labels that belong on the property.
    known_vehicles: tuple = ("blue ford f150",)
    # Repeat entries: alert from the Nth separate entry of the same vehicle per day.
    repeat_entry_threshold: int = 2
    entry_gap_seconds: int = 300
    # Unknown vehicle sitting still for this long (any time of day).
    vehicle_dwell_seconds: int = 600
    vehicle_dwell_gap_seconds: int = 180
    vehicle_stationary_activities: tuple = ("parked", "idle", "stopped")

    # ---- Drone health -------------------------------------------------------
    low_battery_pct: float = 20.0
    battery_recover_pct: float = 25.0
    max_altitude_m: float = 60.0
    max_speed_mps: float = 10.0
    geofence_radius_m: float = 150.0  # max distance from the dock

    # ---- Logging --------------------------------------------------------------
    # Log a sighting again only after this many seconds of absence.
    log_gap_seconds: int = 300

    # ---- Rule switches ------------------------------------------------------
    disabled_rules: tuple = ()  # rule ids to switch off


@dataclass(frozen=True)
class VideoConfig:
    """Real-clip sampling (each kept frame = one Gemini call)."""
    every_s: float = 2.0  # sample one frame every N seconds
    max_frames: int = 40  # total frame budget = API cost cap
    max_side: int = 1024  # downscale before saving / sending


@dataclass(frozen=True)
class StreamConfig:
    """Simulated real-time ingestion (see streaming.py)."""
    # Wall-clock seconds between the moments consecutive frames are handed to Gemini
    # (one at a time, never in parallel). 0 = as fast as possible. If Gemini is slower
    # than this, the stream just runs late; frames are never dropped or sent in parallel.
    frame_interval_s: float = 5.0


@dataclass(frozen=True)
class TelemetryConfig:
    """Drone flight model used when telemetry is synthesised."""
    cruise_altitude_m: float = 30.0
    altitude_jitter_m: float = 1.5
    max_patrol_speed_mps: float = 3.0
    battery_start_pct: float = 100.0
    battery_drain_pct_per_min: float = 0.4  # while airborne
    dock_recharge_pct_per_min: float = 1.0  # while docked (day generator only)
    position_jitter_deg: float = 0.00003  # ~3 m GPS noise around the zone centre


# ------------------------------------------------------------- persistence
def _coerce(cls, data: dict):
    """Build `cls` from a (JSON) dict: unknown keys ignored, lists turned back into tuples."""
    base = cls()
    kwargs = {}
    for f in fields(cls):
        if f.name not in data:
            continue
        default, value = getattr(base, f.name), data[f.name]
        if isinstance(default, tuple):
            value = tuple(value)
        elif isinstance(default, bool):
            value = bool(value)
        elif isinstance(default, int):
            value = int(value)
        elif isinstance(default, float):
            value = float(value)
        kwargs[f.name] = value
    return cls(**kwargs)


@dataclass(frozen=True)
class Settings:
    rules: RuleConfig = RuleConfig()
    video: VideoConfig = VideoConfig()
    telemetry: TelemetryConfig = TelemetryConfig()
    stream: StreamConfig = StreamConfig()

    def to_dict(self) -> dict:
        return {"rules": asdict(self.rules), "video": asdict(self.video),
                "telemetry": asdict(self.telemetry), "stream": asdict(self.stream)}

    @classmethod
    def from_dict(cls, d: dict) -> "Settings":
        return cls(_coerce(RuleConfig, d.get("rules", {})),
                   _coerce(VideoConfig, d.get("video", {})),
                   _coerce(TelemetryConfig, d.get("telemetry", {})),
                   _coerce(StreamConfig, d.get("stream", {})))


def load_settings(path=SETTINGS_FILE) -> Settings:
    """Saved settings, or the defaults if the file is missing / unreadable."""
    try:
        return Settings.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError):
        return Settings()


def save_settings(settings: Settings, path=SETTINGS_FILE) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(settings.to_dict(), indent=2), encoding="utf-8")


def remember_known_vehicles(names, path=SETTINGS_FILE) -> None:
    """Add vehicle names to the saved known-vehicle list (so the dashboard shows them as known)."""
    if not names:
        return
    settings = load_settings(path)
    merged = list(settings.rules.known_vehicles)
    merged += [n for n in names if n not in merged]
    save_settings(replace(settings, rules=replace(settings.rules, known_vehicles=tuple(merged))), path)

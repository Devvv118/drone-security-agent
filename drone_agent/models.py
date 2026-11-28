"""Plain dataclasses shared by every module."""
from dataclasses import dataclass, field, asdict, fields
from datetime import datetime
from typing import List, Optional

SEVERITIES = ("low", "medium", "high", "critical")

# Frame processing status. An UNPROCESSED frame was captured but the analysis failed
# (API error, unreadable image, unusable model output): nothing is known about that
# moment, which is NOT the same as "nothing was there".
PROCESSED = "processed"
UNPROCESSED = "unprocessed"


def parse_ts(ts: str) -> datetime:
    return datetime.fromisoformat(ts)


def hhmm(ts: str) -> str:
    return parse_ts(ts).strftime("%H:%M")


def pretty_zone(zone: str) -> str:
    return zone.replace("_", " ")


def _filter(cls, d: dict) -> dict:
    names = {f.name for f in fields(cls)}
    return {k: v for k, v in d.items() if k in names}


@dataclass
class Telemetry:
    ts: str
    lat: float
    lon: float
    altitude_m: float
    battery_pct: float
    speed_mps: float
    location: str
    status: str  # "docked" | "patrolling"

    @classmethod
    def from_dict(cls, d: dict) -> "Telemetry":
        return cls(**_filter(cls, d))


@dataclass
class Detection:
    object_type: str  # "person" | "vehicle"
    label: str  # e.g. "Blue Ford F150", "Person"
    activity: str = "unknown"  # standing, walking, parked, entering, climbing_fence ...
    subtype: str = ""  # truck, sedan, van ...
    color: str = ""
    make_model: str = ""
    track_id: str = ""

    @property
    def vehicle_key(self) -> str:
        return self.label.strip().lower() if self.object_type == "vehicle" else ""

    @classmethod
    def from_dict(cls, d: dict) -> "Detection":
        return cls(**_filter(cls, d))


@dataclass
class Frame:
    frame_id: int
    ts: str
    location: str
    description: str
    detections: List[Detection] = field(default_factory=list)
    image_path: str = ""
    status: str = PROCESSED  # PROCESSED | UNPROCESSED
    status_note: str = ""  # why the frame was not processed (empty when processed)

    @classmethod
    def from_dict(cls, d: dict) -> "Frame":
        dets = [Detection.from_dict(x) for x in d.get("detections", [])]
        return cls(
            frame_id=int(d["frame_id"]),
            ts=d["ts"],
            location=d["location"],
            description=d.get("description", ""),
            detections=dets,
            image_path=d.get("image_path", ""),
            status=d.get("status") or PROCESSED,
            status_note=d.get("status_note") or "",
        )

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def processed(self) -> bool:
        return self.status != UNPROCESSED


def unprocessed_frame(data: dict, reason: str) -> Frame:
    """A placeholder for a frame whose analysis failed.

    It keeps the frame's time, zone and image so the moment stays on the record, carries
    no detections, and says in plain words that the area was NOT confirmed empty. The
    same text is what the Q&A agent reads later.
    """
    fid = int(data["frame_id"])
    return Frame(
        frame_id=fid,
        ts=data["ts"],
        location=data["location"],
        description=(f"Frame {fid}: [NOT PROCESSED] Frame analysis failed - {reason}. "
                     "No detections were recorded; this does not mean the area was empty."),
        detections=[],
        image_path=data.get("image_path", "") or "",
        status=UNPROCESSED,
        status_note=reason,
    )


@dataclass
class Alert:
    ts: str
    rule_id: str
    severity: str
    zone: str
    subject: str
    message: str
    frame_id: Optional[int] = None

    def format(self) -> str:
        return f"[{self.severity.upper()}] {self.message}, {hhmm(self.ts)}."

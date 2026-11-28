"""Predefined security / safety rules.

Each rule is a small class that sees every frame (with the latest telemetry) and
every telemetry record in time order, keeps its own state, and returns Alerts.
"""
import math
from typing import List, Optional

from .config import BASE_LAT, BASE_LON, RuleConfig
from .models import Alert, Detection, Frame, Telemetry, parse_ts, pretty_zone


def is_night(ts: str, cfg: RuleConfig) -> bool:
    h = parse_ts(ts).hour
    s, e = cfg.night_start_hour, cfg.night_end_hour
    return (h >= s or h < e) if s > e else (s <= h < e)


def is_known_vehicle(d: Detection, cfg: RuleConfig) -> bool:
    """Known = the vehicle's label is on the known-vehicle list."""
    return d.vehicle_key in {v.strip().lower() for v in cfg.known_vehicles}


def distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in metres (haversine)."""
    r = 6_371_000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


class Rule:
    rule_id = "base"
    severity = "low"
    description = ""

    def __init__(self, cfg: RuleConfig):
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        pass

    def on_frame(self, frame: Frame, telemetry: Optional[Telemetry]) -> List[Alert]:
        return []

    def on_telemetry(self, tel: Telemetry) -> List[Alert]:
        return []


class AfterHoursPersonRule(Rule):
    """Any person seen during the night window (once per track per zone)."""
    rule_id = "after_hours_person"
    severity = "high"
    description = "A person is seen inside the night window."

    def reset(self):
        self._seen = set()

    def on_frame(self, frame, telemetry):
        if not is_night(frame.ts, self.cfg):
            return []
        out = []
        for d in frame.detections:
            if d.object_type != "person":
                continue
            key = (d.track_id or "person", frame.location)
            if key in self._seen:
                continue
            self._seen.add(key)
            out.append(Alert(frame.ts, self.rule_id, self.severity, frame.location,
                             d.track_id or "person",
                             f"Person detected at {pretty_zone(frame.location)} after hours",
                             frame.frame_id))
        return out


class LoiteringRule(Rule):
    """Stationary person in one zone for >= loiter_seconds."""
    rule_id = "loitering"
    severity = "medium"  # escalated to critical at night
    description = "A person stays stationary in one zone for the loiter time (critical at night)."

    def reset(self):
        self._tracks = {}

    def on_frame(self, frame, telemetry):
        out = []
        t = parse_ts(frame.ts)
        for d in frame.detections:
            if d.object_type != "person":
                continue
            key = (d.track_id or "person", frame.location)
            if d.activity not in self.cfg.stationary_activities:
                self._tracks.pop(key, None)
                continue
            st = self._tracks.get(key)
            if st is None or (t - st["last"]).total_seconds() > self.cfg.loiter_gap_seconds:
                st = {"first": t, "last": t, "alerted": False}
                self._tracks[key] = st
            else:
                st["last"] = t
            dwell = (t - st["first"]).total_seconds()
            if dwell >= self.cfg.loiter_seconds and not st["alerted"]:
                st["alerted"] = True
                sev = "critical" if is_night(frame.ts, self.cfg) else self.severity
                out.append(Alert(frame.ts, self.rule_id, sev, frame.location,
                                 d.track_id or "person",
                                 f"Person loitering at {pretty_zone(frame.location)}",
                                 frame.frame_id))
        return out


class RestrictedZoneRule(Rule):
    """Anything detected in a restricted zone (once per track per zone)."""
    rule_id = "restricted_zone"
    severity = "critical"
    description = "Anything is detected in a restricted zone."

    def reset(self):
        self._seen = set()

    def on_frame(self, frame, telemetry):
        if frame.location not in self.cfg.restricted_zones:
            return []
        out = []
        for d in frame.detections:
            key = (d.track_id or d.label, frame.location)
            if key in self._seen:
                continue
            self._seen.add(key)
            out.append(Alert(frame.ts, self.rule_id, self.severity, frame.location, d.label,
                             f"{d.label} in restricted zone ({pretty_zone(frame.location)})",
                             frame.frame_id))
        return out


class UnknownVehicleNightRule(Rule):
    """Vehicle not on the known list during the night window."""
    rule_id = "unknown_vehicle_night"
    severity = "high"
    description = "A vehicle that is not on the known-vehicle list appears at night."

    def reset(self):
        self._seen = set()

    def on_frame(self, frame, telemetry):
        if not is_night(frame.ts, self.cfg):
            return []
        out = []
        for d in frame.detections:
            if d.object_type != "vehicle" or is_known_vehicle(d, self.cfg):
                continue
            key = (d.track_id or d.vehicle_key, frame.location)
            if key in self._seen:
                continue
            self._seen.add(key)
            out.append(Alert(frame.ts, self.rule_id, self.severity, frame.location, d.label,
                             f"Unknown vehicle ({d.label}) at {pretty_zone(frame.location)} at night",
                             frame.frame_id))
        return out


class RepeatVehicleEntryRule(Rule):
    """Same vehicle entering the property N+ separate times in one day."""
    rule_id = "repeat_vehicle_entry"
    severity = "low"
    description = "The same vehicle enters the property N or more separate times in a day."

    def reset(self):
        self._last = {}
        self._count = {}

    def on_frame(self, frame, telemetry):
        out = []
        t = parse_ts(frame.ts)
        for d in frame.detections:
            if d.object_type != "vehicle" or d.activity != "entering":
                continue
            key = (d.vehicle_key, t.date())
            last = self._last.get(key)
            self._last[key] = t
            if last is not None and (t - last).total_seconds() <= self.cfg.entry_gap_seconds:
                continue  # still the same entry episode
            self._count[key] = self._count.get(key, 0) + 1
            n = self._count[key]
            if n >= self.cfg.repeat_entry_threshold:
                out.append(Alert(frame.ts, self.rule_id, self.severity, frame.location, d.label,
                                 f"{d.label} has entered {n} times today", frame.frame_id))
        return out


class LowBatteryRule(Rule):
    rule_id = "low_battery"
    severity = "high"
    description = "Drone battery drops below the low-battery threshold."

    def reset(self):
        self._low = False

    def on_telemetry(self, tel):
        if tel.battery_pct < self.cfg.low_battery_pct and not self._low:
            self._low = True
            return [Alert(tel.ts, self.rule_id, self.severity, tel.location, "drone",
                          f"Drone battery low ({tel.battery_pct:.0f}%)")]
        if tel.battery_pct >= self.cfg.battery_recover_pct:
            self._low = False
        return []


class AltitudeBreachRule(Rule):
    rule_id = "altitude_breach"
    severity = "medium"
    description = "Drone flies above the maximum altitude."

    def reset(self):
        self._breach = False

    def on_telemetry(self, tel):
        if tel.altitude_m > self.cfg.max_altitude_m and not self._breach:
            self._breach = True
            return [Alert(tel.ts, self.rule_id, self.severity, tel.location, "drone",
                          f"Drone altitude {tel.altitude_m:.0f} m exceeds limit "
                          f"{self.cfg.max_altitude_m:.0f} m")]
        if tel.altitude_m <= self.cfg.max_altitude_m:
            self._breach = False
        return []


class UnknownVehicleDwellRule(Rule):
    """Unknown vehicle sitting still in one zone for >= vehicle_dwell_seconds (any hour)."""
    rule_id = "unknown_vehicle_dwell"
    severity = "medium"  # escalated to high at night
    description = "An unknown vehicle stays parked in one zone for the dwell time (high at night)."

    def reset(self):
        self._tracks = {}

    def on_frame(self, frame, telemetry):
        out = []
        t = parse_ts(frame.ts)
        for d in frame.detections:
            if d.object_type != "vehicle" or is_known_vehicle(d, self.cfg):
                continue
            key = (d.track_id or d.vehicle_key, frame.location)
            if d.activity not in self.cfg.vehicle_stationary_activities:
                self._tracks.pop(key, None)
                continue
            st = self._tracks.get(key)
            if st is None or (t - st["last"]).total_seconds() > self.cfg.vehicle_dwell_gap_seconds:
                st = {"first": t, "last": t, "alerted": False}
                self._tracks[key] = st
            else:
                st["last"] = t
            dwell = (t - st["first"]).total_seconds()
            if dwell >= self.cfg.vehicle_dwell_seconds and not st["alerted"]:
                st["alerted"] = True
                sev = "high" if is_night(frame.ts, self.cfg) else self.severity
                out.append(Alert(frame.ts, self.rule_id, sev, frame.location, d.label,
                                 f"Unknown vehicle ({d.label}) parked at "
                                 f"{pretty_zone(frame.location)} for {int(dwell // 60)} min",
                                 frame.frame_id))
        return out


class GroupGatheringRule(Rule):
    """N or more people in one zone at the same time."""
    rule_id = "group_gathering"
    severity = "medium"  # escalated to high at night
    description = "Several people are in the same frame (group size threshold; high at night)."

    def reset(self):
        self._last = {}

    def on_frame(self, frame, telemetry):
        n = sum(1 for d in frame.detections if d.object_type == "person")
        if n < self.cfg.group_size_threshold:
            return []
        t = parse_ts(frame.ts)
        last = self._last.get(frame.location)
        self._last[frame.location] = t
        if last is not None and (t - last).total_seconds() <= self.cfg.loiter_gap_seconds:
            return []  # same gathering, already reported
        sev = "high" if is_night(frame.ts, self.cfg) else self.severity
        return [Alert(frame.ts, self.rule_id, sev, frame.location, f"{n} people",
                      f"Group of {n} people at {pretty_zone(frame.location)}", frame.frame_id)]


class SuspiciousActivityRule(Rule):
    """Activities that are alarming by themselves (climbing a fence, running...)."""
    rule_id = "suspicious_activity"
    severity = "high"
    description = "A detection shows an activity from the suspicious-activity list."

    def reset(self):
        self._seen = set()

    def on_frame(self, frame, telemetry):
        out = []
        for d in frame.detections:
            if d.activity not in self.cfg.suspicious_activities:
                continue
            key = (d.track_id or d.label, frame.location, d.activity)
            if key in self._seen:
                continue
            self._seen.add(key)
            out.append(Alert(frame.ts, self.rule_id, self.severity, frame.location,
                             d.track_id or d.label,
                             f"{d.label} {d.activity.replace('_', ' ')} at "
                             f"{pretty_zone(frame.location)}", frame.frame_id))
        return out


class SpeedBreachRule(Rule):
    rule_id = "speed_breach"
    severity = "medium"
    description = "Drone flies faster than the maximum speed."

    def reset(self):
        self._breach = False

    def on_telemetry(self, tel):
        if tel.speed_mps > self.cfg.max_speed_mps and not self._breach:
            self._breach = True
            return [Alert(tel.ts, self.rule_id, self.severity, tel.location, "drone",
                          f"Drone speed {tel.speed_mps:.1f} m/s exceeds limit "
                          f"{self.cfg.max_speed_mps:.0f} m/s")]
        if tel.speed_mps <= self.cfg.max_speed_mps:
            self._breach = False
        return []


class GeofenceBreachRule(Rule):
    rule_id = "geofence_breach"
    severity = "high"
    description = "Drone is farther from the dock than the geofence radius."

    def reset(self):
        self._outside = False

    def on_telemetry(self, tel):
        if tel.lat == 0 and tel.lon == 0:
            return []  # no GPS fix
        dist = distance_m(BASE_LAT, BASE_LON, tel.lat, tel.lon)
        if dist > self.cfg.geofence_radius_m and not self._outside:
            self._outside = True
            return [Alert(tel.ts, self.rule_id, self.severity, tel.location, "drone",
                          f"Drone is {dist:.0f} m from the dock, outside the "
                          f"{self.cfg.geofence_radius_m:.0f} m geofence")]
        if dist <= self.cfg.geofence_radius_m:
            self._outside = False
        return []


ALL_RULES = [
    AfterHoursPersonRule, LoiteringRule, RestrictedZoneRule, UnknownVehicleNightRule,
    RepeatVehicleEntryRule, LowBatteryRule, AltitudeBreachRule,
    UnknownVehicleDwellRule, GroupGatheringRule, SuspiciousActivityRule,
    SpeedBreachRule, GeofenceBreachRule,
]


def describe_rules() -> List[dict]:
    """Rule id / base severity / description, for the dashboard."""
    return [{"rule_id": r.rule_id, "severity": r.severity, "description": r.description}
            for r in ALL_RULES]


def default_rules(cfg: RuleConfig) -> List[Rule]:
    """Every rule except those listed in cfg.disabled_rules."""
    return [r(cfg) for r in ALL_RULES if r.rule_id not in cfg.disabled_rules]

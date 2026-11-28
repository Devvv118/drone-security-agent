"""Unit tests: each rule in isolation with hand-built frames / telemetry."""
from drone_agent.config import BASE_LAT, BASE_LON, RuleConfig
from drone_agent.models import Detection, Frame, Telemetry
from drone_agent.rules import (
    AfterHoursPersonRule, AltitudeBreachRule, GeofenceBreachRule, GroupGatheringRule,
    LoiteringRule, LowBatteryRule, RepeatVehicleEntryRule, RestrictedZoneRule, SpeedBreachRule,
    SuspiciousActivityRule, UnknownVehicleDwellRule, UnknownVehicleNightRule,
    default_rules, is_known_vehicle, is_night,
)

CFG = RuleConfig()


def frame(hms, zone, *dets, fid=1):
    return Frame(fid, f"2026-11-27T{hms}", zone, "", list(dets))


def person(activity="standing", track="P1"):
    return Detection(object_type="person", label="Person", activity=activity, track_id=track)


def vehicle(label="Black Toyota Camry", activity="parked", track="V1"):
    return Detection(object_type="vehicle", label=label, subtype="sedan",
                     activity=activity, track_id=track)


def tel(hms, battery=80.0, alt=30.0):
    return Telemetry(f"2026-11-27T{hms}", 0.0, 0.0, alt, battery, 0.0, "garage", "patrolling")


def test_is_night_boundaries():
    assert is_night("2026-11-27T22:00:00", CFG)
    assert is_night("2026-11-27T04:59:00", CFG)
    assert not is_night("2026-11-27T05:00:00", CFG)
    assert not is_night("2026-11-27T21:59:00", CFG)


def test_loitering_triggers_at_threshold_not_before():
    r = LoiteringRule(CFG)
    assert r.on_frame(frame("00:00:00", "main_gate", person()), None) == []
    alerts = r.on_frame(frame("00:01:00", "main_gate", person()), None)
    assert len(alerts) == 1
    assert alerts[0].severity == "critical"
    assert "loitering at main gate" in alerts[0].message
    # Only once per dwell.
    assert r.on_frame(frame("00:02:00", "main_gate", person()), None) == []


def test_loitering_daytime_is_medium():
    r = LoiteringRule(CFG)
    r.on_frame(frame("12:00:00", "main_gate", person()), None)
    alerts = r.on_frame(frame("12:01:00", "main_gate", person()), None)
    assert alerts[0].severity == "medium"


def test_walking_person_is_not_loitering():
    r = LoiteringRule(CFG)
    for m in range(4):
        assert r.on_frame(frame(f"15:0{m}:00", "main_gate", person("walking")), None) == []


def test_loitering_timer_resets_after_gap():
    r = LoiteringRule(CFG)
    r.on_frame(frame("00:00:00", "main_gate", person()), None)
    assert r.on_frame(frame("00:10:00", "main_gate", person()), None) == []


def test_after_hours_person():
    r = AfterHoursPersonRule(CFG)
    assert r.on_frame(frame("12:00:00", "main_gate", person()), None) == []
    assert len(r.on_frame(frame("00:00:00", "main_gate", person()), None)) == 1
    # Same track, same zone -> no duplicate.
    assert r.on_frame(frame("00:01:00", "main_gate", person()), None) == []


def test_restricted_zone():
    r = RestrictedZoneRule(CFG)
    assert r.on_frame(frame("10:00:00", "main_gate", person()), None) == []
    alerts = r.on_frame(frame("10:00:00", "perimeter_fence", person()), None)
    assert len(alerts) == 1 and alerts[0].severity == "critical"


def test_unknown_vehicle_at_night():
    r = UnknownVehicleNightRule(CFG)
    assert len(r.on_frame(frame("02:30:00", "backyard", vehicle()), None)) == 1


def test_known_vehicle_at_night_is_ignored():
    r = UnknownVehicleNightRule(CFG)
    known = vehicle(label="Blue Ford F150")
    assert r.on_frame(frame("01:00:00", "garage", known), None) == []


def test_unknown_vehicle_by_day_is_ignored():
    r = UnknownVehicleNightRule(CFG)
    assert r.on_frame(frame("14:00:00", "main_gate", vehicle()), None) == []


def test_repeat_vehicle_entry():
    r = RepeatVehicleEntryRule(CFG)
    f150 = lambda: vehicle(label="Blue Ford F150", activity="entering")
    assert r.on_frame(frame("08:30:00", "main_gate", f150()), None) == []
    assert r.on_frame(frame("08:31:00", "main_gate", f150()), None) == []  # same episode
    alerts = r.on_frame(frame("17:45:00", "main_gate", f150()), None)
    assert len(alerts) == 1
    assert "2 times" in alerts[0].message


def test_low_battery_fires_once_and_rearms():
    r = LowBatteryRule(CFG)
    assert len(r.on_telemetry(tel("21:05:00", battery=19))) == 1
    assert r.on_telemetry(tel("21:06:00", battery=18)) == []
    assert r.on_telemetry(tel("21:30:00", battery=26)) == []
    assert len(r.on_telemetry(tel("21:40:00", battery=15))) == 1


def test_altitude_breach_fires_once_and_rearms():
    r = AltitudeBreachRule(CFG)
    assert len(r.on_telemetry(tel("13:04:00", alt=75))) == 1
    assert r.on_telemetry(tel("13:05:00", alt=80)) == []
    assert r.on_telemetry(tel("13:06:00", alt=30)) == []
    assert len(r.on_telemetry(tel("13:07:00", alt=70))) == 1


# ----------------------------------------------------------------- newer rules
def run_each_minute(rule, hour, minutes, zone, make_det):
    out = []
    for m in range(minutes + 1):
        out += rule.on_frame(frame(f"{hour}:{m:02d}:00", zone, make_det()), None)
    return out


def test_unknown_vehicle_dwell_triggers_at_threshold_once():
    r = UnknownVehicleDwellRule(CFG)
    alerts = run_each_minute(r, "10", 12, "main_gate", vehicle)
    assert len(alerts) == 1
    assert alerts[0].ts.endswith("10:10:00") and alerts[0].severity == "medium"


def test_unknown_vehicle_dwell_is_high_at_night():
    r = UnknownVehicleDwellRule(CFG)
    alerts = run_each_minute(r, "02", 10, "backyard", vehicle)
    assert len(alerts) == 1 and alerts[0].severity == "high"


def test_unknown_vehicle_dwell_ignores_known_and_moving_vehicles():
    r = UnknownVehicleDwellRule(CFG)
    assert run_each_minute(r, "10", 12, "garage", lambda: vehicle(label="Blue Ford F150")) == []
    r = UnknownVehicleDwellRule(CFG)
    assert run_each_minute(r, "10", 12, "main_gate", lambda: vehicle(activity="driving")) == []


def test_dwell_threshold_is_configurable():
    r = UnknownVehicleDwellRule(RuleConfig(vehicle_dwell_seconds=120))
    alerts = run_each_minute(r, "10", 5, "main_gate", vehicle)
    assert len(alerts) == 1 and alerts[0].ts.endswith("10:02:00")


def test_known_vehicle_is_matched_by_label_ignoring_case():
    assert is_known_vehicle(Detection(object_type="vehicle", label="BLUE Ford F150"), CFG)
    assert not is_known_vehicle(Detection(object_type="vehicle", label="Silver truck"), CFG)


def test_group_gathering():
    r = GroupGatheringRule(CFG)
    two = [person("walking", "P1"), person("walking", "P2")]
    assert r.on_frame(frame("18:30:00", "backyard", *two), None) == []
    three = two + [person("walking", "P3")]
    alerts = r.on_frame(frame("18:31:00", "backyard", *three), None)
    assert len(alerts) == 1 and "Group of 3" in alerts[0].message
    assert r.on_frame(frame("18:32:00", "backyard", *three), None) == []  # same gathering


def test_group_size_is_configurable():
    r = GroupGatheringRule(RuleConfig(group_size_threshold=2))
    alerts = r.on_frame(frame("12:00:00", "garage", person(track="P1"), person(track="P2")), None)
    assert len(alerts) == 1


def test_suspicious_activity_once_per_track():
    r = SuspiciousActivityRule(CFG)
    assert r.on_frame(frame("12:00:00", "garage", person("walking")), None) == []
    assert len(r.on_frame(frame("19:10:00", "garage", person("running")), None)) == 1
    assert r.on_frame(frame("19:11:00", "garage", person("running")), None) == []
    assert len(r.on_frame(frame("19:12:00", "garage", person("climbing_fence")), None)) == 1


def _tel(speed=1.0, lat=BASE_LAT, lon=BASE_LON):
    return Telemetry("2026-11-27T13:00:00", lat, lon, 30.0, 80.0, speed, "garage", "patrolling")


def test_speed_breach_fires_once_and_rearms():
    r = SpeedBreachRule(CFG)
    assert len(r.on_telemetry(_tel(speed=18))) == 1
    assert r.on_telemetry(_tel(speed=19)) == []
    assert r.on_telemetry(_tel(speed=2)) == []
    assert len(r.on_telemetry(_tel(speed=15))) == 1


def test_geofence_breach_fires_once_and_rearms():
    r = GeofenceBreachRule(CFG)
    assert r.on_telemetry(_tel(lat=BASE_LAT + 0.0006)) == []  # ~67 m from the dock
    assert len(r.on_telemetry(_tel(lat=BASE_LAT + 0.003))) == 1  # ~330 m
    assert r.on_telemetry(_tel(lat=BASE_LAT + 0.004)) == []
    assert r.on_telemetry(_tel()) == []
    assert len(r.on_telemetry(_tel(lat=BASE_LAT + 0.003))) == 1


def test_geofence_ignores_missing_gps_fix():
    assert GeofenceBreachRule(CFG).on_telemetry(_tel(lat=0.0, lon=0.0)) == []


def test_default_rules_respect_disabled_list():
    ids = {r.rule_id for r in default_rules(CFG)}
    assert len(ids) == 12
    ids = {r.rule_id for r in default_rules(RuleConfig(disabled_rules=("loitering", "low_battery")))}
    assert len(ids) == 10 and "loitering" not in ids and "low_battery" not in ids

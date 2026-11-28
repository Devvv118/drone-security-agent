"""Settings persistence, re-running rules on stored data, vehicle registry, frame-aligned telemetry."""
import json
from dataclasses import asdict

from drone_agent import queries, synthetic
from drone_agent.config import (RuleConfig, Settings, TelemetryConfig, VideoConfig,
                                load_settings, save_settings)
from drone_agent.db import SecurityDB
from drone_agent.pipeline import SecurityPipeline


# ------------------------------------------------------------------ settings file
def test_settings_round_trip_keeps_tuples(tmp_path):
    path = tmp_path / "settings.json"
    s = Settings(RuleConfig(loiter_seconds=30, known_vehicles=("a", "b"), disabled_rules=("loitering",)),
                 VideoConfig(every_s=1.0, max_frames=7), TelemetryConfig(cruise_altitude_m=44.0))
    save_settings(s, path)
    loaded = load_settings(path)
    assert loaded == s
    assert isinstance(loaded.rules.known_vehicles, tuple)


def test_missing_or_corrupt_settings_fall_back_to_defaults(tmp_path):
    assert load_settings(tmp_path / "nope.json") == Settings()
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert load_settings(bad) == Settings()


def test_unknown_keys_ignored_and_missing_keys_defaulted(tmp_path):
    path = tmp_path / "s.json"
    path.write_text(json.dumps({"rules": {"bogus": 1, "loiter_seconds": 45}}))
    s = load_settings(path)
    assert s.rules.loiter_seconds == 45
    assert s.rules.night_start_hour == RuleConfig().night_start_hour
    assert s.video == VideoConfig()


# ------------------------------------------------------------------ config drives rules
def test_loiter_setting_changes_pipeline_result(scenario):
    tel, frames = scenario
    db = SecurityDB(":memory:")
    SecurityPipeline(db, cfg=RuleConfig(loiter_seconds=120)).run(tel, frames)
    assert [a["ts"] for a in db.get_alerts(rule_id="loitering")] == ["2026-11-27T00:02:00"]
    db.close()


def test_disabled_rule_does_not_fire(scenario):
    tel, frames = scenario
    db = SecurityDB(":memory:")
    SecurityPipeline(db, cfg=RuleConfig(disabled_rules=("loitering",))).run(tel, frames)
    assert db.get_alerts(rule_id="loitering") == []
    assert db.get_alerts(rule_id="after_hours_person")  # others still work
    db.close()


def test_rerun_applies_new_config_to_stored_data(scenario):
    tel, frames = scenario
    db = SecurityDB(":memory:")
    before = SecurityPipeline(db).run(tel, frames)["counts"]
    assert db.get_alerts(rule_id="loitering")[0]["ts"] == "2026-11-27T00:01:00"

    after = SecurityPipeline(db, cfg=RuleConfig(loiter_seconds=120)).rerun()["counts"]
    assert db.get_alerts(rule_id="loitering")[0]["ts"] == "2026-11-27T00:02:00"
    for table in ("telemetry", "frames", "detections", "logs"):
        assert after[table] == before[table]
    db.close()


# ------------------------------------------------------------------ vehicle registry
def test_vehicle_registry(loaded_db):
    reg = {v["vehicle"]: v for v in queries.vehicle_registry(loaded_db)}
    assert {"Blue Ford F150", "Black Toyota Camry", "Grey Honda Civic"} <= set(reg)
    f150 = reg["Blue Ford F150"]
    assert f150["status"] == "known" and f150["entries"] == 2 and f150["sightings"] == 16
    assert f150["zones"] == "garage, main_gate"
    assert reg["Black Toyota Camry"]["status"] == "unknown"
    assert queries.vehicle_registry(loaded_db)[0]["status"] == "unknown"  # unknown listed first


def test_registry_known_status_follows_config(loaded_db):
    cfg = RuleConfig(known_vehicles=("grey honda civic",))
    reg = {v["vehicle"]: v for v in queries.vehicle_registry(loaded_db, cfg)}
    assert reg["Grey Honda Civic"]["status"] == "known"


# ------------------------------------------------------------------ telemetry for frame splits
def _frames(n=5, step=2, zone="main_gate"):
    return [{"frame_id": i + 1, "ts": f"2026-11-27T12:00:{i * step:02d}", "location": zone}
            for i in range(n)]


def test_telemetry_matches_frame_splits_one_to_one():
    frames = _frames()
    tel = synthetic.telemetry_for_frames(frames)
    assert [t.ts for t in tel] == [f["ts"] for f in frames]
    assert all(t.location == "main_gate" and t.status == "patrolling" for t in tel)


def test_telemetry_is_deterministic_and_battery_drains():
    a = synthetic.telemetry_for_frames(_frames(), seed=3)
    b = synthetic.telemetry_for_frames(_frames(), seed=3)
    assert [asdict(t) for t in a] == [asdict(t) for t in b]
    batt = [t.battery_pct for t in a]
    assert batt[0] == 100.0 and batt == sorted(batt, reverse=True)


def test_telemetry_battery_drain_is_proportional_to_elapsed_time():
    frames = [{"ts": "2026-11-27T12:00:00", "location": "garage"},
              {"ts": "2026-11-27T12:01:00", "location": "garage"}]
    tel = synthetic.telemetry_for_frames(frames)
    assert tel[1].battery_pct == 99.6  # 0.4 % per minute


def test_telemetry_follows_zone_and_dock():
    frames = [{"ts": "2026-11-27T12:00:00", "location": "dock"},
              {"ts": "2026-11-27T12:00:02", "location": "garage"}]
    docked, flying = synthetic.telemetry_for_frames(frames)
    assert docked.status == "docked" and docked.altitude_m == 0.0 and docked.speed_mps == 0.0
    assert flying.status == "patrolling" and flying.altitude_m > 20


def test_telemetry_config_can_trigger_health_alerts():
    cfg = TelemetryConfig(cruise_altitude_m=70.0, altitude_jitter_m=0.0, battery_start_pct=15.0)
    tel = synthetic.telemetry_for_frames(_frames(), cfg)
    db = SecurityDB(":memory:")
    result = SecurityPipeline(db).run(tel, [])
    assert {"altitude_breach", "low_battery"} <= {a.rule_id for a in result["alerts"]}
    db.close()

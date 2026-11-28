"""End-to-end: synthetic day -> pipeline -> DB -> alerts/logs."""
from drone_agent import synthetic
from drone_agent.db import SecurityDB
from drone_agent.pipeline import SecurityPipeline

EXPECTED_RULES = {
    "after_hours_person", "loitering", "restricted_zone", "unknown_vehicle_night",
    "repeat_vehicle_entry", "low_battery", "altitude_breach",
    "unknown_vehicle_dwell", "group_gathering", "suspicious_activity",
    "speed_breach", "geofence_breach",
}


def _by_rule(db, rule_id):
    return db.get_alerts(rule_id=rule_id)


def test_all_expected_rules_fire(loaded_db):
    assert {a["rule_id"] for a in loaded_db.get_alerts()} == EXPECTED_RULES


def test_person_loitering_at_main_gate_0001(loaded_db):
    alerts = _by_rule(loaded_db, "loitering")
    assert len(alerts) == 1
    a = alerts[0]
    assert a["ts"] == "2026-11-27T00:01:00"
    assert a["zone"] == "main_gate"
    assert a["severity"] == "critical"


def test_restricted_zone_alert(loaded_db):
    alerts = _by_rule(loaded_db, "restricted_zone")
    assert len(alerts) == 1 and alerts[0]["ts"] == "2026-11-27T03:15:00"


def test_unknown_vehicle_at_night_alert(loaded_db):
    alerts = _by_rule(loaded_db, "unknown_vehicle_night")
    assert len(alerts) == 1
    assert alerts[0]["zone"] == "backyard" and "Black Toyota Camry" in alerts[0]["message"]


def test_truck_second_entry_alert(loaded_db):
    alerts = _by_rule(loaded_db, "repeat_vehicle_entry")
    assert len(alerts) == 1
    assert alerts[0]["ts"] == "2026-11-27T17:45:00"
    assert "2 times" in alerts[0]["message"]


def test_drone_health_alerts(loaded_db):
    assert _by_rule(loaded_db, "altitude_breach")[0]["ts"] == "2026-11-27T13:04:00"
    assert _by_rule(loaded_db, "low_battery")[0]["ts"] == "2026-11-27T21:05:00"


def test_unknown_vehicle_dwell_alert(loaded_db):
    alerts = _by_rule(loaded_db, "unknown_vehicle_dwell")
    assert len(alerts) == 1  # the 5-minute night Camry stay is below the 10-minute threshold
    a = alerts[0]
    assert a["ts"] == "2026-11-27T10:30:00" and a["zone"] == "main_gate"
    assert a["severity"] == "medium" and "Grey Honda Civic" in a["message"]


def test_group_gathering_alert(loaded_db):
    alerts = _by_rule(loaded_db, "group_gathering")
    assert len(alerts) == 1  # one alert for the whole 4-minute gathering
    assert alerts[0]["ts"] == "2026-11-27T18:30:00" and alerts[0]["zone"] == "backyard"
    assert "3 people" in alerts[0]["message"]


def test_suspicious_activity_alerts(loaded_db):
    times = [a["ts"] for a in _by_rule(loaded_db, "suspicious_activity")]
    assert times == ["2026-11-27T03:15:00", "2026-11-27T19:10:00"]  # fence climb, running person


def test_drone_speed_and_geofence_alerts(loaded_db):
    assert [a["ts"] for a in _by_rule(loaded_db, "speed_breach")] == ["2026-11-27T13:06:00"]
    assert [a["ts"] for a in _by_rule(loaded_db, "geofence_breach")] == ["2026-11-27T13:07:00"]


def test_expected_rules_cover_every_rule():
    from drone_agent.rules import ALL_RULES
    assert EXPECTED_RULES == {r.rule_id for r in ALL_RULES}


def test_each_rule_first_fires_at_its_scripted_time(loaded_db):
    for rule_id, hhmm in synthetic.RULE_TRIGGERS.items():
        alerts = _by_rule(loaded_db, rule_id)
        assert alerts, f"{rule_id} never fired"
        assert alerts[0]["ts"][11:16] == hhmm, (rule_id, alerts[0]["ts"])


def test_normal_situations_raise_no_alerts(loaded_db):
    for start, end in synthetic.NORMAL_WINDOWS:
        for a in loaded_db.get_alerts():
            assert not (start <= a["ts"][11:16] < end), (start, end, a)


def test_truck_logged_at_garage_1200(loaded_db):
    messages = [r["message"] for r in loaded_db.get_logs()]
    assert "Blue Ford F150 spotted at garage, 12:00." in messages


def test_log_written_once_per_sighting_episode(loaded_db):
    gate_person = [r for r in loaded_db.get_logs()
                   if r["message"].startswith("Person spotted at main gate, 00:")]
    assert len(gate_person) == 1  # 4 frames, 1 log line


def test_rerun_is_idempotent(scenario):
    tel, frames = scenario
    db = SecurityDB(":memory:")
    pipe = SecurityPipeline(db)
    first = pipe.run(tel, frames)["counts"]
    second = pipe.run(tel, frames)["counts"]
    assert first == second
    db.close()


def test_pipeline_accepts_plain_dicts(scenario):
    from dataclasses import asdict
    tel, frames = scenario
    db = SecurityDB(":memory:")
    result = SecurityPipeline(db).run([asdict(t) for t in tel], [f.to_dict() for f in frames])
    assert {a.rule_id for a in result["alerts"]} == EXPECTED_RULES
    db.close()

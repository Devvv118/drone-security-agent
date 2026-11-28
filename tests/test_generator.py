from dataclasses import asdict

from drone_agent import synthetic
from drone_agent.config import BASE_LAT, TelemetryConfig


def test_generation_is_deterministic():
    t1, f1 = synthetic.generate_scenario(seed=3)
    t2, f2 = synthetic.generate_scenario(seed=3)
    assert [asdict(t) for t in t1] == [asdict(t) for t in t2]
    assert [f.to_dict() for f in f1] == [f.to_dict() for f in f2]


def test_one_telemetry_record_per_tick(scenario):
    tel, _ = scenario
    assert len(tel) == 24 * 60  # 60 s ticks over 24 h


def test_frames_only_while_airborne(scenario):
    tel, frames = scenario
    by_ts = {t.ts: t for t in tel}
    assert frames, "scenario should contain frames"
    for f in frames:
        assert by_ts[f.ts].status == "patrolling"
        assert by_ts[f.ts].location == f.location


def test_frame_ids_unique_and_sequential(scenario):
    _, frames = scenario
    assert [f.frame_id for f in frames] == list(range(1, len(frames) + 1))


def test_scenario_contains_expected_truck_events(scenario):
    _, frames = scenario
    truck = [f for f in frames if any(d.label == "Blue Ford F150" for d in f.detections)]
    assert any(f.location == "garage" and f.ts.endswith("T12:00:00") for f in truck)
    assert sum(1 for f in truck if f.location == "main_gate") >= 2


def test_anomalies_injected(scenario):
    tel, _ = scenario
    by_ts = {t.ts: t for t in tel}
    assert by_ts["2026-11-27T13:04:00"].altitude_m == 75.0
    assert by_ts["2026-11-27T21:05:00"].battery_pct == 14.0


def test_jsonl_round_trip(scenario, tmp_path):
    tel, frames = scenario
    t_path, f_path = synthetic.write_scenario(tel, frames, tmp_path)
    assert len(synthetic.load_jsonl(t_path)) == len(tel)
    loaded = synthetic.load_jsonl(f_path)
    assert len(loaded) == len(frames)
    assert loaded[0]["frame_id"] == 1 and "detections" in loaded[0]


def test_new_scripted_events_present(scenario):
    _, frames = scenario
    by_ts = {f.ts: f for f in frames}
    assert len(by_ts["2026-11-27T18:30:00"].detections) == 3  # group of three
    assert by_ts["2026-11-27T19:10:00"].detections[0].activity == "running"
    assert by_ts["2026-11-27T16:20:00"].detections[0].label == "Red Maruti Swift"
    assert by_ts["2026-11-27T10:20:00"].detections[0].activity == "parked"


def test_speed_and_position_anomalies_injected(scenario):
    tel, _ = scenario
    by_ts = {t.ts: t for t in tel}
    assert by_ts["2026-11-27T13:06:00"].speed_mps == 18.0
    assert by_ts["2026-11-27T13:07:00"].lat > BASE_LAT + 0.002


def test_telemetry_config_changes_flight_model():
    tel, _ = synthetic.generate_scenario(
        tel_cfg=TelemetryConfig(cruise_altitude_m=50.0, altitude_jitter_m=0.0))
    flying = [t for t in tel if t.status == "patrolling" and not t.ts.endswith("T13:04:00")]
    assert flying and all(t.altitude_m == 50.0 for t in flying)


def test_every_rule_has_a_scripted_trigger():
    from drone_agent.rules import ALL_RULES
    assert set(synthetic.RULE_TRIGGERS) == {r.rule_id for r in ALL_RULES}


def test_normal_situations_are_scripted(scenario):
    _, frames = scenario
    by_ts = {f.ts: f for f in frames}
    two_walking = by_ts["2026-11-27T09:15:00"].detections
    assert [d.activity for d in two_walking] == ["walking", "walking"]  # below group size
    brief_stop = by_ts["2026-11-27T11:00:00"]
    assert [d.activity for d in brief_stop.detections] == ["standing"]
    assert "2026-11-27T11:01:00" not in by_ts  # the drone is back on the dock

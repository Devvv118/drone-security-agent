import json

import pytest

from drone_agent import queries


def test_normalize_time():
    assert queries.normalize_time("00:01", "2026-11-27") == "2026-11-27T00:01:00"
    assert queries.normalize_time("9:05", "2026-11-27") == "2026-11-27T09:05:00"
    assert queries.normalize_time("2026-11-27T10:00:00", "2026-11-27") == "2026-11-27T10:00:00"
    assert queries.normalize_time("", "2026-11-27") is None


def test_search_frames_show_all_truck_events(loaded_db):
    rows = queries.search_frames(loaded_db, "truck")
    zones = {r["location"] for r in rows}
    assert zones == {"main_gate", "garage"}
    assert len(rows) == 3 + 10 + 3


def test_search_frames_with_hhmm_range_and_zone(loaded_db):
    rows = queries.search_frames(loaded_db, start="00:00", end="00:05", zone="main gate")
    assert len(rows) == 4


def test_search_falls_back_to_full_text(loaded_db):
    rows = queries.search_frames(loaded_db, "climbing")
    assert len(rows) == 3


def test_vehicle_history_f150(loaded_db):
    hist = queries.vehicle_history(loaded_db, "F150")
    assert hist["entries"] == 2
    assert [v["zone"] for v in hist["visits"]] == ["main_gate", "garage", "main_gate"]


def test_daily_summary_matches_db(loaded_db):
    s = queries.daily_summary(loaded_db)
    assert s["counts"]["alerts"] == len(s["alerts"])
    assert sum(s["alerts_by_severity"].values()) == s["counts"]["alerts"]
    assert "Blue Ford F150" in s["vehicles_seen"]


def test_alert_formatting(loaded_db):
    a = loaded_db.get_alerts(rule_id="loitering")[0]
    assert queries.format_alert_row(a) == "[CRITICAL] Person loitering at main gate, 00:01."


def test_langchain_tools_return_json(loaded_db):
    pytest.importorskip("langchain_core")
    from drone_agent.agent import build_tools

    tools = {t.name: t for t in build_tools(loaded_db)}
    assert set(tools) == {"search_frames", "get_alerts", "vehicle_history", "daily_summary",
                          "get_unprocessed_frames"}
    out = json.loads(tools["search_frames"].invoke({"query": "truck"}))
    assert len(out) == 16
    assert any("garage" in line for line in out)

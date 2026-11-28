def test_all_frames_and_detections_indexed(loaded_db, scenario):
    tel, frames = scenario
    counts = loaded_db.counts()
    assert counts["telemetry"] == len(tel)
    assert counts["frames"] == len(frames)
    assert counts["detections"] == sum(len(f.detections) for f in frames)


def test_query_by_object_truck(loaded_db):
    rows = loaded_db.query_frames(obj="truck")
    assert rows
    assert all("F150" in r["description"] for r in rows)
    assert any(r["ts"] == "2026-11-27T12:00:00" and r["location"] == "garage" for r in rows)


def test_query_by_object_type_person(loaded_db):
    rows = loaded_db.query_frames(obj="person")
    assert rows
    assert all("Person" in r["description"] for r in rows)


def test_query_by_time_window(loaded_db):
    rows = loaded_db.query_frames(start="2026-11-27T00:00:00", end="2026-11-27T00:05:00")
    assert len(rows) == 4
    assert all(r["location"] == "main_gate" for r in rows)


def test_query_by_zone(loaded_db):
    rows = loaded_db.query_frames(zone="perimeter_fence", obj="person")
    assert len(rows) == 3


def test_full_text_search(loaded_db):
    rows = loaded_db.query_frames(text="climbing")
    assert len(rows) == 3
    assert all(r["location"] == "perimeter_fence" for r in rows)


def test_full_text_handles_special_characters(loaded_db):
    # Must not raise an FTS syntax error.
    loaded_db.query_frames(text='truck" OR (garage')


def test_no_match_returns_empty(loaded_db):
    assert loaded_db.query_frames(obj="helicopter") == []

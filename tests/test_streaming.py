"""Simulated real-time streaming + 'not processed' frame handling.

No API key, no network, no real waiting: Gemini is a fake LLM and time is a fake clock.
"""
import sqlite3
from dataclasses import asdict
from datetime import datetime, timedelta

import pytest

from drone_agent import queries, streaming, synthetic
from drone_agent.analyzers import GeminiVLMAnalyzer
from drone_agent.config import Settings, StreamConfig, load_settings, save_settings
from drone_agent.db import SecurityDB
from drone_agent.pipeline import SecurityPipeline

PERSON = {"object_type": "person", "label": "Person", "activity": "standing"}


# ------------------------------------------------------------------ helpers
class FakeTime:
    """Fake clock + sleep: sleeping just moves the clock forward and records the wait."""

    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


class FlakyLLM:
    """Fails on the listed call numbers (1-based); otherwise sees one person standing."""

    def __init__(self, fail_calls=()):
        self.fail_calls = set(fail_calls)
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        if self.calls in self.fail_calls:
            raise RuntimeError("429 quota exceeded")
        return {"description": "A person stands at the gate.", "detections": [PERSON]}


def make_frames(tmp_path, n=5, step_s=10, start="2026-11-27T00:00:00", zone="main_gate"):
    t0 = datetime.fromisoformat(start)
    out = []
    for i in range(n):
        p = tmp_path / f"{i}.jpg"
        p.write_bytes(bytes([i + 1]))  # distinct bytes -> distinct cache keys
        out.append({"frame_id": i + 1, "ts": (t0 + timedelta(seconds=step_s * i)).isoformat(),
                    "location": zone, "description": "", "detections": [], "image_path": str(p)})
    return out


def vlm(llm, **kw):
    return GeminiVLMAnalyzer(llm=llm, retry_backoff_s=0, max_retries=0, **kw)


def stream(pipeline, frames, **kw):
    ft = FakeTime()
    kw.setdefault("interval_s", 0)
    res = streaming.run_stream(pipeline, frames, sleep=ft.sleep, clock=ft.clock, **kw)
    return res, ft


# ------------------------------------------------------------------ pacing
def test_paced_waits_interval_between_items_but_not_before_the_first():
    ft = FakeTime()
    out = list(streaming.paced([1, 2, 3], 5.0, sleep=ft.sleep, clock=ft.clock))
    assert out == [1, 2, 3]
    assert ft.sleeps == pytest.approx([5.0, 5.0])


def test_paced_does_not_wait_when_the_consumer_is_already_slower_than_the_interval():
    ft = FakeTime()
    for _ in streaming.paced([1, 2, 3], 5.0, sleep=ft.sleep, clock=ft.clock):
        ft.now += 8.0  # e.g. Gemini took 8 s
    assert ft.sleeps == []  # runs late, never catches up in bursts


def test_paced_counts_processing_time_towards_the_interval():
    ft = FakeTime()
    for _ in streaming.paced([1, 2], 5.0, sleep=ft.sleep, clock=ft.clock):
        ft.now += 2.0
    assert ft.sleeps == pytest.approx([3.0])


def test_paced_zero_interval_never_sleeps():
    ft = FakeTime()
    assert list(streaming.paced(range(4), 0, sleep=ft.sleep, clock=ft.clock)) == [0, 1, 2, 3]
    assert ft.sleeps == []


# ------------------------------------------------------------------ streaming behaviour
def test_frames_are_pulled_one_at_a_time_never_all_up_front(tmp_path):
    frames = make_frames(tmp_path, n=4)
    pulled, seen = [], []

    def source():
        for f in frames:
            pulled.append(f["frame_id"])
            yield f

    db = SecurityDB(":memory:")
    stream(SecurityPipeline(db, analyzer=vlm(FlakyLLM())), source(),
           on_frame=lambda fr, al: seen.append((fr.frame_id, len(pulled))))
    assert seen == [(1, 1), (2, 2), (3, 3), (4, 4)]  # frame k handled when only k were pulled


def test_one_gemini_call_per_frame_and_paced(tmp_path):
    llm = FlakyLLM()
    db = SecurityDB(":memory:")
    res, ft = stream(SecurityPipeline(db, analyzer=vlm(llm)), make_frames(tmp_path, n=4),
                     interval_s=5.0)
    assert llm.calls == 4 and res["frames"] == 4
    assert ft.sleeps == pytest.approx([5.0, 5.0, 5.0])


def test_stream_result_equals_batch_result_on_the_synthetic_day(scenario):
    tel, frames = scenario
    batch_db = SecurityDB(":memory:")
    batch = SecurityPipeline(batch_db).run(tel, frames)

    live_db = SecurityDB(":memory:")
    live, _ = stream(SecurityPipeline(live_db), (f.to_dict() for f in frames), telemetry=tel)

    assert live["counts"] == batch["counts"]
    key = lambda a: (a.ts, a.rule_id, a.zone, a.message)
    assert [key(a) for a in live["alerts"]] == [key(a) for a in batch["alerts"]]
    assert live["unprocessed"] == 0
    assert [r["message"] for r in live_db.get_logs()] == [r["message"] for r in batch_db.get_logs()]


def test_simulated_telemetry_one_record_per_frame_and_health_rules_run(tmp_path):
    frames = make_frames(tmp_path, n=3)
    db = SecurityDB(":memory:")
    cfg = synthetic.TelemetryConfig(cruise_altitude_m=70.0, altitude_jitter_m=0.0)
    res, _ = stream(SecurityPipeline(db, analyzer=vlm(FlakyLLM())), frames,
                    telemetry_sim=synthetic.TelemetrySimulator(cfg))
    assert db.counts()["telemetry"] == 3
    assert [t["ts"] for t in db.get_telemetry()] == [f["ts"] for f in frames]
    assert "altitude_breach" in {a.rule_id for a in res["alerts"]}


def test_stream_data_is_committed_after_every_frame(tmp_path):
    """A second connection (like the dashboard) only sees committed rows."""
    path = tmp_path / "live.db"
    db = SecurityDB(path)
    reader = sqlite3.connect(path)
    seen = []
    stream(SecurityPipeline(db, analyzer=vlm(FlakyLLM())), make_frames(tmp_path, n=3),
           on_frame=lambda fr, al: seen.append(
               reader.execute("SELECT COUNT(*) FROM frames").fetchone()[0]))
    reader.close()
    db.close()
    assert seen == [1, 2, 3]


def test_telemetry_simulator_matches_telemetry_for_frames():
    frames = [{"ts": f"2026-11-27T12:00:{i * 2:02d}", "location": "garage"} for i in range(5)]
    sim = synthetic.TelemetrySimulator(seed=3)
    stepped = [sim.step(f["ts"], f["location"]) for f in frames]
    assert [asdict(t) for t in stepped] == [asdict(t) for t in
                                            synthetic.telemetry_for_frames(frames, seed=3)]


# ------------------------------------------------------------------ failure handling
def test_gemini_failure_marks_frame_not_processed_and_stream_continues(tmp_path):
    llm = FlakyLLM(fail_calls={2})  # no retries -> the 2nd frame fails for good
    db = SecurityDB(":memory:")
    res, _ = stream(SecurityPipeline(db, analyzer=vlm(llm)), make_frames(tmp_path, n=3))

    assert res["frames"] == 3 and res["unprocessed"] == 1
    assert db.counts()["frames"] == 3  # the failed frame is still on the record

    bad = db.get_unprocessed_frames()
    assert [b["frame_id"] for b in bad] == [2]
    assert "429" in bad[0]["status_note"]

    frame2 = [r for r in db.query_frames() if r["frame_id"] == 2][0]
    assert frame2["status"] == "unprocessed"
    assert "NOT PROCESSED" in frame2["description"] and "not mean the area was empty" in frame2["description"]
    assert frame2["image_path"].endswith("1.jpg")  # the image is kept for later review

    good = [r for r in db.query_frames() if r["frame_id"] != 2]
    assert all(r["status"] == "processed" for r in good)
    assert len(db.query_frames(obj="person")) == 2  # frames 1 and 3 were analysed normally


def test_failed_frame_is_logged_as_a_warning_and_raises_no_alerts(tmp_path):
    db = SecurityDB(":memory:")
    res, _ = stream(SecurityPipeline(db, analyzer=vlm(FlakyLLM(fail_calls={1}))),
                    make_frames(tmp_path, n=1))
    warn = [r for r in db.get_logs() if r["level"] == "warning"]
    assert len(warn) == 1 and "NOT PROCESSED" in warn[0]["message"] and warn[0]["frame_id"] == 1
    assert res["alerts"] == [] and db.get_alerts() == []


def test_unreadable_image_becomes_not_processed(tmp_path):
    frames = make_frames(tmp_path, n=2)
    frames[0]["image_path"] = str(tmp_path / "missing.jpg")
    llm = FlakyLLM()
    db = SecurityDB(":memory:")
    res, _ = stream(SecurityPipeline(db, analyzer=vlm(llm)), frames)
    assert res["unprocessed"] == 1 and llm.calls == 1  # no API call wasted on the bad frame
    assert "image could not be read" in db.get_unprocessed_frames()[0]["status_note"]


def test_analyzer_crash_is_contained_by_the_pipeline(tmp_path):
    class Exploding:
        def analyze(self, record):
            raise ValueError("boom")

    db = SecurityDB(":memory:")
    res, _ = stream(SecurityPipeline(db, analyzer=Exploding()), make_frames(tmp_path, n=2))
    assert res["frames"] == 2 and res["unprocessed"] == 2
    assert "ValueError: boom" in db.get_unprocessed_frames()[0]["status_note"]


def test_unusable_model_output_becomes_not_processed(tmp_path):
    class BadShape:
        def invoke(self, messages):
            return {"description": "x", "detections": [42]}  # a detection that is not a dict

    db = SecurityDB(":memory:")
    res, _ = stream(SecurityPipeline(db, analyzer=vlm(BadShape())), make_frames(tmp_path, n=1))
    assert res["unprocessed"] == 1
    assert "unusable model output" in db.get_unprocessed_frames()[0]["status_note"]


def test_failed_frames_are_never_cached_so_a_rerun_can_recover(tmp_path):
    frames = make_frames(tmp_path, n=2)
    cache = tmp_path / "cache"
    db = SecurityDB(":memory:")
    stream(SecurityPipeline(db, analyzer=vlm(FlakyLLM(fail_calls={1}), cache_dir=cache)), frames)
    assert len(list(cache.glob("*.json"))) == 1  # only the good frame was cached

    llm2 = FlakyLLM()  # Gemini is healthy again
    db2 = SecurityDB(":memory:")
    res, _ = stream(SecurityPipeline(db2, analyzer=vlm(llm2, cache_dir=cache)), frames)
    assert res["unprocessed"] == 0 and llm2.calls == 1  # only the previously failed frame is re-sent


def test_rerun_keeps_the_not_processed_status(tmp_path):
    db = SecurityDB(":memory:")
    pipe = SecurityPipeline(db, analyzer=vlm(FlakyLLM(fail_calls={2})))
    stream(pipe, make_frames(tmp_path, n=3))
    pipe.rerun()  # e.g. after changing rule settings; no API calls
    assert [b["frame_id"] for b in db.get_unprocessed_frames()] == [2]
    assert len([r for r in db.get_logs() if r["level"] == "warning"]) == 1


# ------------------------------------------------------------------ what the agent can see
def test_daily_summary_and_queries_expose_the_gap(tmp_path):
    db = SecurityDB(":memory:")
    stream(SecurityPipeline(db, analyzer=vlm(FlakyLLM(fail_calls={2}))), make_frames(tmp_path, n=3))

    summary = queries.daily_summary(db)
    assert len(summary["unprocessed_frames"]) == 1
    assert "NOT PROCESSED" in summary["unprocessed_frames"][0]
    assert "1 frame(s) could not be analysed" in summary["coverage_note"]

    rows = queries.unprocessed_frames(db, start="00:00", end="00:05")
    assert [r["frame_id"] for r in rows] == [2]
    assert queries.unprocessed_frames(db, start="05:00", end="06:00") == []


def test_clean_run_reports_full_coverage(loaded_db):
    summary = queries.daily_summary(loaded_db)
    assert summary["unprocessed_frames"] == [] and summary["coverage_note"] == "All frames were analysed."


def test_agent_has_a_tool_for_unprocessed_frames_and_prompt_warns_about_gaps(tmp_path):
    pytest.importorskip("langchain_core")
    from drone_agent.agent import SYSTEM_PROMPT, build_tools

    db = SecurityDB(":memory:")
    stream(SecurityPipeline(db, analyzer=vlm(FlakyLLM(fail_calls={1}))), make_frames(tmp_path, n=1))
    tools = {t.name: t for t in build_tools(db)}
    assert "get_unprocessed_frames" in tools
    out = tools["get_unprocessed_frames"].invoke({})
    assert "NOT PROCESSED" in out and "429" in out
    assert "NOT PROCESSED" in SYSTEM_PROMPT and "UNKNOWN" in SYSTEM_PROMPT


# ------------------------------------------------------------------ storage + settings
def test_existing_database_without_status_columns_is_migrated(tmp_path):
    path = tmp_path / "old.db"
    old = sqlite3.connect(path)
    old.execute("CREATE TABLE frames (frame_id INTEGER PRIMARY KEY, ts TEXT NOT NULL, "
                "location TEXT, description TEXT, image_path TEXT)")
    old.execute("INSERT INTO frames VALUES (1, '2026-11-27T00:00:00', 'main_gate', 'old row', '')")
    old.commit()
    old.close()

    db = SecurityDB(path)
    rows = db.query_frames()
    assert len(rows) == 1 and rows[0]["status"] == "processed" and rows[0]["status_note"] == ""
    assert db.get_unprocessed_frames() == []
    db.close()


def test_stream_settings_round_trip_and_default(tmp_path):
    path = tmp_path / "s.json"
    save_settings(Settings(stream=StreamConfig(frame_interval_s=3.5)), path)
    assert load_settings(path).stream.frame_interval_s == 3.5
    assert Settings().stream.frame_interval_s == 5.0


# ------------------------------------------------------------------ learning known vehicles
class NamingLLM:
    """Answers the naming prompt with several names per vehicle; frames with one person."""

    def __init__(self):
        self.events = []

    def invoke(self, messages):
        text = messages[0].content[0]["text"]
        if "FIRST frame" in text:
            self.events.append("names")
            return {"vehicles": [{"names": ["Blue Ford F150", "blue ford pickup truck", "Blue truck"]},
                                 {"names": ["Grey Honda Civic", "blue truck"]}]}
        self.events.append("frame")
        return {"description": "A person stands at the gate.", "detections": [PERSON]}


def test_vehicle_names_are_learned_from_first_frame_before_streaming_starts(tmp_path):
    llm = NamingLLM()
    pipeline = SecurityPipeline(SecurityDB(":memory:"), analyzer=vlm(llm))
    res, _ = stream(pipeline, make_frames(tmp_path, n=3), learn_vehicles=True)

    assert llm.events == ["names", "frame", "frame", "frame"]  # naming first, then the stream
    # several names per vehicle, de-duplicated, and only those not already known
    assert res["learned_vehicles"] == ["blue ford pickup truck", "blue truck", "grey honda civic"]
    assert {"blue truck", "grey honda civic"} <= set(pipeline.cfg.known_vehicles)
    assert pipeline.engine.cfg is pipeline.cfg and all(r.cfg is pipeline.cfg for r in pipeline.engine.rules)
    assert res["frames"] == 3  # the first frame is still streamed


def test_learning_is_off_by_default_and_a_failed_naming_does_not_stop_the_stream(tmp_path):
    llm = NamingLLM()
    off, _ = stream(SecurityPipeline(SecurityDB(":memory:"), analyzer=vlm(llm)),
                    make_frames(tmp_path, n=2))
    assert "names" not in llm.events and off["learned_vehicles"] == []

    class NamingDown(NamingLLM):
        def invoke(self, messages):
            if "FIRST frame" in messages[0].content[0]["text"]:
                raise RuntimeError("429 quota")
            return super().invoke(messages)

    res, _ = stream(SecurityPipeline(SecurityDB(":memory:"), analyzer=vlm(NamingDown())),
                    make_frames(tmp_path, n=2), learn_vehicles=True)
    assert res["learned_vehicles"] == [] and res["frames"] == 2


def test_remember_known_vehicles_persists_without_duplicates(tmp_path):
    from drone_agent.config import remember_known_vehicles
    path = tmp_path / "settings.json"
    remember_known_vehicles(["blue truck", "blue ford f150"], path)
    assert load_settings(path).rules.known_vehicles == ("blue ford f150", "blue truck")


def test_known_vehicles_are_named_in_every_frame_prompt_after_learning(tmp_path):
    prompts = []

    class Spy(NamingLLM):
        def invoke(self, messages):
            prompts.append(messages[0].content[0]["text"])
            return super().invoke(messages)

    stream(SecurityPipeline(SecurityDB(":memory:"), analyzer=vlm(Spy())),
           make_frames(tmp_path, n=2), learn_vehicles=True)
    naming, frames = prompts[0], prompts[1:]
    assert "Known vehicles" not in naming  # the naming call gets no context
    assert len(frames) == 2 and all(
        "Known vehicles on this property" in p and "blue truck" in p and "use that exact name" in p
        for p in frames)


def test_unknown_vehicles_seen_earlier_are_named_in_later_frame_prompts(tmp_path):
    prompts = []

    class CivicLLM:
        def invoke(self, messages):
            prompts.append(messages[0].content[0]["text"])
            return {"description": "A car.", "detections": [
                {"object_type": "vehicle", "label": "Grey Honda Civic", "activity": "parked"}]}

    stream(SecurityPipeline(SecurityDB(":memory:"), analyzer=vlm(CivicLLM())),
           make_frames(tmp_path, n=3))
    assert "already seen" not in prompts[0]
    assert all("Other vehicles already seen in this video: Grey Honda Civic" in p for p in prompts[1:])
    assert all(p.count("Grey Honda Civic") == 1 for p in prompts[1:])  # listed once, not per frame

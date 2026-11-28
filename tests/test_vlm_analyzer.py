"""Gemini VLM path with a FAKE llm: no API key, no network."""
from datetime import datetime, timedelta

from drone_agent.analyzers import GeminiVLMAnalyzer
from drone_agent.db import SecurityDB
from drone_agent.pipeline import SecurityPipeline


class FakeLLM:
    """Stands in for ChatGoogleGenerativeAI(...).with_structured_output(...)."""

    def __init__(self, responses=None, fail_first=0, always_fail=False):
        self.responses = responses or []
        self.calls = 0
        self.fail_first = fail_first
        self.always_fail = always_fail
        self.last_prompt = ""

    def invoke(self, messages):
        self.calls += 1
        self.last_prompt = messages[0].content[0]["text"]
        if self.always_fail or self.calls <= self.fail_first:
            raise RuntimeError("429 quota")
        i = min(self.calls - 1 - self.fail_first, len(self.responses) - 1)
        return self.responses[i]


PERSON = {"object_type": "person", "label": "Person", "activity": "Standing"}
TRUCK = {"object_type": "vehicle", "label": "Blue Ford F150", "subtype": "Truck",
         "color": "blue", "make_model": "Ford F150", "activity": "parked"}


def img(tmp_path, name="f1.jpg", body=b"jpegbytes"):
    p = tmp_path / name
    p.write_bytes(body)
    return str(p)


def rec(path, fid=1, ts="2026-11-27T00:00:00", loc="main_gate"):
    return {"frame_id": fid, "ts": ts, "location": loc, "description": "", "detections": [],
            "image_path": path}


def analyzer(llm, **kw):
    return GeminiVLMAnalyzer(llm=llm, retry_backoff_s=0, **kw)


def test_structured_output_becomes_frame(tmp_path):
    llm = FakeLLM([{"description": "A truck at the gate.", "detections": [TRUCK, PERSON]}])
    f = analyzer(llm).analyze(rec(img(tmp_path)))
    assert f.description == "Frame 1: A truck at the gate."
    assert [d.object_type for d in f.detections] == ["vehicle", "person"]
    assert f.detections[0].subtype == "truck" and f.detections[1].activity == "standing"
    assert f.image_path.endswith("f1.jpg")


def test_prompt_contains_zone_and_time(tmp_path):
    llm = FakeLLM([{"description": "x", "detections": []}])
    analyzer(llm).analyze(rec(img(tmp_path)))
    assert "main gate" in llm.last_prompt and "2026-11-27T00:00:00" in llm.last_prompt


def test_track_ids_stable_across_frames_and_unique_within_frame(tmp_path):
    llm = FakeLLM([{"description": "x", "detections": [PERSON, PERSON, TRUCK]}])
    a = analyzer(llm)
    f1 = a.analyze(rec(img(tmp_path, "a.jpg", b"1")))
    f2 = a.analyze(rec(img(tmp_path, "b.jpg", b"2"), fid=2))
    ids = [d.track_id for d in f1.detections]
    assert len(set(ids)) == 3 and ids[1].endswith("#2")
    assert ids == [d.track_id for d in f2.detections]


def test_cache_avoids_second_call(tmp_path):
    llm = FakeLLM([{"description": "x", "detections": [PERSON]}])
    a = analyzer(llm, cache_dir=tmp_path / "cache")
    p = img(tmp_path)
    a.analyze(rec(p))
    f = a.analyze(rec(p))
    assert llm.calls == 1 and a.stats["cache_hits"] == 1 and len(f.detections) == 1


def test_retry_then_success(tmp_path):
    llm = FakeLLM([{"description": "ok", "detections": [PERSON]}], fail_first=2)
    a = analyzer(llm, max_retries=3)
    f = a.analyze(rec(img(tmp_path)))
    assert llm.calls == 3 and len(f.detections) == 1 and a.stats["failures"] == 0


def test_permanent_failure_degrades_instead_of_crashing(tmp_path):
    a = analyzer(FakeLLM(always_fail=True), max_retries=1)
    f = a.analyze(rec(img(tmp_path)))
    assert f.detections == [] and "failed" in f.description
    assert a.stats["failures"] == 1


def test_failures_are_not_cached(tmp_path):
    a = analyzer(FakeLLM(always_fail=True), max_retries=0, cache_dir=tmp_path / "c")
    a.analyze(rec(img(tmp_path)))
    assert list((tmp_path / "c").glob("*.json")) == []


def test_analyze_many_preserves_order(tmp_path):
    llm = FakeLLM([{"description": "x", "detections": []}])
    recs = [rec(img(tmp_path, f"{i}.jpg", bytes([i])), fid=i) for i in range(1, 9)]
    out = analyzer(llm, workers=4).analyze_many(recs)
    assert [f.frame_id for f in out] == list(range(1, 9))


def test_vlm_frames_trigger_night_loitering_alert_and_are_indexed(tmp_path):
    """Whole path with 'VLM' output: frames -> analyzer -> DB -> rules -> alert."""
    llm = FakeLLM([{"description": "A person stands at the gate.", "detections": [PERSON]}])
    t0 = datetime(2026, 11, 27, 0, 0, 0)
    recs = [rec(img(tmp_path, f"{i}.jpg", bytes([i])), fid=i + 1,
                ts=(t0 + timedelta(seconds=10 * i)).isoformat())
            for i in range(10)]  # 10 frames, 10 s apart = 90 s of standing
    db = SecurityDB(":memory:")
    res = SecurityPipeline(db, analyzer=analyzer(llm)).run([], recs)
    rules = {a.rule_id for a in res["alerts"]}
    assert {"loitering", "after_hours_person"} <= rules
    loiter = db.get_alerts(rule_id="loitering")[0]
    assert loiter["severity"] == "critical" and loiter["zone"] == "main_gate"
    assert db.query_frames(obj="person")  # searchable by object
    assert db.query_frames(obj="person")[0]["image_path"].endswith(".jpg")


def test_known_truck_from_vlm_is_logged_not_alerted_by_day(tmp_path):
    llm = FakeLLM([{"description": "Truck at garage.", "detections": [TRUCK]}])
    db = SecurityDB(":memory:")
    SecurityPipeline(db, analyzer=analyzer(llm)).run(
        [], [rec(img(tmp_path), ts="2026-11-27T12:00:00", loc="garage")])
    assert [r["message"] for r in db.get_logs()] == ["Blue Ford F150 spotted at garage, 12:00."]
    assert db.get_alerts() == []


def test_default_model_is_gemini_3_5_flash(monkeypatch):
    from drone_agent.config import gemini_model
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    assert gemini_model() == "gemini-3.5-flash"
    monkeypatch.setenv("GEMINI_MODEL", "custom-model")
    assert gemini_model() == "custom-model"

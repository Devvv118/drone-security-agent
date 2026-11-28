"""OpenCV extraction on tiny generated videos (skipped if OpenCV is missing)."""
import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from drone_agent.video_frames import (VideoSource, extract_frames, extract_videos,
                                      find_videos, iter_frames, iter_videos,
                                      nearest_location_fn)


def make_video(path, seconds=10, fps=10, moving=True):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (160, 90))
    for i in range(seconds * fps):
        img = np.zeros((90, 160, 3), np.uint8)
        if moving:  # white block sweeping across -> large frame-to-frame change
            x = (i * 7) % 130
            img[30:60, x:x + 30] = 255
        w.write(img)
    w.release()
    return path


def test_extract_every_second_with_timestamps(tmp_path):
    v = make_video(tmp_path / "a.avi")
    recs = extract_frames(v, tmp_path / "f", "2026-11-27T00:00:00", every_s=1.0, location="main_gate")
    assert len(recs) == 10
    assert recs[0]["ts"] == "2026-11-27T00:00:00"
    assert recs[3]["ts"] == "2026-11-27T00:00:03"
    assert [r["frame_id"] for r in recs] == list(range(1, 11))
    assert all(r["location"] == "main_gate" and (tmp_path / "f").exists() for r in recs)
    assert (tmp_path / "f" / "frame_000001.jpg").exists()


def test_static_video_skipped_but_heartbeat_kept(tmp_path):
    v = make_video(tmp_path / "s.avi", seconds=12, moving=False)
    recs = extract_frames(v, tmp_path / "f", "2026-11-27T00:00:00", every_s=1.0,
                          min_change=0.02, max_gap_s=5.0)
    # nothing changes: only t=0, 5, 10
    assert [r["ts"][-2:] for r in recs] == ["00", "05", "10"]


def test_moving_video_keeps_changing_frames(tmp_path):
    v = make_video(tmp_path / "m.avi")
    recs = extract_frames(v, tmp_path / "f", "2026-11-27T00:00:00", every_s=1.0, min_change=0.005)
    assert len(recs) == 10


def test_max_frames_cap(tmp_path):
    v = make_video(tmp_path / "a.avi")
    assert len(extract_frames(v, tmp_path / "f", "2026-11-27T00:00:00", max_frames=3)) == 3


def test_downscale(tmp_path):
    v = make_video(tmp_path / "a.avi")
    r = extract_frames(v, tmp_path / "f", "2026-11-27T00:00:00", max_frames=1, max_side=80)[0]
    assert max(cv2.imread(r["image_path"]).shape[:2]) == 80


def test_missing_video_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        extract_frames(tmp_path / "nope.avi", tmp_path / "f", "2026-11-27T00:00:00")


def test_multiple_videos_unique_ids_and_chained_time(tmp_path):
    a = make_video(tmp_path / "a.avi", seconds=3)
    b = make_video(tmp_path / "b.avi", seconds=3)
    recs = extract_videos([VideoSource(str(a), location="garage"), VideoSource(str(b))],
                          tmp_path / "f", "2026-11-27T12:00:00", gap_s=30, every_s=1.0)
    assert [r["frame_id"] for r in recs] == list(range(1, 7))
    ts = [r["ts"] for r in recs]
    assert ts == sorted(ts)
    assert ts[3] == "2026-11-27T12:00:33"  # 3 s clip + 30 s gap
    assert recs[0]["location"] == "garage" and recs[3]["location"] == "unknown"


def test_total_frame_budget_across_videos(tmp_path):
    a = make_video(tmp_path / "a.avi", seconds=3)
    b = make_video(tmp_path / "b.avi", seconds=3)
    recs = extract_videos([VideoSource(str(a)), VideoSource(str(b))], tmp_path / "f",
                          "2026-11-27T12:00:00", max_frames=4)
    assert len(recs) == 4


def test_location_from_nearest_telemetry(tmp_path):
    tel = [{"ts": "2026-11-27T00:00:00", "location": "dock"},
           {"ts": "2026-11-27T00:00:05", "location": "garage"}]
    fn = nearest_location_fn(tel)
    assert fn("2026-11-27T00:00:01") == "dock"
    assert fn("2026-11-27T00:00:04") == "garage"
    assert fn("2026-11-27T05:00:00") == "garage"
    assert nearest_location_fn([], "x")("2026-11-27T00:00:00") == "x"


def test_find_videos_in_folder(tmp_path):
    make_video(tmp_path / "b.avi", seconds=1)
    make_video(tmp_path / "a.avi", seconds=1)
    (tmp_path / "notes.txt").write_text("x")
    assert [p.name for p in find_videos(tmp_path)] == ["a.avi", "b.avi"]
    assert find_videos(tmp_path / "a.avi") == [tmp_path / "a.avi"]


def test_iter_frames_is_lazy_and_matches_extract_frames(tmp_path):
    v = make_video(tmp_path / "a.avi")
    it = iter_frames(v, tmp_path / "lazy", "2026-11-27T00:00:00", every_s=1.0)
    first = next(it)
    assert first["frame_id"] == 1
    # only the first frame has been decoded and written so far
    assert [p.name for p in (tmp_path / "lazy").glob("*.jpg")] == ["frame_000001.jpg"]
    rest = list(it)
    eager = extract_frames(v, tmp_path / "eager", "2026-11-27T00:00:00", every_s=1.0)
    assert [r["ts"] for r in [first] + rest] == [r["ts"] for r in eager]
    assert len(eager) == 10


def test_iter_videos_is_lazy_across_clips(tmp_path):
    a = make_video(tmp_path / "a.avi", seconds=3)
    b = make_video(tmp_path / "b.avi", seconds=3)
    it = iter_videos([VideoSource(str(a)), VideoSource(str(b))], tmp_path / "f",
                     "2026-11-27T12:00:00", every_s=1.0)
    assert next(it)["frame_id"] == 1
    assert not (tmp_path / "f" / "b").exists()  # the second clip has not been touched yet
    assert [r["frame_id"] for r in it] == [2, 3, 4, 5, 6]

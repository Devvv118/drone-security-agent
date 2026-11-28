"""Real-video frame extraction with OpenCV.

video file(s) -> frame records (dicts) compatible with the pipeline / VLM analyzer.

Cost control (each kept frame = one Gemini call):
  * sample every `every_s` seconds, not every frame;
  * skip a sample that barely differs from the last KEPT frame (`min_change`),
    but always keep one at least every `max_gap_s` so a stationary person is still
    seen often enough for the loitering rule;
  * downscale to `max_side` pixels before saving.
"""
from bisect import bisect_left
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Iterable, Iterator, List, Optional

from .config import VIDEO_EXTS


@dataclass
class VideoSource:
    path: str
    start_ts: Optional[str] = None  # ISO; None -> chained after the previous video
    location: str = "unknown"


def find_videos(path) -> List[Path]:
    """A video file, or every video inside a folder (sorted)."""
    p = Path(path)
    if p.is_dir():
        return sorted(f for f in p.rglob("*") if f.suffix.lower() in VIDEO_EXTS)
    return [p]


def nearest_location_fn(telemetry: Iterable[dict], default: str = "unknown") -> Callable[[str], str]:
    """Build ts -> zone using the closest telemetry record (dicts with ts + location)."""
    recs = sorted(((t["ts"], t["location"]) for t in telemetry), key=lambda x: x[0])
    if not recs:
        return lambda ts: default
    stamps = [datetime.fromisoformat(r[0]) for r in recs]

    def fn(ts: str) -> str:
        t = datetime.fromisoformat(ts)
        i = bisect_left(stamps, t)
        cands = [j for j in (i - 1, i) if 0 <= j < len(stamps)]
        return recs[min(cands, key=lambda j: abs((stamps[j] - t).total_seconds()))][1]

    return fn


def _signature(img):
    import cv2
    small = cv2.resize(img, (64, 36), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype("float32")


def _change(a, b) -> float:
    """Mean absolute pixel difference, 0..1."""
    return float(abs(a - b).mean() / 255.0)


def iter_frames(video_path, out_dir, start_ts: str, every_s: float = 1.0,
                location: str = "unknown", first_frame_id: int = 1,
                min_change: float = 0.0, max_gap_s: float = 5.0,
                max_frames: Optional[int] = None, max_side: int = 1024,
                location_fn: Optional[Callable[[str], str]] = None) -> Iterator[dict]:
    """Lazily yield frame records one at a time as the clip is decoded.

    Nothing is read until the first `next()`, and the video is only decoded as far as the
    consumer has asked, which is what lets the live stream pull frames at its own pace.
    """
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        step = max(1, int(round(fps * every_s)))
        start = datetime.fromisoformat(start_ts)
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

        kept = 0
        idx, fid, last_sig, last_kept_t = 0, first_frame_id, None, None
        while True:
            if idx % step != 0:
                if not cap.grab():  # skip decoding work for frames we don't sample
                    break
                idx += 1
                continue
            ok, img = cap.read()
            if not ok:
                break
            t_s = idx / fps
            sig = _signature(img)
            keep = (
                last_sig is None
                or min_change <= 0
                or _change(sig, last_sig) >= min_change
                or (t_s - last_kept_t) >= max_gap_s
            )
            if keep:
                h, w = img.shape[:2]
                if max(h, w) > max_side:
                    k = max_side / max(h, w)
                    img = cv2.resize(img, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
                path = out / f"frame_{fid:06d}.jpg"
                cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
                ts = (start + timedelta(seconds=t_s)).isoformat()
                record = {
                    "frame_id": fid,
                    "ts": ts,
                    "location": location_fn(ts) if location_fn else location,
                    "description": "",
                    "detections": [],
                    "image_path": str(path),
                }
                fid += 1
                kept += 1
                last_sig, last_kept_t = sig, t_s
                yield record
                if max_frames and kept >= max_frames:
                    break
            idx += 1
    finally:
        cap.release()


def extract_frames(video_path, out_dir, start_ts: str, **kw) -> List[dict]:
    """All frame records of one clip as a list (see `iter_frames` for the parameters)."""
    return list(iter_frames(video_path, out_dir, start_ts, **kw))


def video_duration_s(video_path) -> float:
    import cv2
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.release()
    return n / fps


def iter_videos(sources: List[VideoSource], out_dir, default_start_ts: str,
                gap_s: float = 30.0, max_frames: Optional[int] = None,
                location_fn: Optional[Callable[[str], str]] = None, **kw) -> Iterator[dict]:
    """Lazily yield frames from several videos as ONE stream with globally unique,
    increasing ids.

    A source without start_ts starts `gap_s` after the previous video ends, so the
    timeline stays ordered even for clips that have no real timestamp.
    `max_frames` is a total budget across all videos.
    """
    count = 0
    next_start = datetime.fromisoformat(default_start_ts)
    for src in sources:
        start = datetime.fromisoformat(src.start_ts) if src.start_ts else next_start
        budget = None if not max_frames else max_frames - count
        if budget is not None and budget <= 0:
            break
        sub = Path(out_dir) / Path(src.path).stem
        for record in iter_frames(src.path, sub, start.isoformat(), location=src.location,
                                  first_frame_id=count + 1, max_frames=budget,
                                  location_fn=location_fn, **kw):
            count += 1
            yield record
        next_start = start + timedelta(seconds=video_duration_s(src.path) + gap_s)


def extract_videos(sources: List[VideoSource], out_dir, default_start_ts: str,
                   gap_s: float = 30.0, max_frames: Optional[int] = None,
                   location_fn: Optional[Callable[[str], str]] = None, **kw) -> List[dict]:
    """Same as `iter_videos`, collected into one list."""
    return list(iter_videos(sources, out_dir, default_start_ts, gap_s=gap_s,
                            max_frames=max_frames, location_fn=location_fn, **kw))

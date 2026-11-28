"""CLI: generate synthetic data, run the pipeline, query the index, ask the agent.

  python main.py generate            # write data/telemetry.jsonl + data/frames.jsonl
  python main.py ingest              # load those files, run rules, fill data/security.db
  python main.py demo                # generate + ingest + print alerts/logs
  python main.py video --location main_gate --start-ts 2026-11-27T00:00:00 --dry-run   # uses video_clips/
  python main.py video video_clips/a.mp4 --start-ts 2026-11-27T00:00:00 --synth-telemetry
  python main.py stream --synthetic --interval 0.2   # simulated real time: synthetic day, 1 frame / 0.2 s
  python main.py stream video_clips/a.mp4 --interval 5   # real clip: 1 frame to Gemini every 5 s
  python main.py query --object truck
  python main.py query --start 00:00 --end 00:05 --zone main_gate
  python main.py ask "Did the blue truck enter more than once?"
"""
import argparse
import os

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from drone_agent import queries, synthetic
from drone_agent.config import (DATA_DIR, DB_PATH, DEFAULT_DAY, FRAMES_FILE, TELEMETRY_FILE,
                                VIDEO_FRAMES_DIR, VIDEOS_DIR, VLM_CACHE_DIR, load_settings)
from drone_agent.db import SecurityDB
from drone_agent.pipeline import SecurityPipeline


def cmd_generate(a):
    tel, frames = synthetic.generate_scenario(day=a.day, interval_s=a.interval, seed=a.seed,
                                              tel_cfg=load_settings().telemetry)
    t_path, f_path = synthetic.write_scenario(tel, frames, DATA_DIR)
    print(f"Wrote {len(tel)} telemetry records -> {t_path}")
    print(f"Wrote {len(frames)} frames -> {f_path}")


def cmd_ingest(a):
    db = SecurityDB(DB_PATH)
    tel = synthetic.load_jsonl(TELEMETRY_FILE)
    frames = synthetic.load_jsonl(FRAMES_FILE)
    result = SecurityPipeline(db, cfg=load_settings().rules).run(tel, frames)
    _print_results(db, result)


def _print_results(db, result):
    print("Stored:", result["counts"])
    print("\nLOGS")
    for row in db.get_logs():
        print(" ", row["message"])
    print("\nALERTS")
    for row in db.get_alerts():
        print(" ", queries.format_alert_row(row))


def cmd_video(a):
    """Real video -> OpenCV frames -> Gemini VLM -> same pipeline as synthetic data."""
    import json
    from pathlib import Path

    from drone_agent import video_frames as vf

    settings = load_settings()
    vs = settings.video
    if a.manifest:  # [{"path":..., "start_ts":..., "location":...}, ...]
        sources = [vf.VideoSource(**m) for m in json.loads(Path(a.manifest).read_text())]
    else:
        files = [f for p in (a.paths or [str(VIDEOS_DIR)]) for f in vf.find_videos(p)]
        sources = [vf.VideoSource(str(f), location=a.location) for f in files]
    if not sources:
        raise SystemExit("No video files found.")

    tel = synthetic.load_jsonl(Path(a.telemetry)) if a.telemetry else []
    loc_fn = vf.nearest_location_fn(tel, a.location) if tel else None
    records = vf.extract_videos(
        sources, VIDEO_FRAMES_DIR, a.start_ts or f"{DEFAULT_DAY}T12:00:00",
        every_s=a.every, min_change=a.min_change, max_gap_s=a.max_gap,
        max_frames=a.max_frames, max_side=vs.max_side, location_fn=loc_fn,
    )
    if a.synth_telemetry and not tel:  # one telemetry record per extracted frame
        from dataclasses import asdict
        tel = [asdict(t) for t in synthetic.telemetry_for_frames(records, settings.telemetry)]
        synthetic.write_jsonl(DATA_DIR / "video_telemetry.jsonl", tel)
        print(f"Generated {len(tel)} telemetry record(s), one per frame.")
    print(f"{len(sources)} video(s) -> {len(records)} frame(s) to analyse "
          f"({records[0]['ts']} .. {records[-1]['ts']})" if records else "No frames extracted.")
    if a.dry_run or not records:
        print("Dry run: no API calls made." if a.dry_run else "")
        return

    from drone_agent.analyzers import GeminiVLMAnalyzer
    analyzer = GeminiVLMAnalyzer(cache_dir=VLM_CACHE_DIR, workers=a.workers)
    print(f"Analysing with {analyzer.model} ...")
    db = SecurityDB(DB_PATH)
    result = SecurityPipeline(db, analyzer=analyzer, cfg=settings.rules).run(tel, records)
    print("VLM stats:", analyzer.stats)
    _print_results(db, result)


def _print_stream_event(frame, alerts):
    """One line per frame as it is processed, plus any alerts it raised."""
    mark = "  !! NOT PROCESSED" if frame.status == "unprocessed" else ""
    print(f"[{frame.frame_id:>4}] {frame.ts[11:19]} {frame.location:<16} "
          f"{frame.description[:110]}{mark}", flush=True)
    for al in alerts:
        print(f"       ALERT {al.format()}", flush=True)


def cmd_stream(a):
    """Simulated real time: frames are handed to the pipeline one at a time, N s apart."""
    from itertools import islice

    from drone_agent import streaming

    settings = load_settings()
    interval = settings.stream.frame_interval_s if a.interval is None else a.interval
    db = SecurityDB(DB_PATH)
    analyzer = None

    if a.synthetic:  # text frames (no API calls); telemetry from the generated day
        tel, frames = synthetic.generate_scenario(day=a.day, seed=a.seed, tel_cfg=settings.telemetry)
        source = (f.to_dict() for f in frames)
        if a.max_frames:
            source = islice(source, a.max_frames)
        pipeline = SecurityPipeline(db, cfg=settings.rules)
        feed = {"telemetry": tel}
    else:  # real clips -> lazy OpenCV frames -> Gemini, one call per frame
        if not os.getenv("GOOGLE_API_KEY"):
            raise SystemExit("Set GOOGLE_API_KEY (see .env.example), or use --synthetic.")
        from drone_agent import video_frames as vf
        from drone_agent.analyzers import GeminiVLMAnalyzer

        vs = settings.video
        files = [f for p in (a.paths or [str(VIDEOS_DIR)]) for f in vf.find_videos(p)]
        sources = [vf.VideoSource(str(f), location=a.location) for f in files]
        if not sources:
            raise SystemExit("No video files found.")
        source = vf.iter_videos(
            sources, VIDEO_FRAMES_DIR, a.start_ts or f"{DEFAULT_DAY}T12:00:00",
            every_s=a.every, min_change=a.min_change, max_gap_s=a.max_gap,
            max_frames=a.max_frames or vs.max_frames, max_side=vs.max_side)
        analyzer = GeminiVLMAnalyzer(cache_dir=VLM_CACHE_DIR, workers=1)
        pipeline = SecurityPipeline(db, analyzer=analyzer, cfg=settings.rules)
        feed = {"telemetry_sim": synthetic.TelemetrySimulator(settings.telemetry, seed=a.seed)}

    print(f"Streaming one frame every {interval:g}s (Ctrl-C to stop; progress is saved) ...",
          flush=True)
    try:
        result = streaming.run_stream(pipeline, source, interval_s=interval,
                                      on_frame=_print_stream_event, **feed)
    except KeyboardInterrupt:
        print("\nStopped by user. Everything processed so far is saved.")
        result = None
    print("Stored:", db.counts())
    if result:
        print(f"Frames: {result['frames']}  not processed: {result['unprocessed']}  "
              f"alerts: {len(result['alerts'])}")
    if analyzer:
        print("VLM stats:", analyzer.stats)


def cmd_demo(a):
    cmd_generate(a)
    cmd_ingest(a)


def cmd_query(a):
    db = SecurityDB(DB_PATH)
    rows = queries.search_frames(db, query=a.object or a.text or "", start=a.start or "",
                                 end=a.end or "", zone=a.zone or "", limit=a.limit)
    print(f"{len(rows)} frame(s)")
    for r in rows:
        print(" ", queries.format_frame_row(r))


def cmd_ask(a):
    from drone_agent.agent import ask, build_agent
    db = SecurityDB(DB_PATH)
    print(ask(build_agent(db), a.question))


def main():
    vs = load_settings().video  # sampling defaults come from the saved developer settings
    p = argparse.ArgumentParser(description="Drone Security Analyst Agent")
    sub = p.add_subparsers(dest="cmd", required=True)

    for name, fn in (("generate", cmd_generate), ("demo", cmd_demo)):
        s = sub.add_parser(name)
        s.add_argument("--day", default=DEFAULT_DAY)
        s.add_argument("--interval", type=int, default=60, help="seconds between ticks")
        s.add_argument("--seed", type=int, default=7)
        s.set_defaults(fn=fn)

    sub.add_parser("ingest").set_defaults(fn=cmd_ingest)

    s = sub.add_parser("video", help="analyse real video file(s) with Gemini")
    s.add_argument("paths", nargs="*", help="video files and/or folders (default: video_clips/)")
    s.add_argument("--manifest", help="JSON list of {path,start_ts,location} instead of paths")
    s.add_argument("--location", default="main_gate", help="zone the camera is covering")
    s.add_argument("--start-ts", help="ISO time of the first video (later ones chain on)")
    s.add_argument("--telemetry", help="optional telemetry .jsonl; frame zone = nearest record")
    s.add_argument("--every", type=float, default=vs.every_s, help="sample one frame every N s")
    s.add_argument("--min-change", type=float, default=vs.min_change, help="skip near-identical frames (0 = keep all)")
    s.add_argument("--max-gap", type=float, default=vs.max_gap_s, help="but keep one at least every N s")
    s.add_argument("--max-frames", type=int, default=vs.max_frames, help="total frame budget (API cost cap)")
    s.add_argument("--synth-telemetry", action="store_true",
                   help="generate one drone-telemetry record per extracted frame")
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--dry-run", action="store_true", help="extract frames only, no Gemini calls")
    s.set_defaults(fn=cmd_video)

    s = sub.add_parser("stream", help="simulated real-time ingestion, one frame at a time")
    s.add_argument("paths", nargs="*", help="video files and/or folders (default: video_clips/)")
    s.add_argument("--synthetic", action="store_true",
                   help="stream the synthetic day instead of video (no API calls)")
    s.add_argument("--interval", type=float, default=None,
                   help="seconds between frames (default: Developer settings, 5 s)")
    s.add_argument("--day", default=DEFAULT_DAY, help="synthetic day")
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--location", default="main_gate", help="zone the camera is covering")
    s.add_argument("--start-ts", help="ISO time of the first video (later ones chain on)")
    s.add_argument("--every", type=float, default=vs.every_s, help="sample one frame every N s of video")
    s.add_argument("--min-change", type=float, default=vs.min_change, help="skip near-identical frames")
    s.add_argument("--max-gap", type=float, default=vs.max_gap_s, help="but keep one at least every N s")
    s.add_argument("--max-frames", type=int, default=None,
                   help="stop after N frames (video default: Developer settings cap)")
    s.set_defaults(fn=cmd_stream)

    s = sub.add_parser("query")
    s.add_argument("--object", help="truck, person, F150, blue ...")
    s.add_argument("--text", help="free-text search over frame descriptions")
    s.add_argument("--zone")
    s.add_argument("--start", help="HH:MM or ISO")
    s.add_argument("--end", help="HH:MM or ISO")
    s.add_argument("--limit", type=int, default=50)
    s.set_defaults(fn=cmd_query)

    s = sub.add_parser("ask")
    s.add_argument("question")
    s.set_defaults(fn=cmd_ask)

    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()

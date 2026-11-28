"""Streamlit dashboard:  streamlit run dashboard.py"""
import os
from dataclasses import asdict
from datetime import date, datetime, time
from pathlib import Path

import pandas as pd
import streamlit as st

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from drone_agent import queries, synthetic
from drone_agent.config import (DATA_DIR, DB_PATH, DEFAULT_DAY, PERSON_ACTIVITIES,
                                SETTINGS_FILE, VEHICLE_ACTIVITIES, VIDEO_EXTS, VIDEOS_DIR, ZONES,
                                RuleConfig, Settings, StreamConfig, VideoConfig,
                                load_settings, save_settings)
from drone_agent.db import SecurityDB
from drone_agent.pipeline import SecurityPipeline
from drone_agent.rules import describe_rules

st.set_page_config(page_title="Drone Security Analyst", layout="wide")


@st.cache_resource
def get_db() -> SecurityDB:
    return SecurityDB(DB_PATH)


db = get_db()
settings = load_settings()  # re-read every run, so saved changes apply immediately
rcfg = settings.rules


# ------------------------------------------------------------------ helpers
def list_clips() -> list:
    """Video files in the clip library, as paths relative to VIDEOS_DIR."""
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(str(f.relative_to(VIDEOS_DIR)) for f in VIDEOS_DIR.rglob("*")
                  if f.is_file() and f.suffix.lower() in VIDEO_EXTS)


def _opts(base, current) -> list:
    """Choice list = base choices plus anything already selected (so saved values stay valid)."""
    return list(dict.fromkeys([*base, *current]))


def _lines(text: str) -> list:
    return [ln.strip() for ln in text.splitlines() if ln.strip()]


# ------------------------------------------------------------------ settings tab
def render_settings() -> None:
    r, v = settings.rules, settings.video
    flash = st.session_state.pop("flash", None)
    if flash:
        st.success(flash)
    st.caption(f"Saved to `{SETTINGS_FILE}`. Rule changes apply to the next run; use "
               "**Save & re-run rules** to re-evaluate what is already stored (no API calls).")

    with st.form("dev_settings"):
        st.subheader("Night window")
        c1, c2 = st.columns(2)
        night_start = c1.slider("Night starts (hour)", 0, 23, r.night_start_hour)
        night_end = c2.slider("Night ends (hour)", 0, 23, r.night_end_hour)

        st.subheader("People")
        c1, c2, c3 = st.columns(3)
        loiter_s = c1.number_input("Loiter time (s)", 5, 3600, r.loiter_seconds, step=5)
        loiter_gap = c2.number_input("Loiter gap reset (s)", 5, 3600, r.loiter_gap_seconds, step=5)
        group_n = c3.number_input("Group size alert (people)", 2, 20, r.group_size_threshold)
        stationary = st.multiselect("Activities that count as stationary (loitering)",
                                    _opts(PERSON_ACTIVITIES, r.stationary_activities),
                                    default=list(r.stationary_activities))
        suspicious = st.multiselect("Suspicious activities (alert on their own)",
                                    _opts([*PERSON_ACTIVITIES, *VEHICLE_ACTIVITIES], r.suspicious_activities),
                                    default=list(r.suspicious_activities))

        st.subheader("Zones")
        restricted = st.multiselect("Restricted zones (any detection = alert)",
                                    _opts([z for z in ZONES if z != "dock"], r.restricted_zones),
                                    default=list(r.restricted_zones))

        st.subheader("Vehicles")
        known_txt = st.text_area("Known vehicles (label, one per line)",
                                 "\n".join(r.known_vehicles), height=110,
                                 help="e.g. blue ford f150. Case-insensitive.")
        c1, c2, c3, c4 = st.columns(4)
        repeat_n = c1.number_input("Repeat entries (alert from Nth)", 2, 20, r.repeat_entry_threshold)
        entry_gap = c2.number_input("Same-entry gap (s)", 10, 7200, r.entry_gap_seconds, step=10)
        dwell_s = c3.number_input("Unknown vehicle dwell (s)", 30, 86400, r.vehicle_dwell_seconds, step=30)
        dwell_gap = c4.number_input("Dwell gap reset (s)", 10, 3600, r.vehicle_dwell_gap_seconds, step=10)
        veh_stationary = st.multiselect("Vehicle activities that count as stationary",
                                        _opts(VEHICLE_ACTIVITIES, r.vehicle_stationary_activities),
                                        default=list(r.vehicle_stationary_activities))

        st.subheader("Drone health")
        c1, c2, c3, c4, c5 = st.columns(5)
        low_batt = c1.number_input("Low battery (%)", 1.0, 100.0, float(r.low_battery_pct), step=1.0)
        recover = c2.number_input("Battery recovered (%)", 1.0, 100.0, float(r.battery_recover_pct), step=1.0)
        max_alt = c3.number_input("Max altitude (m)", 1.0, 500.0, float(r.max_altitude_m), step=5.0)
        max_speed = c4.number_input("Max speed (m/s)", 1.0, 100.0, float(r.max_speed_mps), step=1.0)
        geofence = c5.number_input("Geofence radius (m)", 10.0, 5000.0, float(r.geofence_radius_m), step=10.0)

        st.subheader("Logging")
        log_gap = st.number_input("Log a sighting again after (s)", 10, 7200, r.log_gap_seconds, step=10)

        st.subheader("Enabled rules")
        enabled = {}
        cols = st.columns(2)
        for i, info in enumerate(describe_rules()):
            enabled[info["rule_id"]] = cols[i % 2].checkbox(
                f"{info['rule_id']} ({info['severity']}) - {info['description']}",
                value=info["rule_id"] not in r.disabled_rules)

        st.subheader("Video sampling (real clips)")
        c1, c2, c3, c4 = st.columns(4)
        every_s = c1.number_input("Sample every (s)", 0.1, 60.0, float(v.every_s), step=0.5)
        min_change = c2.number_input("Skip if change below", 0.0, 1.0, float(v.min_change),
                                     step=0.01, format="%.2f")
        max_gap_s = c3.number_input("Always keep one every (s)", 1.0, 300.0, float(v.max_gap_s), step=1.0)
        max_frames = c4.number_input("Max frames (API cost cap)", 1, 2000, int(v.max_frames))
        stream_every = st.number_input(
            "Live stream: seconds between frames sent to Gemini", 0.0, 600.0,
            float(settings.stream.frame_interval_s), step=0.5,
            help="One frame at a time, never in parallel. 0 = as fast as Gemini answers.")

        b1, b2, b3 = st.columns(3)
        save = b1.form_submit_button("Save", type="primary")
        save_run = b2.form_submit_button("Save & re-run rules on stored data")
        reset = b3.form_submit_button("Reset to defaults")

    if not (save or save_run or reset):
        with st.expander("Rules reference"):
            st.dataframe(pd.DataFrame(describe_rules()), width="stretch", hide_index=True)
        return

    if reset:
        new = Settings()
    else:
        new = Settings(
            RuleConfig(
                night_start_hour=int(night_start), night_end_hour=int(night_end),
                loiter_seconds=int(loiter_s), loiter_gap_seconds=int(loiter_gap),
                stationary_activities=tuple(stationary),
                group_size_threshold=int(group_n),
                suspicious_activities=tuple(suspicious),
                restricted_zones=tuple(restricted),
                known_vehicles=tuple(x.lower() for x in _lines(known_txt)),
                repeat_entry_threshold=int(repeat_n), entry_gap_seconds=int(entry_gap),
                vehicle_dwell_seconds=int(dwell_s), vehicle_dwell_gap_seconds=int(dwell_gap),
                vehicle_stationary_activities=tuple(veh_stationary),
                low_battery_pct=float(low_batt), battery_recover_pct=float(recover),
                max_altitude_m=float(max_alt), max_speed_mps=float(max_speed),
                geofence_radius_m=float(geofence),
                log_gap_seconds=int(log_gap),
                disabled_rules=tuple(k for k, on in enabled.items() if not on),
            ),
            VideoConfig(every_s=float(every_s), min_change=float(min_change),
                        max_gap_s=float(max_gap_s), max_frames=int(max_frames), max_side=v.max_side),
            settings.telemetry,  # flight model is not edited here; keep what is saved
            StreamConfig(frame_interval_s=float(stream_every)),
        )
    save_settings(new)
    msg = "Settings reset to defaults." if reset else "Settings saved."
    if (save_run or reset) and db.counts()["frames"] + db.counts()["telemetry"] > 0:
        res = SecurityPipeline(db, cfg=new.rules).rerun()
        msg += f" Rules re-run on stored data: {len(res['alerts'])} alert(s)."
    st.session_state["flash"] = msg
    st.rerun()


# ------------------------------------------------------------------ sidebar
st.title("Drone Security Analyst")
live_area = st.empty()  # the live stream view is drawn here while a stream is running
_stream_msg = st.session_state.pop("stream_msg", None)
if _stream_msg:
    live_area.success(_stream_msg)

with st.sidebar:
    st.header("Synthetic day")
    day = st.text_input("Day", DEFAULT_DAY)
    interval = st.number_input("Tick (seconds)", 10, 300, 60, step=10)
    seed = st.number_input("Seed", 0, 9999, 7)
    if st.button("Generate + run pipeline"):
        tel, frames = synthetic.generate_scenario(day=day, interval_s=int(interval), seed=int(seed),
                                                  tel_cfg=settings.telemetry)
        synthetic.write_scenario(tel, frames, DATA_DIR)
        result = SecurityPipeline(db, cfg=rcfg).run(tel, frames)
        st.success(f"Stored {result['counts']}")

    st.divider()
    st.header("Analyse video (Gemini VLM)")
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    uploads = st.file_uploader("Add clips to the library", accept_multiple_files=True,
                               type=[e.lstrip(".") for e in VIDEO_EXTS])
    for up in uploads or []:
        dest = VIDEOS_DIR / Path(up.name).name
        if not dest.exists():
            dest.write_bytes(up.getbuffer())
    clips = list_clips()
    chosen = st.multiselect(f"Video clips (from ./{VIDEOS_DIR}/)", clips,
                            help="Several clips are analysed in the order you pick them.")
    if not clips:
        st.caption(f"No clips yet. Drop files into `{VIDEOS_DIR}/` or upload above.")
    vloc = st.selectbox("Camera zone", list(ZONES), index=list(ZONES).index("main_gate"))
    d_col, t_col = st.columns(2)
    vdate = d_col.date_input("Clip date", date.fromisoformat(DEFAULT_DAY))
    vtime = t_col.time_input("Clip start", time(12, 0), step=60)
    gen_tel = st.checkbox("Generate matching drone telemetry", value=True,
                          help="One telemetry record per extracted frame, same timestamp and zone.")
    vs = settings.video
    stream_live = st.checkbox(
        "Stream live (simulated real time)", value=False,
        help=f"Frames reach Gemini one at a time, {settings.stream.frame_interval_s:g}s apart "
             "(Developer settings). Results appear as they come in. Use Streamlit's Stop to abort; "
             "everything processed so far is kept.")
    if st.button("Analyse video"):
        if not os.getenv("GOOGLE_API_KEY"):
            st.error("Set GOOGLE_API_KEY first (see .env.example).")
        elif not chosen:
            st.error("Pick at least one clip.")
        else:
            from drone_agent import video_frames as vf
            from drone_agent.analyzers import GeminiVLMAnalyzer
            from drone_agent.config import VIDEO_FRAMES_DIR, VLM_CACHE_DIR
            start_iso = datetime.combine(vdate, vtime).isoformat()
            if stream_live:
                from drone_agent import streaming
                sources = [vf.VideoSource(str(VIDEOS_DIR / c), location=vloc) for c in chosen]
                an = GeminiVLMAnalyzer(cache_dir=VLM_CACHE_DIR, workers=1)
                shown_alerts: list = []

                def on_frame(frame, new_alerts):
                    shown_alerts.extend(a.format() for a in new_alerts)
                    with live_area.container():
                        st.subheader(f"Live: frame {frame.frame_id} at {frame.ts[11:19]} "
                                     f"({frame.location.replace('_', ' ')})")
                        img_col, txt_col = st.columns([1, 2])
                        if frame.image_path and os.path.exists(frame.image_path):
                            img_col.image(frame.image_path)
                        if frame.status == "unprocessed":
                            txt_col.warning(f"NOT PROCESSED: {frame.status_note}")
                        else:
                            txt_col.write(frame.description)
                        for line in shown_alerts[-8:]:
                            txt_col.error(line)

                result = streaming.run_stream(
                    SecurityPipeline(db, analyzer=an, cfg=rcfg),
                    vf.iter_videos(sources, VIDEO_FRAMES_DIR, start_iso, every_s=vs.every_s,
                                   min_change=vs.min_change, max_gap_s=vs.max_gap_s,
                                   max_frames=vs.max_frames, max_side=vs.max_side),
                    telemetry_sim=(synthetic.TelemetrySimulator(settings.telemetry, seed=int(seed))
                                   if gen_tel else None),
                    interval_s=settings.stream.frame_interval_s, on_frame=on_frame)
                st.session_state["stream_msg"] = (
                    f"Streamed {result['frames']} frame(s), {result['unprocessed']} not "
                    f"processed | {an.stats}")
                st.rerun()  # redraw the tabs below with the data that just arrived
            with st.spinner("Extracting frames and calling Gemini..."):
                recs = vf.extract_videos(
                    [vf.VideoSource(str(VIDEOS_DIR / c), location=vloc) for c in chosen],
                    VIDEO_FRAMES_DIR, start_iso, every_s=vs.every_s, min_change=vs.min_change,
                    max_gap_s=vs.max_gap_s, max_frames=vs.max_frames, max_side=vs.max_side)
                if not recs:
                    st.error("No frames could be extracted from those clips.")
                else:
                    tel = (synthetic.telemetry_for_frames(recs, settings.telemetry, seed=int(seed))
                           if gen_tel else [])
                    if tel:
                        synthetic.write_jsonl(DATA_DIR / "video_telemetry.jsonl", [asdict(x) for x in tel])
                    an = GeminiVLMAnalyzer(cache_dir=VLM_CACHE_DIR)
                    res = SecurityPipeline(db, analyzer=an, cfg=rcfg).run(tel, recs)
                    st.success(f"Stored {res['counts']} | {an.stats}")
    st.caption(f"DB: {DB_PATH}")

# ------------------------------------------------------------------ main area
counts = db.counts()
if counts["telemetry"] == 0 and counts["frames"] == 0:
    st.info("Database is empty. Use the sidebar to generate data or analyse a clip. "
            "You can already tune things below.")
    (only_tab,) = st.tabs(["Developer settings"])
    with only_tab:
        render_settings()
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Telemetry records", counts["telemetry"])
c2.metric("Frames indexed", counts["frames"])
c3.metric("Detections", counts["detections"])
c4.metric("Alerts", counts["alerts"])

gaps = db.get_unprocessed_frames(limit=1000)
if gaps:
    st.warning(f"{len(gaps)} frame(s) could not be analysed (API failure, unreadable image...). "
               "Activity at those moments is UNKNOWN, not 'nothing happened'.")
    with st.expander("Unprocessed frames"):
        st.dataframe(pd.DataFrame(gaps)[["ts", "location", "frame_id", "status_note"]],
                     width="stretch", hide_index=True)

tab_alerts, tab_logs, tab_frames, tab_vehicles, tab_tel, tab_agent, tab_dev = st.tabs(
    ["Alerts", "Logs", "Frame search", "Vehicles", "Telemetry", "Ask the agent", "Developer settings"]
)

with tab_alerts:
    alerts = pd.DataFrame(db.get_alerts())
    if alerts.empty:
        st.write("No alerts.")
    else:
        f1, f2 = st.columns(2)
        sevs = f1.multiselect("Severity", ["critical", "high", "medium", "low"],
                              default=["critical", "high", "medium", "low"])
        rule_ids = sorted(alerts["rule_id"].unique())
        rules_sel = f2.multiselect("Rule", rule_ids, default=rule_ids)
        view = alerts[alerts["severity"].isin(sevs) & alerts["rule_id"].isin(rules_sel)]
        st.dataframe(view[["ts", "severity", "rule_id", "zone", "message"]], width="stretch")

with tab_logs:
    logs = pd.DataFrame(db.get_logs())
    if not logs.empty:
        st.dataframe(logs[["ts", "level", "zone", "message"]], width="stretch")

with tab_frames:
    a, b, c = st.columns(3)
    obj = a.text_input("Object / text (e.g. truck, person, climbing)")
    zone = b.selectbox("Zone", [""] + list(ZONES))
    d, e = c.columns(2)
    start = d.text_input("From (HH:MM)")
    end = e.text_input("To (HH:MM)")
    rows = queries.search_frames(db, obj, start, end, zone, limit=200)
    st.write(f"{len(rows)} frame(s)")
    if rows:
        st.dataframe(pd.DataFrame(rows), width="stretch")
        shots = [r for r in rows if r.get("image_path") and os.path.exists(r["image_path"])][:6]
        if shots:
            st.caption("Matching frames")
            for col, r in zip(st.columns(len(shots)), shots):
                col.image(r["image_path"], caption=str(r.get("ts", ""))[11:19])

with tab_vehicles:
    registry = queries.vehicle_registry(db, rcfg)
    if not registry:
        st.write("No vehicles seen yet.")
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("Distinct vehicles", len(registry))
        m2.metric("Known", sum(1 for x in registry if x["status"] == "known"))
        m3.metric("Unknown", sum(1 for x in registry if x["status"] == "unknown"))
        st.dataframe(pd.DataFrame(registry), width="stretch", hide_index=True)
        pick = st.selectbox("Inspect a vehicle", [x["vehicle"] for x in registry])
        hist = queries.vehicle_history(db, pick, rcfg)
        st.write(f"**{pick}**: {hist['sightings']} sighting(s), {len(hist['visits'])} visit(s), "
                 f"{hist['entries']} entry/entries")
        if hist["visits"]:
            vdf = pd.DataFrame(hist["visits"])
            vdf["start"], vdf["end"] = vdf["start"].str[11:19], vdf["end"].str[11:19]
            vdf["activities"] = vdf["activities"].apply(", ".join)
            st.dataframe(vdf[["start", "end", "zone", "activities"]], width="stretch", hide_index=True)
        shots = [r for r in queries.search_frames(db, pick, limit=200)
                 if r.get("image_path") and os.path.exists(r["image_path"])][:4]
        if shots:
            for col, r in zip(st.columns(len(shots)), shots):
                col.image(r["image_path"], caption=str(r.get("ts", ""))[11:19])

with tab_tel:
    tel_df = pd.DataFrame(db.get_telemetry())
    if tel_df.empty:
        st.write("No telemetry. Tick 'Generate matching drone telemetry' when analysing a video.")
    else:
        tel_df["ts"] = pd.to_datetime(tel_df["ts"])
        g1, g2 = st.columns(2)
        g1.caption("Altitude (m) and battery (%)")
        g1.line_chart(tel_df.set_index("ts")[["altitude_m", "battery_pct"]])
        g2.caption("Speed (m/s)")
        g2.line_chart(tel_df.set_index("ts")[["speed_mps"]])
        st.caption("Drone track")
        st.map(tel_df, latitude="lat", longitude="lon", size=3)
        st.dataframe(tel_df.tail(50), width="stretch")

with tab_agent:
    question = st.text_input("Question", "Summarise today's security events and what I should do.")
    if st.button("Ask") and os.getenv("GOOGLE_API_KEY"):
        from drone_agent.agent import ask, build_agent
        with st.spinner("Thinking..."):
            st.write(ask(build_agent(db), question))

with tab_dev:
    render_settings()

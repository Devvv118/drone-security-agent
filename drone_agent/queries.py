"""Pure-Python query helpers used by the CLI, dashboard and the LangChain tools."""
from typing import List, Optional

from .config import DEFAULT_DAY, RuleConfig
from .db import SecurityDB
from .models import Detection, hhmm, parse_ts
from .rules import is_known_vehicle


def normalize_time(value: Optional[str], day: str) -> Optional[str]:
    """'00:05' -> '<day>T00:05:00'; full ISO strings pass through; blank -> None."""
    value = (value or "").strip()
    if not value:
        return None
    if len(value) <= 5 and ":" in value:
        return f"{day}T{value.zfill(5)}:00"
    return value


def search_frames(db: SecurityDB, query: str = "", start: str = "", end: str = "",
                  zone: str = "", limit: int = 25) -> List[dict]:
    """Object query first (truck, person, F150, blue); falls back to full-text."""
    day = db.data_day() or DEFAULT_DAY
    s, e = normalize_time(start, day), normalize_time(end, day)
    zone_n = (zone or "").strip().lower().replace(" ", "_") or None
    query = (query or "").strip()
    rows = db.query_frames(obj=query or None, zone=zone_n, start=s, end=e, limit=limit)
    if not rows and query:
        rows = db.query_frames(text=query, zone=zone_n, start=s, end=e, limit=limit)
    return rows


def _group_visits(rows: List[dict], gap: float) -> List[dict]:
    """Sightings -> visits (new visit = zone change or a gap longer than `gap` seconds)."""
    visits: List[dict] = []
    for r in rows:
        t = parse_ts(r["ts"])
        cur = visits[-1] if visits else None
        if cur and cur["zone"] == r["zone"] and (t - cur["_last"]).total_seconds() <= gap:
            cur["_last"] = t
            cur["end"] = r["ts"]
            cur["activities"].add(r["activity"])
        else:
            visits.append({"label": r["label"], "zone": r["zone"], "start": r["ts"],
                           "end": r["ts"], "activities": {r["activity"]}, "_last": t})
    return [{"label": v["label"], "zone": v["zone"], "start": v["start"], "end": v["end"],
             "activities": sorted(v["activities"])} for v in visits]


def vehicle_history(db: SecurityDB, vehicle: str, cfg: Optional[RuleConfig] = None) -> dict:
    """Sightings grouped into visits (new visit = zone change or >5 min gap)."""
    gap = (cfg or RuleConfig()).log_gap_seconds
    rows = db.get_vehicle_detections(vehicle)
    clean = _group_visits(rows, gap)
    entries = sum(1 for v in clean if "entering" in v["activities"])
    return {"vehicle": vehicle, "sightings": len(rows), "entries": entries, "visits": clean}


def vehicle_registry(db: SecurityDB, cfg: Optional[RuleConfig] = None) -> List[dict]:
    """One row per distinct vehicle seen: known/unknown, how often, where and when."""
    cfg = cfg or RuleConfig()
    groups: dict = {}
    for r in db.get_vehicle_detections():
        groups.setdefault((r["label"] or "").strip().lower(), []).append(r)
    out = []
    for rows in groups.values():
        first = rows[0]
        known = is_known_vehicle(Detection(object_type="vehicle", label=first["label"]), cfg)
        visits = _group_visits(rows, cfg.log_gap_seconds)
        out.append({
            "vehicle": first["label"],
            "status": "known" if known else "unknown",
            "type": first["subtype"] or "",
            "sightings": len(rows),
            "visits": len(visits),
            "entries": sum(1 for v in visits if "entering" in v["activities"]),
            "zones": ", ".join(sorted({r["zone"] for r in rows})),
            "first_seen": hhmm(rows[0]["ts"]),
            "last_seen": hhmm(rows[-1]["ts"]),
        })
    return sorted(out, key=lambda v: (v["status"] != "unknown", v["vehicle"]))


def unprocessed_frames(db: SecurityDB, start: str = "", end: str = "",
                       limit: int = 100) -> List[dict]:
    """Frames whose analysis failed (coverage gaps), optionally within a time window."""
    day = db.data_day() or DEFAULT_DAY
    return db.get_unprocessed_frames(normalize_time(start, day), normalize_time(end, day), limit)


def daily_summary(db: SecurityDB) -> dict:
    alerts = db.get_alerts(limit=1000)
    by_sev: dict = {}
    for a in alerts:
        by_sev[a["severity"]] = by_sev.get(a["severity"], 0) + 1
    gaps = db.get_unprocessed_frames(limit=1000)
    return {
        "day": db.data_day(),
        "counts": db.counts(),
        "alerts_by_severity": by_sev,
        "alerts": [format_alert_row(a) for a in alerts],
        "vehicles_seen": db.distinct_vehicles(),
        "unprocessed_frames": [format_unprocessed_row(g) for g in gaps],
        "coverage_note": (
            f"{len(gaps)} frame(s) could not be analysed, so activity at those times is unknown "
            "(not 'nothing happened')." if gaps else "All frames were analysed."),
    }


def format_unprocessed_row(r: dict) -> str:
    return (f"{hhmm(r['ts'])} | {r['location']} | frame {r['frame_id']} NOT PROCESSED: "
            f"{r['status_note']}")


def format_alert_row(a: dict) -> str:
    return f"[{a['severity'].upper()}] {a['message']}, {hhmm(a['ts'])}."


def format_frame_row(r: dict) -> str:
    return f"{hhmm(r['ts'])} | {r['location']} | {r['description']}"

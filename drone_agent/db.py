"""SQLite storage + frame index.

Tables: telemetry, frames, detections, logs, alerts, plus an FTS5 virtual table
(frames_fts) for full-text search over frame descriptions. If the SQLite build has
no FTS5 the code silently falls back to LIKE queries.

Frame index = (timestamp index on frames) + (detections table indexed by object
type / vehicle key / timestamp) + (FTS5 over the description text).
"""
import re
import sqlite3
from pathlib import Path
from typing import List, Optional

from .models import Alert, Frame, Telemetry

SCHEMA = """
CREATE TABLE IF NOT EXISTS telemetry (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL, lat REAL, lon REAL, altitude_m REAL,
    battery_pct REAL, speed_mps REAL, location TEXT, status TEXT
);
CREATE INDEX IF NOT EXISTS idx_tel_ts ON telemetry(ts);

CREATE TABLE IF NOT EXISTS frames (
    frame_id INTEGER PRIMARY KEY,
    ts TEXT NOT NULL, location TEXT, description TEXT, image_path TEXT,
    status TEXT NOT NULL DEFAULT 'processed', status_note TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_frames_ts ON frames(ts);
CREATE INDEX IF NOT EXISTS idx_frames_loc ON frames(location);

CREATE TABLE IF NOT EXISTS detections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    frame_id INTEGER NOT NULL REFERENCES frames(frame_id),
    ts TEXT NOT NULL, zone TEXT, object_type TEXT, subtype TEXT, label TEXT,
    color TEXT, make_model TEXT, track_id TEXT, activity TEXT,
    vehicle_key TEXT
);
CREATE INDEX IF NOT EXISTS idx_det_ts ON detections(ts);
CREATE INDEX IF NOT EXISTS idx_det_type ON detections(object_type);
CREATE INDEX IF NOT EXISTS idx_det_vkey ON detections(vehicle_key);
CREATE INDEX IF NOT EXISTS idx_det_frame ON detections(frame_id);

CREATE TABLE IF NOT EXISTS logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL, level TEXT, zone TEXT, message TEXT, frame_id INTEGER
);
CREATE INDEX IF NOT EXISTS idx_logs_ts ON logs(ts);

CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL, rule_id TEXT, severity TEXT, zone TEXT,
    subject TEXT, message TEXT, frame_id INTEGER
);
CREATE INDEX IF NOT EXISTS idx_alerts_ts ON alerts(ts);
CREATE INDEX IF NOT EXISTS idx_alerts_sev ON alerts(severity);
"""

TABLES = ("telemetry", "frames", "detections", "logs", "alerts")


def _fts_query(text: str) -> str:
    """Turn free text into a safe FTS5 query (AND of quoted tokens)."""
    tokens = re.findall(r"\w+", text)
    return " ".join(f'"{t}"' for t in tokens)


def _range(col: str, start, end, where: list, params: list) -> None:
    if start:
        where.append(f"{col} >= ?")
        params.append(start)
    if end:
        where.append(f"{col} <= ?")
        params.append(end)


class SecurityDB:
    def __init__(self, path=":memory:"):
        path = str(path)
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.has_fts = False
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(SCHEMA)
        self._migrate_frames_status()
        try:
            self.conn.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS frames_fts "
                "USING fts5(description, frame_id UNINDEXED)"
            )
            self.has_fts = True
        except sqlite3.OperationalError:
            self.has_fts = False
        self.conn.commit()

    def _migrate_frames_status(self) -> None:
        """Databases created before frame status existed get the two columns added in place."""
        cols = {row[1] for row in self.conn.execute("PRAGMA table_info(frames)")}
        if "status" not in cols:
            self.conn.execute("ALTER TABLE frames ADD COLUMN status TEXT NOT NULL DEFAULT 'processed'")
        if "status_note" not in cols:
            self.conn.execute("ALTER TABLE frames ADD COLUMN status_note TEXT NOT NULL DEFAULT ''")
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_frames_status ON frames(status)")

    def reset(self) -> None:
        for table in TABLES:
            self.conn.execute(f"DELETE FROM {table}")
        if self.has_fts:
            self.conn.execute("DELETE FROM frames_fts")
        self.conn.commit()

    def commit(self) -> None:
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    # ---------------------------------------------------------------- writes
    def insert_telemetry(self, t: Telemetry) -> None:
        self.conn.execute(
            "INSERT INTO telemetry (ts,lat,lon,altitude_m,battery_pct,speed_mps,location,status) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (t.ts, t.lat, t.lon, t.altitude_m, t.battery_pct, t.speed_mps, t.location, t.status),
        )

    def insert_frame(self, f: Frame) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO frames (frame_id,ts,location,description,image_path,"
            "status,status_note) VALUES (?,?,?,?,?,?,?)",
            (f.frame_id, f.ts, f.location, f.description, f.image_path, f.status, f.status_note),
        )
        for d in f.detections:
            self.conn.execute(
                "INSERT INTO detections (frame_id,ts,zone,object_type,subtype,label,color,"
                "make_model,track_id,activity,vehicle_key) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (f.frame_id, f.ts, f.location, d.object_type, d.subtype, d.label, d.color,
                 d.make_model, d.track_id, d.activity, d.vehicle_key),
            )
        if self.has_fts:
            self.conn.execute(
                "INSERT INTO frames_fts (description, frame_id) VALUES (?,?)",
                (f.description, f.frame_id),
            )

    def insert_log(self, ts: str, level: str, zone: str, message: str, frame_id: Optional[int]) -> None:
        self.conn.execute(
            "INSERT INTO logs (ts,level,zone,message,frame_id) VALUES (?,?,?,?,?)",
            (ts, level, zone, message, frame_id),
        )

    def insert_alert(self, a: Alert) -> None:
        self.conn.execute(
            "INSERT INTO alerts (ts,rule_id,severity,zone,subject,message,frame_id) "
            "VALUES (?,?,?,?,?,?,?)",
            (a.ts, a.rule_id, a.severity, a.zone, a.subject, a.message, a.frame_id),
        )

    # ----------------------------------------------------------------- reads
    def _all(self, sql: str, params: list) -> List[dict]:
        return [dict(r) for r in self.conn.execute(sql, params).fetchall()]

    def query_frames(self, obj=None, text=None, zone=None, start=None, end=None, limit=200) -> List[dict]:
        """Frames filtered by object (label/subtype/type/colour), free text,
        zone and time range (ISO strings, inclusive)."""
        sql = ("SELECT DISTINCT f.frame_id, f.ts, f.location, f.description, f.image_path, "
               "f.status, f.status_note FROM frames f")
        where: list = []
        params: list = []
        if obj:
            sql += " JOIN detections d ON d.frame_id = f.frame_id"
            like = f"%{obj.lower()}%"
            where.append(
                "(LOWER(d.label) LIKE ? OR LOWER(d.subtype) LIKE ? OR LOWER(d.object_type) LIKE ? "
                "OR LOWER(d.color) LIKE ?)"
            )
            params += [like] * 4
        if text:
            if self.has_fts:
                q = _fts_query(text)
                if q:
                    where.append("f.frame_id IN (SELECT frame_id FROM frames_fts WHERE frames_fts MATCH ?)")
                    params.append(q)
            else:
                where.append("LOWER(f.description) LIKE ?")
                params.append(f"%{text.lower()}%")
        if zone:
            where.append("f.location = ?")
            params.append(zone)
        _range("f.ts", start, end, where, params)
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY f.ts LIMIT ?"
        params.append(limit)
        return self._all(sql, params)

    def get_vehicle_detections(self, vehicle: str = "") -> List[dict]:
        """Vehicle sightings; `vehicle` matches label or type. Blank = every vehicle."""
        sql = ("SELECT ts, zone, label, subtype, activity, frame_id FROM detections "
               "WHERE object_type = 'vehicle'")
        params: list = []
        if vehicle:
            like = f"%{vehicle.lower()}%"
            sql += " AND (LOWER(vehicle_key) LIKE ? OR LOWER(subtype) LIKE ?)"
            params = [like, like]
        return self._all(sql + " ORDER BY ts, id", params)

    def get_frames_full(self) -> List[dict]:
        """Every stored frame with its detections, as dicts the pipeline can re-ingest."""
        frames = self._all("SELECT frame_id, ts, location, description, image_path, status, "
                           "status_note FROM frames ORDER BY ts, frame_id", [])
        by_frame: dict = {}
        for d in self._all(
            "SELECT frame_id, object_type, subtype, label, color, make_model, track_id, "
            "activity FROM detections ORDER BY id", []
        ):
            by_frame.setdefault(d.pop("frame_id"), []).append(d)
        for f in frames:
            f["detections"] = by_frame.get(f["frame_id"], [])
            f["image_path"] = f["image_path"] or ""
        return frames

    def get_unprocessed_frames(self, start=None, end=None, limit=500) -> List[dict]:
        """Frames whose analysis failed: the moments the system has NO evidence about."""
        where = ["status = 'unprocessed'"]
        params: list = []
        _range("ts", start, end, where, params)
        sql = ("SELECT frame_id, ts, location, status_note, image_path FROM frames WHERE "
               + " AND ".join(where) + " ORDER BY ts, frame_id LIMIT ?")
        params.append(limit)
        return self._all(sql, params)

    def distinct_vehicles(self) -> List[str]:
        rows = self.conn.execute(
            "SELECT DISTINCT label FROM detections WHERE object_type = 'vehicle' ORDER BY label"
        ).fetchall()
        return [r[0] for r in rows]

    def get_alerts(self, severity=None, rule_id=None, start=None, end=None, limit=500) -> List[dict]:
        where: list = []
        params: list = []
        if severity:
            where.append("severity = ?")
            params.append(severity)
        if rule_id:
            where.append("rule_id = ?")
            params.append(rule_id)
        _range("ts", start, end, where, params)
        sql = "SELECT * FROM alerts"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY ts, id LIMIT ?"
        params.append(limit)
        return self._all(sql, params)

    def get_logs(self, start=None, end=None, limit=500) -> List[dict]:
        where: list = []
        params: list = []
        _range("ts", start, end, where, params)
        sql = "SELECT * FROM logs"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY ts, id LIMIT ?"
        params.append(limit)
        return self._all(sql, params)

    def get_telemetry(self, start=None, end=None, limit=5000) -> List[dict]:
        where: list = []
        params: list = []
        _range("ts", start, end, where, params)
        sql = "SELECT * FROM telemetry"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY ts LIMIT ?"
        params.append(limit)
        return self._all(sql, params)

    def counts(self) -> dict:
        return {t: self.conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in TABLES}

    def data_day(self) -> Optional[str]:
        row = self.conn.execute("SELECT substr(MIN(ts), 1, 10) FROM telemetry").fetchone()
        return row[0] if row and row[0] else None

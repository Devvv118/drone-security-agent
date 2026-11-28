"""Ingestion pipeline: telemetry + frames -> analyzer -> DB -> rules -> alerts.

Two ways to drive it, sharing the same per-item steps (`ingest_telemetry` /
`ingest_frame`), so they produce identical results:
  * run()                      - batch: everything is in hand, processed in time order.
  * streaming.run_stream(...)  - simulated real time: one frame at a time, paced.
"""
import logging
from typing import Dict, Iterable, List, Optional

from .analyzers import TextFrameAnalyzer
from .config import RuleConfig
from .db import SecurityDB
from .engine import RuleEngine
from .models import (UNPROCESSED, Alert, Frame, Telemetry, hhmm, parse_ts, pretty_zone,
                     unprocessed_frame)

log = logging.getLogger(__name__)


class SecurityPipeline:
    def __init__(self, db: SecurityDB, engine: Optional[RuleEngine] = None, analyzer=None,
                 cfg: Optional[RuleConfig] = None):
        self.cfg = cfg or RuleConfig()
        self.db = db
        self.engine = engine or RuleEngine(self.cfg)
        self.analyzer = analyzer or TextFrameAnalyzer()
        self._last_logged: Dict[tuple, object] = {}

    # ------------------------------------------------------------ per-item steps
    def begin(self, reset: bool = True) -> None:
        """Start a fresh run: optionally empty the DB, clear all rule state."""
        if reset:
            self.db.reset()
        self.engine.reset()
        self._last_logged = {}

    def ingest_telemetry(self, tel: Telemetry) -> List[Alert]:
        """Store one telemetry record and run the drone-health rules on it."""
        self.db.insert_telemetry(tel)
        return self._store_alerts(self.engine.on_telemetry(tel))

    def ingest_frame(self, frame: Frame, current: Optional[Telemetry]) -> List[Alert]:
        """Store + index one analysed frame, log it, run the rules on it.

        An UNPROCESSED frame is stored and logged as a warning so the gap stays visible,
        but the rules are not run on it: no evidence, no verdict.
        """
        self.db.insert_frame(frame)
        if frame.status == UNPROCESSED:
            self._log_unprocessed(frame)
            return []
        self._log_detections(frame)
        return self._store_alerts(self.engine.on_frame(frame, current))

    def analyze_one(self, record) -> Frame:
        """Analyse a single frame; any analyzer error becomes an UNPROCESSED frame."""
        try:
            return self.analyzer.analyze(record)
        except Exception as exc:  # the stream must survive a bad frame
            log.warning("Frame analysis crashed: %s", exc)
            data = record.to_dict() if isinstance(record, Frame) else dict(record)
            return unprocessed_frame(data, f"{type(exc).__name__}: {str(exc)[:200]}")

    def _store_alerts(self, alerts: List[Alert]) -> List[Alert]:
        for a in alerts:
            self.db.insert_alert(a)
        return alerts

    # ------------------------------------------------------------------- batch
    def run(self, telemetry: Iterable, frames: Iterable, reset: bool = True) -> dict:
        """Process everything in timestamp order. Accepts dicts or dataclasses."""
        self.begin(reset)

        tels = [t if isinstance(t, Telemetry) else Telemetry.from_dict(t) for t in telemetry]
        frames = list(frames)
        if hasattr(self.analyzer, "analyze_many"):  # VLM: parallel + cached
            parsed = self.analyzer.analyze_many(frames)
        else:
            parsed = [self.analyzer.analyze(f) for f in frames]

        # Telemetry sorts before a frame with the same timestamp.
        timeline = [(t.ts, 0, i, t) for i, t in enumerate(tels)]
        timeline += [(f.ts, 1, i, f) for i, f in enumerate(parsed)]
        timeline.sort(key=lambda x: (x[0], x[1], x[2]))

        current: Optional[Telemetry] = None
        alerts: List[Alert] = []
        for _, kind, _, item in timeline:
            if kind == 0:
                current = item
                alerts.extend(self.ingest_telemetry(item))
            else:
                alerts.extend(self.ingest_frame(item, current))

        self.db.commit()
        return {"counts": self.db.counts(), "alerts": alerts}

    def rerun(self) -> dict:
        """Re-evaluate rules / logs on what is already stored (e.g. after changing settings).

        Frames keep the detections the VLM already produced (and their processed /
        unprocessed status), so no API calls are made.
        """
        tels = self.db.get_telemetry(limit=10 ** 9)
        frames = self.db.get_frames_full()
        analyzer, self.analyzer = self.analyzer, TextFrameAnalyzer()
        try:
            return self.run(tels, frames)
        finally:
            self.analyzer = analyzer

    # ------------------------------------------------------------------- logs
    def _log_detections(self, frame: Frame) -> None:
        """Log 'X spotted at Z, HH:MM.' once per sighting episode."""
        t = parse_ts(frame.ts)
        for d in frame.detections:
            key = (d.track_id or d.label.lower(), frame.location)
            last = self._last_logged.get(key)
            self._last_logged[key] = t
            if last is None or (t - last).total_seconds() > self.cfg.log_gap_seconds:
                self.db.insert_log(
                    frame.ts, "info", frame.location,
                    f"{d.label} spotted at {pretty_zone(frame.location)}, {hhmm(frame.ts)}.",
                    frame.frame_id,
                )

    def _log_unprocessed(self, frame: Frame) -> None:
        """Keep the coverage gap on the record: 'we looked, but could not analyse it'."""
        self.db.insert_log(
            frame.ts, "warning", frame.location,
            f"Frame {frame.frame_id} at {pretty_zone(frame.location)}, {hhmm(frame.ts)} "
            f"was NOT PROCESSED ({frame.status_note}); activity at this moment is unknown.",
            frame.frame_id,
        )

"""Frame analyzers: turn a raw frame record into a structured Frame.

TextFrameAnalyzer   - used now. Synthetic frames already carry simulated detector
                      output, so this only validates / normalises it.
GeminiVLMAnalyzer   - Gemini looks at a real extracted frame (image_path) and returns
                      structured detections. Same output contract as the text path, so
                      rules / DB / agent are untouched. Tests inject a fake LLM; the
                      real API call needs GOOGLE_API_KEY.
"""
import base64
import hashlib
import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional, Protocol, Union

from .config import gemini_model

from .models import PROCESSED, Frame, unprocessed_frame

log = logging.getLogger(__name__)


class FrameAnalyzer(Protocol):
    def analyze(self, record: Union[dict, Frame]) -> Frame: ...


class TextFrameAnalyzer:
    def analyze(self, record: Union[dict, Frame]) -> Frame:
        data = record.to_dict() if isinstance(record, Frame) else record
        frame = Frame.from_dict(data)
        for d in frame.detections:
            d.object_type = d.object_type.strip().lower()
            d.subtype = (d.subtype or "").strip().lower()
            d.activity = (d.activity or "unknown").strip().lower().replace(" ", "_")
        return frame


_MIME = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}
PROMPT_VERSION = "v4"  # bump to invalidate the cache when the prompt changes

PROMPT = (
    "You are a property-security camera analyst looking at ONE frame from a drone.\n"
    "Camera zone: {zone}. Local time: {time}.\n"
    "1. `description`: one factual sentence about what is happening. Do not speculate.\n"
    "2. `detections`: one entry for every person and every vehicle clearly visible. "
    "Do not invent objects; if nothing is visible return an empty list.\n"
    "   - vehicles: label MUST be '<Colour> <Make> <Model>' when identifiable "
    "(e.g. 'Blue Ford F150'), otherwise '<Colour> <type>' (e.g. 'White van'). "
    "Fill subtype (truck, sedan, van, suv, motorbike...), color and make_model.\n"
    "   - people: label 'Person'. Never describe identity or face.\n"
    "   - activity: one of standing, walking, running, parked, entering, leaving, "
    "driving, climbing_fence, carrying_object, unknown. Use 'standing' for a person who is "
    "stationary (waiting, loitering, looking around)."
)


NAMING_PROMPT = (
    "You are a property-security camera analyst looking at the FIRST frame of a drone video.\n"
    "Camera zone: {zone}. Local time: {time}.\n"
    "List every vehicle clearly visible. For EACH vehicle give several different names a person "
    "might use for it, most specific first, e.g. ['Blue Ford F150', 'Blue Ford pickup truck', "
    "'Blue truck']. Use '<Colour> <Make> <Model>' where identifiable, plus looser variants "
    "('<Colour> <Make> <type>', '<Colour> <type>'). Do not invent vehicles; if none are visible "
    "return an empty list."
)


def _name_schema():
    from pydantic import BaseModel, Field

    class VehicleNames(BaseModel):
        names: List[str] = Field(default_factory=list,
                                 description="Several alternative names for ONE vehicle")

    class VehicleNamesModel(BaseModel):
        vehicles: List[VehicleNames] = Field(default_factory=list)

    return VehicleNamesModel


def _schemas():
    from pydantic import BaseModel, Field

    class DetectionModel(BaseModel):
        object_type: str = Field(description="'person' or 'vehicle'")
        label: str = Field(description="'Blue Ford F150', 'White van', 'Person'")
        subtype: str = ""
        color: str = ""
        make_model: str = ""
        activity: str = Field(default="unknown")

    class FrameModel(BaseModel):
        description: str
        detections: List[DetectionModel] = Field(default_factory=list)

    return FrameModel


def _to_dict(result) -> dict:
    if isinstance(result, dict):
        return result
    return result.model_dump()


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


class GeminiVLMAnalyzer:
    """image -> structured Frame via Gemini (LangChain `with_structured_output`).

    Reliability features: retries with backoff, per-frame disk cache (reruns cost
    nothing), graceful degradation (a frame that cannot be analysed becomes an explicit
    UNPROCESSED frame carrying the reason, never an empty "nothing here" frame and never
    a crash), and `analyze_many` for small-thread-pool parallelism (batch mode only;
    the live stream calls `analyze` one frame at a time).

    `llm` can be any object with `.invoke(messages)` returning the structured
    result (dict or pydantic) - used by tests so no API key is needed.
    """

    def __init__(self, model: Optional[str] = None, llm=None, cache_dir=None, names_llm=None,
                 max_retries: int = 3, retry_backoff_s: float = 2.0, workers: int = 4):
        self.model = model or gemini_model()
        self.max_retries = max_retries
        self.retry_backoff_s = retry_backoff_s
        self.workers = max(1, workers)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.known_vehicles: tuple = ()  # set by the pipeline; named in the per-frame prompt
        self.seen_vehicles: tuple = ()  # unknown vehicles seen earlier in this stream (pipeline)
        self.stats = {"api_calls": 0, "cache_hits": 0, "failures": 0}
        if llm is not None:
            self._llm = llm
            self._names_llm = names_llm or llm
        else:
            from langchain_google_genai import ChatGoogleGenerativeAI
            base = ChatGoogleGenerativeAI(model=self.model, temperature=0)
            self._llm = base.with_structured_output(_schemas())
            self._names_llm = names_llm or base.with_structured_output(_name_schema())

    # -- public ---------------------------------------------------------------
    def analyze(self, record: Union[dict, Frame]) -> Frame:
        data = record.to_dict() if isinstance(record, Frame) else dict(record)
        raw, reason = self._describe(data)
        if raw is not None:
            try:
                dets = self._track(raw.get("detections") or [], data["location"])
                data["description"] = f"Frame {data['frame_id']}: {(raw.get('description') or '').strip()}"
                data["detections"] = dets
                data["status"], data["status_note"] = PROCESSED, ""
                return TextFrameAnalyzer().analyze(data)
            except Exception as exc:  # model answered, but not in a usable shape
                self.stats["failures"] += 1
                reason = f"unusable model output ({type(exc).__name__}: {exc})"
        return unprocessed_frame(data, reason or "unknown error")

    def identify_vehicles(self, record: Union[dict, Frame]) -> List[str]:
        """Every name Gemini gives the vehicles in one frame (several per vehicle, lower-cased,
        de-duplicated, most specific first). Returns [] when nothing is seen or the call fails."""
        data = record.to_dict() if isinstance(record, Frame) else dict(record)
        raw, _ = self._describe(data, kind="names")
        names: List[str] = []
        for vehicle in (raw or {}).get("vehicles") or []:
            for name in vehicle.get("names") or []:
                name = " ".join(str(name).split()).lower()
                if name and name not in names:
                    names.append(name)
        return names

    def analyze_many(self, records: list) -> List[Frame]:
        """Same as [analyze(r) for r in records], order preserved, run in threads."""
        if self.workers == 1 or len(records) < 2:
            return [self.analyze(r) for r in records]
        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            return list(ex.map(self.analyze, records))

    # -- internals ------------------------------------------------------------
    def _describe(self, data: dict, kind: str = "frame"):
        """-> (raw model output, None) on success, (None, human-readable reason) on failure."""
        try:
            img = Path(data["image_path"]).read_bytes()
        except (OSError, KeyError, TypeError) as exc:
            self.stats["failures"] += 1
            return None, f"image could not be read ({type(exc).__name__})"
        known = ",".join(self.known_vehicles) + "|" + ",".join(self.seen_vehicles) if kind == "frame" else ""
        key = hashlib.sha256(
            img + f"{self.model}|{PROMPT_VERSION}|{kind}|{data['location']}|{known}".encode()).hexdigest()
        cached = self._cache_get(key)
        if cached is not None:
            self.stats["cache_hits"] += 1
            return cached, None
        raw, reason = self._call(img, data, kind)
        if raw is None:
            return None, reason
        self._cache_put(key, raw)
        return raw, None

    def _call(self, img: bytes, data: dict, kind: str = "frame"):
        """-> (result dict, None) or (None, reason). Failures are never cached."""
        from langchain_core.messages import HumanMessage

        mime = _MIME.get(Path(data["image_path"]).suffix.lower(), "image/jpeg")
        b64 = base64.b64encode(img).decode()
        template, llm = (NAMING_PROMPT, self._names_llm) if kind == "names" else (PROMPT, self._llm)
        prompt = template.format(zone=data["location"].replace("_", " "), time=data["ts"])
        if kind == "frame" and self.known_vehicles:
            prompt += ("\nKnown vehicles on this property: " + ", ".join(self.known_vehicles) +
                       ". If a vehicle is one of these, use that exact name as its label.")
        if kind == "frame" and self.seen_vehicles:
            prompt += ("\nOther vehicles already seen in this video: " + ", ".join(self.seen_vehicles) +
                       ". If a vehicle is the same one, reuse that exact name as its label.")
        msg = HumanMessage(content=[
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
        ])
        last_error = "unknown error"
        for attempt in range(self.max_retries + 1):
            try:
                self.stats["api_calls"] += 1
                return _to_dict(llm.invoke([msg])), None
            except Exception as exc:  # rate limit, timeout, malformed output ...
                last_error = f"{type(exc).__name__}: {str(exc)[:200]}"
                log.warning("VLM call failed (%s/%s): %s", attempt + 1, self.max_retries + 1, exc)
                if attempt < self.max_retries:
                    time.sleep(self.retry_backoff_s * (2 ** attempt))
        self.stats["failures"] += 1
        return None, f"Gemini call failed after {self.max_retries + 1} attempt(s) ({last_error})"

    @staticmethod
    def _track(dets: list, zone: str) -> list:
        """Heuristic tracker: stable id per (type, label, zone); several of the same
        kind in one frame get #1, #2... Swap for a real tracker / embedding match later."""
        seen, out = {}, []
        for d in dets:
            item = dict(d)
            base = f"{_slug(item.get('object_type', ''))}-{_slug(item.get('label', ''))}-{zone}"
            n = seen[base] = seen.get(base, 0) + 1
            item["track_id"] = base if n == 1 else f"{base}#{n}"
            out.append(item)
        return out

    def _cache_get(self, key: str) -> Optional[dict]:
        if not self.cache_dir:
            return None
        f = self.cache_dir / f"{key}.json"
        try:
            return json.loads(f.read_text()) if f.exists() else None
        except (OSError, ValueError):
            return None

    def _cache_put(self, key: str, raw: dict) -> None:
        if self.cache_dir:
            (self.cache_dir / f"{key}.json").write_text(json.dumps(raw))

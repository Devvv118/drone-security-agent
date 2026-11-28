"""LangChain agent (Gemini) on top of the indexed data.

The tools are thin wrappers over queries.py, so every answer is grounded in the
database. Requires: langchain, langchain-google-genai, GOOGLE_API_KEY.
Not covered by automated tests (needs the API); the tool layer is.
"""
import json
import os

from . import queries as q
from .config import gemini_model
from .db import SecurityDB

SYSTEM_PROMPT = (
    "You are a security analyst assistant for a property monitored by a docked drone. "
    "Answer ONLY from tool results; never invent sightings, times or vehicles. "
    "Quote times as HH:MM. Be concise. When asked for recommendations, base them on "
    "alert severity (critical/high first) and say what evidence supports them. "
    "Some frames are marked NOT PROCESSED: the drone captured them but the analysis failed, "
    "so what happened at that moment is UNKNOWN. Never read an unprocessed frame as 'no "
    "activity'. When you answer about a time window, zone or vehicle, check "
    "get_unprocessed_frames (or the coverage_note in daily_summary) and tell the user "
    "plainly if the evidence has gaps."
)


def build_tools(db: SecurityDB):
    from langchain_core.tools import tool

    @tool
    def search_frames(query: str = "", start: str = "", end: str = "", zone: str = "") -> str:
        """Search indexed drone video frames. query is an object word (truck, person, F150,
        blue, sedan) or free text (climbing). start/end are HH:MM or ISO datetimes (optional).
        zone is one of main_gate, garage, backyard, perimeter_fence (optional)."""
        rows = q.search_frames(db, query, start, end, zone)
        return json.dumps([q.format_frame_row(r) for r in rows])

    @tool
    def get_alerts(severity: str = "") -> str:
        """List security/safety alerts for the day. severity is optional:
        low, medium, high or critical."""
        rows = db.get_alerts(severity=severity or None)
        return json.dumps([q.format_alert_row(r) for r in rows])

    @tool
    def vehicle_history(vehicle: str) -> str:
        """History of a vehicle (label or type such as 'F150' or 'truck'):
        visits, zones, times and how many times it entered the property."""
        return json.dumps(q.vehicle_history(db, vehicle), default=str)

    @tool
    def daily_summary() -> str:
        """Counts, alerts by severity, alert list and vehicles seen for the day."""
        return json.dumps(q.daily_summary(db), default=str)

    @tool
    def get_unprocessed_frames(start: str = "", end: str = "") -> str:
        """List frames that could NOT be analysed (API failure, unreadable image...). Activity
        at those moments is unknown. start/end are HH:MM or ISO datetimes (optional)."""
        rows = q.unprocessed_frames(db, start, end)
        return json.dumps([q.format_unprocessed_row(r) for r in rows])

    return [search_frames, get_alerts, vehicle_history, daily_summary, get_unprocessed_frames]


def build_agent(db: SecurityDB, model: str = None):
    from langchain_google_genai import ChatGoogleGenerativeAI

    llm = ChatGoogleGenerativeAI(model=model or gemini_model(),
                                 temperature=0)
    tools = build_tools(db)
    try:
        from langchain.agents import create_agent  # LangChain >= 1.0
        return create_agent(llm, tools, system_prompt=SYSTEM_PROMPT)
    except ImportError:
        from langgraph.prebuilt import create_react_agent  # older LangChain
        return create_react_agent(llm, tools, prompt=SYSTEM_PROMPT)


def _text(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)


def ask(agent, question: str) -> str:
    result = agent.invoke({"messages": [{"role": "user", "content": question}]})
    return _text(result["messages"][-1].content)

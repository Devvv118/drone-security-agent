# Drone Security Analyst Agent

A docked drone patrols a fixed property. This system ingests the drone's **telemetry** and
**video frames**, logs what it sees, raises **rule-based alerts** in real time, and **indexes every
frame** so the owner can search history by time, zone or object ("show all truck events") or simply
ask a question in plain English.

It runs end to end on synthetic data with no API key, and switches to real video and a
Gemini-powered agent when a key is provided.

**Contents**
1. [Feature spec](#1-feature-spec)
2. [Architecture and design decisions](#2-architecture-and-design-decisions)
3. [AI tools](#3-ai-tools)
4. [Setup](#4-setup)
5. [Running the project](#5-running-the-project)
6. [Dashboard guide](#6-dashboard-guide)
7. [Rules and the default synthetic day](#7-rules-and-the-default-synthetic-day)
8. [Configuration](#8-configuration)
9. [Real video, streaming and failure handling](#9-real-video-streaming-and-failure-handling)
10. [Project layout](#10-project-layout)
11. [Design artifacts](#11-design-artifacts)
12. [Demo video](#12-demo-video)

Testing is documented separately in [`TEST_REPORT.md`](TEST_REPORT.md).

---

## 1. Feature spec

**Value to property owners:** automated 24/7 monitoring that turns hours of raw drone footage into
a searchable record and immediate alerts, so owners review *events* instead of video, and hear about
real problems (an intruder, an unknown vehicle, a failing drone) the moment they happen.

**Key requirements**

1. **Detect and log.** Identify people and vehicles in every frame and record them with time and
   zone context, for example `Blue Ford F150 spotted at garage, 12:00.`
2. **Alert in real time.** Apply predefined security and safety rules (loitering, after-hours presence,
   restricted zones, unknown or lingering vehicles, group gatherings, suspicious activity, repeat
   entries, and drone health: battery, altitude, speed, geofence) and rank every alert by severity.
3. **Index and explain.** Make every frame queryable by time, zone or object, and let the owner ask
   questions through a natural-language agent whose answers come only from the stored data.

---

## 2. Architecture and design decisions

### 2.1 Overview

```mermaid
flowchart LR
    subgraph Sources
        G[Synthetic generator<br/>one timeline, two streams]
        V[Real video clips<br/>OpenCV sampler]
    end
    G -->|telemetry + frames| P
    V -->|JPEG frames| A[Frame analyzer<br/>Text now / Gemini VLM]
    A --> P[Pipeline<br/>merge by timestamp<br/>one frame at a time in stream mode]
    P --> DB[(SQLite<br/>telemetry, frames, detections,<br/>logs, alerts, FTS5 index)]
    P --> E[Rule engine<br/>12 rules]
    E -->|alerts| DB
    DB --> Q[queries.py]
    Q --> CLI[CLI]
    Q --> UI[Streamlit dashboard]
    Q --> T[LangChain tools] --> AG[Gemini agent]
```

**Flow.** The pipeline merges telemetry and frames into one timestamp-ordered timeline (telemetry first
on ties). Each frame is analysed into structured detections, stored, indexed, logged, and then passed,
together with the latest telemetry, to every rule. Each telemetry record is stored and passed to the
drone-health rules. Everything the owner sees (CLI, dashboard, agent) reads from the same database
through one query layer.

### 2.2 Design decisions

| Decision | Why |
|---|---|
| **Telemetry and video are separate streams, produced by one generator.** | In reality they differ in rate and format, so they are written to separate files (`telemetry.jsonl`, `frames.jsonl`) and handled separately. A single generator keeps them consistent: the drone is always where the frame says it is. |
| **A frame is "description + structured detections".** | This is the exact contract a vision-language model fulfils (`image -> Frame`). Swapping the text analyzer for the Gemini analyzer changes nothing downstream: rules, DB, agent and dashboard are untouched. |
| **One SQLite file.** | Zero setup, transactional, and includes FTS5 for text search (with an automatic `LIKE` fallback). Separate tables rather than separate databases keep joins trivial. Postgres is the natural scale-up path. |
| **Frame index = timestamp index + detections table + FTS5.** | Supports "all truck events", "00:00 to 00:05 at the main gate" and free-text search ("climbing") with fast, simple queries. |
| **Rules are small stateful classes** (`rules.py`). | Each rule owns its state (timers, once-only flags, re-arming) and is unit-testable in isolation. Adding a rule is one class plus one line in `ALL_RULES`. |
| **All thresholds live in one config object** (`RuleConfig`) editable from the dashboard. | Owners tune behaviour (loiter time, known vehicles, night window) without touching code. Saved settings can be re-applied to stored data with no API calls. |
| **The agent is grounded.** | LangChain tools only wrap `queries.py`, and the system prompt forbids inventing sightings, so answers come from the database, not the model's memory. |
| **Vehicle identity is the lower-cased label** (for example `blue ford f150`). | Simple and effective given what the VLM reliably returns. The prompt asks for labels as `<Colour> <Make> <Model>` so the known-vehicle list matches. |
| **Streaming is simulated without a queue.** | A lazy frame source, a pacing loop and the same per-frame steps as batch mode. One frame is in flight at a time, so there is nothing to rate-limit and the pacing interval is the API budget. |
| **Known vehicles are learned from the first frame of a video.** | Before a real-video stream starts, Gemini names the vehicles in frame 1, giving several names per vehicle (for example `blue ford f150`, `blue truck`). All are added to the known-vehicle list and saved to settings. The known names, plus any unknown vehicle seen earlier in the stream, are then included in every per-frame prompt ("use that exact name"), so the same vehicle is not flagged as unknown under a slightly different label. Only then does the paced stream begin. |
| **A failed analysis is never "nothing happened".** | A frame that cannot be analysed is stored as `unprocessed` with the reason. Rules are not run on it, no alert is invented, and the agent is told to report the coverage gap. |
| **Telemetry for video clips is synthesised.** | Real clips carry no flight data. A simple flight model produces one record per frame so the drone-health rules also run on video. |

---

## 3. AI tools

### 3.1 AI inside the product

| Tool | Role | Impact on the owner's workflow |
|---|---|---|
| **Gemini** (`gemini-3.5-flash` by default, set with `GEMINI_MODEL`) via LangChain `ChatGoogleGenerativeAI.with_structured_output` | **Vision-language analyzer.** Looks at one frame plus its zone and time and returns a description and structured detections (type, label, colour, make/model, activity). | Removes manual video review: raw footage becomes structured, searchable events that the rules can act on. Retries, a per-frame disk cache and graceful failure handling keep it cheap and reliable. |
| **Gemini + LangChain agent** (`agent.py`) with five tools: `search_frames`, `get_alerts`, `vehicle_history`, `daily_summary`, `get_unprocessed_frames` | **Question answering.** Answers questions such as "Did the blue truck enter more than once today?" or "Summarise today's events and what I should do." | Replaces scrolling through logs with a conversation. Answers are grounded in tool results and state coverage gaps honestly. |

The AI is used where it is strongest (perceiving images and answering questions), while the safety-critical
decisions, the alert rules, are deterministic code. Alerts are therefore predictable, testable and explainable.

### 3.2 AI used to build the project

- **Claude** helped with most coding tasks, for example, it build the whole database format, while I designed how the queries would be run on them
- **ChatGPT** helped with developing the system architecture, with minor debugging, and specific ideas like the different rules for the agent.

Claude helped with the code, while GPT assisted with and verified the architecture design.

---

## 4. Setup

### 4.1 Prerequisites
- **Python 3.10 or newer** and `pip`
- A **Gemini API key** from Google AI Studio. This is **optional**: it is needed only for real video analysis and the Q&A agent.

### 4.2 Install

All commands are run from the project root (the folder containing `main.py`), because data paths such as
`data/` and `video_clips/` are relative.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Create your environment file
cp .env.example .env               # Windows: copy .env.example .env
```

Edit `.env` (only needed for the Gemini features):

```
GOOGLE_API_KEY=your-gemini-api-key
GEMINI_MODEL=gemini-3.5-flash
```

### 4.3 Verify the install

```bash
pytest -q
```

### 4.4 What works with and without a key

| Capability | No API key | With `GOOGLE_API_KEY` |
|---|:---:|:---:|
| Synthetic day: generate, ingest, rules, alerts, logs | yes | yes |
| Frame search (time / zone / object / free text) | yes | yes |
| Dashboard on synthetic data, Developer settings, vehicle registry | yes | yes |
| Simulated live stream of the synthetic day | yes | yes |
| Test suite | yes | yes |
| Real video analysis (Gemini VLM), live stream of real clips | no | yes |
| Natural-language agent (`ask`, "Ask the agent" tab) | no | yes |

### 4.5 Troubleshooting
- **`ModuleNotFoundError: drone_agent`**: run commands from the project root.
- **Windows activation blocked**: run `Set-ExecutionPolicy -Scope Process RemoteSigned` in PowerShell, then activate again.
- **FTS5 not available in your SQLite build**: nothing to do, search silently falls back to `LIKE` queries.
- **OpenCV tests skipped**: install `opencv-python-headless` and `numpy` (both are in `requirements.txt`).

---

## 5. Running the project

### 5.1 Quick start (no API key)

```bash
python main.py demo
```

This generates a 24-hour synthetic day, loads it through the pipeline, and prints the logs and alerts.
Excerpt of the output:

```
Blue Ford F150 spotted at garage, 12:00.
[CRITICAL] Person loitering at main gate, 00:01.
[CRITICAL] Person in restricted zone (perimeter fence), 03:15.
[LOW] Blue Ford F150 has entered 2 times today, 17:45.
[MEDIUM] Group of 3 people at backyard, 18:30.
[HIGH] Drone battery low (14%), 21:05.
```

### 5.2 Command reference

```bash
# Synthetic data
python main.py generate                   # write data/telemetry.jsonl and data/frames.jsonl
python main.py ingest                     # load those files into data/security.db, run rules
python main.py demo                       # generate + ingest + print

# Query the index
python main.py query --object truck                              # all truck events
python main.py query --start 00:00 --end 00:05 --zone main_gate  # time window + zone
python main.py query --text climbing                             # full-text search

# Simulated real time
python main.py stream --synthetic --interval 0.2                 # synthetic day, 1 frame / 0.2 s, no API calls
python main.py stream video_clips/a.mp4 --interval 5             # real clip, 1 frame to Gemini every 5 s

# Real video (needs GOOGLE_API_KEY)
python main.py video --location main_gate --start-ts 2026-11-27T00:00:00 --dry-run    # extract frames only, free
python main.py video video_clips/a.mp4 --start-ts 2026-11-27T00:00:00 --synth-telemetry --max-frames 40
python main.py video --manifest videos.json                                           # per-video start_ts / location

# Agent (needs GOOGLE_API_KEY)
python main.py ask "Did the blue truck enter more than once today?"

# Dashboard and tests
streamlit run dashboard.py
pytest -v
```

`generate` and `demo` accept `--day`, `--interval` (seconds per tick, default 60) and `--seed` (default 7).
Generation is deterministic for a given seed.

### 5.3 Typical workflows

**A. Explore with synthetic data (no key).**
`streamlit run dashboard.py` then, in the sidebar, click **Generate + run pipeline**. Browse the tabs.

**B. Analyse your own footage.**
Put clips in `video_clips/` (or upload them in the sidebar), pick the camera zone and the clip's start
time, tick *Generate matching drone telemetry*, and click **Analyse video**. Try `--dry-run` first on the
CLI to see how many frames (and therefore API calls) a clip will cost.

**C. Watch it live.**
Tick **Stream live (simulated real time)** before **Analyse video**, or use `main.py stream`. Frames
reach Gemini one at a time and alerts appear as they are raised.

**D. Tune and re-evaluate.**
Change thresholds in **Developer settings**, then **Save & re-run rules on stored data**. The stored
detections are re-evaluated instantly with no API calls.

---

## 6. Dashboard guide

`streamlit run dashboard.py`

**Sidebar**
- **Synthetic day:** choose day, tick length and seed, then generate and run the pipeline.
- **Analyse video (Gemini VLM):** clip library (uploads are saved to `video_clips/`), camera zone, clip date and start time, optional matching telemetry, optional live streaming.

**Tabs**

| Tab | What it shows |
|---|---|
| **Alerts** | All alerts, filterable by severity and rule. |
| **Logs** | One line per sighting episode, for example `Person spotted at main gate, 00:00.` |
| **Frame search** | Search by object or text, zone and time range, with thumbnails for real frames. |
| **Vehicles** | Registry of every vehicle seen (known or unknown, visits, entries, zones, first and last seen), unknown vehicles first, plus a per-vehicle inspector. |
| **Telemetry** | Altitude, battery and speed charts and the drone's track on a map. |
| **Ask the agent** | Natural-language questions answered from the database (needs a key). |
| **Developer settings** | Every threshold and list, per-rule on/off switches, video sampling and live-stream pace. |

A banner appears whenever frames could not be analysed, with a table of the affected moments.

---

## 7. Rules and the default synthetic day

### 7.1 The 12 rules

Night is 22:00 to 05:00 by default. Severity escalates at night for some rules.

| Rule id | Fires when | Severity | Main settings |
|---|---|---|---|
| `after_hours_person` | A person is seen in the night window (once per track and zone) | high | night start / end |
| `loitering` | A person stays stationary in one zone for the loiter time | medium (critical at night) | loiter seconds, gap reset, stationary activities |
| `group_gathering` | N or more people in one zone at once | medium (high at night) | group size |
| `suspicious_activity` | An activity on the suspicious list (climbing a fence, running) | high | suspicious activities |
| `restricted_zone` | Anything is detected in a restricted zone | critical | restricted zones |
| `unknown_vehicle_night` | A vehicle not on the known list appears at night | high | known vehicles |
| `unknown_vehicle_dwell` | An unknown vehicle stays parked in one zone for the dwell time | medium (high at night) | dwell seconds, gap reset, stationary activities |
| `repeat_vehicle_entry` | The same vehicle enters N or more separate times in a day | low | entry threshold, same-entry gap |
| `low_battery` | Battery drops below the threshold (re-arms at the recover level) | high | low / recover % |
| `altitude_breach` | Altitude above the limit | medium | max altitude |
| `speed_breach` | Speed above the limit | medium | max speed |
| `geofence_breach` | Drone farther from the dock than the radius | high | geofence radius |

Defaults: loiter 60 s, group of 3, vehicle dwell 600 s, repeat entry from the 2nd, low battery 20 %,
max altitude 60 m, max speed 10 m/s, geofence 150 m.

### 7.2 Default synthetic day

The default scenario is built so that **every rule fires at least once**, alongside several ordinary
situations that must **not** raise an alert. It is also the data used when video is generated synthetically.

| Time | Event | Expected result |
|---|---|---|
| 00:00-00:04 | Person standing at the main gate | after-hours alert, **loitering (critical) at 00:01** |
| 02:30-02:36 | Black Toyota Camry in the backyard | **unknown vehicle at night** (stay is below the dwell time) |
| 03:15-03:18 | Person climbing the perimeter fence | **restricted zone** + after-hours + **suspicious activity** |
| 06:00-06:08 | Routine patrol, nothing seen | normal, no alert |
| 08:30 | Known Blue Ford F150 enters once | normal, no alert |
| 09:15-09:18 | Two people walking at the gate (below group size) | normal, no alert |
| 10:20-10:36 | Unknown grey Honda Civic parked at the gate | **unknown vehicle dwell at 10:30** |
| 11:00 | A person stops for a single frame (below loiter time) | normal, no alert |
| 12:00-12:10 | Known truck parked in the garage | normal, logged |
| 13:04 / 13:06 / 13:07 | Telemetry: altitude 75 m, speed 18 m/s, about 330 m from the dock | **altitude, speed and geofence alerts** |
| 14:10, 15:00, 16:20 | Delivery van, pedestrian, unknown visitor car that enters once | normal, no alert |
| 17:45 | The known truck enters a second time | **repeat vehicle entry** |
| 18:30-18:34 | Three people walking in the backyard | **group gathering** |
| 19:10-19:13 | Person running through the garage | **suspicious activity** |
| 21:05 | Telemetry: battery 14 % | **low battery** |

The mapping from each rule to its trigger time (`RULE_TRIGGERS`) and the list of quiet windows
(`NORMAL_WINDOWS`) live in `drone_agent/synthetic.py`, and the tests enforce them.

---

## 8. Configuration

Settings are saved to `data/settings.json` and re-read on every dashboard run.

| Group | Controls |
|---|---|
| `RuleConfig` | Night window, loiter and dwell times, group size, suspicious activities, restricted zones, known vehicles, repeat-entry threshold, battery / altitude / speed / geofence limits, log gap, per-rule on/off. |
| `VideoConfig` | How real clips are sampled: every N s (default 2; every sample is kept), max frames (40, the API cost cap), max image side (1024 px). |
| `StreamConfig` | Seconds between frames handed to Gemini in live mode (default 5). |
| `TelemetryConfig` | Flight model used when telemetry is synthesised (cruise altitude, jitter, speed, battery drain). Defaults are in `config.py`; edit the `telemetry` block of `data/settings.json` to change them. |

Files written under `data/`: `telemetry.jsonl`, `frames.jsonl`, `security.db`, `settings.json`,
`video_frames/` (extracted JPEGs) and `vlm_cache/` (per-frame Gemini results, so reruns are free).

---

## 9. Real video, streaming and failure handling

```
video file(s) -> OpenCV sampler -> frame JPEGs -> Gemini VLM analyzer -> Frame
              -> SecurityPipeline (store, index, log, rules, alerts) -> queries / agent / dashboard
```

- **Sampling.** One frame every `--every` seconds, and every sample is analysed (nothing is skipped as
  "near-identical", so a stationary person always reaches the loitering rule). `--max-frames` caps total API calls.
- **Timestamps and zones.** Clips carry no wall-clock time, so you supply `--start-ts` (later clips chain on
  after the previous one) and `--location`, or a `--manifest` with per-video values, or `--telemetry` to take
  each frame's zone from the nearest record.
- **Reliability.** Retries with exponential backoff, a per-frame disk cache, and a small thread pool in batch mode.
- **Simulated real time.** Frames are handed to the pipeline one at a time, at a fixed pace (default 5 s,
  start to start). If Gemini is slower than the interval, the stream runs late; it never bursts or sends
  frames in parallel. Before the first frame is streamed, the vehicles in it are named and added to the
  known list (see section 2.2). Everything is committed after each frame, so the dashboard and `query` can read
  the database while a stream runs. Batch and stream modes produce identical alerts for the same frames.
- **Not-processed frames.** If a frame cannot be analysed (API error after all retries, unreadable image,
  unusable model output), it is stored with `status = unprocessed`, the reason, time, zone and image path,
  and a description that says plainly: *this does not mean the area was empty*. A warning is logged, no
  rules run on it, failures are never cached (so a rerun retries only those frames), and the agent reports the
  gap when asked about an affected window.

---

## 10. Project layout

```
drone_agent/
  config.py        paths, zones, RuleConfig / VideoConfig / StreamConfig / TelemetryConfig, settings file
  models.py        Telemetry, Detection, Frame, Alert
  synthetic.py     scripted-day generator, rule coverage map, telemetry simulator, jsonl IO
  analyzers.py     TextFrameAnalyzer and GeminiVLMAnalyzer
  video_frames.py  OpenCV sampling: video -> frame records
  db.py            SQLite schema, inserts, frame-index queries
  rules.py         the 12 rules
  engine.py        RuleEngine (fans each frame / telemetry record out to every rule)
  pipeline.py      merge -> store -> log -> evaluate -> alert, plus rerun on stored data
  streaming.py     paced, one-frame-at-a-time ingestion
  queries.py       query helpers shared by CLI, dashboard and agent
  agent.py         LangChain tools and Gemini agent
video_clips/       your video library
main.py            CLI
dashboard.py       Streamlit UI
tests/             pytest suite
TEST_REPORT.md     testing documentation
```

---

## 11. Design artifacts

All diagrams and flowcharts are in [`design_artifacts/`](design_artifacts/):

| Artifact | What it shows |
|---|---|
| [`Architecture Diagram.png`](design_artifacts/Architecture%20Diagram.png) | How telemetry, video frames, the analyzer, pipeline, rule engine, database and the owner-facing interfaces (CLI, dashboard, agent) fit together. |
| [`Problem Solving Process.png`](design_artifacts/Problem%20Solving%20Process.png) | How the problem was broken down and how the design decisions in section 2 were reached. |

---

## 12. Demo video

[Watch the demo video](ADD_DEMO_VIDEO_LINK_HERE)

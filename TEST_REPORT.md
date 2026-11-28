# Testing Documentation

This document explains how the Drone Security Analyst Agent was validated: the strategy, the
scenarios used for dynamic inputs and emergency responses, every automated test, and the manual checks
for the parts that need a live API key or a browser.

**Result: all 128 automated tests pass** (9 test files, run by the project author with `pytest`).
None of the automated tests needs an API key, network access, or real waiting.

---

## 1. How to run

```bash
pip install -r requirements.txt
pytest -v                          # whole suite
pytest tests/test_rules.py -v      # a single file
pytest -k "stream or failure" -v   # by keyword
```

Tests that need optional libraries skip themselves cleanly if the library is missing
(`langchain_core` for the tool-layer test, OpenCV and NumPy for video extraction).

---

## 2. Validation strategy

The system is validated in layers, from the smallest unit up to the full pipeline, and each layer
uses a test double in place of anything slow, costly or non-deterministic.

| Layer | What is checked | How it avoids external dependencies |
|---|---|---|
| **Unit: each rule in isolation** | Thresholds, once-only firing, re-arming, night escalation, boundaries | Hand-built `Frame` and `Telemetry` objects, no database |
| **Scenario / end to end** | The full pipeline on a scripted 24-hour day: the right alerts at the right minutes, and no alerts in quiet periods | Seeded synthetic generator, in-memory SQLite |
| **Dynamic inputs** | Behaviour when settings, sources, timing or model output change | Settings files in temp folders, fake clock, fake LLM |
| **Emergency and failure handling** | Critical alerts, drone-health alerts, and what happens when analysis itself fails | Injected anomalies, fake LLM that raises or returns garbage |
| **Storage and query** | Indexing, filters, full-text search, migration of older databases | In-memory SQLite, throwaway database files |
| **Manual** | Real Gemini answers, real clips, the Streamlit UI | Run by hand with an API key (section 8) |

Principles used throughout:

- **Determinism.** The generator is seeded, so the same inputs always give the same data and the same alerts.
- **Ground truth by construction.** The synthetic day is scripted, so the expected alert for every event is known in advance.
- **Fakes at the boundary only.** A fake LLM (same `.invoke` interface, scripted answers) replaces Gemini; a fake clock and fake `sleep` replace real time; generated `.avi` clips replace real footage. Everything inside the boundary is the real code.
- **Coverage enforced by tests.** The generator declares which minute each rule is designed to fire (`RULE_TRIGGERS`) and which windows must stay quiet (`NORMAL_WINDOWS`). Tests fail if a rule exists without scripted data, fires at the wrong time, or if an alert appears in a normal window.

---

## 3. Scenario validation: the synthetic day

The default day is the main scenario set. Every rule is triggered at least once, and several ordinary
situations are included to prove the system stays quiet when nothing is wrong.

### 3.1 Situations that must raise an alert

| Time | Scenario | Expected alert | Verified by |
|---|---|---|---|
| 00:00-00:04 | Person standing at the main gate at night | `after_hours_person` at 00:00 and `loitering` at 00:01, **critical** because it is night | `test_person_loitering_at_main_gate_0001`, `test_each_rule_first_fires_at_its_scripted_time` |
| 02:30-02:36 | Unknown Black Toyota Camry in the backyard at night | `unknown_vehicle_night` at 02:30 (no dwell alert: stay is under 10 min) | `test_unknown_vehicle_at_night_alert` |
| 03:15-03:18 | Person climbing the perimeter fence | `restricted_zone` (critical) and `suspicious_activity` at 03:15 | `test_restricted_zone_alert`, `test_suspicious_activity_alerts` |
| 10:20-10:36 | Unknown grey Honda Civic parked 16 min at the gate | `unknown_vehicle_dwell` at 10:30, medium | `test_unknown_vehicle_dwell_alert` |
| 13:04 | Telemetry: altitude 75 m | `altitude_breach` | `test_drone_health_alerts` |
| 13:06 | Telemetry: speed 18 m/s | `speed_breach` | `test_drone_speed_and_geofence_alerts` |
| 13:07 | Telemetry: position about 330 m from the dock | `geofence_breach` | `test_drone_speed_and_geofence_alerts` |
| 17:45 | Known truck enters for the second time | `repeat_vehicle_entry`, message "has entered 2 times" | `test_truck_second_entry_alert` |
| 18:30-18:34 | Three people walking together | `group_gathering` once for the whole gathering | `test_group_gathering_alert` |
| 19:10-19:13 | Person running through the garage | `suspicious_activity` at 19:10 | `test_suspicious_activity_alerts` |
| 21:05 | Telemetry: battery 14 % | `low_battery` | `test_drone_health_alerts` |

### 3.2 Normal situations that must stay silent

| Time | Scenario | Why no alert |
|---|---|---|
| 06:00-06:08 | Routine patrol, nothing seen | Empty frames |
| 08:30 | Known truck enters once | A single entry is below the repeat threshold |
| 09:15-09:18 | Two people walking | Below the group size of 3 |
| 11:00 | A person stops for one frame | Far below the loiter time |
| 12:00-12:10 | Known truck parked in the garage | Known vehicles never trigger the dwell rule |
| 14:10 | Delivery van enters | Daytime, single entry, not stationary |
| 15:00 | Pedestrian walks past | Walking is not suspicious |
| 16:20 | Unknown visitor car enters once by day | Daytime and does not stay |
| 21:00-21:05 | Routine patrol before the battery anomaly | Telemetry within limits |

Verified by `test_normal_situations_raise_no_alerts`, which asserts that no alert falls inside any window in `NORMAL_WINDOWS`,
and `test_normal_situations_are_scripted`, which asserts the quiet scenarios are really present in the data.

---

## 4. Dynamic input scenarios

These tests change the *inputs* (configuration, timing, sources, model output) and check that the
system responds correctly.

| Dynamic input | Scenario | Test |
|---|---|---|
| **Changed rule settings** | Loiter time raised from 60 s to 120 s: the loitering alert moves from 00:01 to 00:02 | `test_loiter_setting_changes_pipeline_result` |
| **Rule switched off** | `loitering` disabled: no loitering alerts, other rules unaffected | `test_disabled_rule_does_not_fire`, `test_default_rules_respect_disabled_list` |
| **Re-evaluating stored data** | New settings applied to what is already in the database with **no** new analysis; row counts unchanged, alert times updated | `test_rerun_applies_new_config_to_stored_data`, `test_rerun_is_idempotent` |
| **Known-vehicle list edited** | Adding a label to the known list flips that vehicle from unknown to known in the registry | `test_registry_known_status_follows_config` |
| **Threshold edited** | Dwell time 120 s and group size 2 are respected | `test_dwell_threshold_is_configurable`, `test_group_size_is_configurable` |
| **Corrupt or partial settings file** | Missing file or bad JSON falls back to defaults; unknown keys ignored; missing keys defaulted; tuples survive the JSON round trip | `test_missing_or_corrupt_settings_fall_back_to_defaults`, `test_unknown_keys_ignored_and_missing_keys_defaulted`, `test_settings_round_trip_keeps_tuples` |
| **Different seed or day** | Same seed gives identical output | `test_generation_is_deterministic` |
| **Dict or object input** | The pipeline accepts plain dicts (as read from `.jsonl`) as well as dataclasses | `test_pipeline_accepts_plain_dicts`, `test_jsonl_round_trip` |
| **Time boundaries** | Night window edges (22:00, 05:00); loiter timer resets after a gap; "walking" never counts as loitering | `test_is_night_boundaries`, `test_loitering_timer_resets_after_gap`, `test_walking_person_is_not_loitering` |
| **Re-arming** | A drone-health alert fires once, does not repeat while the condition lasts, and fires again after recovery | `test_low_battery_fires_once_and_rearms`, `test_altitude_breach_fires_once_and_rearms`, `test_speed_breach_fires_once_and_rearms`, `test_geofence_breach_fires_once_and_rearms` |
| **Video content** | A static video is mostly skipped but a heartbeat frame is still kept; a moving video keeps changing frames; a frame budget caps API cost, including across several clips | `test_static_video_skipped_but_heartbeat_kept`, `test_moving_video_keeps_changing_frames`, `test_max_frames_cap`, `test_total_frame_budget_across_videos` |
| **Several clips** | Frame ids stay unique and time chains across clips; a folder of clips is discovered | `test_multiple_videos_unique_ids_and_chained_time`, `test_find_videos_in_folder` |
| **Camera zone source** | Each frame's zone can come from the nearest telemetry record | `test_location_from_nearest_telemetry` |
| **Live, paced arrival** | Frames are pulled lazily one at a time; the interval is measured start to start; no wait before the first frame; no extra wait if processing is already slow; interval 0 never sleeps | `test_paced_*` (5 tests), `test_frames_are_pulled_one_at_a_time_never_all_up_front`, `test_iter_frames_is_lazy_and_matches_extract_frames`, `test_iter_videos_is_lazy_across_clips` |
| **Stream vs batch** | Streaming the synthetic day gives the same counts, alerts and logs as batch ingestion | `test_stream_result_equals_batch_result_on_the_synthetic_day` |
| **Data read while streaming** | A second database connection sees each frame as soon as it is processed | `test_stream_data_is_committed_after_every_frame` |
| **Variable model output** | The VLM's casing, repeated detections and track ids are normalised (e.g. `Truck` becomes `truck`); the prompt carries the zone and time | `test_structured_output_becomes_frame`, `test_prompt_contains_zone_and_time`, `test_track_ids_stable_across_frames_and_unique_within_frame` |
| **Hostile search text** | Quotes and operators in a query cannot break full-text search | `test_full_text_handles_special_characters` |
| **Model selection** | Default Gemini model and environment override | `test_default_model_is_gemini_3_5_flash` |
| **Stream pacing setting** | `StreamConfig` persists and defaults to 5 s | `test_stream_settings_round_trip_and_default` |

---

## 5. Emergency response scenarios

"Emergency" is covered in two senses: events on the property that must be escalated correctly, and
failures of the system itself that must never be silent.

### 5.1 Security emergencies: the right alert, the right severity, once

| Emergency | Expected response | Test |
|---|---|---|
| Intruder lingering at night | `loitering` escalated to **critical** at night, **medium** by day | `test_person_loitering_at_main_gate_0001`, `test_loitering_daytime_is_medium` |
| Anything in a restricted zone | **Critical** alert, once per track and zone | `test_restricted_zone_alert`, `test_restricted_zone` |
| Fence climbing or running | **High** `suspicious_activity`, once per track, and again for a new activity | `test_suspicious_activity_once_per_track` |
| Unknown vehicle at night | **High** alert; known vehicles ignored; unknown vehicles by day ignored | `test_unknown_vehicle_at_night`, `test_known_vehicle_at_night_is_ignored`, `test_unknown_vehicle_by_day_is_ignored` |
| Unknown vehicle lingering | Alert exactly at the dwell threshold, once; **high** at night; ignores known and moving vehicles | `test_unknown_vehicle_dwell_triggers_at_threshold_once`, `test_unknown_vehicle_dwell_is_high_at_night`, `test_unknown_vehicle_dwell_ignores_known_and_moving_vehicles` |
| Group gathering | One alert for the whole gathering, not one per frame | `test_group_gathering`, `test_group_gathering_alert` |
| Repeat entries | Alert from the Nth separate entry; frames of the same entry do not count twice | `test_repeat_vehicle_entry` |
| Alert storms | Each rule reports a condition once and does not repeat on every frame | `test_log_written_once_per_sighting_episode` and the "once" tests above |

### 5.2 Drone emergencies

| Emergency | Expected response | Test |
|---|---|---|
| Battery below 20 % | **High** alert once; re-arms only after recovery to 25 % | `test_low_battery_fires_once_and_rearms` |
| Altitude above 60 m | **Medium** alert once, re-arms after returning under the limit | `test_altitude_breach_fires_once_and_rearms` |
| Speed above 10 m/s | **Medium** alert once, re-arms | `test_speed_breach_fires_once_and_rearms` |
| Drone outside the 150 m geofence | **High** alert once, re-arms on return; no alert when there is no GPS fix | `test_geofence_breach_fires_once_and_rearms`, `test_geofence_ignores_missing_gps_fix` |
| Health problems on video runs | Synthesised telemetry can trigger the health rules on real clips | `test_telemetry_config_can_trigger_health_alerts`, `test_simulated_telemetry_one_record_per_frame_and_health_rules_run` |

### 5.3 System failure emergencies: no silent gaps

The rule is: **a frame that could not be analysed is never treated as "nothing happened".**

| Failure | Expected response | Test |
|---|---|---|
| Gemini call fails after all retries | Frame stored as `unprocessed` with the reason and image path; neighbouring frames and the stream carry on | `test_gemini_failure_marks_frame_not_processed_and_stream_continues`, `test_permanent_failure_degrades_instead_of_crashing` |
| Temporary API error | Retry with backoff succeeds | `test_retry_then_success` |
| Unreadable or missing image | Marked not processed with no API call wasted | `test_unreadable_image_becomes_not_processed` |
| Unexpected analyzer exception | Contained by the pipeline; the stream cannot be killed by one bad frame | `test_analyzer_crash_is_contained_by_the_pipeline` |
| Malformed model output | Marked not processed, with a reason | `test_unusable_model_output_becomes_not_processed` |
| Gap visibility | A **warning** log line is written, **no alert is invented**, and rules do not run on the frame | `test_failed_frame_is_logged_as_a_warning_and_raises_no_alerts` |
| Recovery | Failures are never cached, so a rerun re-sends only the failed frames | `test_failures_are_not_cached`, `test_failed_frames_are_never_cached_so_a_rerun_can_recover` |
| Re-running rules | The not-processed status survives "Save and re-run rules" | `test_rerun_keeps_the_not_processed_status` |
| Telling the owner | `daily_summary` carries a coverage note and `unprocessed_frames` lists the gaps; a clean run reports full coverage | `test_daily_summary_and_queries_expose_the_gap`, `test_clean_run_reports_full_coverage` |
| Telling the agent | The agent has a `get_unprocessed_frames` tool and its prompt forbids reading a gap as "no activity" | `test_agent_has_a_tool_for_unprocessed_frames_and_prompt_warns_about_gaps` |
| Older database | A database without the status columns is migrated in place | `test_existing_database_without_status_columns_is_migrated` |
| Cost control during failures | Cached frames are not re-sent; the cache avoids a second API call | `test_cache_avoids_second_call` |

### 5.4 End to end with the model in the loop

`test_vlm_frames_trigger_night_loitering_alert_and_are_indexed` feeds fake-Gemini output through the whole
pipeline and checks that a night loitering alert (critical) and an after-hours alert are raised and the frames are searchable.
`test_known_truck_from_vlm_is_logged_not_alerted_by_day` checks the opposite: a known truck by day is logged
as `Blue Ford F150 spotted at garage, 12:00.` with no alert.

---

## 6. Test catalogue

### 6.1 Generator: `tests/test_generator.py` (12)
| Test | Verifies |
|---|---|
| `test_generation_is_deterministic` | Same seed gives identical telemetry and frames |
| `test_one_telemetry_record_per_tick` | 1,440 records for 24 h at 60 s |
| `test_frames_only_while_airborne` | Every frame has matching patrolling telemetry (time and zone) |
| `test_frame_ids_unique_and_sequential` | Frame ids run 1..N |
| `test_scenario_contains_expected_truck_events` | Truck at the garage at 12:00 and at the gate at least twice |
| `test_anomalies_injected` | 75 m altitude at 13:04, 14 % battery at 21:05 |
| `test_jsonl_round_trip` | Written files reload with the same counts |
| `test_new_scripted_events_present` | Group of three at 18:30, running person at 19:10, visitor car at 16:20, parked civic at 10:20 |
| `test_speed_and_position_anomalies_injected` | 18 m/s at 13:06, latitude shift at 13:07 |
| `test_telemetry_config_changes_flight_model` | `TelemetryConfig` changes the generated altitude |
| `test_every_rule_has_a_scripted_trigger` | The coverage map matches `ALL_RULES` exactly |
| `test_normal_situations_are_scripted` | Two walkers at 09:15 and a one-frame stop at 11:00 are present |

### 6.2 Rules in isolation: `tests/test_rules.py` (25)
| Test | Verifies |
|---|---|
| `test_is_night_boundaries` | 22:00 and 05:00 edges of the night window |
| `test_loitering_triggers_at_threshold_not_before` | No alert before the loiter time, alert at it |
| `test_loitering_daytime_is_medium` | Severity by day |
| `test_walking_person_is_not_loitering` | Moving people are ignored |
| `test_loitering_timer_resets_after_gap` | A long gap restarts the timer |
| `test_after_hours_person` | Night presence, once per track and zone |
| `test_restricted_zone` | Any detection in a restricted zone |
| `test_unknown_vehicle_at_night` | Unknown vehicle at night |
| `test_known_vehicle_at_night_is_ignored` | Known vehicles do not alert |
| `test_unknown_vehicle_by_day_is_ignored` | The night rule is silent by day |
| `test_repeat_vehicle_entry` | Alert from the Nth separate entry; same-entry frames merge |
| `test_low_battery_fires_once_and_rearms` | Once-only and recovery |
| `test_altitude_breach_fires_once_and_rearms` | Once-only and recovery |
| `test_unknown_vehicle_dwell_triggers_at_threshold_once` | Dwell timing, once |
| `test_unknown_vehicle_dwell_is_high_at_night` | Night escalation |
| `test_unknown_vehicle_dwell_ignores_known_and_moving_vehicles` | No false dwell alerts |
| `test_dwell_threshold_is_configurable` | Config changes the dwell time |
| `test_known_vehicle_is_matched_by_label_ignoring_case` | Known-vehicle matching by label |
| `test_group_gathering` | Below threshold silent, at threshold one alert, same gathering not repeated |
| `test_group_size_is_configurable` | Config changes the group size |
| `test_suspicious_activity_once_per_track` | Walking is ignored; running and fence climbing alert once each |
| `test_speed_breach_fires_once_and_rearms` | Once-only and recovery |
| `test_geofence_breach_fires_once_and_rearms` | Distance check, once-only and recovery |
| `test_geofence_ignores_missing_gps_fix` | No alert without GPS |
| `test_default_rules_respect_disabled_list` | 12 rules by default; disabled rules are removed |

### 6.3 Pipeline end to end: `tests/test_pipeline.py` (17)
| Test | Verifies |
|---|---|
| `test_all_expected_rules_fire` | Exactly the 12 expected rule ids appear in the alerts |
| `test_expected_rules_cover_every_rule` | The expected set equals `ALL_RULES` |
| `test_each_rule_first_fires_at_its_scripted_time` | Each rule's first alert is at its scripted minute |
| `test_normal_situations_raise_no_alerts` | Quiet windows stay quiet |
| `test_person_loitering_at_main_gate_0001` | One critical loitering alert at 00:01 |
| `test_restricted_zone_alert` | One alert at 03:15 |
| `test_unknown_vehicle_at_night_alert` | Backyard Camry at night |
| `test_truck_second_entry_alert` | 17:45, "2 times" |
| `test_drone_health_alerts` | Altitude 13:04, battery 21:05 |
| `test_unknown_vehicle_dwell_alert` | 10:30, medium, grey Honda Civic |
| `test_group_gathering_alert` | One alert for the 4-minute gathering |
| `test_suspicious_activity_alerts` | 03:15 and 19:10 |
| `test_drone_speed_and_geofence_alerts` | 13:06 and 13:07 |
| `test_truck_logged_at_garage_1200` | Log line `Blue Ford F150 spotted at garage, 12:00.` |
| `test_log_written_once_per_sighting_episode` | Four frames, one log line |
| `test_rerun_is_idempotent` | Running twice gives the same counts |
| `test_pipeline_accepts_plain_dicts` | Dict input works and raises the same rules |

### 6.4 Frame index and queries: `tests/test_db_indexing.py` (8), `tests/test_queries.py` (8)
| Test | Verifies |
|---|---|
| `test_all_frames_and_detections_indexed` | Row counts match the input |
| `test_query_by_object_truck` | "Show all truck events" returns only F150 frames, including the garage at 12:00 |
| `test_query_by_object_type_person` | Object-type query |
| `test_query_by_time_window` | 00:00-00:05 returns exactly the four main-gate frames |
| `test_query_by_zone` | Zone and object filter |
| `test_full_text_search` | Full-text search finds "climbing" (3 fence frames) |
| `test_full_text_handles_special_characters` | Quotes and operators do not break search |
| `test_no_match_returns_empty` | Unknown object gives an empty list |
| `test_normalize_time` | `HH:MM` and ISO inputs |
| `test_search_frames_show_all_truck_events` | 16 truck frames across the gate and garage |
| `test_search_frames_with_hhmm_range_and_zone` | Time range plus zone ("main gate") |
| `test_search_falls_back_to_full_text` | Text fallback when no object matches |
| `test_vehicle_history_f150` | Visits and entry count |
| `test_daily_summary_matches_db` | Summary counts equal database counts |
| `test_alert_formatting` | `[CRITICAL] Person loitering at main gate, 00:01.` |
| `test_langchain_tools_return_json` | The five agent tools exist and return JSON |

### 6.5 Settings, registry and frame-aligned telemetry: `tests/test_settings.py` (13)
| Test | Verifies |
|---|---|
| `test_settings_round_trip_keeps_tuples` | Save and load preserve values and tuple types |
| `test_missing_or_corrupt_settings_fall_back_to_defaults` | Safe fallback |
| `test_unknown_keys_ignored_and_missing_keys_defaulted` | Tolerant loading |
| `test_loiter_setting_changes_pipeline_result` | Config drives the pipeline |
| `test_disabled_rule_does_not_fire` | Per-rule switch |
| `test_rerun_applies_new_config_to_stored_data` | Re-evaluation without re-analysis |
| `test_vehicle_registry` | Known and unknown status, entries, sightings, zones, unknown listed first |
| `test_registry_known_status_follows_config` | Registry follows the known-vehicle list |
| `test_telemetry_matches_frame_splits_one_to_one` | One record per frame, same time and zone |
| `test_telemetry_is_deterministic_and_battery_drains` | Seeded, battery only falls |
| `test_telemetry_battery_drain_is_proportional_to_elapsed_time` | 0.4 % per minute |
| `test_telemetry_follows_zone_and_dock` | Docked means altitude and speed zero |
| `test_telemetry_config_can_trigger_health_alerts` | High altitude and low starting battery raise alerts |

### 6.6 Streaming and failure handling: `tests/test_streaming.py` (22)
Covered in sections 4 and 5. Groups: pacing (`test_paced_*`), lazy pulling, one Gemini call per frame,
stream equals batch, simulated telemetry, per-frame commits, and all of the not-processed handling.

### 6.7 Video extraction: `tests/test_video_frames.py` (12)
| Test | Verifies |
|---|---|
| `test_extract_every_second_with_timestamps` | Sampling rate and timestamps |
| `test_static_video_skipped_but_heartbeat_kept` | De-duplication with a guaranteed heartbeat |
| `test_moving_video_keeps_changing_frames` | Motion is kept |
| `test_max_frames_cap` | API cost cap |
| `test_downscale` | Images are downscaled before sending |
| `test_missing_video_raises` | Clear error for a missing file |
| `test_multiple_videos_unique_ids_and_chained_time` | Several clips chain correctly |
| `test_total_frame_budget_across_videos` | One budget across clips |
| `test_location_from_nearest_telemetry` | Zone from the nearest telemetry record |
| `test_find_videos_in_folder` | Folder discovery |
| `test_iter_frames_is_lazy_and_matches_extract_frames` | Lazy and eager give the same frames |
| `test_iter_videos_is_lazy_across_clips` | Decoding stops when the consumer stops |

### 6.8 Gemini analyzer: `tests/test_vlm_analyzer.py` (11)
| Test | Verifies |
|---|---|
| `test_structured_output_becomes_frame` | Structured model output becomes a normalised `Frame` |
| `test_prompt_contains_zone_and_time` | Prompt carries the zone and time |
| `test_track_ids_stable_across_frames_and_unique_within_frame` | Heuristic tracker behaviour |
| `test_cache_avoids_second_call` | Disk cache saves API calls |
| `test_retry_then_success` | Retry with backoff |
| `test_permanent_failure_degrades_instead_of_crashing` | Becomes a not-processed frame |
| `test_failures_are_not_cached` | A rerun can recover |
| `test_analyze_many_preserves_order` | Threaded analysis keeps order |
| `test_vlm_frames_trigger_night_loitering_alert_and_are_indexed` | Model output flows through to alerts and the index |
| `test_known_truck_from_vlm_is_logged_not_alerted_by_day` | Known vehicle logged, no alert |
| `test_default_model_is_gemini_3_5_flash` | Model default and environment override |

---

## 7. Results

| Item | Outcome |
|---|---|
| Automated tests | **128 / 128 passing** |
| Test files | 9 (`db_indexing`, `generator`, `pipeline`, `queries`, `rules`, `settings`, `streaming`, `video_frames`, `vlm_analyzer`) |
| Rules exercised end to end | **12 / 12** (each fires at its scripted time) |
| Quiet scenarios | 9 windows with no alert |

**Defect found by the tests and fixed:** the VLM returned `Truck` instead of `truck` for a vehicle subtype, which would have
broken subtype matching. `TextFrameAnalyzer` now lower-cases subtypes (`test_structured_output_becomes_frame`).

---

## 8. Manual checks

These need a real API key, real footage or a browser, so they are not part of the automated suite.

| Check | How | Expected |
|---|---|---|
| Demo output | `python main.py demo` | Prints the log line `Blue Ford F150 spotted at garage, 12:00.` and the alerts listed in section 3 |
| Dashboard | `streamlit run dashboard.py`, click **Generate + run pipeline** | Every tab shows data; Developer settings saves and re-runs rules |
| Synthetic stream | `python main.py stream --synthetic --interval 0.2` | One line per frame, alerts printed as they occur |
| Gemini analysis | `python main.py video clip.mp4 --max-frames 3` | Valid structured detections |
| Dry run | `python main.py video video_clips/ --dry-run` | Frame count shown, no API calls |
| Real-time pacing | `python main.py stream clip.mp4 --interval 5 --max-frames 6` | One Gemini call per interval, none in parallel |
| Live stream in the UI | Tick *Stream live*, then **Analyse video** | Frames and alerts update as they arrive |
| Agent answers | `python main.py ask "Show all truck events"` | Answer built from tool results |
| Provoked failure | Run a stream with an invalid `GOOGLE_API_KEY` | Frames marked `NOT PROCESSED`, stream continues, dashboard banner appears |
| Agent reports gaps | Ask about a window containing failed frames | The answer states that part of the window was not analysed |

---

## 9. Limits of this testing

- Real Gemini accuracy on real footage is not measured automatically; the fake LLM proves the plumbing, not the model's perception.
- The Streamlit interface and the live agent are verified by hand.
- The tracker is heuristic, so multi-person tracking across long gaps is a known limitation rather than a tested guarantee.

# Code Review — Fantasy Vibes

**Date:** 2026-12-24
**Scope:** Full codebase — `app/`, `src/`, `scripts/`, `tests/`, config
**Reviewer:** Devin (automated review, verified against source)

## Overall Assessment

Well-engineered codebase: consistent XSS escaping via `safe_html`, thoughtful HTTP caching
(dedup locks, negative caching, stale-fallback, Retry-After caps), real test coverage,
localhost-bound Streamlit server, `.env` gitignored and never committed. The model math
(Poisson, Dixon–Coles, Elo, temperature calibration, market-blend) is implemented with care.

The main gaps are at the edges: a few real bugs in the data-source layer, silent data loss
in the prediction pipeline, unguarded API parsing, and some hardcoded-theme/timezone issues
in the UI.

---

## Bugs (fix first)

| Severity | Location | Issue | Fix |
|---|---|---|---|
| bug | `src/data/sources/openfootball.py:104` | `get_matches(season=...)` ignores the `season` arg — `_fetch` always uses `cfg["season"]` | Pass `season` through to `_fetch` |
| bug | `src/data/sources/openfootball.py:101` | Current season cached with `TTL_HISTORICAL` (7d) — mid-season results/standings stale for a week | Use `TTL_CURRENT` when `season == cfg["season"]` |
| bug | `src/data/sources/psl_scraper.py:251` | `LOG_CACHE_FILE` is one file for all `log_slug` values — league A's cached log served for league B | Key cache filename by slug |
| bug | `app/pages/fixtures.py:157`, `app/pages/international.py:232` | Batch predict stores under `m.get("match_id")` but render looks up the `home_away_date` fallback — id-less predictions land under `None` and never display | Use one shared `fixture_id()` helper for store and lookup |
| bug | `src/data/sources/thesportsdb.py:230` | `int(row.get("intRank", 0))` raises `ValueError` on `""`/`null` — one dirty row kills the table | Safe-int helper (like `_cell` in `psl_scraper.py`) |
| bug | `src/data/sources/football_data.py:171` | `get_standings` returns `standings[0]` — multi-group comps (UCL, AFCON) return only group 1 | Concatenate groups or pick the league-phase/`TOTAL` table |
| bug | `src/data/sources/fixture_download.py:63` | `e.get("HomeTeam", "").strip()` → `AttributeError` on JSON `null` | `(e.get("HomeTeam") or "").strip()` (same for AwayTeam) |
| bug | `src/data/prediction_engine.py:1110` | `_fallback` uses primary `self.dc_rho` instead of `comp_rho[competition]` — wrong low-score correlation for cross-competition fallbacks | Use the same comp lookup as `predict` |
| bug | `app/pages/track_record.py:213` | `max(probs)` on all-zero probs displays a bogus "Home" pick on pending entries | Skip pick when `max(probs.values()) == 0` |
| bug | `app/pages/todays_fixtures.py:210` | Fallback hardcodes `get_league_service("PL")` — crashes if "PL" leaves `leagues.json` | Iterate the registry or wrap in try/except |
| bug | `scripts/tune.py:189` | `min()` on `(ll, tag, dict)` tuples → `TypeError` on exact ll tie | Sort by `r[0]` or add index tiebreaker |
| bug | `src/data/sources/bbc.py:82` | `is_dupe` returns True when either date is unparseable, regardless of round — can drop a genuine home/away leg | Require equal round when a date is missing |

## Reliability

| Severity | Location | Issue | Fix |
|---|---|---|---|
| risk | `src/data/sources/composite.py:57,68` | No try/except in the cascade — one source crash kills fallback for all remaining sources | Wrap `get_matches`/`get_standings` calls and continue |
| risk | `src/data/prediction_log.py:38-96` | `_entries` cached in-process forever — a second writer's entries are silently clobbered on next `_save` | Re-stat mtime before save; merge/reload on change |
| risk | `src/data/prediction_log.py:82-95` | One transient read error quarantines the whole track record to `.corrupt-*` | Retry once before quarantining |
| risk | `src/data/utils.py:165` | `Retry-After: 0`/absent → `time.sleep(0)` — hammers the rate-limiter | Floor with `_RETRY_BACKOFF * 2**attempt` |
| risk | `src/data/utils.py:136` | `_STALE_SERVED` grows unboundedly for the process lifetime | Cap size or expire entries |
| risk | `src/data/league_service.py:610` | `refresh_live_matches` refits only on new FT rows *with* `match_id` — id-less feeds never trigger refit | Fall back to a results-signature diff |
| risk | `src/data/league_service.py:388` | `_model_is_fresh()` keys on file mtime, not data signature — can reload a model trained on older results | Store the results signature inside the model JSON |
| risk | `src/data/league_service.py:848` | difflib fallback at cutoff 0.75 silently merges wrong teams into stats | Log fuzzy hits at WARNING / raise the cutoff |
| risk | `src/data/sources/psl_scraper.py:229,235` | `get_standings` parses HTML twice per call (fallback path + forms) | Compute once, reuse |

## Accuracy (model)

| Severity | Location | Issue | Fix |
|---|---|---|---|
| risk | `src/data/prediction_engine.py:898-919` | Score matrix truncated at 6 goals, never renormalized when `rho==0`. 1X2 is renormalized (L927) but `_goal_markets` underestimates "over" lines and scoreline probs lose tail mass — material at high λ | Renormalize the matrix or extend `max_goals` until tail < ε |
| risk | `src/data/prediction_engine.py:469` | `-Timedelta(hours=2)` hard-assumes naive dates are SAST — naive-UTC feeds get double-shifted in dedup/recency weighting | Track source tz per row or store tz explicitly |
| risk | `scripts/backtest.py:89`, `scripts/tune.py:93` | `initial_elo=svc._elo_seed()` injects *current* squad values into historic walk-forward fits — look-ahead leakage inflates reported accuracy | Use point-in-time priors or flat Elo seed |
| risk | `app/pages/live.py:139`, `app/pages/home.py:53` | tz-aware ISO dates formatted without `.astimezone(SAST)` — kickoffs mislabeled as SAST | Convert before `strftime` |
| nit | `src/data/prediction_engine.py:735-761` | `_fit_elo` multiplies updates by recency `weight` — early-season results barely move ratings when priors are least accurate | Consider dropping `weight` from the Elo update |
| nit | `src/data/prediction_engine.py:862-865` | `home_factor` multiplies attack *and* divides defense — a hot streak counts twice in xG | Apply to attack only |
| nit | `src/data/sources/thesportsdb.py:78` | `STATUS_MAP` misses `"Match Finished"`/`"AET"`/`"PEN"` — they map to `scheduled` with nulled scores | Extend the map |

## Performance / Usability

| Severity | Location | Issue | Fix |
|---|---|---|---|
| risk | `app/pages/live.py:56` | Per-session auto-refresh triggers network fetches — N viewers = N fetch storms | Gate refresh on the service's own TTL/last-fetch timestamp |
| risk | `app/pages/todays_fixtures.py:365` | Empty `_predict_all_matches` retries the full prediction storm every rerun | Set an "attempted" flag |
| risk | `app/pages/stats.py:52-56,109-127`, `app/pages/predictions.py:109` | Hardcoded dark colors — unreadable in Light theme | Use `var(--fv-*)` tokens / themed CSS |
| nit | `app/pages/fixtures.py:141-160` | 20 serial predictions under one spinner — slow on cold cache | ThreadPoolExecutor or progress bar (like `international.py`) |
| nit | `app/pages/fixtures.py:243`, `app/pages/international.py:275` | Feed-supplied `round`/`competition_name` interpolated unescaped into `unsafe_allow_html` — the one place `safe_html` is missed | Wrap with `safe_html` |
| nit | `app/pages/predictions.py:77`, `app/pages/international.py:297` | Unguarded `predict` calls blank the whole page on exception | try/except + `show_error_message` |
| nit | `app/pages/track_record.py:266` | Full unbounded entry list rendered — log is already ~300KB | Cap or paginate |
| nit | `app/pages/live.py:150` + `app/ui.py:1109` | `" SAST"` appended to any time containing a colon — mislabels non-local times | Normalize tz at call sites |
| nit | `app/main.py:267` | `service.refresh()` is synchronous on a shared `cache_resource` — one user's refresh blocks/mutates all sessions | Lock or document single-user intent |
| nit | `app/main.py:317` | `st.exception(e)` leaks tracebacks/paths if ever deployed beyond localhost | Gate behind a debug flag |

## Housekeeping

- `src/data/sources/psl_scraper.py:13` — imports `_norm_key` from `prediction_engine` (data layer → prediction layer dependency, circular-import hazard). Move the normalizer to `utils.py`.
- `src/data/prediction_engine.py:550` — `home_advantage` fitted/serialized but never read. Use or remove.
- `src/data/utils.py:172` — `prune_cache()` runs at module import (disk scan side effect on every import/test). Move behind app startup.
- `src/data/utils.py:427` — `apply_postponements` rewrites `cancelled` → `postponed`. Add `"cancelled"`/`"postponed"` to the skip set.
- `src/data/utils.py:371` — `compute_table` "last 5 form" depends on input ordering. Sort by `m["date"]` internally.
- `src/data/league_service.py:269` — `_results_signature` uses salted `hash()` — can't be persisted/compared across processes. Use `hashlib` if needed for model freshness (see above).
- `src/data/sources/thesportsdb.py:132` — `date.today()` uses server-local date, not `sast_now()`.
- `src/data/sources/football_data.py:33` — dead defensive block in `_load_api_key`.
- `src/data/league_service.py:1001` — `math.log(v)` with no `v>0` guard in `_team_value_seed` — one bad row in `team_values.json` silently aborts retrain.
- `scripts/results_on.py:48` — date filter compares raw strings; parse `date` objects instead.
- `scripts/tune2.py:75` — `evaluate()` can return `None`; guard before printing `s['ll']`.
- Repo root clutter: `bt_*.txt`, `retrain_*.txt`, `tune_*.txt`, `go-vs-python-review.pdf` are local artifacts (gitignored). Consider a `runs/` dir.

## Security Notes

- `.env` contains a real `FOOTBALL_DATA_API_KEY` but is gitignored and was never committed — verified.
- `unsafe_allow_html=True` is used broadly but escaping via `safe_html` is consistent — the only gaps are `fixtures.py:243` and `international.py:275` (listed above).
- Streamlit binds to `localhost` on fixed port 8502 — good.
- No `eval`/`exec`/`pickle`/`subprocess`/`verify=False` anywhere.
- If the API key has ever been exposed outside `.env`, rotate it — it lives in plaintext.

## Highest-Leverage Fixes

1. **`openfootball.py`** — `season` ignored + 7-day cache on the current season: the no-key fallback path is both wrong and stale.
2. **`fixtures.py` / `international.py`** — `match_id` key mismatch: silent data loss on two pages.
3. **`composite.py`** — wrap source calls so one crash can't defeat the whole fallback chain.
4. **`prediction_engine.py`** — renormalize the truncated score matrix so goal markets and scorelines carry full probability mass.
5. **`prediction_log.py`** — mtime check + merge on save so concurrent writers don't clobber the track record.

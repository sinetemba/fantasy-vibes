"""Today's fixtures page showing matches across all configured leagues."""

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from itertools import groupby
from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st

from app.ui import (
    apply_theme,
    display_disclaimer,
    display_header,
    fixture_id,
    get_league_service,
    match_card_html,
)
from src.data import LeagueService, prediction_log
from src.data.league_service import dedupe_matches, default_league_code, match_importance
from src.data.sources.bbc import BBCSource
from src.data.sources.composite import CompositeDataSource
from src.data.sources.fixture_download import FixtureDownloadSource
from src.data.sources.football_data import FootballDataSource
from src.data.sources.openfootball import OpenfootballSource
from src.data.sources.psl_scraper import PSLScraperSource
from src.data.sources.thesportsdb import TheSportsDBSource
from src.data.utils import apply_postponements, bust_live_cache, kickoff_sast, sast_now

logger = logging.getLogger(__name__)

# How many fixtures get auto-predictions on first load — each predicted
# league may need a full service build (fetch + fit), so uncapped
# auto-prediction can block the page for a long time on a cold cache.
AUTO_PREDICT_LIMIT = 10

STATUS_GROUPS = {
    "live": ["live", "half_time"],
    "played": ["full_time"],
    "scheduled": ["scheduled", "postponed", "cancelled"],
}
STATUS_LABELS = {"live": "🔴 Live", "played": "✅ Completed", "scheduled": "📅 Scheduled"}


def _match_date(m: Dict[str, Any]) -> date:
    try:
        return kickoff_sast(m["date"]).date()
    except Exception:
        return date.min


def _apply_league_postponements(
    fixtures: List[Dict[str, Any]], leagues: Dict[str, Dict[str, Any]]
) -> None:
    """Apply configured fixture call-offs (e.g. election-day postponements)
    to each league's rows in place — feeds usually still list them as scheduled."""
    by_code: Dict[Optional[str], List[Dict[str, Any]]] = {}
    for m in fixtures:
        by_code.setdefault(m.get("league_code"), []).append(m)
    for code, rows in by_code.items():
        apply_postponements(rows, leagues.get(code) or {})


def _dedupe_fixtures(fixtures: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Collapse rows for the same fixture coming from different feeds. Feeds
    are appended in priority order, so on a collision the earlier row wins."""
    rank = {id(m): i for i, m in enumerate(fixtures)}
    return dedupe_matches(
        fixtures, prefer=lambda new, kept: rank[id(new)] < rank[id(kept)]
    )


@st.cache_data(ttl=3600, show_spinner=False)
def _load_thesportsdb_id_to_code() -> Dict[str, str]:
    """Map TheSportsDB league ids to configured league codes."""
    path = Path(__file__).resolve().parent.parent.parent / "data" / "leagues.json"
    try:
        with open(path, "r", encoding="utf-8") as f:
            leagues = json.load(f)
    except Exception:
        return {}
    return {
        str(cfg["thesportsdb"]["league_id"]): code
        for code, cfg in leagues.items()
        if "thesportsdb" in cfg and cfg["thesportsdb"].get("league_id")
    }


@st.cache_data(ttl=3600, show_spinner=False)
def _load_leagues() -> Dict[str, Dict[str, Any]]:
    """Load the leagues registry."""
    path = Path(__file__).resolve().parent.parent.parent / "data" / "leagues.json"
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


@st.cache_data(ttl=300, show_spinner=False)
def _load_todays_fixtures(today: str) -> List[Dict[str, Any]]:
    target = date.fromisoformat(today)
    fixtures: List[Dict[str, Any]] = []
    leagues = _load_leagues()

    # TheSportsDB eventsday gives all soccer fixtures for this date (free demo key works).
    try:
        tsdb_matches = TheSportsDBSource().get_matches_by_date(target)
        if tsdb_matches:
            id_to_code = _load_thesportsdb_id_to_code()
            for m in tsdb_matches:
                tsdb_id = str(m.get("league_code", ""))
                if tsdb_id not in id_to_code:
                    continue  # only configured leagues — eventsday covers everything
                m["league_code"] = id_to_code[tsdb_id]
                m["league_name"] = leagues.get(m["league_code"], {}).get("name", "")
                fixtures.append(m)
    except Exception as exc:
        logger.warning(f"TheSportsDB eventsday failed: {exc}")

    # Football-Data.org for configured leagues (often has scheduled fixtures TheSportsDB misses).
    fd_covered = set()
    try:
        fd_source = FootballDataSource()
        entries = [
            (code, cfg) for code, cfg in leagues.items() if "football_data" in cfg
        ]

        def _fd_rows(item):
            code, cfg = item
            try:
                fd_matches = fd_source.get_matches(
                    cfg,
                    date_from=today,
                    date_to=today,
                    ttl_seconds=1800,
                )
            except Exception as exc:
                logger.warning(f"Football-Data fixtures for {code} failed: {exc}")
                return code, []
            rows = []
            for m in fd_matches:
                row = dict(m)
                row["league_code"] = code
                row["league_name"] = cfg["name"]
                rows.append(row)
            return code, rows

        with ThreadPoolExecutor(max_workers=min(6, len(entries) or 1)) as pool:
            for code, rows in pool.map(_fd_rows, entries):
                if rows:
                    fd_covered.add(code)
                fixtures.extend(rows)
    except Exception as exc:
        logger.warning(f"Football-Data fixtures failed: {exc}")

    # Pull remaining leagues through the source cascade — PSL (scraper) and
    # the international competitions (BBC) that eventsday/Football-Data
    # miss. Leagues whose Football-Data date query already returned today's
    # fixtures are skipped: the cascade would only re-fetch the same
    # season feed and re-filter it by date.
    source = CompositeDataSource(
        match_sources=[
            FixtureDownloadSource(),
            BBCSource(),
            FootballDataSource(),
            OpenfootballSource(),
            PSLScraperSource(),
            TheSportsDBSource(),
        ],
        standings_sources=[],
    )

    def _league_rows(item):
        code, cfg = item
        try:
            league_matches = source.get_matches(cfg)
        except Exception as exc:
            logger.warning(f"{code} fixtures failed: {exc}")
            return []
        rows = []
        for m in league_matches:
            if _match_date(m) != target:
                continue
            row = dict(m)
            row["league_code"] = code
            row["league_name"] = cfg.get("name", code)
            rows.append(row)
        return rows

    cascade_entries = [(c, cfg) for c, cfg in leagues.items() if c not in fd_covered]
    with ThreadPoolExecutor(max_workers=6) as pool:
        for rows in pool.map(_league_rows, cascade_entries):
            fixtures.extend(rows)

    _apply_league_postponements(fixtures, leagues)

    if fixtures:
        # Dedupe across sources: feeds disagree on name spelling
        # ("Man City" vs "Manchester City", "Fenerbahçe" vs "Fenerbahce")
        # and kickoff can drift by minutes or sit either side of a timezone
        # midnight, so compare on team equivalence plus a tolerant window.
        unique = _dedupe_fixtures(fixtures)
        unique.sort(key=lambda m: (m.get("league_name", ""), m.get("date") or ""))
        return unique

    # Fallback: iterate configured leagues and filter by today's date.
    fallback: List[Dict[str, Any]] = []
    for code, cfg in leagues.items():
        try:
            league_service = get_league_service(code)
        except Exception as exc:
            logger.error(f"Could not load league {code}: {exc}")
            continue
        for m in league_service.get_matches():
            if _match_date(m) != target:
                continue
            row = dict(m)
            row["league_code"] = code
            row["league_name"] = cfg.get("name", code)
            fallback.append(row)
    _apply_league_postponements(fallback, leagues)
    fallback = _dedupe_fixtures(fallback)
    fallback.sort(key=lambda m: (m["league_name"], m.get("date") or ""))
    return fallback


def _league_service_for(code: str) -> LeagueService:
    """Return a cached LeagueService for a configured league code."""
    return get_league_service(code)


def _predict_all_matches(matches: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Generate predictions for every match. Falls back to a generic model for unconfigured leagues."""
    predictions: Dict[str, Any] = {}
    fallback_svc = None
    by_code: Dict[str, List] = {}
    for m in matches:
        code = m.get("league_code")
        if not code:
            continue
        try:
            svc = _league_service_for(code)
            pred = svc.predict_fixture(m, log=False)
            predictions[fixture_id(m)] = pred
            by_code.setdefault(code, []).append((m, pred))
        except ValueError as exc:
            if "Unknown league code" not in str(exc):
                logger.warning(f"Prediction failed for {m.get('match_id')}: {exc}")
                continue
            # Unconfigured TheSportsDB league: use a fallback model so every fixture gets a prediction.
            if fallback_svc is None:
                try:
                    fallback_svc = _league_service_for(default_league_code())
                except Exception as inner:
                    logger.warning(f"Could not create fallback prediction service: {inner}")
                    continue
            pred = fallback_svc.predict(m["home_team"], m["away_team"])
            predictions[fixture_id(m)] = pred
        except Exception as exc:
            logger.warning(f"Prediction failed for {m.get('match_id')}: {exc}")
    # One log write per league instead of one per fixture.
    for code, pairs in by_code.items():
        try:
            prediction_log.record(code, pairs)
        except Exception as exc:
            logger.warning(f"Could not log predictions for {code}: {exc}")
    return predictions


def _clear_cache():
    """Force today's fixtures to refetch: clear the page memoisation and open
    a live-refresh window so source calls bypass their TTLs. Cache files stay
    intact — other pages keep their cached data."""
    _load_todays_fixtures.clear()
    bust_live_cache(30)


def _top_games(matches: List[Dict[str, Any]], n: int = 5) -> List[Dict[str, Any]]:
    """Marquee fixtures for the day, ranked by shared importance scoring
    (national-team ratings + competition bonus). Only live/scheduled games
    count, and zero-scoring fixtures are dropped so the section hides on
    plain domestic slates."""
    watchable = [m for m in matches if m.get("status") in ("live", "half_time", "scheduled")]
    ranked = sorted(watchable, key=match_importance, reverse=True)
    return [m for m in ranked if match_importance(m) > 0][:n]


def render(service: LeagueService):
    apply_theme()

    today = sast_now().date()
    with st.spinner("Loading today's fixtures..."):
        matches = _load_todays_fixtures(today.isoformat())

    today_str = today.strftime("%A, %d %B %Y")
    if matches:
        leagues = sorted({m["league_name"] for m in matches})
        subtitle = f"{', '.join(leagues)} - {today_str}"
    else:
        subtitle = f"All leagues - {today_str}"
    display_header("Today's Fixtures", subtitle)

    if not matches:
        st.info("No fixtures found across the configured leagues for today.")
        return

    # Predictions are keyed to the date they were generated for — a session
    # that survives midnight shouldn't show yesterday's predictions.
    if st.session_state.get("today_predictions_date") != today.isoformat():
        st.session_state["today_predictions"] = {}
        st.session_state["today_predictions_date"] = today.isoformat()

    # One labelled multi-select with per-status counts (counted over all of
    # today's fixtures) instead of unlabelled toggles under metrics.
    counts = {
        group: sum(1 for m in matches if m.get("status") in statuses)
        for group, statuses in STATUS_GROUPS.items()
    }
    shown = st.pills(
        "Show",
        list(STATUS_GROUPS),
        selection_mode="multi",
        default=list(STATUS_GROUPS),
        format_func=lambda g: f"{STATUS_LABELS[g]} ({counts[g]})",
        key="today_status",
    ) or []
    visible_statuses = {s for g in shown for s in STATUS_GROUPS[g]}
    visible_matches = [m for m in matches if m.get("status") in visible_statuses]
    live_only = shown == ["live"]

    if not visible_matches:
        st.info("No fixtures match the selected filters.")
        return

    c1, c2, c3 = st.columns([4, 1, 1])
    with c1:
        st.markdown("Fixture list aggregated across all configured leagues for the current day.")
    with c2:
        if st.button("🔄 Refresh", use_container_width=True):
            _clear_cache()
            st.session_state["today_predictions"] = {}
            st.session_state.pop("today_pred_attempted", None)
            st.rerun()
    with c3:
        if st.button("🔮 Regenerate Predictions", use_container_width=True):
            with st.spinner("Predicting selected fixtures..."):
                new = _predict_all_matches(visible_matches)
                st.session_state["today_predictions"].update(new)
            missed = len(visible_matches) - len(new)
            st.session_state["today_pred_warning"] = (
                f"{missed} fixture(s) could not be predicted — service unavailable."
                if missed
                else ""
            )
            st.rerun()
    if st.session_state.get("today_pred_warning"):
        st.warning(st.session_state.pop("today_pred_warning"))

    # Auto-generate predictions on first load, capped — every distinct
    # league may trigger a full service build (fetch + model fit), so an
    # uncapped pass can block the page for a long time on a cold cache.
    # Marquee fixtures (national ratings + competition bonus) go first.
    # The attempted flag stops an all-failed run from retrying the whole
    # prediction storm on every rerun.
    if not st.session_state["today_predictions"] and not st.session_state.get(
        "today_pred_attempted"
    ):
        st.session_state["today_pred_attempted"] = True
        ranked = sorted(visible_matches, key=match_importance, reverse=True)
        to_predict = ranked[:AUTO_PREDICT_LIMIT]
        if to_predict:
            with st.spinner("Generating predictions for selected fixtures..."):
                st.session_state["today_predictions"] = _predict_all_matches(to_predict)
            if len(visible_matches) > len(to_predict):
                st.caption(
                    f"Auto-predicted {len(to_predict)} of {len(visible_matches)} "
                    "fixtures — 'Regenerate Predictions' covers the rest."
                )

    predictions = st.session_state.get("today_predictions", {})

    # Marquee fixtures pinned above the full list — on international weeks
    # this surfaces the strongest national-team matchups; on club nights the
    # CL/EL bonus keeps European games at the top.
    top = _top_games(matches)
    if top:
        st.markdown("### ⭐ Top Games")
        for m in top:
            _render_match(m, predictions)
        st.markdown("---")

    if live_only:
        # Live-only view: flat list ranked by importance — same scoring as
        # the Top Games section (national ratings + competition bonus).
        ranked_live = sorted(visible_matches, key=match_importance, reverse=True)
        st.markdown(f"### 🔴 Live Now ({len(ranked_live)})")
        for m in ranked_live:
            _render_match(m, predictions)
    else:
        for league_name, league_matches in groupby(visible_matches, key=lambda m: m["league_name"]):
            league_list = list(league_matches)
            st.markdown(f"### 🏆 {league_name} ({len(league_list)})")
            for m in league_list:
                _render_match(m, predictions)

    display_disclaimer()


def _render_match(m: Dict[str, Any], predictions: Optional[Dict[str, Any]] = None):
    time = ""
    if m.get("date"):
        try:
            dt = kickoff_sast(m["date"])
            time = dt.strftime("%H:%M")
        except Exception:
            pass

    minutes = m.get("minutes_elapsed") or ""
    if m.get("status") == "full_time":
        minutes = "FT"
    elif m.get("status") == "live":
        minutes = minutes or "LIVE"

    pred = predictions.get(fixture_id(m)) if predictions else None
    st.markdown(
        match_card_html(
            m["home_team"],
            m["away_team"],
            m.get("home_score"),
            m.get("away_score"),
            m.get("status", "scheduled"),
            str(minutes),
            round_label=" · ".join(
                p for p in (m.get("round", ""), m.get("postponed_reason", "")) if p
            ),
            time=time,
            venue=m.get("venue") or "",
            prediction=pred,
        ),
        unsafe_allow_html=True,
    )
